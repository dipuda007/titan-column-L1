"""
Global estimator of the 18 hidden L1 parameters from per-setting features (features.predict_vec layout, 14 per
setting) with their 14x14 information matrices.

    x_hat, cov, diag = fit_global(model, illum, settings, feats, infos, x0=None, prior=True, staged=True)

Parameters are handled internally in prior-normalised units z = (x - nominal) / prior_sigma.
"""
from __future__ import annotations

import time

import numpy as np

import features as F
from fm import PARAM_KEYS, L1_DEFLECTORS

# finite-difference steps (physical units)
STEP = {"z_mm": 0.05, "half_width_mm": 0.02, "gain": 2e-4, "gain_mT_per_unit": 2e-5, "rotation_deg": 0.05}


def info_sqrt(I):
    """L with L L^T = I (I symmetric PSD, negative eigenvalues clipped): residual r = L^T e."""
    I = 0.5 * (I + I.T)
    w, V = np.linalg.eigh(I)
    w = np.clip(w, 0, None)
    return V * np.sqrt(w)[None, :]


def nominal_vector(model):
    return np.array([model.nominal_value(k) for k in PARAM_KEYS])


def prior_vector(model):
    return np.array([model.prior(k) for k in PARAM_KEYS])


# ------------------------------------------------------------------ optional process pool (parallel Jacobian)
_W = {}


def _winit(nominal, settings):
    try:                                       # one numba thread per worker (the pool provides the parallelism)
        import numba
        numba.set_num_threads(1)
    except Exception:                          # noqa: BLE001
        pass
    import fm as _fm
    import design as _D
    m = _fm.ColumnModel(nominal)
    _W["m"], _W["il"], _W["st"] = m, _D.IllumBank(m), settings


def _wpred(args):
    x, sel = args[0], args[1]
    R = args[2] if len(args) > 2 else None
    m = _W["m"]
    m.set_params(np.asarray(x, float))
    if R:
        return [F.predict_sec_vec(m, _il(_W["il"], _W["st"][i]), _W["st"][i], R) for i in sel]
    return [predict_one(m, _W["il"], _W["st"][i]) for i in sel]


def make_pool(nominal, settings, n_workers=None):
    """A multiprocessing pool whose workers each hold a column model and the settings (for fit_global)."""
    import multiprocessing as mp_
    import os
    n = n_workers or max(1, (os.cpu_count() or 2) - 1)
    return mp_.get_context("spawn").Pool(n, initializer=_winit, initargs=(nominal, list(settings)))


def _il(il, st):
    return il.for_setting(st) if hasattr(il, "for_setting") else il


def predict_one(model, il, st, ht=0.0):
    return F.predict_vec(model, _il(il, st), st, ht)


def predict_all(model, il, settings, x, ht=0.0):
    model.set_params(x)
    return np.array([predict_one(model, il, st, ht) for st in settings])


def jacobian_all(model, il, settings, x, idx=None, central=False):
    """d features / d x for every setting: (n_settings, 14, 18) (only columns idx computed)."""
    idx = range(len(PARAM_KEYS)) if idx is None else idx
    f0 = predict_all(model, il, settings, x)
    J = np.zeros(f0.shape + (len(PARAM_KEYS),))
    for j in idx:
        h = STEP[PARAM_KEYS[j][1]]
        xp = x.copy(); xp[j] += h
        fp = predict_all(model, il, settings, xp)
        if central:
            xm = x.copy(); xm[j] -= h
            fm_ = predict_all(model, il, settings, xm)
            J[:, :, j] = (fp - fm_) / (2 * h)
        else:
            J[:, :, j] = (fp - f0) / h
    model.set_params(x)
    return J, f0


def _relevant(settings, which):
    """Settings indices used in a stage ('defl': settings with a deflector on; 'all')."""
    if which == "all":
        return list(range(len(settings)))
    return [i for i, st in enumerate(settings) if any(np.any(np.asarray(v) != 0)
                                                      for k, v in st.get("deflector", {}).items()
                                                      if k in L1_DEFLECTORS)]


def _lm(resid_jac, z0, max_iter=30, tol=1e-6, verbose=False, label="", jac_every=1):
    """Levenberg-Marquardt in prior-normalised units. resid_jac(z, need_jac) -> (r, J or None)."""
    z = np.asarray(z0, float).copy()
    r, J = resid_jac(z, True)
    cost = float(r @ r)
    lam = 1e-3
    it = 0
    for it in range(max_iter):
        g = J.T @ r
        H = J.T @ J
        dH = np.diag(np.diag(H)) + 1e-12 * np.eye(len(z))
        improved = False
        for _ in range(12):
            step = -np.linalg.solve(H + lam * dH, g)
            r2, _ = resid_jac(z + step, False)
            c2 = float(r2 @ r2)
            if np.isfinite(c2) and c2 < cost:
                improved = True
                break
            lam *= 10
        if not improved:
            break
        z = z + step
        rel = (cost - c2) / max(cost, 1e-300)
        cost = c2
        lam = max(lam / 10, 1e-9)
        if verbose:
            print("  %s it %d cost %.6g |step| %.3g lam %.1e" % (label, it, cost, np.abs(step).max(), lam), flush=True)
        if rel < tol or np.abs(step).max() < 1e-5:
            break
        if it == max_iter - 1:                          # no Jacobian after the final iteration (it is not used)
            break
        if jac_every > 1 and (it + 1) % jac_every:      # Broyden rank-1 update instead of a new Jacobian
            J = J + np.outer(r2 - r - J @ step, step) / max(float(step @ step), 1e-300)
            r = r2
        else:
            r, J = resid_jac(z, True)
    return z, cost, it + 1


def fit_global(model, il, settings, feats, infos, x0=None, prior=True, staged=False, scale_chi2=True,
               max_iter=40, verbose=False, anneal=(1e-6, 1e-4, 1e-2, 1.0), anneal_iter=12, pool=None):
    """Estimate the 18 parameters. Returns x_hat (physical units, PARAM_KEYS order), covariance (18x18),
    diagnostics. Each iteration costs (n_free + 1) x n_settings predictions (~4 ms each)."""
    t0 = time.time()
    feats = [np.asarray(f, float) for f in feats]
    Ls = [info_sqrt(np.asarray(I, float)) for I in infos]
    nom, ps = nominal_vector(model), prior_vector(model)
    x = nom.copy() if x0 is None else np.asarray(x0, float).copy()
    npar = len(PARAM_KEYS)
    nfev = [0]

    wscale = [1.0]

    def make(sel, free):
        free = np.asarray(free)

        def unpack(zf):
            xx = x.copy()
            xx[free] = nom[free] + zf * ps[free]
            return xx

        def preds(xx):
            nfev[0] += 1
            if pool is not None:
                return pool.map(_wpred, [(xx, sel)])[0]
            model.set_params(xx)
            return [predict_one(model, il, settings[i]) for i in sel]

        def preds_many(xs):
            nfev[0] += len(xs)
            if pool is not None:
                return pool.map(_wpred, [(xx, sel) for xx in xs], chunksize=1)
            out = []
            for xx in xs:
                model.set_params(xx)
                out.append([predict_one(model, il, settings[i]) for i in sel])
            return out

        def resid_from(xx, P):
            sw = np.sqrt(wscale[0])
            r = [sw * (Ls[i].T @ (feats[i] - p)) for i, p in zip(sel, P)]
            if prior:
                r.append((xx - nom) / ps)
            return np.concatenate(r)

        def resid_jac(zf, need_jac):
            xx = unpack(zf)
            if not need_jac:
                return resid_from(xx, preds(xx)), None
            xs = [xx]
            for j in free:
                xp = xx.copy(); xp[j] += STEP[PARAM_KEYS[j][1]]
                xs.append(xp)
            allP = preds_many(xs)
            P0 = allP[0]
            r = resid_from(xx, P0)
            J = np.zeros((len(r), len(free)))
            for c, j in enumerate(free):
                h = STEP[PARAM_KEYS[j][1]]
                Pp = allP[c + 1]
                sw = np.sqrt(wscale[0])
                col = [-sw * (Ls[i].T @ ((pp - p0) / h)) * ps[j] for i, pp, p0 in zip(sel, Pp, P0)]
                if prior:
                    pc = np.zeros(npar); pc[j] = 1.0
                    col.append(pc)
                J[:, c] = np.concatenate(col)
            model.set_params(xx)
            return r, J
        return unpack, resid_jac

    stages = []
    if staged:
        dfl = [j for j, k in enumerate(PARAM_KEYS) if k[0] in L1_DEFLECTORS]
        lns = [j for j, k in enumerate(PARAM_KEYS) if k[0] not in L1_DEFLECTORS]
        nodefl = [i for i in range(len(settings)) if i not in _relevant(settings, "defl")]
        stages = [("lenses", nodefl or _relevant(settings, "all"), lns, 12),
                  ("deflectors", _relevant(settings, "defl") or _relevant(settings, "all"), dfl, 12)]
    for a in (anneal or ())[:-1]:
        stages.append(("anneal %.0e" % a, _relevant(settings, "all"), list(range(npar)), anneal_iter, a))
    stages = [s if len(s) == 5 else s + (1.0,) for s in stages]
    stages.append(("joint", _relevant(settings, "all"), list(range(npar)), max_iter, 1.0))
    hist = []
    for name, sel, free, nit, wsc in stages:
        wscale[0] = wsc
        unpack, resid_jac = make(sel, free)
        z0 = (x[free] - nom[free]) / ps[free]
        z, cost, its = _lm(resid_jac, z0, max_iter=nit, verbose=verbose, label=name, tol=1e-6 if wsc >= 1 else 1e-3)
        x = unpack(z)
        hist.append(dict(stage=name, cost=cost, iters=its, seconds=round(time.time() - t0, 1)))
        if verbose:
            print("stage %-10s cost %.6g iters %d (%.1fs)" % (name, cost, its, time.time() - t0), flush=True)
    wscale[0] = 1.0
    unpack, resid_jac = make(_relevant(settings, "all"), list(range(npar)))
    zf = (x - nom) / ps
    rr, Jz = resid_jac(zf, True)
    n_data = sum(int(np.sum(np.linalg.eigvalsh(0.5 * (np.asarray(I) + np.asarray(I).T)) > 1e-300 * 0 + 0))
                 for I in infos)
    chi2_data = float(np.sum(rr[:-npar] ** 2)) if prior else float(np.sum(rr ** 2))
    red = chi2_data / max(1, n_data - npar)
    H = Jz.T @ Jz
    Hp = np.eye(npar) if prior else np.zeros((npar, npar))
    Hd = H - Hp
    Cz = np.linalg.inv((Hd / red if (scale_chi2 and red > 1) else Hd) + Hp)
    cov = Cz * np.outer(ps, ps)
    diag = dict(stages=hist, chi2=chi2_data, n_data=n_data, red_chi2=red, seconds=time.time() - t0,
                n_predict_sets=nfev[0])
    return x, cov, diag


def fisher_sigma(model, il, settings, infos, x=None, prior=True):
    """Predicted 1-sigma (physical units) of the 18 parameters for a design (settings + per-setting info)."""
    x = nominal_vector(model) if x is None else np.asarray(x, float)
    J, _ = jacobian_all(model, il, settings, x)
    ps = prior_vector(model)
    H = np.zeros((len(PARAM_KEYS),) * 2)
    for Js, I in zip(J, infos):
        H += Js.T @ np.asarray(I) @ Js
    if prior:
        H += np.diag(1 / ps ** 2)
    C = np.linalg.inv(H)
    return np.sqrt(np.diag(C)), C


def fit_global_multistart(model, il, settings, feats, infos, n_starts=4, seed=0, pool=None, verbose=False,
                          **kw):
    """fit_global from nominal and from (n_starts - 1) random prior draws (|z| <= 1.5); the lowest final cost
    wins. Returns (x, cov, diag) with diag['starts'] = [(cost, x), ...]."""
    nom, ps = nominal_vector(model), prior_vector(model)
    rng = np.random.default_rng(seed)
    starts = [nom.copy()] + [nom + np.clip(rng.normal(0, 1, len(nom)), -1.5, 1.5) * ps for _ in range(n_starts - 1)]
    best, results = None, []
    for k, x0 in enumerate(starts):
        x, cov, dg = fit_global(model, il, settings, feats, infos, x0=x0, pool=pool, verbose=False, **kw)
        cost = dg["chi2"] + float(np.sum(((x - nom) / ps) ** 2))
        results.append((cost, x))
        if verbose:
            print("start %d: cost %.1f red_chi2 %.3f (%.0fs)" % (k, cost, dg["red_chi2"], dg["seconds"]), flush=True)
        if best is None or cost < best[0]:
            best = (cost, x, cov, dg)
    cost, x, cov, dg = best
    dg = dict(dg, starts=results)
    return x, cov, dg
