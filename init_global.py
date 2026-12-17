"""
Coarse GLOBAL initialisation of the 18 hidden parameters (the true column can be far from nominal:
magnifications differ by x10-x20 at the same commands, so local Gauss-Newton from nominal fails).

Stage 1 (lenses, 12 params): differential evolution over the truncated prior box on the lens-only settings,
    using the fast batched paraxial model (fastpar) and robust features:
        a = conformal part of A (complex: magnification * e^{i rotation})  ->  residual log(a_pred / a_obs)
        b = d_+x (complex, defocus-like offset of the +x diffracted copy)    ->  loose residual (aberrations)
    then a local least-squares polish (still fast model).
Stage 2 (deflectors, 6 params) and the joint polish run on the exact model (globalfit), from this start.

    x0 = initial_lenses(model, il, settings, feats, infos=None)    -> (18,) vector (deflectors nominal)
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import differential_evolution, least_squares

import fm
import fastpar

LENS_IDX = np.arange(12)


def conformal(A):
    """complex conformal part of 2x2 (..., 2, 2) matrices: ((A11 + A22) + i (A21 - A12)) / 2."""
    return 0.5 * ((A[..., 0, 0] + A[..., 1, 1]) + 1j * (A[..., 1, 0] - A[..., 0, 1]))


def robust_obs(feats):
    """feats (S, 14) -> complex a (S,), complex b (S,) (b in camera metres, the +x copy)."""
    F = np.asarray(feats, float)
    a = conformal(F[:, :4].reshape(-1, 2, 2))
    b = F[:, 6] + 1j * F[:, 7]
    return a, b


def lens_only(settings):
    return [i for i, st in enumerate(settings) if not any(np.any(np.asarray(v) != 0) for v in
                                                          st.get("deflector", {}).values())]


class LensCost:
    def __init__(self, fp, settings, a_obs, b_obs, x_base, ps, sig_a=1e-3, sig_b_px=0.3, rel_b=0.15,
                 w_b=1.0, prior_w=1.0, a_ok=None):
        self.fp, self.settings = fp, settings
        self.a_obs, self.b_obs = a_obs, b_obs
        self.x_base, self.ps = x_base.copy(), ps
        self.sig_a = sig_a
        self.sig_b = sig_b_px * fm.CAM_PX + rel_b * np.abs(b_obs)
        self.w_b, self.prior_w = w_b, prior_w
        self.a_ok = np.ones(len(a_obs), bool) if a_ok is None else a_ok

    def X(self, Z):
        Z = np.atleast_2d(Z)
        X = np.tile(self.x_base, (len(Z), 1))
        X[:, LENS_IDX] = self.x_base[LENS_IDX] + Z * self.ps[LENS_IDX]
        return X

    def resid(self, Z):
        Z = np.atleast_2d(Z)
        Fp = self.fp.features(self.X(Z), self.settings)
        a = conformal(Fp[..., :4].reshape(len(Z), -1, 2, 2))
        b = Fp[..., 6] + 1j * Fp[..., 7]
        with np.errstate(all="ignore"):
            la = np.log(a / self.a_obs) / self.sig_a
        la = np.where(np.isfinite(la), la, 1e6)[:, self.a_ok]
        rb = (b - self.b_obs) / self.sig_b * np.sqrt(self.w_b)
        r = np.concatenate([la.real, la.imag, rb.real, rb.imag, Z * np.sqrt(self.prior_w)], 1)
        return r

    def cost(self, Z):
        r = self.resid(Z)
        # robust (soft-L1-like) so that one bad setting cannot dominate the global search
        return np.sum(2 * (np.sqrt(1 + r * r) - 1), 1)


def initial_lenses(model, il, settings, feats, x_base=None, seed=0, popsize=40, maxiter=300, bound=2.6,
                   verbose=False, sig_a=1e-3, w_b=1.0, n_restarts=2, fp=None):
    """Global search over the 12 lens parameters. Returns (x (18,), info dict)."""
    t0 = time.time()
    nom = np.array([model.nominal_value(k) for k in fm.PARAM_KEYS])
    ps = np.array([model.prior(k) for k in fm.PARAM_KEYS])
    x_base = nom.copy() if x_base is None else np.asarray(x_base, float).copy()
    idx = lens_only(settings)
    sets = [settings[i] for i in idx]
    a_obs, b_obs = robust_obs([feats[i] for i in idx])
    fp = fp or fastpar.FastPar(model, il)
    C = LensCost(fp, sets, a_obs, b_obs, x_base, ps, sig_a=sig_a, w_b=w_b)
    best = None
    runs = []
    for r in range(n_restarts):
        res = differential_evolution(lambda Z: C.cost(Z.T), [(-bound, bound)] * 12, vectorized=True,
                                     popsize=popsize, maxiter=maxiter, tol=1e-8, seed=seed + r, polish=False,
                                     init="sobol", mutation=(0.5, 1.0), recombination=0.7, updating="deferred")
        ls = least_squares(lambda z: C.resid(z[None])[0], res.x, method="lm", x_scale=1.0)
        c = float(np.sum(ls.fun ** 2))
        runs.append((c, ls.x, res.fun, res.nit))
        if verbose:
            print("  DE run %d: robust cost %.1f (%d gens) -> LM chi2 %.2f  (%.0fs)" % (r, res.fun, res.nit, c,
                                                                                   time.time() - t0), flush=True)
        if best is None or c < best[0]:
            best = (c, ls.x)
    x = C.X(best[1])[0]
    return x, dict(chi2=best[0], runs=runs, seconds=time.time() - t0, n_settings=len(sets))


# ====================================================================================== from coarse image features
def _wrap(a, p):
    return (a + p / 2) % p - p / 2


class CoarseLensCost:
    """Robust lens cost on coarse image measurements (coarse.coarse_features dicts) of lens-only settings.
    grating: complex log(a_obs / a_sec_pred) (magnification + absolute rotation); lattice: rotation mod 90 deg
    (+ magnification mod sqrt 2 loosely); blobs / failures: ignored."""

    def __init__(self, fs, settings, cfs, x_base, ps, sig_m=0.04, sig_r=0.01, sig_r_lat=0.02, idx=LENS_IDX,
                 paraxial=False):
        self.fs, self.settings, self.cfs = fs, settings, cfs
        self.x_base, self.ps, self.idx = np.asarray(x_base, float), ps, idx
        self.paraxial = paraxial
        g, l = [], []
        a_g, a_l = [], []
        for i, cf in enumerate(cfs):
            if not cf or not cf.get("ok"):
                continue
            if cf["kind"] in ("grating", "spots+grating") and cf.get("abs_rot", True):
                g.append(i); a_g.append(conformal(np.asarray(cf["A"], float)))
            elif cf["kind"] in ("lattice", "grating"):
                l.append(i); a_l.append(conformal(np.asarray(cf["A"], float)))
        self.ig, self.il_ = np.array(g, int), np.array(l, int)
        self.ag, self.al = np.array(a_g, complex), np.array(a_l, complex)
        self.sig_m, self.sig_r, self.sig_r_lat = sig_m, sig_r, sig_r_lat

    def X(self, Z):
        Z = np.atleast_2d(Z)
        X = np.tile(self.x_base, (len(Z), 1))
        X[:, self.idx] = self.x_base[self.idx] + Z * self.ps[self.idx]
        return X

    def pred(self, Z):
        if self.paraxial:
            Fp = self.fs.fp.features(self.X(Z), self.settings)
            N, S = Fp.shape[:2]
            return conformal(Fp[..., :4].reshape(N, S, 2, 2))
        return self.fs.predict(self.X(Z), self.settings)["a_sec"]

    def resid(self, Z):
        Z = np.atleast_2d(Z)
        a = self.pred(Z)
        with np.errstate(all="ignore"):
            lg = np.log(a[:, self.ig] / self.ag)
            ll = np.log(a[:, self.il_] / self.al)
        rg = np.concatenate([lg.real / self.sig_m, _wrap(lg.imag, 2 * np.pi) / self.sig_r], 1)
        rl = _wrap(ll.imag, np.pi / 4) / self.sig_r_lat      # lattice may lock onto the (11) peaks
        r = np.concatenate([rg, rl, Z], 1)
        return np.where(np.isfinite(r), r, 1e3)

    def cost(self, Z):
        r = self.resid(Z)
        return np.sum(2 * (np.sqrt(1 + r * r) - 1), 1)


def _make_fs(model, il):
    import solve_draft as SD
    pts, w = SD._disc_points(il)
    return fastpar.FastSecant(fastpar.FastPar(model, il), pts[1:], w[1:])


def lens_search(model, il, settings, cfs, popsize=15, maxiter=100, bound=2.6, seed=0, verbose=False, fs=None,
                n_polish=8, log=print, para_iter=200, deadline=None):
    """Stage 1 on coarse features: DE (paraxial tangent, cheap) + DE / LM polish on the fast secant model."""
    t0 = time.time()
    dl = float("inf") if deadline is None else deadline
    t_para, t_sec, t_pol = min(t0 + 150, dl - 600), min(t0 + 480, dl - 300), dl - 120
    nom = np.array([model.nominal_value(k) for k in fm.PARAM_KEYS])
    ps = np.array([model.prior(k) for k in fm.PARAM_KEYS])
    idx = lens_only(settings)
    sets = [settings[i] for i in idx]
    c = [cfs[i] for i in idx]
    fs = fs or _make_fs(model, il)
    Cs = CoarseLensCost(fs, sets, c, nom, ps)
    init = "sobol"
    if para_iter:
        Cp = CoarseLensCost(fs, sets, c, nom, ps, paraxial=True)
        rp = differential_evolution(lambda Z: Cp.cost(Z.T), [(-bound, bound)] * 12, vectorized=True,
                                    popsize=popsize, maxiter=para_iter, tol=1e-7, seed=seed, polish=False,
                                    init="sobol", mutation=(0.5, 1.0), recombination=0.7, updating="deferred",
                                    callback=lambda *a_, **k_: time.time() > t_para)     # slow machines
        init = rp.population
        if verbose:
            log("  lens DE (paraxial): robust cost %.1f (%d gens, %.0fs)" % (rp.fun, rp.nit, time.time() - t0))
    res = differential_evolution(lambda Z: Cs.cost(Z.T), [(-bound, bound)] * 12, vectorized=True,
                                 popsize=popsize, maxiter=maxiter, tol=1e-7, seed=seed + 1, polish=False,
                                 init=init, mutation=(0.5, 1.0), recombination=0.7, updating="deferred",
                                 callback=lambda *a_, **k_: time.time() > t_sec)        # slow machines
    if verbose:
        log("  lens DE: robust cost %.1f (%d gens, %.0fs)" % (res.fun, res.nit, time.time() - t0))
    # local polish from the best distinct members of the final population (the DE optimum is not always the
    # global one: the cost has several close minima along weakly determined directions)
    order = np.argsort(res.population_energies)
    starts = []
    for i in order:
        p = res.population[i]
        if all(np.abs(p - q).max() > 0.15 for q in starts):
            starts.append(p)
        if len(starts) >= n_polish:
            break
    best = None
    for p in starts:
        if best is not None and time.time() > t_pol:
            log("  lens polish: init deadline, remaining starts skipped")
            break
        ls_ = least_squares(lambda z: Cs.resid(z[None])[0], p, method="trf", loss="soft_l1", x_scale=1.0)
        if best is None or ls_.cost < best.cost:
            best = ls_
    ls = best
    z = ls.x
    x = Cs.X(z)[0]
    r = Cs.resid(z[None])[0]
    if verbose:
        log("  lens polish: robust cost %.1f, n_resid %d, |r|>3: %d (%.0fs)" % (2 * ls.cost, len(r),
                                                                          int(np.sum(np.abs(r) > 3)), time.time() - t0))
    return x, dict(cost=2 * ls.cost, de_cost=res.fun, seconds=time.time() - t0, n_grating=len(Cs.ig),
                   n_lattice=len(Cs.il_))


def deflector_fit(model, il, settings, cfs, x, verbose=False, log=print):
    """Stage 2: the 6 image-deflector parameters from the coarse main-beam positions c0 of the deflector settings
    (exact model, lenses fixed at x)."""
    import features as F
    t0 = time.time()
    nom = np.array([model.nominal_value(k) for k in fm.PARAM_KEYS])
    ps = np.array([model.prior(k) for k in fm.PARAM_KEYS])
    di = np.arange(12, 18)
    use = []
    for i, st in enumerate(settings):
        if any(k in fm.L1_DEFLECTORS for k, v in st.get("deflector", {}).items() if np.any(np.asarray(v) != 0)):
            cf = cfs[i]
            if cf and cf.get("ok") and cf.get("c") is not None:
                s = {"grating": 3.0, "spots+grating": 3.0, "lattice": 6.0, "blob": 4.0, "spots": 1.0}.get(cf["kind"], 6.0)
                use.append((st, np.asarray(cf["c"], float)[0], s * fm.CAM_PX))
    x = np.asarray(x, float).copy()

    def resid(zd):
        xx = x.copy()
        xx[di] = nom[di] + zd * ps[di]
        model.set_params(xx)
        r = []
        for st, c0, s in use:
            v = F.predict_vec(model, il, st)
            r.extend((v[4:6] - c0) / s)
        return np.r_[np.asarray(r), zd]
    ls = least_squares(resid, (x[di] - nom[di]) / ps[di], method="trf", loss="soft_l1", x_scale=1.0,
                       diff_step=1e-3, max_nfev=60)
    x[di] = nom[di] + ls.x * ps[di]
    model.set_params(x)
    if verbose:
        log("  deflector fit: %d settings, robust cost %.1f (%.0fs)" % (len(use), 2 * ls.cost, time.time() - t0))
    return x, dict(cost=2 * ls.cost, n=len(use), seconds=time.time() - t0)


def initial_estimate(model, settings, coarse_feats, il=None, log=print, verbose=True, deadline=None):
    """Hook for solve_draft: global coarse estimate of all 18 parameters from coarse image features."""
    import features as F
    x0 = model.vector()
    il = il or F.Illumination(model)
    x, i1 = lens_search(model, il, settings, coarse_feats, verbose=verbose, log=log, deadline=deadline)
    if deadline is None or time.time() < deadline:
        x, i2 = deflector_fit(model, il, settings, coarse_feats, x, verbose=verbose, log=log)
    else:
        log("  deflector fit skipped (init deadline): nominal deflectors")
    model.set_params(x)
    return x
