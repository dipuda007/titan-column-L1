"""
Robust global fit of the 18 parameters from per-setting features (globalfit conventions), tolerant of a few
settings whose image fit fell into a wrong minimum:
  1. IRLS Levenberg-Marquardt with per-setting Cauchy weights  w_s = 1 / (1 + chi2_s / C)
  2. inliers: chi2_s < max(lim_min, k * median); final unweighted LM on the inliers; covariance from the inliers
     (scaled by the reduced chi2 when > 1).
Predictions run on a process pool (globalfit.make_pool) when given.

    x, cov, diag = robust_fit(model, il, settings, feats, infos, x0, pool=pool)
"""
from __future__ import annotations

import time

import numpy as np
from multiprocessing import TimeoutError as mp_TimeoutError

import globalfit as G
import features as F
from fm import PARAM_KEYS


class _Problem:
    def __init__(self, model, il, settings, feats, infos, pool=None, sec_R=None):
        self.model, self.il, self.settings = model, il, settings
        self.sec_R = sec_R
        self.feats = [np.asarray(f, float) for f in feats]
        self.Ls = [G.info_sqrt(np.asarray(I, float)) for I in infos]
        self.pool = pool
        self.nom, self.ps = G.nominal_vector(model), G.prior_vector(model)
        self.nfev = 0
        self.t_jac = 0.0                  # wall time of the last Jacobian batch (s)
        self.hard = None                  # never start a Jacobian batch that cannot finish by this time

    def preds_many(self, xs, sel):
        self.nfev += len(xs)
        if self.pool is not None:
            nw = getattr(self.pool, "_processes", 4) or 4
            nch = max(1, min(nw, len(sel) // 4)) if len(xs) < nw else 1     # single-x calls: split the settings
            chunks = [list(c) for c in np.array_split(np.asarray(sel), nch)]
            tasks = [(xx, c, self.sec_R) for xx in xs for c in chunks]
            try:
                res = self.pool.map_async(G._wpred, tasks, chunksize=1).get(timeout=900)
            except mp_TimeoutError:
                raise _Timeout()
            return [[p for c in res[a * nch:(a + 1) * nch] for p in c] for a in range(len(xs))]
        out = []
        for xx in xs:
            self.model.set_params(xx)
            if self.sec_R:
                out.append([F.predict_sec_vec(self.model, G._il(self.il, self.settings[i]), self.settings[i],
                                              self.sec_R) for i in sel])
            else:
                out.append([G.predict_one(self.model, self.il, self.settings[i]) for i in sel])
        return out

    def _jac_late(self):
        return self.hard is not None and self.t_jac > 0 and time.time() + 1.1 * self.t_jac > self.hard

    def _probes(self, x):
        """central-difference probes x +- h_j (one-sided differences are ~1 % off here, and the problem is so
        ill-conditioned that this misplaces the optimum and shrinks the covariance)."""
        out = []
        for j in range(len(PARAM_KEYS)):
            h = G.STEP[PARAM_KEYS[j][1]]
            xp = x.copy()
            xp[j] += h
            xm = x.copy()
            xm[j] -= h
            out += [xp, xm]
        return out

    def setting_resid(self, sel, P):
        return [self.Ls[i].T @ (self.feats[i] - p) for i, p in zip(sel, P)]

    def chi2(self, x, sel):
        P = self.preds_many([x], sel)[0]
        return np.array([float(r @ r) for r in self.setting_resid(sel, P)])

    deadline = None

    def lm(self, x0, sel, w, max_iter=25, tol=1e-6, log=None, label="", jac_every=1):
        """LM in prior units on settings sel with weights w (len(sel))."""
        nom, ps = self.nom, self.ps
        npar = len(PARAM_KEYS)
        sw = np.sqrt(np.asarray(w, float))

        if self.deadline is not None and time.time() > self.deadline:
            if log:
                log("    LM %s: skipped (deadline)" % label)
            return np.asarray(x0, float).copy(), float("nan")
        best = {"c": np.inf, "z": None}

        def rj(z, need_jac):
            if self.deadline is not None and time.time() > self.deadline and best["z"] is not None:
                raise _Timeout()
            x = nom + z * ps
            if need_jac and self._jac_late() and best["z"] is not None:
                raise _Timeout()
            xs = [x] + (self._probes(x) if need_jac else [])
            tj = time.time()
            allP = self.preds_many(xs, sel)
            if need_jac:
                self.t_jac = time.time() - tj
            R0 = self.setting_resid(sel, allP[0])
            r = np.concatenate([s * q for s, q in zip(sw, R0)] + [z])
            c = float(r @ r)
            if np.isfinite(c) and c < best["c"]:
                best["c"], best["z"] = c, np.array(z, float)
            if not need_jac:
                return r, None
            J = np.zeros((len(r), npar))
            for j in range(npar):
                h = G.STEP[PARAM_KEYS[j][1]]
                Rp = self.setting_resid(sel, allP[1 + 2 * j])
                Rm = self.setting_resid(sel, allP[2 + 2 * j])
                col = [s * (b - a) / (2 * h) * ps[j] for s, a, b in zip(sw, Rm, Rp)]
                e = np.zeros(npar)
                e[j] = 1.0
                J[:, j] = np.concatenate(col + [e])
            return r, J

        try:
            z, cost, its = G._lm(rj, (np.asarray(x0, float) - nom) / ps, max_iter=max_iter, tol=tol, jac_every=jac_every)
        except _Timeout:
            z, cost, its = best["z"], best["c"], -1
            if z is None:                 # timed out before any evaluation: keep the start
                z, cost = (np.asarray(x0, float) - nom) / ps, float("nan")
            if log:
                log("    LM %s: stopped at the deadline" % label)
        if log:
            log("    LM %s: cost %.1f, %d iterations" % (label, cost, its))
        return nom + z * ps, cost

    def covariance(self, x, sel):
        nom, ps = self.nom, self.ps
        npar = len(PARAM_KEYS)
        if self._jac_late():
            raise _Timeout()
        xs = [x] + self._probes(x)
        tj = time.time()
        allP = self.preds_many(xs, sel)
        self.t_jac = time.time() - tj
        R0 = self.setting_resid(sel, allP[0])
        J = np.zeros((sum(len(q) for q in R0), npar))
        for j in range(npar):
            h = G.STEP[PARAM_KEYS[j][1]]
            Rp = self.setting_resid(sel, allP[1 + 2 * j])
            Rm = self.setting_resid(sel, allP[2 + 2 * j])
            J[:, j] = np.concatenate([(b - a) / (2 * h) * ps[j] for a, b in zip(Rm, Rp)])
        chi2 = float(sum(float(q @ q) for q in R0))
        n_data = sum(int(np.sum(np.linalg.eigvalsh(L @ L.T) > 1e-12 * max(1e-300, np.abs(L @ L.T).max())))
                     for L in (self.Ls[i] for i in sel))
        red = chi2 / max(1, n_data - npar)
        Hd = J.T @ J
        Cz = np.linalg.inv((Hd / red if red > 1 else Hd) + np.eye(npar))
        return Cz * np.outer(ps, ps), chi2, red, n_data


class _Timeout(Exception):
    pass


def robust_fit(model, il, settings, feats, infos, x0, pool=None, C=50.0, n_irls=3, lim_min=60.0, k_med=6.0,
               log=print, deadline=None, sec_R=None, fast=False, hard_deadline=None):
    t0 = time.time()
    je = 2 if fast else 1
    pb = _Problem(model, il, settings, feats, infos, pool, sec_R)
    pb.deadline = deadline
    pb.hard = hard_deadline
    allsel = list(range(len(settings)))
    x = np.asarray(x0, float).copy()
    c2 = pb.chi2(x, allsel)
    for it in range(n_irls):
        Ceff = max(C, 2.0 * float(np.median(c2)))     # do not let every weight saturate at a poor start
        w = 1.0 / (1.0 + c2 / Ceff)
        x, cost = pb.lm(x, allsel, w, max_iter=6 if fast else 8, tol=1e-3, log=log, label="IRLS %d" % (it + 1),
                         jac_every=je)
        c2 = pb.chi2(x, allsel)
        log("  robust it %d: median setting chi2 %.1f, %d over %.0f (%.0fs)" % (
            it + 1, np.median(c2), int(np.sum(c2 > max(lim_min, k_med * np.median(c2)))),
            max(lim_min, k_med * np.median(c2)), time.time() - t0))
        if deadline is not None and time.time() > deadline:
            break
    lim = max(lim_min, k_med * float(np.median(c2)))
    inl = [i for i in allsel if c2[i] <= lim]
    x, cost = pb.lm(x, inl, np.ones(len(inl)), max_iter=8 if fast else 15, tol=1e-6, log=log, label="inliers",
                    jac_every=je)
    c2 = pb.chi2(x, allsel)
    # second pass: an outlier may become an inlier (or vice versa) at the final x
    lim = max(lim_min, k_med * float(np.median(c2)))
    inl2 = [i for i in allsel if c2[i] <= lim]
    if inl2 != inl and not fast and (deadline is None or time.time() < deadline):
        inl = inl2
        x, cost = pb.lm(x, inl, np.ones(len(inl)), max_iter=10, tol=1e-6, log=log, label="inliers 2")
    try:
        if deadline is not None and time.time() > deadline + 150:
            raise _Timeout()
        cov, chi2, red, n_data = pb.covariance(x, inl)
    except _Timeout:
        log("  covariance skipped (deadline): prior-scale fallback")
        cov, chi2, red, n_data = np.diag(pb.ps ** 2) * 0.25, float("nan"), float("nan"), 0
    out = [i for i in allsel if i not in inl]
    log("robust fit: %d/%d inliers, red chi2 %.2f, %d predictions, %.0fs" % (len(inl), len(allsel), red, pb.nfev,
                                                                           time.time() - t0))
    return x, cov, dict(inliers=inl, outliers=out, red_chi2=red, chi2=chi2, n_data=n_data,
                        setting_chi2=c2, seconds=time.time() - t0)
