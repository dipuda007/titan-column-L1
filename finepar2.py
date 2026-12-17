"""
Parallel fine image fits (features.ImageFit per setting) over a process pool. Each worker builds its own column
model once. Same logic as solve_draft.fine_features (re-anchoring to the coarse features when the predicted maps
are far off).

    pool = FinePool(nominal, n_workers)          # create once (Windows: inside  if __name__ == "__main__")
    feats, infos, sts, keep = pool.fine_features(data, x, log)
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np

_W = {}


def _init(nominal, upstream=None):
    try:                                       # one thread per worker: the pool provides the parallelism
        import numba
        numba.set_num_threads(1)
    except Exception:                          # noqa: BLE001
        pass
    import fm
    import features as F
    import design as D
    m = fm.ColumnModel(nominal)
    _W["model"] = m
    _W["il"] = D.IllumBank(m)


def _fit_one(args):
    i, st, shot, cf, x, r_in = args[:6]
    dist_max = args[6] if len(args) > 6 else None
    import coarse as C
    import features as F
    m, bank = _W["model"], _W["il"]
    try:
        il = bank.for_setting(st)
        m.set_params(x)
        mp = F.SettingMaps(m, il, st)
        try:
            dist = F.map_distortion(mp)
        except Exception:                        # noqa: BLE001
            dist = 0.0
        if dist_max is not None and dist >= dist_max:
            return i, None, None, False, "skip"
        shifted = False
        if cf and cf.get("ok") and cf.get("kind") in ("grating", "spots+grating"):
            Ao, co = np.asarray(cf["A"]), np.asarray(cf["c"])
            Mo, _ = C.A_mag_rot(Ao)
            per = Mo * C.P
            far = np.abs(mp.features["A"] - Ao).max() / Mo > 0.03 + 1.5 * dist or \
                np.linalg.norm(mp.features["c"][0] - co[0]) > 0.25 * per
            if far:
                c_new = mp.features["c"] - mp.features["c"][0] + co[0]
                C.shift_maps(mp, Ao, c_new)
                shifted = True
                try:
                    dist = F.map_distortion(mp)
                except Exception:                # noqa: BLE001
                    pass
        fit = F.ImageFit(mp, shot.shape, shot.px)
        if isinstance(r_in, tuple):              # adaptive: shrink the fitted disc until the distortion is small
            r_max, d_target, r_min = r_in
            r_eff = max(r_min, r_max * min(1.0, (d_target / max(dist, 1e-9)) ** 0.5))
            r = fit.fit(shot.full(), shot.w_e, r_in=r_eff if r_eff < 0.999 else None)
            dist = dist * r_eff ** 2             # distortion over the fitted disc (~ r^2)
        else:
            r = fit.fit(shot.full(), shot.w_e, r_in=r_in)
        if not np.all(np.isfinite(r["vec"])) or not np.all(np.isfinite(r["info"])):
            return i, None, None, shifted, "non-finite"
        return i, r["vec"], r["info"], shifted, dist
    except Exception as ex:                      # noqa: BLE001
        return i, None, None, False, repr(ex)


class FinePool:
    def __init__(self, nominal, n_workers=None):
        n = n_workers or max(1, (os.cpu_count() or 2) - 1)
        import multiprocessing as _mp   # spawn: fork is unsafe once numba/OpenMP threads exist (Linux)
        self.ex = ProcessPoolExecutor(max_workers=n, mp_context=_mp.get_context("spawn"), initializer=_init,
                                      initargs=(nominal,))
        self.n = n
        self._left = []                   # fits that were still running when a deadline passed
        self.last_dist = []

    @property
    def busy(self):
        self._left = [f for f in self._left if f.running()]
        return bool(self._left)

    def fine_features(self, data, x, log=print, deadline=None, which=None, r_in=None, dist_max=None):
        t0 = time.time()
        idx = range(len(data)) if which is None else which
        jobs = [(i, data[i]["st"], data[i]["shot"], data[i]["coarse"], np.asarray(x, float), r_in, dist_max)
                for i in idx]
        # small images first: a deadline then loses the few expensive fits, not many cheap ones
        jobs.sort(key=lambda j: j[2].crop.size)
        res = {}
        futs = [self.ex.submit(_fit_one, j) for j in jobs]
        done, pending = wait(futs, timeout=None if deadline is None else max(1.0, deadline - time.time()))
        for f in pending:
            f.cancel()
        self._left = [f for f in pending if not f.cancelled()]
        if pending:
            log("  fine fits lost at the deadline: %d" % len(pending))
        n_shift = n_skip = 0
        for f in done:
            try:
                i, v, I, sh, err = f.result()
                dist = err if isinstance(err, float) else None
                err = None if isinstance(err, float) else err
            except Exception as ex:              # noqa: BLE001
                log("  fine fit lost: %r" % ex)
                continue
            n_shift += bool(sh)
            if v is None:
                if err == "skip":
                    n_skip += 1
                else:
                    log("  setting %d skipped: %s" % (i, err))
                continue
            res[i] = (v, I, dist or 0.0)
        keep = sorted(res)
        feats = [res[i][0] for i in keep]
        infos = [res[i][1] for i in keep]
        sts = [data[i]["st"] for i in keep]
        self.last_dist = [res[i][2] for i in keep]
        log("fine features: %d/%d settings (%d re-anchored, %d above the distortion cut), %.0fs on %d workers"
            % (len(keep), len(jobs), n_shift, n_skip, time.time() - t0, self.n))
        return feats, infos, sts, keep

    def close(self):
        procs = list((getattr(self.ex, "_processes", None) or {}).values())
        self.ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:                          # workers still busy on timed-out fits would outlive the solver
            try:
                p.terminate()
            except Exception:                    # noqa: BLE001
                pass
