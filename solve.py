"""
Solution for challenge 2.4, Titan column reverse engineering, level L1.

    python solve.py --level L1 --seed <secret> --url http://127.0.0.1:8790 --out L1_<secret>.json --team "name"
    python solve.py --level L1 --seed 3 --local --out L1_3.json            # practice, oracle in this process

The column is driven ONLY through the free-lens-control calls (reset, set_lens, set_deflector, acquire,
nominal, hidden_parameters, info). Our forward model (fm.py) is built from emtwin and the public nominal design.

Pipeline
  1. experiments: every setting of the design, n images each (first one unbinned, for the coarse analysis)
  2. coarse features per setting (coarse.py: lattice FFT, disc/grating registration with absolute rotation,
     diffraction spots, centroid)
  3. coarse global fit of the 18 parameters to rotation-robust coarse observables (staged: small lens steps
     and deflector settings first, then all)
  4. precise image fit per setting (features.ImageFit) with the predicted maps at the coarse estimate
     (re-anchored to the coarse features where the prediction is still far off)
  5. global fit to the precise features (globalfit.fit_global), one more image-fit / global-fit round
  6. submission JSON: [value, 1-sigma] per parameter, identifiability verdict, acquisitions
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PRIOR = {"z_mm": 2.0, "half_width_rel": 0.15, "gain": 0.05, "hysteresis": 0.002,
         "deflector_gain_rel": 0.10, "rotation_deg": 5.0}
BUDGET = 3000.0
TIME_LIMIT_S = 5400.0
TILTS = True
R_IN_FIRST = 0.6           # round 1 fits only the inner disc (robust to the coarse distortion maps)
DIST_CUT = 0.05            # later rounds: drop settings whose predicted map is strongly distorted (near a
                           # crossover): their affine features are biased by 10-100 sigma even at the truth
ROUND_CUTOFF_S = 4300.0     # no new fine round after this (time limit 5400 s)
USE_FLOORS = False
SIGMA_INFLATE = 1.5          # calibration of the reported sigma (to be tuned on practice seeds)
# systematic floors in units of the prior sigma (the residual bias of the fit, mostly a common shift of the lens
# z's, is not in the statistical covariance): sigma = sqrt((k s_stat)^2 + (f p)^2), tuned on practice seeds
SIGMA_FLOOR = {("lens", "z_mm"): 0.25, ("defl", "z_mm"): 0.15, "other": 0.05}
ANDERSON = os.environ.get("TITAN_ANDERSON", "1") == "1"
USE_SEC = os.environ.get("TITAN_SEC", "1") == "1"
SEC_R_FULL = float(os.environ.get("TITAN_SECR", "1.0"))   # secant disc radius in full-disc rounds
SEC_FIRST = os.environ.get("TITAN_SEC1", "1") == "1"    # secant also in round 1 (inner disc)
CUT_FULL = float(os.environ.get("TITAN_CUT", "0.10"))     # full-disc distortion cut
SOFT_D = float(os.environ.get("TITAN_SOFT", "0.10"))         # >0: soft weight 1/(1+(d/SOFT_D)^2) in full-disc rounds
CREEP = os.environ.get("TITAN_CREEP", "1") == "1"         # fixed-point creep detection
EXT_MAX = 10.0
PARTIAL = os.environ.get("TITAN_PARTIAL", "1") == "1"   # slow machine: a partial round 2 rather than none
N_PRED_R1 = 400                   # most predictions a round-1 robust fit used in the 2-core F2 practice runs
FAST_ENV = os.environ.get("TITAN_FAST", "1")               # 1/0/auto: cheaper fits for 2-4 core machines      # secant-consistent residual (experiment)   # extrapolate the map expansion point between rounds
SIGMA_STAT_K = 1.2
# sigma floors in prior units: after >= 2 fine rounds (converged regime) and after a single round
# converged floors: fitted leave-one-seed-out on 15 practice seeds (v4), then made somewhat more cautious
FLOOR_CONV = {("lens", "z_mm"): 0.12, ("defl", "z_mm"): 0.08, ("lens", "gain"): 0.06, ("lens", "half_width_mm"): 0.03,
              ("defl", "gain_mT_per_unit"): 0.03, ("defl", "rotation_deg"): 0.008}
FLOOR_R1 = {("lens", "z_mm"): 0.45, ("defl", "z_mm"): 0.30, ("lens", "gain"): 0.20, ("lens", "half_width_mm"): 0.08,
            ("defl", "gain_mT_per_unit"): 0.08, ("defl", "rotation_deg"): 0.02}


def cost(exposure_s: float = 0.01, binning: int = 8) -> float:
    return max(1, int(math.floor(float(exposure_s) / 5.0 + 1e-9))) / math.sqrt(int(binning))


class Budget:
    """Wraps the column: counts the budget and refuses an image that would not fit (the server does the same)."""

    def __init__(self, col, budget: float = BUDGET, time_limit_s: float = TIME_LIMIT_S):
        self.col, self.budget, self.used, self.images = col, float(budget), 0.0, 0
        self.time_limit_s, self.t0 = float(time_limit_s), time.time()

    def left(self) -> float:
        return self.budget - self.used

    def time_left(self) -> float:
        return self.time_limit_s - (time.time() - self.t0)

    def acquire(self, exposure_s: float = 0.01, binning: int = 8) -> dict:
        c = cost(exposure_s, binning)
        if self.used + c > self.budget + 1e-9:
            raise RuntimeError("budget: %.2f of %.0f used, this image costs %.2f" % (self.used, self.budget, c))
        shot = self.col.acquire(exposure_s=exposure_s, binning=binning)
        self.used += c
        self.images += 1
        return shot

    def __getattr__(self, name):
        return getattr(self.col, name)


def _find_packages():
    import os
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "mlm3" / "column_oracle").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
        if (p / "MLM3_Challenges" / "mlm3" / "column_oracle").is_dir() and str(p / "MLM3_Challenges") not in sys.path:
            sys.path.insert(0, str(p / "MLM3_Challenges"))
        if (p / "vendor" / "talos-twin" / "tem_twin3").is_dir():
            sys.path.insert(0, str(p / "vendor" / "talos-twin"))
    if os.environ.get("EDMORE"):
        sys.path.append(str(Path(os.environ["EDMORE"]) / "vendor" / "talos-twin"))


def open_column(a):
    """The column: the organisers' server (--url) or the oracle in this process (--local, practice only)."""
    _find_packages()
    if a.local:
        try:
            from mlm3.column_oracle import ColumnOracle
        except ImportError:
            from tem_twin3.column_oracle import ColumnOracle
        return ColumnOracle(a.level, a.seed)
    try:
        from mlm3.column_oracle.client import ColumnClient
    except ImportError:
        from tem_twin3.column_oracle.client import ColumnClient
    u = urlparse(a.url)
    return ColumnClient(u.hostname or "127.0.0.1", u.port or 8790)


def prior_sigma(key: str, nom: dict) -> float:
    return {"z_mm": PRIOR["z_mm"], "half_width_mm": PRIOR["half_width_rel"] * nom.get("half_width_mm", 1.0),
            "gain": PRIOR["gain"], "hysteresis": PRIOR["hysteresis"],
            "gain_mT_per_unit": PRIOR["deflector_gain_rel"] * nom.get("gain_mT_per_unit", 0.1),
            "rotation_deg": PRIOR["rotation_deg"]}[key]


def nominal_value(key: str, nom: dict) -> float:
    return {"hysteresis": 0.0, "gain": 1.0, "rotation_deg": 0.0}.get(key, nom.get(key, 0.0))


# =============================================================================================== experiments
def local_default_design():
    """The organisers' 37-setting default design, re-created locally (no oracle import)."""
    lenses = ["diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]
    out = [dict(lens={}, deflector={})]
    for n in lenses:
        for s in (-0.1, -0.03, 0.03, 0.1):
            out.append(dict(lens={n: 1 + s}, deflector={}))
    for d in ("image_deflector_upper", "image_deflector_lower"):
        for xy in ((0.3, 0.0), (0.0, 0.3)):
            out.append(dict(lens={}, deflector={d: xy}))
            for n in ("diffraction_lens", "intermediate_lens"):
                for s in (-0.1, 0.1):
                    out.append(dict(lens={n: 1 + s}, deflector={d: xy}))
    return out


def get_settings(n_img, units=None):
    try:
        import design
        st = design.get_design(n_img, units)
    except Exception:
        st = local_default_design()
    for s in st:
        s.setdefault("lens", {})
        s.setdefault("deflector", {})
        s["n_img"] = int(s.get("n_img", n_img))
    return st


def apply_setting(col, st):
    col.reset()
    for n, v in st.get("lens", {}).items():
        col.set_lens(n, float(v))
    for n, v in st.get("deflector", {}).items():
        col.set_deflector(n, float(v[0]), float(v[1]))


def soft_bin(img, b):
    if b == 1:
        return img
    h, w = img.shape
    return img.reshape(h // b, b, w // b, b).sum((1, 3))


class Shot:
    """Summed image of one setting, stored as a crop (memory) with its full-frame geometry."""

    def __init__(self, img, b, w_e):
        img = np.asarray(img, float)
        on = img > 0
        rows, cols = np.nonzero(on)
        m = 40 // b + 8
        self.r0, self.c0 = max(0, rows.min() - m), max(0, cols.min() - m)
        self.r1, self.c1 = min(img.shape[0], rows.max() + m + 1), min(img.shape[1], cols.max() + m + 1)
        self.crop = img[self.r0:self.r1, self.c0:self.c1].copy()
        self.shape, self.b, self.w_e = img.shape, b, w_e
        self.px = 14e-6 * b

    def full(self):
        out = np.zeros(self.shape)
        out[self.r0:self.r1, self.c0:self.c1] = self.crop
        return out


def run_experiments(col, settings, model, il, log=print, deadline=None):
    """Acquire every setting. The first image of a setting is unbinned (coarse analysis); the rest at a binning
    that makes the illuminated disc about 64 px wide (from the coarse magnification), summed with the first image
    binned in software."""
    import coarse as C
    import features as F
    from design import binning_for
    data = []
    for i, st in enumerate(settings):
        if deadline is not None and time.time() > deadline:
            log("experiments: time limit reached at setting %d" % i)
            break
        try:
            apply_setting(col, st)
            shot = col.acquire(exposure_s=0.01, binning=1)
            img1 = np.asarray(shot["image"], float)
            if not np.isfinite(img1).all() or img1.max() <= 0:
                raise ValueError("empty image")
            e = float(shot.get("electrons", 1e6))
            w_e = e / min(e, 1e6) if e > 1 else 1.0
            ils = il.for_setting(st) if hasattr(il, "for_setting") else il
            pred_v = F.predict_vec(model, ils, st)
            pred = dict(A=pred_v[:4].reshape(2, 2), c=np.vstack([pred_v[4:6], pred_v[4:6] + pred_v[6:].reshape(4, 2)]))
            try:
                cf = C.coarse_features(img1, shot.get("pixel_size_m", 14e-6), ils, pred)
            except Exception as ex:                                     # keep going: the setting is only skipped
                cf = dict(ok=False, kind="error", error=str(ex))
            # binning from the image itself (never from the prediction: the magnification can be ~8x off)
            if cf.get("A") is not None and cf.get("kind") in ("grating", "spots+grating", "lattice"):
                b = binning_for(np.asarray(cf["A"]), ils.radius)
            else:
                diam = cf.get("main_diam_px") or cf.get("size_px") or 64
                b = 1
                while b < 8 and diam / (2 * b) >= 64:
                    b *= 2
            acc = soft_bin(img1, b)
            for _ in range(max(0, st.get("n_img", 1) - 1)):
                s2 = col.acquire(exposure_s=0.01, binning=b)
                acc = acc + np.asarray(s2["image"], float)
            data.append(dict(st=st, shot=Shot(acc, b, w_e), coarse=cf))
        except Exception as ex:                                     # one bad setting must not end the solve
            log("  setting %d skipped: %r" % (i, ex))
            continue
        if (i + 1) % 10 == 0:
            log("  %d/%d settings, %d images" % (i + 1, len(settings), getattr(col, "images", 0)))
    return data


# =============================================================================================== coarse fit
_PTS = None


def _disc_points(il):
    """Specimen sample offsets over the illuminated disc (polar grid) and their grating transmission."""
    global _PTS
    if _PTS is None:
        import coarse as C
        g = np.linspace(-1, 1, 7)
        U = np.array([(a, b) for a in g for b in g if a * a + b * b <= 1.0])
        x = U @ il.R.T
        xa = x + il.x_ref
        # transmission fraction around each sample (smooth weight: local mean of the mask)
        k = np.linspace(-0.5, 0.5, 5) * (g[1] - g[0])
        w = np.zeros(len(U))
        for a in k:
            for b in k:
                y = xa + np.array([a, b]) @ il.R.T
                w += C._mask(y[:, 0], y[:, 1])
        _PTS = (np.vstack([[0.0, 0.0], x]), np.r_[0.0, w / 25.0])
    return _PTS


def predict_coarse(model, il, st, need_vec=True):
    """Disc-averaged (secant) predictions comparable with the coarse image measurements: A_sec (affine fit over
    the disc), c0, image second moment (trace, m^2) of the transmitted pattern and the tangent features."""
    import features as F
    lens = dict(il.upstream_lens)
    lens.update(st.get("lens", {}))
    model.set_commands(lens, st.get("deflector", {}))
    x, w = _disc_points(il)
    cam = model.trace(model.z_spec, model.z_cam, il.states(x))[:, :2]
    c0 = cam[0]
    xs, us, ws = x[1:], cam[1:], w[1:]
    ok = np.all(np.isfinite(us), 1)
    Fm = np.c_[np.ones(ok.sum()), xs[ok]]
    coef, *_ = np.linalg.lstsq(Fm * np.sqrt(ws[ok])[:, None], us[ok] * np.sqrt(ws[ok])[:, None], rcond=None)
    A_sec = coef[1:].T
    mu = (us[ok] * ws[ok, None]).sum(0) / ws[ok].sum()
    var = float(np.sum(ws[ok] * np.sum((us[ok] - mu) ** 2, 1)) / ws[ok].sum())
    v = F.predict_vec(model, il, st) if need_vec else None
    return dict(A_sec=A_sec, c0=c0, var=var, vec=v)
def _wrap(a, period):
    return (a + period / 2) % period - period / 2


def coarse_residual_fn(model, il, data, idx, nom_x, ps):
    import coarse as C
    import features as F

    def resid(z):
        x = nom_x + z * ps
        model.set_params(x)
        r = []
        for i in idx:
            d = data[i]
            cf = d["coarse"]
            if not cf.get("ok"):
                continue
            pc = predict_coarse(model, il, d["st"], need_vec=(cf["kind"] == "spots"))
            v = pc["vec"]
            Ap = pc["A_sec"]
            c0p = pc["c0"]
            kind = cf["kind"]
            px1 = 14e-6
            per = cf.get("period_px", 0.0) or 0.0
            diam = cf.get("main_diam_px", 0.0) or 0.0
            # moments are only trusted when the disc is one connected blob (period well below the disc size)
            if cf.get("M_mom") and kind != "spots" and (per == 0.0 or per < 0.4 * diam):
                Mmp = math.sqrt(pc["var"] / C._spec_var(il))
                r.append(math.log(cf["M_mom"] / max(Mmp, 1e-12)) / 0.06)
            ncell = diam / per if per > 0 else 0.0                  # grating periods across the disc
            if kind in ("grating", "spots+grating"):
                sA = 0.05 if per >= 15 else 0.1 if per >= 8 else 0.25
                Ao = np.asarray(cf["A"])
                Mo, _ = C.A_mag_rot(Ao)
                r.extend(((Ao - Ap) / (sA * Mo)).ravel())
                r.extend((cf["c"][0] - c0p) / (3.0 * px1))
            elif kind == "lattice":
                Mo, ro = C.A_mag_rot(cf["A"])
                Mp, rp = C.A_mag_rot(Ap)
                sM = 0.05 if (per >= 15 and ncell >= 3) else None         # small/few-cell lattices: rotation only
                sr = math.radians(3 if ncell >= 3 else 10)
                best = None
                for sc, dr in ((1.0, 0.0), (math.sqrt(2), math.pi / 4), (1 / math.sqrt(2), math.pi / 4)):
                    rr = [_wrap(ro + dr - rp, math.pi / 2) / sr]          # lattice may lock onto the (11) peaks
                    if sM:
                        rr.append(math.log(Mo * sc / max(Mp, 1e-9)) / sM)
                    if best is None or sum(t * t for t in rr) < sum(t * t for t in best):
                        best = rr
                r.extend(best + [0.0] * (2 - len(best)))
                r.extend((cf["c"][0] - c0p) / (6.0 * px1))
            elif kind == "spots":
                r.extend((cf["c"][0] - c0p) / (0.5 * px1))
                dp = v[6:].reshape(4, 2)
                rad_o = cf.get("spot_r", np.mean(np.hypot(*(cf["c"][1:] - cf["c"][0]).T)))
                rad_p = np.mean(np.hypot(*dp.T))
                r.append(math.log(rad_o / max(rad_p, 1e-12)) / 0.03)
            elif kind == "blob":
                r.extend((cf["c"][0] - c0p) / (2.0 * px1))
        r.extend(z)                                                  # prior (z = (x - nominal) / prior sigma)
        return np.asarray(r, float)
    return resid


def coarse_fit(model, il, data, log=print, x0=None, deadline=None):
    from scipy.optimize import least_squares
    from globalfit import nominal_vector, prior_vector
    nom_x, ps = nominal_vector(model), prior_vector(model)
    z = np.zeros(len(nom_x)) if x0 is None else (np.asarray(x0) - nom_x) / ps

    def small(st):
        return all(abs(v - 1) <= 0.035 for v in st.get("lens", {}).values())
    usable = [i for i, d in enumerate(data) if d["coarse"].get("ok")]
    sm = [i for i in usable if small(data[i]["st"])]
    big = [i for i in usable if i not in sm]
    # the coarse fit only needs to land in the basin of the fine fit: a subset of settings keeps it quick
    # (each Jacobian costs 19 evaluations of every used setting)
    stages = [("small", sm[:14]), ("all", sm[:10] + big[::max(1, len(big) // 18)])]
    for name, idx in stages:
        if deadline is not None and time.time() > deadline:
            log("coarse fit: time limit, stage %s skipped" % name)
            break
        f = coarse_residual_fn(model, il, data, idx, nom_x, ps)
        r = least_squares(f, z, method="trf", loss="soft_l1", f_scale=3.0, diff_step=1e-3, max_nfev=10,
                          bounds=(-3.0, 3.0))
        z = r.x
        log("coarse fit %-6s: %d settings, cost %.1f, nfev %d" % (name, len(idx), 2 * r.cost, r.nfev))
    x = nom_x + z * ps
    model.set_params(x)
    return x


# =============================================================================================== fine
def initial_estimate(model, il, data, log=print, deadline=None):
    """Starting point for the fine stage. Uses the coordinator's global initialiser
    init_global.initial_estimate(model, settings, coarse_feats) -> x0 (18, PARAM_KEYS order) when it is present and
    returns finite values inside the bounds, else this file's coarse least-squares fit. coarse_feats[i] is the dict of
    coarse.coarse_features for settings[i] (keys: ok, kind, A, c (5x2, m), M, rot, M_mom, period_px, main_diam_px,
    reg_score, ...; rotation absolute only for kind 'grating')."""
    from globalfit import nominal_vector, prior_vector
    settings = [d["st"] for d in data]
    coarse_feats = [d["coarse"] for d in data]
    try:
        import init_global
    except ImportError:
        init_global = None
    if init_global is not None:
        try:
            x0 = np.asarray(init_global.initial_estimate(model, settings, coarse_feats), float)
            z = (x0 - nominal_vector(model)) / prior_vector(model)
            if x0.shape == (len(z),) and np.all(np.isfinite(z)) and np.all(np.abs(z) < 6):
                log("initial estimate from init_global")
                model.set_params(x0)
                return x0
            log("init_global result rejected (non-finite or > 6 prior sigma)")
        except Exception as ex:
            log("init_global failed: %s" % ex)
    return coarse_fit(model, il, data, log=log, deadline=deadline)


def fine_features(model, il, data, x, log=print, deadline=None):
    """Precise features of every setting with the maps predicted at x (re-anchored to the coarse features where
    the prediction is far off)."""
    import coarse as C
    import features as F
    model.set_params(x)
    feats, infos, sts, keep = [], [], [], []
    n_shift = 0
    for i, d in enumerate(data):
        if deadline is not None and time.time() > deadline:
            log("fine features: time limit at setting %d" % i)
            break
        sh = d["shot"]
        try:
            mp = F.SettingMaps(model, il, d["st"])
            cf = d["coarse"]
            if cf.get("ok") and cf.get("kind") in ("grating", "spots+grating"):
                Ao, co = np.asarray(cf["A"]), np.asarray(cf["c"])
                Mo, _ = C.A_mag_rot(Ao)
                per = Mo * C.P
                far = np.abs(mp.features["A"] - Ao).max() / Mo > 0.03 or \
                    np.linalg.norm(mp.features["c"][0] - co[0]) > 0.25 * per
                if far:
                    c_new = mp.features["c"] - mp.features["c"][0] + co[0]
                    C.shift_maps(mp, Ao, c_new)
                    n_shift += 1
            fit = F.ImageFit(mp, sh.shape, sh.px)
            r = fit.fit(sh.full(), sh.w_e)
            if not np.all(np.isfinite(r["vec"])) or not np.all(np.isfinite(r["info"])):
                continue
            feats.append(r["vec"])
            infos.append(r["info"])
            sts.append(d["st"])
            keep.append(i)
        except Exception as ex:
            log("  setting %d skipped: %s" % (i, ex))
    log("fine features: %d/%d settings (%d re-anchored to coarse features)" % (len(feats), len(data), n_shift))
    return feats, infos, sts, keep


# =============================================================================================== estimate
def estimate(col, level, log=print, write=None, n_img=2, rounds=14):
    import fm
    import features as F
    import finepar2 as finepar
    import design as D
    import globalfit as G
    import init_global
    import robustfit
    t0 = time.time()
    T0 = getattr(col, "t0", t0)
    T_END = T0 + getattr(col, "time_limit_s", TIME_LIMIT_S)
    hidden = col.hidden_parameters()
    nom = col.nominal()
    model = fm.ColumnModel(nom)
    il = F.Illumination(model)
    bank = D.IllumBank(model, il)
    settings = get_settings(n_img, bank.tilt_units() if TILTS else None)
    log("design: %d settings x %d images" % (len(settings), n_img))
    try:
        ncpu = len(os.sched_getaffinity(0))      # Linux containers: the CPUs we may actually use
    except AttributeError:
        ncpu = os.cpu_count() or 2
    try:                                         # cgroup v2 CPU quota (Docker), if any
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            ncpu = min(ncpu, max(1, round(float(q) / float(per))))
    except Exception:                            # noqa: BLE001
        pass
    nw = max(2, min(8, ncpu))
    fast = FAST_ENV == "1" or (FAST_ENV == "auto" and ncpu <= 4)
    log("cpus %d, workers %d, fast mode %s" % (ncpu, nw, fast))                    # the main process idles while the pools work
    fpool = finepar.FinePool(nom, nw)                      # worker start-up overlaps the experiments
    data = run_experiments(col, settings, model, bank, log=log,
                           deadline=min(T_END - 1800, T0 + 0.4 * getattr(col, "time_limit_s", TIME_LIMIT_S)))
    col.reset()
    log("experiments done: %d images, %.1f full acquisitions, %.0f s" % (col.images, col.used, time.time() - t0))
    kinds = {}
    for d in data:
        kinds[d["coarse"].get("kind")] = kinds.get(d["coarse"].get("kind"), 0) + 1
    log("coarse kinds: %s" % kinds)
    ps = G.prior_vector(model)
    try:
        x = init_global.initial_estimate(model, [d["st"] for d in data], [d["coarse"] for d in data], il=il,
                                         log=log,
                                         deadline=min(T_END - 1800, time.time() + 0.5 * (T_END - time.time())))
    except Exception as ex:                                 # noqa: BLE001
        log("init_global failed (%r): coarse fit instead" % ex)
        x = coarse_fit(model, il, data, log=log, deadline=T_END - 1500)
    log("initial estimate done (%.0f s)" % (time.time() - t0))
    if write:
        write(*to_submission(hidden, nom, x, np.diag(ps ** 2) * 0.25))
    cov = None
    gpool = None
    feat_s = fit_s = 0.0
    n_feat = n_fit = 1
    x_anchor = x                      # expansion point of the maps for the next extraction
    f_prev = g_prev = None
    f_last, n_done, rho = None, 0, 0.6
    e_fp_last = None
    red_prev = None
    partial = False
    for k in range(rounds):
        now = time.time()
        est = 0.0
        if k > 0:
            if partial:
                log("partial round %d was the last one" % k)
                break
            if fpool.busy:
                log("workers still busy after the last deadline: stopping")
                break
            n_next = max(12, n_cut) if k == 1 else n_fit
            est = 1.3 * (feat_s * n_next / n_feat + fit_s * n_next / n_fit * (0.5 if k == 1 else 1.0)) + 30
            if now + est > T_END - 300:
                # round 2 matters most (one round leaves the coarse-anchor bias): if the full round does not fit,
                # extract features until the fit must start (small images first) and fit those settings
                fit_est = 1.3 * fit_s * n_next / n_fit * 0.5 + 60
                win = T_END - 450 - fit_est - now
                n_proj = win / max(1e-6, 0.8 * feat_s / n_feat)     # later rounds extract faster (closer anchor)
                if PARTIAL and k == 1 and n_proj >= 0.6 * n_next:
                    partial = True
                    log("round 2 needs %.0f s: partial round, features for %.0f s (~%d of %d settings)"
                        % (est, win, min(n_proj, n_next), n_next))
                else:
                    log("no time left for fine round %d (need %.0f s)" % (k + 1, est))
                    break
        feat_deadline = (min(T_END - 1000, now + 0.5 * (T_END - 450 - now)) if k == 0
                         else (now + win if partial else T_END - 300 - 0.4 * est))
        r_in = R_IN_FIRST if k == 0 else None
        t1 = time.time()
        feats, infos, sts, keep = fpool.fine_features(data, x_anchor, log=log, deadline=feat_deadline, r_in=r_in,
                                                      dist_max=None if k == 0 else CUT_FULL)
        feat_s, n_feat = time.time() - t1, max(1, len(feats))
        if k == 0:            # round 1: maps at a coarse x; down-weight strongly distorted (near-crossover) settings
            n_cut = sum(d < CUT_FULL for d in fpool.last_dist)
            infos = [I / (1 + (d / 0.05) ** 2) for I, d in zip(infos, fpool.last_dist)]
        else:                 # full-disc rounds: keep only weakly distorted settings
            ok = [j for j, d in enumerate(fpool.last_dist) if d < CUT_FULL]
            log("round %d: %d of %d settings below distortion %.2f" % (k + 1, len(ok), len(sts), CUT_FULL))
            if SOFT_D > 0:
                infos = [I / (1 + (d / SOFT_D) ** 2) for I, d in zip(infos, fpool.last_dist)]
            feats, infos, sts = [feats[j] for j in ok], [infos[j] for j in ok], [sts[j] for j in ok]
        if len(feats) < (max(12, 0.5 * n_next) if partial else 12):
            log("round %d: only %d usable settings: keeping the previous estimate" % (k + 1, len(feats)))
            break
        if partial and fpool.busy:            # fits still running past the deadline would slow the fit down
            fpool.close()
        if USE_FLOORS:
            infos = [floor_info(I, f) for I, f in zip(infos, feats)]
        if gpool is None or gpool_sts != [str(s) for s in sts]:
            if gpool is not None:
                gpool.close()
            gpool = G.make_pool(nom, sts, nw)
            gpool_sts = [str(s) for s in sts]
        x_old, cov_old = x, cov
        t2 = time.time()
        sec_R = None
        if USE_SEC and (k > 0 or SEC_FIRST):   # consistent residual: correct the features to secant (disc-mean) form
            try:
                sec_R = R_IN_FIRST if k == 0 else SEC_R_FULL
                allsel = list(range(len(sts)))
                t_sp = time.time()
                sec_e, tan_e = gpool.map(G._wpred, [(x_anchor, allsel, sec_R), (x_anchor, allsel, None)])
                t_sp = time.time() - t_sp
                pred_fit = N_PRED_R1 * t_sp / max(1, nw)
                if k == 0 and pred_fit > 0.5 * (T_END - 450 - time.time()):
                    log("  round 1: secant fit would take ~%.0f s: tangent round 1 (slow machine)" % pred_fit)
                    sec_R = None
                else:
                    feats = [np.asarray(f) + np.asarray(a) - np.asarray(b) for f, a, b in zip(feats, sec_e, tan_e)]
            except Exception as ex:       # noqa: BLE001
                log("  secant correction failed (%r): tangent model" % ex)
                sec_R = None
        try:
            x, cov, diag = robustfit.robust_fit(model, bank, sts, feats, infos, x, pool=gpool, log=log,
                                                deadline=T_END - 450, n_irls=2 if (k == 0 and not fast) else 1,
                                                sec_R=sec_R, fast=fast, hard_deadline=T_END - 200)
        except Exception as ex:           # noqa: BLE001  (e.g. a prediction batch timed out)
            log("round %d: robust fit failed (%r): keeping the previous estimate" % (k + 1, ex))
            x, cov = x_old, cov_old
            break
        fit_s, n_fit = time.time() - t2, len(sts)
        red = diag["red_chi2"]
        if k > 0 and np.isfinite(red) and red_prev is not None and red > max(30.0, 5 * red_prev):
            log("round %d diverged (red chi2 %.1f vs %.1f): keeping round %d result" % (k + 1, red, red_prev, k))
            x, cov = x_old, cov_old
            break
        if not np.isfinite(red) and cov_old is not None:
            cov = cov_old                 # covariance skipped at the deadline: keep the last one
        if np.isfinite(red):
            red_prev = red
        f_k = (x - x_anchor) / ps         # fixed-point residual of this round
        if k >= 2 and f_last is not None and np.linalg.norm(f_last) > 0:   # same operator (full disc) only
            rho = float(np.clip(np.linalg.norm(f_k) / np.linalg.norm(f_last), 0.3, 0.8))
        f_last, n_done = f_k, k + 1
        x_next = x
        creep, e_fp = False, None
        if CREEP and k >= 2 and f_prev is not None:   # rounds k-1, k: same (full-disc) operator
            df = f_k - f_prev
            ext = float(np.clip(-(f_k @ df) / max(df @ df, 1e-12), 0.0, EXT_MAX))
            cs = float(f_k @ f_prev) / max(np.linalg.norm(f_k) * np.linalg.norm(f_prev), 1e-12)
            creep = cs > 0.5 and ext > 1.0
            log("  fixed point: cos %.2f, ext %.2f, creep %s" % (cs, ext, creep))
            if creep:
                e_fp = ext * (x - g_prev) / ps
                if ANDERSON:
                    x_next = x + ext * (x - g_prev)
                    log("  anchor extrapolated (factor %.2f)" % ext)
        elif ANDERSON and k >= 2 and f_prev is not None:        # extrapolate the expansion point only
            df = f_k - f_prev
            ext = float(np.clip(-(f_k @ df) / max(df @ df, 1e-12), 0.0, 2.0))
            if 0.05 < np.linalg.norm(f_k) < 1.2 * np.linalg.norm(f_prev):
                x_next = x + ext * (x - g_prev)
                log("  anchor extrapolated (factor %.2f)" % ext)
        g_prev, f_prev, x_anchor = x, f_k, x_next
        e_fp_last = e_fp
        dz = np.abs(f_k).max()
        log("round %d: red chi2 %.2f, %d outliers, max change %.3f prior sigma (%.0f s)"
            % (k + 1, red, len(diag["outliers"]), dz, time.time() - t0))
        if write:
            write(*to_submission(hidden, nom, x, cov, f_last, n_done, rho, e_fp_last, partial))
        if CREEP:
            if k >= 2 and dz < 0.03 and (e_fp is None or np.abs(e_fp).max() < 0.05):
                break
        elif dz < 0.03:
            break
    fpool.close()
    if gpool is not None:
        gpool.close()
    if cov is None:
        cov = np.diag(ps ** 2) * 0.25
    return to_submission(hidden, nom, x, cov, f_last, n_done, rho, e_fp_last, partial)


FLOOR_C0_M = 0.2 * 14e-6         # c0 bias seen at the truth: 0.1-0.2 px (seed 3, all-setting design)
FLOOR_A_REL = 1e-3


def floor_info(I, vec, c0_floor=FLOOR_C0_M, a_rel=FLOOR_A_REL):
    """Add independent variance floors to features (c0 x/y, A elements) in information form (Sherman-Morrison;
    valid for a singular information matrix)."""
    I = np.array(I, float)
    M = math.sqrt(abs(np.linalg.det(np.asarray(vec[:4]).reshape(2, 2))))
    for k, s in [(4, c0_floor), (5, c0_floor)] + [(k, a_rel * M) for k in range(4)]:
        Ie = I[:, k].copy()
        I -= np.outer(Ie, Ie) / (1.0 / s ** 2 + I[k, k])
    return 0.5 * (I + I.T)


def setting_chi2(model, il, sts, feats, infos, x):
    from globalfit import predict_all, info_sqrt
    pr = predict_all(model, il, sts, x)
    out = []
    for f, I, p in zip(feats, infos, pr):
        r = info_sqrt(I) @ (np.asarray(f) - np.asarray(p))
        out.append(float(r @ r))
    return np.array(out)


def robust_global(model, il, sts, feats, infos, x0, log=print, deadline=None, staged=True):
    """Global fit with feature floors and rejection of settings whose features are inconsistent with the fit
    (wrong local minimum in an image fit)."""
    from globalfit import fit_global
    infos = [floor_info(I, f) for I, f in zip(infos, feats)]
    use = np.ones(len(feats), bool)
    x, cov, diag = x0, None, {}
    for it in range(3):
        idx = np.flatnonzero(use)
        x, cov, diag = fit_global(model, il, [sts[i] for i in idx], [feats[i] for i in idx],
                                  [infos[i] for i in idx], x0=x, prior=True, staged=(staged and it == 0))
        c2 = setting_chi2(model, il, sts, feats, infos, x)
        lim = max(60.0, 8.0 * float(np.median(c2[use])))
        bad = c2 > lim
        log("robust global it %d: %d settings, red chi2 %.2f, median setting chi2 %.1f, %d over %.0f"
            % (it + 1, use.sum(), diag.get("red_chi2", float("nan")), np.median(c2[use]), bad.sum(), lim))
        if np.array_equal(bad, ~use) or (deadline is not None and time.time() > deadline):
            break
        use = ~bad
    return x, cov, diag


def to_submission(hidden, nom, x, cov, f_last=None, n_rounds=0, rho=0.6, e_fp=None, partial=False):
    """[value, sigma] per hidden parameter. sigma = statistical (k * sqrt(diag cov)) + floor (by convergence state)
    + remaining fixed-point error (c_D * |last round change|), combined in quadrature."""
    from fm import PARAM_KEYS
    floors = FLOOR_R1 if (n_rounds <= 1 or partial) else FLOOR_CONV      # a partial round 2 is not converged
    cD = 0.3 if n_rounds <= 1 else 0.55 * rho / (1 - rho)
    sig = []
    for j, (n, k) in enumerate(PARAM_KEYS):
        p = prior_sigma(k, nom.get(n, {}))
        kind = "defl" if "deflector" in n else "lens"
        s_stat = SIGMA_STAT_K * math.sqrt(max(float(cov[j, j]), 0.0)) / p
        fl = floors.get((kind, k), 0.05)
        fd = cD * abs(float(f_last[j])) if f_last is not None else 0.0
        if e_fp is not None:
            fd = max(fd, 0.5 * abs(float(e_fp[j])))
        sig.append(p * math.sqrt(s_stat ** 2 + fl ** 2 + fd ** 2))
    est, ident = {}, {}
    for (n, k), v, s in zip(PARAM_KEYS, x, sig):
        if n not in hidden or k not in hidden[n]:
            continue
        p = prior_sigma(k, nom.get(n, {}))
        s = float(min(max(s, 1e-6 * p), p))
        est.setdefault(n, {})[k] = [float(v), s]
        r = s / p
        ident["%s.%s" % (n, k)] = "well" if r < 0.1 else "coarse" if r < 0.5 else "not"
    return est, ident


def _kill_workers():
    """Stop every worker process of this run (pools, fit executors), so none lingers into the next seed."""
    try:
        import multiprocessing as _mp
        ch = _mp.active_children()
        for p in ch:
            p.terminate()
        for p in ch:
            p.join(timeout=2)
            if p.is_alive():
                p.kill()
    except Exception:                             # noqa: BLE001
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", default="http://127.0.0.1:8790", help="column-oracle server (final runs)")
    ap.add_argument("--local", action="store_true", help="run the oracle in this process (practice)")
    ap.add_argument("--out", default=None, help="submission JSON (default <level>_<seed>.json)")
    ap.add_argument("--team", default="team name")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT_S, help="wall clock per seed, s")
    ap.add_argument("--n-img", type=int, default=1, help="images per setting")
    a = ap.parse_args(argv)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"          # inherited by the spawned pool workers (one BLAS thread each)

    print("settings: secant %s (round 1 %s, R %.2f), distortion cut %.2f, soft %.2f, creep %s, fast %s, "
          "anderson %s, partial round 2 %s, n_img %d" % (USE_SEC, SEC_FIRST, SEC_R_FULL, CUT_FULL, SOFT_D, CREEP,
                                                         FAST_ENV, ANDERSON, PARTIAL, a.n_img), flush=True)
    t0 = time.time()
    col = Budget(open_column(a), a.budget, a.time_limit)
    out = Path(a.out or "%s_%d.json" % (a.level, a.seed))

    import threading
    wlock = threading.Lock()

    def write(estimates, ident):
        sub = {"team": a.team, "level": a.level, "seed": a.seed, "acquisitions": round(col.used, 3),
               "images": col.images, "seconds": round(time.time() - t0, 1),
               "estimates": estimates, "identifiability": ident}
        with wlock:                               # atomic: never leave a truncated JSON behind
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_text(json.dumps(sub, indent=1))
            os.replace(tmp, out)

    def bail():                                   # hard stop just before the wall-clock limit
        with wlock:
            print("watchdog: time limit reached, last written estimate kept")
            sys.stdout.flush()
            _kill_workers()
            os._exit(0)
    wd = threading.Timer(max(1.0, a.time_limit - 120 - (time.time() - t0)), bail)
    wd.daemon = True
    wd.start()

    hidden, nom = col.hidden_parameters(), col.nominal()
    write({el: {k: [nominal_value(k, nom.get(el, {})), prior_sigma(k, nom.get(el, {}))] for k in ps}
           for el, ps in hidden.items()}, {"%s.%s" % (el, k): "not" for el, ps in hidden.items() for k in ps})
    if a.level != "L1":
        print("only L1 is implemented: the fallback (public design) was written")
        return
    try:
        estimates, ident = estimate(col, a.level, write=write, n_img=a.n_img)
        write(estimates, ident)
    except Exception as ex:                       # the last intermediate JSON stays in place
        import traceback
        traceback.print_exc()
        print("estimate failed: %s (last written estimate kept)" % ex)
    print("%s: %d images, %.2f of %.0f full acquisitions, %.0f of %.0f s" % (out, col.images, col.used, a.budget,
                                                                            time.time() - t0, a.time_limit))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        pass
    except BaseException:                         # noqa: BLE001  (the last written JSON stays in place)
        import traceback
        traceback.print_exc()
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        _kill_workers()
        os._exit(0)      # do not wait for pool workers still busy on timed-out fits
