"""
Features of one command setting, their prediction from our column model, and their measurement from images.

Per setting the camera image is five copies of the illuminated, grating-masked specimen disc:
    u = P_j(x)        j = 0: transmitted beam (75 %), j = 1..4: Au {200} beams (6.25 % each, +x, -x, +y, -y)
where P_j is the (nonlinear) specimen -> camera map along the illumination (slope theta(x) + Bragg kick j).

Features (14 per setting), all first-order quantities at the reference point x_ref (beam centre):
    A    = dP_0/dx at x_ref (2x2: magnification and rotation, including the illumination slope gradient)
    c_0  = P_0(x_ref)                (2)
    d_j  = P_j(x_ref) - P_0(x_ref)   (4 x 2)
The image fit uses our model's prediction of the full nonlinear maps (distortion of a few per cent across the
illuminated disc!) and fits linear corrections on top of it, so the measured features are unbiased first-order
quantities.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from fm import CRYSTAL_SCATTER_FRACTION, GRATING_BAR_FRACTION, GRATING_PERIOD_M, ColumnModel

KICK_DIRS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)
W_COPY = np.array([1 - CRYSTAL_SCATTER_FRACTION] + [CRYSTAL_SCATTER_FRACTION / 4] * 4)
NP = 19                                       # image-fit parameters (14 feature corrections + 5 nuisance)
FEATURE_NAMES = ["A11", "A12", "A21", "A22", "c0x", "c0y"] + ["d%s%s" % (j, a) for j in ("+x", "-x", "+y", "-y")
                                                             for a in "xy"]


class Illumination:
    """The beam at the specimen for the (exactly known, nominal) illumination system: disc centre x_ref, chief
    ray slope theta_ref, slope gradient K (theta = theta_ref + K (x - x_ref)), disc matrix R (x = x_ref + R u,
    |u| <= 1) and edge blur."""

    def __init__(self, model: ColumnModel, upstream_lens=None, upstream_deflector=None):
        model.set_commands(lens=upstream_lens or {}, deflector=upstream_deflector or {})
        model._apply()
        rs = model.rs
        rays = rs.point_source_rays("c2_aperture", n_grid=9, n_rim=24)
        U = rays.u
        out = model.trace(rays.z0, model.z_spec, rays.states)
        X, T = out[:, :2], out[:, 2:]
        F = np.c_[np.ones(len(U)), U]
        cx, *_ = np.linalg.lstsq(F, X, rcond=None)
        self.x_ref = cx[0]
        self.R = cx[1:].T
        G = np.c_[np.ones(len(X)), X - self.x_ref]
        ct, *_ = np.linalg.lstsq(G, T, rcond=None)
        self.theta_ref = ct[0]
        self.K = ct[1:].T
        src = model.scope.source
        h = 1e-9
        r2 = rs.point_source_rays("c2_aperture", n_grid=1, n_rim=0, source_xy=(h, 0.0))
        o2 = model.trace(r2.z0, model.z_spec, r2.states)
        self.sigma_edge = float(abs(o2[0, 0] - out[0, 0]) / h) * src.virtual_source_size / 2.3548
        self.radius = float(math.sqrt(abs(np.linalg.det(self.R))))
        self.Rinv = np.linalg.inv(self.R)
        self.upstream_lens = dict(upstream_lens or {})
        self.upstream_deflector = {k: tuple(v) for k, v in (upstream_deflector or {}).items()}

    def commands(self, st):
        """Full (lens, deflector) commands of setting st on top of this illumination."""
        lens = dict(self.upstream_lens)
        lens.update(st.get("lens", {}))
        defl = dict(self.upstream_deflector)
        defl.update({k: tuple(v) for k, v in st.get("deflector", {}).items()})
        return lens, defl

    def states(self, pts):
        """Specimen states (x, theta) of the illumination at offsets pts (n, 2) from x_ref."""
        return np.hstack([self.x_ref + pts, self.theta_ref + pts @ self.K.T])


# ------------------------------------------------------------------------------------------------ polynomials
_EXPS = [(i, j) for d in range(4) for i in range(d + 1) for j in range(d + 1) if i + j == d]   # 2D, degree <= 3


def _poly_feats(s):
    return np.stack([s[:, 0] ** i * s[:, 1] ** j for i, j in _EXPS], 1)


def _poly_jac(s):
    dx = np.stack([(i * s[:, 0] ** (i - 1) if i else 0 * s[:, 0]) * s[:, 1] ** j for i, j in _EXPS], 1)
    dy = np.stack([s[:, 0] ** i * (j * s[:, 1] ** (j - 1) if j else 0 * s[:, 1]) for i, j in _EXPS], 1)
    return dx, dy


def _sample_pts(n_ring=(12, 18, 24), radii=(0.4, 0.8, 1.15)):
    pts = [np.zeros(2)]
    for n, r in zip(n_ring, radii):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) + 0.1 * r
        pts += list(np.c_[np.cos(a), np.sin(a)] * r)
    return np.array(pts)


SAMPLE_U = _sample_pts()          # in units of the disc radius (u-space of the illumination disc)
if os.environ.get("TITAN_NODES") == "uniform":     # area-uniform nodes inside the disc (experiment)
    SAMPLE_U = _sample_pts((6, 12, 18, 24), (0.25, 0.5, 0.75, 1.0))
elif os.environ.get("TITAN_NODES") == "uniform2":
    SAMPLE_U = _sample_pts((6, 12, 18, 24, 30), (0.2, 0.4, 0.6, 0.8, 1.0))


class SettingMaps:
    """Polynomial maps P_j (specimen offset from x_ref, in units of the disc radius -> camera position, m) for
    one setting of the model, plus the exact first-order features."""

    def __init__(self, model: ColumnModel, il: Illumination, st: dict, ht_offset_V=0.0):
        lens, defl = il.commands(st)
        model.set_commands(lens, defl)
        th_b = model.theta_bragg(ht_offset_V)
        s = SAMPLE_U
        pts = s * il.radius
        base = il.states(pts)
        allst = [base]
        for k in KICK_DIRS:
            b = base.copy()
            b[:, 2:] += th_b * k
            allst.append(b)
        # tangent probes at x_ref (+-h along x and y) for copy 0
        h = 1e-3 * il.radius
        tp = il.states(np.array([[h, 0], [-h, 0], [0, h], [0, -h]]))
        S = np.vstack(allst + [tp])
        out = model.trace(model.z_spec, model.z_cam, S, np.full(len(S), ht_offset_V))
        cam = out[:, :2]
        n = len(s)
        F = _poly_feats(s)
        self.coef = []
        self.resid = 0.0
        for j in range(5):
            Y = cam[j * n:(j + 1) * n]
            c, *_ = np.linalg.lstsq(F, Y, rcond=None)
            self.coef.append(c)
            self.resid = max(self.resid, float(np.sqrt(np.mean((F @ c - Y) ** 2))))
        t = cam[5 * n:]
        A = np.c_[(t[0] - t[1]) / (2 * h), (t[2] - t[3]) / (2 * h)]
        c0 = cam[0]                                   # SAMPLE_U[0] is the centre
        cj = np.array([cam[j * n] for j in range(5)])
        self.features = dict(A=A, c=cj)
        self.vec = feature_vector(self.features)
        self.il = il

    def eval(self, j, s):
        return _poly_feats(s) @ self.coef[j]

    def jac(self, j, s):
        dx, dy = _poly_jac(s)
        return np.stack([dx @ self.coef[j], dy @ self.coef[j]], 2)     # (n, 2 (u), 2 (s))

    def invert(self, j, U, iters=8):
        """Specimen offsets s (disc-radius units) that map to camera points U (n, 2), by Newton's method."""
        c = self.coef[j]
        Lx = c[_EXPS.index((1, 0))]
        Ly = c[_EXPS.index((0, 1))]
        L = np.c_[Lx, Ly]
        s = (U - c[0]) @ np.linalg.inv(L).T
        for _ in range(iters):
            r = self.eval(j, s) - U
            J = self.jac(j, s)
            s = s - np.linalg.solve(J, r[:, :, None])[:, :, 0]
        return s, self.jac(j, s)


def feature_vector(f):
    return np.concatenate([f["A"].ravel(), f["c"][0], (f["c"][1:] - f["c"][0]).ravel()])


def predict_vec(model, il, st, ht_offset_V=0.0):
    """Exact first-order features (14) by ray tracing (only the 4 tangent probes and 5 reference rays)."""
    lens, defl = il.commands(st)
    model.set_commands(lens, defl)
    th_b = model.theta_bragg(ht_offset_V)
    h = 1e-3 * il.radius
    tp = il.states(np.array([[0, 0], [h, 0], [-h, 0], [0, h], [0, -h]]))
    kk = np.repeat(tp[:1], 4, 0)
    kk[:, 2:] += th_b * KICK_DIRS
    S = np.vstack([tp, kk])
    cam = model.trace(model.z_spec, model.z_cam, S, np.full(len(S), ht_offset_V))[:, :2]
    A = np.c_[(cam[1] - cam[2]) / (2 * h), (cam[3] - cam[4]) / (2 * h)]
    return np.concatenate([A.ravel(), cam[0], (cam[5:9] - cam[0]).ravel()])


_SEC = {}


def _sec_design(R):
    """Sample offsets (disc-radius units) and the operator that turns their camera positions into the
    least-squares affine map over the uniform disc |s| <= R (what ImageFit's linear corrections measure)."""
    if R not in _SEC:
        a8 = np.arange(8) * np.pi / 4
        ring = lambda r: np.c_[np.cos(a8), np.sin(a8)] * r
        P0 = np.vstack([[0.0, 0.0], ring(0.5 * R), ring(R)])
        a4 = np.arange(4) * np.pi / 2 + np.pi / 4
        Pk = np.c_[np.cos(a4), np.sin(a4)] * R / np.sqrt(2)        # 4-point mean = disc mean of a quadratic
        g = np.linspace(-R, R, 41)
        Gd = np.array([(u, v) for u in g for v in g if u * u + v * v <= R * R])
        M = np.linalg.pinv(np.c_[np.ones(len(Gd)), Gd]) @ _poly_feats(Gd) @ np.linalg.pinv(_poly_feats(P0))
        _SEC[R] = (M, P0, Pk)
    return _SEC[R]


def predict_sec_vec(model, il, st, R=0.6, ht_offset_V=0.0):
    """Disc-averaged ("secant") features over |s| <= R: A and c0 from the least-squares affine map of copy 0,
    c_j from the disc means of the diffracted copies. Comparable with ImageFit features independently of the
    maps the fit was anchored to (after obs + sec(x_e) - tan(x_e))."""
    lens, defl = il.commands(st)
    model.set_commands(lens, defl)
    th_b = model.theta_bragg(ht_offset_V)
    M, P0, Pk = _sec_design(R)
    allst = [il.states(P0 * il.radius)]
    bk = il.states(Pk * il.radius)
    for k in KICK_DIRS:
        b = bk.copy()
        b[:, 2:] += th_b * k
        allst.append(b)
    S = np.vstack(allst)
    cam = model.trace(model.z_spec, model.z_cam, S, np.full(len(S), ht_offset_V))[:, :2]
    n0 = len(P0)
    coef = M @ cam[:n0]
    A = coef[1:].T / il.radius
    c0 = coef[0]
    cj = np.array([cam[n0 + 4 * i:n0 + 4 * i + 4].mean(0) for i in range(4)])
    return np.concatenate([A.ravel(), c0, (cj - c0).ravel()])


def predict_paraxial_vec(model, il, st):
    """First-order features from emtwin's 4x4 paraxial transfer map about the reference ray."""
    lens, defl = il.commands(st)
    model.set_commands(lens, defl)
    model._apply()
    ref = il.states(np.zeros((1, 2)))[0]
    M, o = model.rs._paraxial_map(model.z_spec, model.z_cam, ref=ref)
    Am, Bm = M[:2, :2], M[:2, 2:]
    th = model.theta_bragg()
    A = Am + Bm @ il.K
    d = np.array([Bm @ (th * k) for k in KICK_DIRS])
    return np.concatenate([A.ravel(), o[:2], d.ravel()])


# ------------------------------------------------------------------------------------------------ image model
def _bars(f, s):
    """Transmission along one grating axis (open for frac(f) in [0.35, 1)), Gaussian-blurred by s (periods)."""
    a = GRATING_BAR_FRACTION
    if s < 0.08:
        f = f - np.floor(f)
        return ndtr((f - a) / s) - ndtr((f - 1) / s) + ndtr(-f / s)
    out = np.full(f.shape, 1 - a)
    nmax = int(min(60, 4.0 / (2 * math.pi * s)) + 1)
    for n in range(1, nmax + 1):
        cn = (np.exp(-2j * math.pi * n * a) - 1) / (2j * math.pi * n)
        out = out + 2 * np.real(cn * np.exp(2j * math.pi * n * f)) * math.exp(-2 * (math.pi * n * s) ** 2)
    return out


def pixel_centres(shape, px, roi, ss=1):
    """Camera positions of the pixel centres of the roi (rows run towards -y); with ss > 1 an ss x ss grid of
    sub-pixel points per pixel, ordered so that reshape(h, ss, w, ss).mean((1, 3)) gives pixels."""
    i0, i1, j0, j1 = roi
    half = shape[0] * px / 2
    o = (np.arange(ss) + 0.5) / ss
    iy = (np.arange(i0, i1)[:, None] + o[None, :]).ravel()
    ix = (np.arange(j0, j1)[:, None] + o[None, :]).ravel()
    UX, UY = np.meshgrid(ix * px - half, half - iy * px)
    return np.c_[UX.ravel(), UY.ravel()]


def map_distortion(maps):
    """|log(secant / tangent)| of the transmitted-beam map over the disc; needs only the maps (cheap)."""
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.c_[np.cos(ang), np.sin(ang)]
    P = maps.eval(0, ring) - maps.eval(0, np.zeros((1, 2)))
    As, *_ = np.linalg.lstsq(ring @ maps.il.R.T, P, rcond=None)
    ms = math.sqrt(abs(np.linalg.det(As)))
    mt = math.sqrt(abs(np.linalg.det(maps.features["A"])))
    return abs(math.log(max(ms, 1e-300) / max(mt, 1e-300)))


SS_MAX = int(os.environ.get("TITAN_SS", "4"))      # sub-pixels per binned pixel: 4 instead of 8 changes the fitted A by <~0.1 sigma, 2-4x faster


class ImageFit:
    """Fit linear corrections (dA, dc_0, dd_j) to the predicted 5-copy image of one setting.

    Parameters p (16): dA (2x2, relative to A: u-shift = dA (x - x_ref)), dc0 (2), dd_j (8), amplitude, blur."""

    def __init__(self, maps: SettingMaps, shape, px, margin_px=5, ss=None):
        self.maps, self.il, self.px, self.shape = maps, maps.il, px, shape
        il = self.il
        # region of interest: the predicted footprint of the five copies
        ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = np.c_[np.cos(ang), np.sin(ang)] * 1.0
        pts = np.vstack([maps.eval(j, ring) for j in range(5)])
        half = shape[0] * px / 2
        ix, iy = (pts[:, 0] + half) / px, (half - pts[:, 1]) / px
        self.roi = (max(0, int(np.floor(iy.min())) - margin_px), min(shape[0], int(np.ceil(iy.max())) + margin_px + 1),
                    max(0, int(np.floor(ix.min())) - margin_px), min(shape[1], int(np.ceil(ix.max())) + margin_px + 1))
        self.M = math.sqrt(abs(np.linalg.det(maps.features["A"])))
        diam_px = 2 * il.radius * self.M / px
        # sub-pixel sampling: sub-pixels of <= ~10 um (the Gaussian sub-pixel approximation biases the
        # magnification by ~1e-3 at 28 um sub-pixels, ~1.5e-4 at 9 um)
        self.diam_px = diam_px
        self.ss = ss if ss else int(min(SS_MAX, max(2, math.ceil(px / 10e-6), 4 if diam_px < 16 else 0)))
        self.hw = (self.roi[1] - self.roi[0], self.roi[3] - self.roi[2])
        self.U = pixel_centres(shape, px, self.roi, self.ss)
        # pull-back of every pixel through each predicted map, and the local inverse Jacobians
        self.s0, self.Jinv = [], []
        for j in range(5):
            s, J = maps.invert(j, self.U)
            self.s0.append(s)
            self.Jinv.append(np.linalg.inv(J))          # (n, 2, 2): d s / d u
        self.detJ = [np.abs(np.linalg.det(Ji)) for Ji in self.Jinv]     # density per camera area
        self.s0a = np.ascontiguousarray(np.stack(self.s0))
        self.Jinva = np.ascontiguousarray(np.stack(self.Jinv))
        self.detJa = np.ascontiguousarray(np.stack(self.detJ))
        self.amp0 = 1.0
        self.M = math.sqrt(abs(np.linalg.det(maps.features["A"])))

    # parameters q (17, all of order 1): dA in units of 1e-3 |A| (4), dc0 in pixels (2), dd_j in pixels (8),
    # relative amplitude (1), blur in pixels (1), illuminated-disc shape: symmetric stretch E (e11, e12, e22) in
    # units of 1e-3 (3): the disc is |(I - E) R^-1 x| <= 1
    def _unpack(self, q):
        dA = q[0:4].reshape(2, 2) * 1e-3 * self.M
        dc0 = q[4:6] * self.px
        dd = q[6:14].reshape(4, 2) * self.px
        return dA, dc0, dd, self.amp0 * (1 + q[14]), q[15] * self.px ** 2

    def render(self, q, jac=False):
        il, px = self.il, self.px
        dA, dc0, dd, amp, blur2 = self._unpack(q)
        s_pix2 = (px / self.ss) ** 2 / 12
        s_cam2 = max(s_pix2 + blur2, 0.05 * s_pix2)
        s_sp = math.sqrt(il.sigma_edge ** 2 + s_cam2 / self.M ** 2)
        dssp = (px ** 2 / self.M ** 2) / (2 * s_sp) if s_pix2 + blur2 > 0.05 * s_pix2 else 0.0
        E = 1e-3 * np.array([[q[16], q[17]], [q[17], q[18]]])
        Q = (np.eye(2) - E) @ il.Rinv
        dcs = np.vstack([dc0, dc0 + dd])
        n = len(self.U)
        m = np.zeros(n)
        G = np.zeros((n, NP)) if jac else np.zeros((1, NP))
        _render_nb(self.s0a, self.Jinva, self.detJa, dA, dcs, amp, self.amp0, s_sp, dssp, Q,
                   np.ascontiguousarray(il.Rinv), np.ascontiguousarray(il.x_ref, dtype=np.float64), il.radius,
                   GRATING_PERIOD_M, W_COPY, 1e-3 * self.M, px, GRATING_BAR_FRACTION, jac, m, G)
        if jac:
            return self._bin(m), self._bin(G)
        return self._bin(m)

    # systematic floors, calibrated on synthetic images (exact physics) and on repeated oracle images
    # (see PHASE2_REPORT.md): magnification bias ~1.5-3e-4 at <= 10 um sub-pixels; c0 scatter ~2-3x the
    # Cramer-Rao value; free diffracted-copy offsets ~0.03 px; sub-pixel spots (disc < 3 px) unreliable
    FLOOR = dict(A_rel=3e-4, c0_scale=3.0, c0_px=0.01, d_px=0.03, tiny_diam_px=3.0, tiny_c0_px=0.05, tiny_d_px=0.1,
                 small_diam_px=30.0, small_A_rel=1.5e-3)   # discs < 30 px: A errors up to ~2e-3 (37-setting table)

    def _apply_floors(self, Iff, keep):
        fl = self.FLOOR
        idx = np.array(sorted(keep))
        if len(idx) == 0:
            return Iff
        C = np.linalg.inv(Iff[np.ix_(idx, idx)])
        pos = {k: i for i, k in enumerate(idx)}
        tiny = self.diam_px < fl["tiny_diam_px"]
        Amax = np.max(np.abs(self.maps.vec[:4]))
        for k in idx:
            i = pos[k]
            if k < 4:
                a_rel = fl["small_A_rel"] if self.diam_px < fl["small_diam_px"] else fl["A_rel"]
                C[i, i] += (a_rel * Amax) ** 2
            elif k < 6:
                C[i, :] *= fl["c0_scale"]
                C[:, i] *= fl["c0_scale"]
                C[i, i] += ((fl["tiny_c0_px"] if tiny else fl["c0_px"]) * self.px) ** 2
            else:
                C[i, i] += ((fl["tiny_d_px"] if tiny else fl["d_px"]) * self.px) ** 2
        out = np.zeros_like(Iff)
        if tiny:                                  # the magnification of a sub-pixel spot is not measured
            sel = [pos[k] for k in idx if k >= 4]
            ks = [k for k in idx if k >= 4]
            out[np.ix_(ks, ks)] = np.linalg.inv(C[np.ix_(sel, sel)])
            return out
        out[np.ix_(idx, idx)] = np.linalg.inv(C)
        return out

    def _bin(self, a):
        if self.ss == 1:
            return a
        h, w = self.hw
        s = self.ss
        if a.ndim == 1:
            return a.reshape(h, s, w, s).mean((1, 3)).ravel()
        return a.reshape(h, s, w, s, a.shape[1]).mean((1, 3)).reshape(h * w, a.shape[1])

    def inner_mask(self, r_in):
        """Pixels whose pull-back lies within r_in disc radii of the beam centre for some copy (the cubic
        distortion error of a wrong model grows as r^3: fitting the inner disc first is robust)."""
        r = np.sqrt(np.min(np.sum(self.s0a ** 2, axis=2), axis=0))          # (n_sub,)
        return self._bin((r < r_in).astype(float)) > 0.5

    def distortion(self):
        """|log(secant / tangent)| of the transmitted-beam map over the disc (0 = no distortion)."""
        return map_distortion(self.maps)

    def fit(self, img, w_e, prior_d_px=None, max_iter=40, passes=2, sep_px=2.0, r_in=None):
        """Fit one image (or a sum of images of one setting).

        img: counts; w_e: electrons per simulated ray (pixel variance = w_e * mean counts). Levenberg-Marquardt on
        the analytic Jacobian, the variance re-evaluated from the model (IRLS, ``passes``). The diffracted-copy
        offsets get a very weak prior (prior_d_px, numerical stability only, where a copy lies exactly on the
        transmitted image); the returned information is that of the data alone.
        Returns vec (14 features), info (14 x 14 information, data only, marginalised over the nuisance
        parameters, scaled by chi2 if > 1), chi2, q, roi, model, data."""
        i0, i1, j0, j1 = self.roi
        D = np.asarray(img, float)[i0:i1, j0:j1].ravel()
        self.amp0 = 1.0
        q = np.zeros(NP)
        m1 = self.render(q)
        self.amp0 = D.sum() / max(m1.sum(), 1e-300)
        # copy offsets: free (weak prior) when every diffracted copy is predicted at least sep_px pixels from the
        # transmitted image; otherwise (copies overlapping within ~a pixel: nonlinear, nearly unidentifiable)
        # held near the prediction with a 0.3 px prior, and no information on them is reported
        dpred = (self.maps.vec[6:14].reshape(4, 2)) / self.px
        self.d_free = bool(np.min(np.hypot(dpred[:, 0], dpred[:, 1])) > sep_px)
        if prior_d_px is None:
            prior_d_px = 8.0 if self.d_free else 0.3
        pw = np.zeros(NP)
        pw[6:14] = 1.0 / prior_d_px ** 2                  # prior precision (diagonal): copy offsets
        pw[15] = 1.0 / 1.0 ** 2                           # extra blur variance: 1 px^2
        pw[16:19] = 1.0 / 5.0 ** 2                        # disc stretch: 5e-3 (measured ~1.5e-3)
        nit = 0
        excl = None
        if r_in is not None:
            keep_pix = self.inner_mask(r_in)
            if keep_pix.sum() > 4 * NP:
                excl = ~keep_pix
        for _ in range(passes):
            m = self.render(q)
            sv = np.sqrt(w_e * np.maximum(m, w_e) + 1.0)
            if excl is not None:
                sv = np.where(excl, 1e9, sv)

            def evaluate(qq):
                mm, G = self.render(qq, jac=True)
                r = (D - mm) / sv
                return float(r @ r + qq @ (pw * qq)), r, G / sv[:, None]

            cost, r, J = evaluate(q)
            lam = 1e-3
            for it in range(max_iter):
                H = J.T @ J + np.diag(pw)
                g = J.T @ r - pw * q                       # minus half the gradient of the cost
                dg = np.sqrt(np.diag(H)) + 1e-30
                Hn = H / np.outer(dg, dg)
                accepted = False
                for _t in range(12):
                    step = np.linalg.solve(Hn + lam * np.eye(NP), g / dg) / dg
                    c2, r2, J2 = evaluate(q + step)
                    nit += 1
                    if c2 < cost:
                        accepted = True
                        break
                    lam *= 4
                if not accepted:
                    break
                dec = cost - c2
                q, cost, r, J = q + step, c2, r2, J2
                lam = max(lam / 3, 1e-9)
                # converged: the step is far below one (conditional) standard deviation
                if dec < 0.01 or np.all(np.abs(step) * dg < 0.03):
                    break
        m = self.render(q)
        nD = len(D)
        lit = m > 0.05 * m.max()                          # chi2 over the illuminated pixels only
        if excl is not None:
            lit &= ~excl                                  # excluded pixels carry no residual (sv = 1e9)
        chi2 = float(np.sum(r[lit] ** 2) / max(1, lit.sum() - NP))
        info_q = J.T @ J * (1.0 / max(chi2, 1.0))         # data only
        S = np.zeros((14, NP))
        S[0:4, 0:4] = np.eye(4) * 1e-3 * self.M
        S[4:14, 4:14] = np.eye(10) * self.px
        f = self.maps.vec + S @ q
        # marginalise the nuisance parameters (amplitude, blur, disc stretch); the weak d-prior is included
        # when inverting so that fully unidentifiable copies do not make the matrix singular
        pn = np.zeros(NP)
        pn[15:19] = pw[15:19]                             # nuisance priors are real prior knowledge
        pn[6:14] = pw[6:14] * (1e-6 if self.d_free else 1.0)
        Ifull = info_q + np.diag(pn)
        keep = np.arange(14) if self.d_free else np.arange(6)
        nuis = np.setdiff1d(np.arange(NP), keep)
        Ik = Ifull[np.ix_(keep, keep)] - Ifull[np.ix_(keep, nuis)] @ np.linalg.solve(
            Ifull[np.ix_(nuis, nuis)], Ifull[np.ix_(nuis, keep)])
        Iqq = np.zeros((14, 14))
        Iqq[np.ix_(keep, keep)] = Ik
        Sinv = np.diag(1.0 / np.diag(S[:, :14]))
        Iff = Sinv.T @ Iqq @ Sinv
        Iff = self._apply_floors(Iff, keep)
        return dict(vec=f, info=Iff, chi2=chi2, q=q, nfev=nit, d_free=self.d_free, roi=self.roi, model=m.reshape(i1 - i0, j1 - j0),
                    data=D.reshape(i1 - i0, j1 - j0), blur_px=float(np.sqrt(max(q[15], 0.0))),
                    disc_stretch=q[16:19] * 1e-3)


def _bars_d(f, s):
    """_bars, its derivative d/df and its derivative d/ds (s: Gaussian blur in periods)."""
    a = GRATING_BAR_FRACTION
    if s < 0.08:
        f = f - np.floor(f)
        g = lambda z: np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)   # noqa: E731
        z1, z2, z3 = (f - a) / s, (f - 1) / s, -f / s
        v = ndtr(z1) - ndtr(z2) + ndtr(z3)
        g1, g2, g3 = g(z1), g(z2), g(z3)
        d = (g1 - g2 - g3) / s
        ds = -(g1 * z1 - g2 * z2 + g3 * z3) / s
        return v, d, ds
    out = np.full(f.shape, 1 - a)
    d = np.zeros(f.shape)
    ds = np.zeros(f.shape)
    nmax = int(min(60, 4.0 / (2 * math.pi * s)) + 1)
    for n in range(1, nmax + 1):
        cn = (np.exp(-2j * math.pi * n * a) - 1) / (2j * math.pi * n)
        e = np.exp(2j * math.pi * n * f) * math.exp(-2 * (math.pi * n * s) ** 2)
        out = out + 2 * np.real(cn * e)
        d = d + 2 * np.real(cn * 2j * math.pi * n * e)
        ds = ds + 2 * np.real(cn * e) * (-4 * (math.pi * n) ** 2 * s)
    return out, d, ds


# ------------------------------------------------------------------------------------------------ numba kernel
import numba  # noqa: E402

_SQ2PI = math.sqrt(2 * math.pi)


@numba.njit(cache=True, fastmath=False)
def _ndtr(z):
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


@numba.njit(cache=True)
def _bars_nb(f, s, a):
    """value, d/df, d/ds of the blurred bar pattern (open for frac in [a, 1)), s in periods."""
    if s < 0.08:
        f = f - math.floor(f)
        z1 = (f - a) / s
        z2 = (f - 1.0) / s
        z3 = -f / s
        g1 = math.exp(-0.5 * z1 * z1) / _SQ2PI
        g2 = math.exp(-0.5 * z2 * z2) / _SQ2PI
        g3 = math.exp(-0.5 * z3 * z3) / _SQ2PI
        v = _ndtr(z1) - _ndtr(z2) + _ndtr(z3)
        d = (g1 - g2 - g3) / s
        ds = -(g1 * z1 - g2 * z2 + g3 * z3) / s
        return v, d, ds
    v = 1.0 - a
    d = 0.0
    ds = 0.0
    nmax = int(min(60.0, 4.0 / (2 * math.pi * s)) + 1)
    for n in range(1, nmax + 1):
        # c_n = (exp(-2 pi i n a) - 1) / (2 pi i n)
        th = 2 * math.pi * n * a
        cre = -math.sin(th) / (2 * math.pi * n)
        cim = -(math.cos(th) - 1.0) / (2 * math.pi * n)
        ph = 2 * math.pi * n * f
        att = math.exp(-2 * (math.pi * n * s) ** 2)
        ere = math.cos(ph) * att
        eim = math.sin(ph) * att
        re = cre * ere - cim * eim                  # Re(c e)
        im = cre * eim + cim * ere                  # Im(c e)
        v += 2 * re
        d += 2 * (-im) * 2 * math.pi * n            # Re(c * 2 pi i n * e) = -2 pi n Im(c e)
        ds += 2 * re * (-4 * (math.pi * n) ** 2 * s)
    return v, d, ds


@numba.njit(cache=True, parallel=True)
def _render_nb(s0, Jinv, detJ, dA, dcs, amp, amp0, s_sp, dssp, Q, Rinv, xref, radius, period, wcopy, sA, px,
               bar, jac, out_m, out_G):
    n = s0.shape[1]
    sg = s_sp / period
    for i in numba.prange(n):
        tot = 0.0
        for j in range(5):
            x0 = s0[j, i, 0] * radius
            y0 = s0[j, i, 1] * radius
            shx = dcs[j, 0] + dA[0, 0] * x0 + dA[0, 1] * y0
            shy = dcs[j, 1] + dA[1, 0] * x0 + dA[1, 1] * y0
            J00 = Jinv[j, i, 0, 0]
            J01 = Jinv[j, i, 0, 1]
            J10 = Jinv[j, i, 1, 0]
            J11 = Jinv[j, i, 1, 1]
            xo = x0 - radius * (J00 * shx + J01 * shy)
            yo = y0 - radius * (J10 * shx + J11 * shy)
            yvx = Rinv[0, 0] * xo + Rinv[0, 1] * yo
            yvy = Rinv[1, 0] * xo + Rinv[1, 1] * yo
            zx = Q[0, 0] * xo + Q[0, 1] * yo
            zy = Q[1, 0] * xo + Q[1, 1] * yo
            r = math.sqrt(zx * zx + zy * zy) + 1e-30
            arg = (1.0 - r) * radius / s_sp
            rho = _ndtr(arg)
            tx, dtx, stx = _bars_nb((xo + xref[0]) / period, sg, bar)
            ty, dty, sty = _bars_nb((yo + xref[1]) / period, sg, bar)
            w = wcopy[j] * detJ[j, i]
            v = w * rho * tx * ty
            tot += v
            if jac:
                phi = math.exp(-0.5 * arg * arg) / _SQ2PI
                drho = phi * (-radius / s_sp)
                # disc stretch e11, e12, e22: dE = [[1,0],[0,0]], [[0,1],[1,0]], [[0,0],[0,1]]
                k0 = amp * w * drho * tx * ty * 1e-3 / r
                out_G[i, 16] += -k0 * (zx * yvx)
                out_G[i, 17] += -k0 * (zx * yvy + zy * yvx)
                out_G[i, 18] += -k0 * (zy * yvy)
                # blur
                dv_ds = w * (phi * (-arg / s_sp) * tx * ty + rho * (stx * ty + tx * sty) / period)
                out_G[i, 15] += amp * dv_ds * dssp
                # position gradient: gr = (z @ Q) / r
                grx = (zx * Q[0, 0] + zy * Q[1, 0]) / r
                gry = (zx * Q[0, 1] + zy * Q[1, 1]) / r
                gVx = w * (drho * grx * tx * ty + rho * dtx * ty / period)
                gVy = w * (drho * gry * tx * ty + rho * tx * dty / period)
                Gcx = -radius * (gVx * J00 + gVy * J10) * amp
                Gcy = -radius * (gVx * J01 + gVy * J11) * amp
                out_G[i, 0] += Gcx * x0 * sA
                out_G[i, 1] += Gcx * y0 * sA
                out_G[i, 2] += Gcy * x0 * sA
                out_G[i, 3] += Gcy * y0 * sA
                out_G[i, 4] += Gcx * px
                out_G[i, 5] += Gcy * px
                if j > 0:
                    out_G[i, 6 + 2 * (j - 1)] += Gcx * px
                    out_G[i, 7 + 2 * (j - 1)] += Gcy * px
        out_m[i] = amp * tot
        if jac:
            out_G[i, 14] = amp0 * tot
