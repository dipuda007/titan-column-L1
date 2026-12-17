"""
Coarse, model-light feature estimates from one camera image (fork C).

Used to (re)initialise the precise image fit (features.ImageFit) when the current parameter estimate is far from
the truth (magnification off by tens of per cent, rotation by tens of degrees or 180 deg flips).

Image geometry (public): camera centre on the axis, rows run towards -y, pixel px (m).
Specimen: cross grating, period P, bars cover frac(x/P) in [0, 0.35) (and the same in y); the illuminated disc
(radius il.radius) is centred on the specimen origin x_ref ~ 0, which lies on a bar crossing. The pattern is 4-fold
symmetric only about the centre of an open square, so the disc-vs-grating registration fixes the absolute
rotation of A (not only mod 90 deg).

Main entry: coarse_features(img, px, il, pred=None) -> dict(A, c (5x2), kind, ok, info...)
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

P = 463e-9
BAR = 0.35


_FRAME = {"full": None, "r0": 0, "c0": 0}           # crop offset of the image being analysed


def to_cam(iy, ix, shape, px):
    """pixel (row, col) centre of the (possibly cropped) image -> camera (x, y) in m"""
    full = _FRAME["full"] or shape
    half = full[0] * px / 2
    return np.c_[(np.asarray(ix) + _FRAME["c0"] + 0.5) * px - half, half - (np.asarray(iy) + _FRAME["r0"] + 0.5) * px]


def to_pix(u, shape, px):
    full = _FRAME["full"] or shape
    half = full[0] * px / 2
    u = np.atleast_2d(u)
    return (half - u[:, 1]) / px - 0.5 - _FRAME["r0"], (u[:, 0] + half) / px - 0.5 - _FRAME["c0"]


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def A_mag_rot(A):
    A = np.asarray(A).reshape(2, 2)
    return math.sqrt(abs(np.linalg.det(A))), math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])


# ------------------------------------------------------------------------------------------------ footprint
def footprint(img, frac=0.02, smooth=1.5):
    """Bounding box (i0, i1, j0, j1) of the illuminated area, total counts, count-weighted centroid (row, col)."""
    im = np.asarray(img, float)
    s = ndimage.gaussian_filter(im, smooth) if smooth else im
    on = s > frac * s.max()
    if not on.any():
        return None
    rows, cols = np.nonzero(on)
    tot = im.sum()
    iy = np.arange(im.shape[0]) + 0.0
    ix = np.arange(im.shape[1]) + 0.0
    cy = (im.sum(1) * iy).sum() / tot
    cx = (im.sum(0) * ix).sum() / tot
    return dict(box=(rows.min(), rows.max() + 1, cols.min(), cols.max() + 1), total=tot, centroid=(cy, cx),
                mask=on)


# ------------------------------------------------------------------------------------------------ lattice
def _peak_refine(Pw, j, i):
    """parabolic sub-bin refinement of a 2-D peak"""
    n0, n1 = Pw.shape

    def para(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d == 0 else 0.5 * (a - c) / d
    dj = para(Pw[(j - 1) % n0, i], Pw[j, i], Pw[(j + 1) % n0, i])
    di = para(Pw[j, (i - 1) % n1], Pw[j, i], Pw[j, (i + 1) % n1])
    return j + dj, i + di


def lattice(roi, px, disc_px=None, pad=4):
    """Grating lattice of an image region: frequency vectors g1, g2 (cycles per m, camera x/y), their peak
    strengths and the matrix A0 = (P [g1 g2])^-T with det > 0 (A up to rotations by multiples of 90 deg)."""
    im = np.asarray(roi, float)
    h, w = im.shape
    n = int(2 ** math.ceil(math.log2(max(h, w) * pad)))
    win = np.outer(np.hanning(h), np.hanning(w))
    # region of the illuminated disc (bars included): smoothed footprint
    sm = ndimage.gaussian_filter(im, max(1.0, 0.08 * max(h, w)))
    inside = sm > 0.15 * sm.max()
    a = (im - im[inside].mean()) * inside if inside.any() else im - im.mean()
    a = a * win
    F = np.fft.fftshift(np.abs(np.fft.fft2(a, s=(n, n))) ** 2)
    c = n // 2
    fy = (np.arange(n) - c) / n                       # cycles per pixel (rows)
    FX, FY = np.meshgrid(fy, fy)
    fr = np.hypot(FX, FY)
    # low-frequency cut: below ~1.5 / (disc diameter) cycles per pixel
    lo = 1.5 / max(disc_px or max(h, w), 4)
    Pw = F.copy()
    Pw[fr < lo] = 0
    Pw[fr > 0.45] = 0
    j, i = np.unravel_index(np.argmax(Pw), Pw.shape)
    g1p = np.array(_peak_refine(Pw, j, i)) - c       # (row, col) bins
    v1 = np.array([g1p[1], -g1p[0]])                  # camera orientation: x = col, y = -row
    s1 = Pw[j, i]
    # second peak: perpendicular, similar length
    ang = np.arctan2(-(FY), FX)
    a1 = math.atan2(v1[1], v1[0])
    L1 = np.hypot(*v1)
    rr = fr * n
    da = np.abs(((ang - a1 - np.pi / 2) + np.pi / 2) % np.pi - np.pi / 2)
    sel = (da < np.radians(20)) & (np.abs(rr - L1) < 0.25 * L1)
    Q = np.where(sel, Pw, 0)
    if Q.max() <= 0:
        return None
    j2, i2 = np.unravel_index(np.argmax(Q), Q.shape)
    g2p = np.array(_peak_refine(Pw, j2, i2)) - c
    v2 = np.array([g2p[1], -g2p[0]])
    s2 = Pw[j2, i2]
    g1 = v1 / (n * px)
    g2 = v2 / (n * px)
    G = np.c_[g1, g2]
    if np.linalg.det(G) < 0:
        G = np.c_[g2, g1]
    A0 = np.linalg.inv(P * G).T
    if np.linalg.det(A0) < 0:                         # cannot happen after the swap, keep for safety
        A0 = A0 @ np.diag([1, -1])
    noise = np.median(Pw[Pw > 0]) if (Pw > 0).any() else 1.0
    return dict(A0=A0, g1=g1, g2=g2, snr=float(min(s1, s2) / max(noise, 1e-300)),
                period_px=float(1 / (np.hypot(*g1) * px)))


# ------------------------------------------------------------------------------------------------ template
def _mask(xs, ys):
    fx = np.mod(xs / P, 1.0) >= BAR
    fy = np.mod(ys / P, 1.0) >= BAR
    return (fx & fy).astype(float)


def _affine_template(roi_box, full_shape, px, A, c0, il, ss=2):
    i0, i1, j0, j1 = roi_box
    o = (np.arange(ss) + 0.5) / ss
    iy = (np.arange(i0, i1)[:, None] + o[None, :]).ravel() + _FRAME["r0"]
    ix = (np.arange(j0, j1)[:, None] + o[None, :]).ravel() + _FRAME["c0"]
    half = (_FRAME["full"] or full_shape)[0] * px / 2
    UX, UY = np.meshgrid(ix * px - half, half - iy * px)
    U = np.c_[UX.ravel(), UY.ravel()]
    X = (U - c0) @ np.linalg.inv(A).T                 # specimen offset from x_ref
    r = np.sqrt(np.sum((X @ il.Rinv.T) ** 2, 1))
    xa = X + il.x_ref
    v = (r <= 1.0) * _mask(xa[:, 0], xa[:, 1])
    hh, ww = i1 - i0, j1 - j0
    return v.reshape(hh, ss, ww, ss).mean((1, 3))


def register(img, px, A, il, c_guess, box, search_periods=0.75):
    """Best translation c0 for a given A by FFT cross-correlation of the image region with an affine template.
    Returns (c0, normalised correlation peak)."""
    i0, i1, j0, j1 = box
    D = np.asarray(img, float)[i0:i1, j0:j1]
    # template rendered with c0 at the box centre
    cy, cx = (i0 + i1) / 2 - 0.5, (j0 + j1) / 2 - 0.5
    ucen = to_cam([cy], [cx], img.shape, px)[0]
    T = _affine_template(box, img.shape, px, A, ucen, il)
    Dz = D - D.mean()
    Tz = T - T.mean()
    n0, n1 = 2 * D.shape[0], 2 * D.shape[1]
    C = np.real(np.fft.ifft2(np.fft.fft2(Dz, s=(n0, n1)) * np.conj(np.fft.fft2(Tz, s=(n0, n1)))))
    C = np.fft.fftshift(C)
    # restrict the shift search around the guess
    gy, gx = to_pix(c_guess, img.shape, px)
    sy0, sx0 = gy[0] - cy, gx[0] - cx                 # expected shift (rows, cols)
    M, _ = A_mag_rot(A)
    rad = max(3.0, search_periods * M * P / px)
    yy, xx = np.mgrid[0:n0, 0:n1]
    sy, sx = yy - n0 // 2, xx - n1 // 2
    sel = (sy - sy0) ** 2 + (sx - sx0) ** 2 <= rad ** 2
    Cs = np.where(sel, C, -np.inf)
    j, i = np.unravel_index(np.argmax(Cs), Cs.shape)
    rj, ri = _peak_refine(np.where(np.isfinite(Cs), Cs, Cs[sel].min()), j, i)
    shy, shx = rj - n0 // 2, ri - n1 // 2
    c0 = to_cam([cy + shy], [cx + shx], img.shape, px)[0]
    norm = math.sqrt(np.sum(Dz ** 2) * np.sum(Tz ** 2)) + 1e-300
    return c0, float(C[j, i] / norm)


# ------------------------------------------------------------------------------------------------ blobs
def blobs(img, px, max_n=5, frac=0.01, smooth=1.0):
    """Connected bright regions (diffraction spots / discs): list of dict(c (camera m), counts, npix), sorted by
    counts, descending."""
    im = np.asarray(img, float)
    s = ndimage.gaussian_filter(im, smooth)
    on = s > frac * s.max()
    lab, n = ndimage.label(on)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    cnt = ndimage.sum(im, lab, idx)
    cy = ndimage.sum(im * np.arange(im.shape[0])[:, None], lab, idx) / np.maximum(cnt, 1e-300)
    cx = ndimage.sum(im * np.arange(im.shape[1])[None, :], lab, idx) / np.maximum(cnt, 1e-300)
    npx = ndimage.sum(np.ones_like(im), lab, idx)
    yy = np.arange(im.shape[0])[:, None] + 0.0 * im
    xx = np.arange(im.shape[1])[None, :] + 0.0 * im
    out = []
    for y, x, k, m, l in zip(cy, cx, cnt, npx, idx):
        sel = lab == l
        wv = im[sel]
        dy, dx = yy[sel] - y, xx[sel] - x
        var = float(np.sum(wv * (dx * dx + dy * dy)) / max(k, 1e-300))      # trace of the covariance, px^2
        out.append(dict(c=to_cam([y], [x], im.shape, px)[0], counts=float(k), npix=int(m), var_px2=var))
    out.sort(key=lambda b: -b["counts"])
    return out[:max_n]


KICKS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)


def assign_spots(c0, others, pred_d):
    """Assign 4 diffracted-spot positions to the kick order (+x, -x, +y, -y) up to the 90-deg ambiguity, choosing
    the rotation (by 90k) closest to the predicted offsets pred_d (4x2). Returns d (4x2)."""
    D = np.array([o - c0 for o in others])
    best, bd = None, np.inf
    import itertools
    for perm in itertools.permutations(range(4)):
        d = D[list(perm)]
        # must be two +- pairs
        if np.linalg.norm(d[0] + d[1]) > 0.3 * np.linalg.norm(d[0]) or \
           np.linalg.norm(d[2] + d[3]) > 0.3 * np.linalg.norm(d[2]):
            continue
        err = np.sum((d - pred_d) ** 2) if pred_d is not None else 0.0
        if err < bd:
            best, bd = d, err
    return best


# ------------------------------------------------------------------------------------------------ main
def _crop(img, k=8, frac=0.002, margin=24):
    """Fast crop around everything illuminated: detect on a k-binned copy. Returns (sub-image, row0, col0)."""
    h, w = img.shape
    if h <= 512:
        return img, 0, 0
    b = img[:h // k * k, :w // k * k].reshape(h // k, k, w // k, k).sum((1, 3))
    on = b > frac * b.max()
    rows, cols = np.nonzero(on)
    r0 = max(0, rows.min() * k - margin)
    r1 = min(h, (rows.max() + 1) * k + margin)
    c0 = max(0, cols.min() * k - margin)
    c1 = min(w, (cols.max() + 1) * k + margin)
    return img[r0:r1, c0:c1], r0, c0


def coarse_features(img, px, il, pred=None, verbose=False):
    """Coarse features of a full camera frame (see _coarse_features); works on a crop for speed."""
    img = np.asarray(img, float)
    sub, r0, c0 = _crop(img)
    # camera coordinates of the crop: shift the frame so that to_cam/to_pix stay valid
    half = img.shape[0] * px / 2
    _FRAME.update(full=img.shape, r0=r0, c0=c0)
    try:
        return _coarse_features(sub, px, il, pred)
    finally:
        _FRAME.update(full=None, r0=0, c0=0)


def _coarse_features(img, px, il, pred=None):
    """Coarse features of one image.

    Returns dict(A (2x2), c (5x2), kind, ok, M, rot, lattice_snr, reg_score, ...). `pred` (optional): predicted
    features dict(A, c) at the current estimate, used for spot assignment and as a fallback.
    kind: 'grating' (A and c0 from the lattice and registration, absolute rotation), 'spots' (c0 and d_j from
    separated spots, A unknown), 'blob' (only the centroid)."""
    img = np.asarray(img, float)
    fp = footprint(img)
    out = dict(ok=False, kind="none")
    if fp is None:
        return out
    i0, i1, j0, j1 = fp["box"]
    size_px = max(i1 - i0, j1 - j0)
    cen = to_cam([fp["centroid"][0]], [fp["centroid"][1]], img.shape, px)[0]
    out.update(centroid=cen, size_px=size_px)
    pA = None if pred is None else np.asarray(pred["A"]).reshape(2, 2)
    pc = None if pred is None else np.asarray(pred["c"])
    # smoothing on the scale of the footprint merges the open squares of one disc into one blob
    bl = blobs(img, px, smooth=float(np.clip(0.06 * size_px, 1.0, 8.0)))
    if bl:
        out["main_diam_px"] = 2 * math.sqrt(bl[0]["npix"] / math.pi)
        # magnification from the second moment of the main blob (specimen side known exactly)
        vimg = (bl[0]["var_px2"] - 2 / 12.0) * px * px
        vsp = _spec_var(il)
        if vimg > 0:
            out["M_mom"] = math.sqrt(vimg / vsp)
    # separated spots (diffraction-like): 5 blobs with the brightest at the centre of the others
    if len(bl) >= 5 and bl[0]["counts"] > 4 * bl[1]["counts"]:
        c0 = bl[0]["c"]
        others = [b["c"] for b in bl[1:5]]
        d = assign_spots(c0, others, None if pc is None else pc[1:] - pc[0])
        if d is not None:
            out.update(kind="spots", ok=True, c=np.vstack([c0, c0 + d]),
                       A=pA if pA is not None else None, spot_r=float(np.mean(np.hypot(*d.T))))
            # the main spot alone: try the lattice too if it is large enough
            if bl[0]["npix"] < 200:
                return out
            img_main = img
        else:
            img_main = img
    # grating: lattice from the region around the brightest blob / footprint
    box = (max(0, i0 - 4), min(img.shape[0], i1 + 4), max(0, j0 - 4), min(img.shape[1], j1 + 4))
    if len(bl) >= 2 and bl[0]["counts"] > 4 * bl[1]["counts"]:
        r, cc = to_pix(bl[0]["c"], img.shape, px)
        rad = int(math.sqrt(bl[0]["npix"] / math.pi) * 1.3) + 4
        box = (max(0, int(r[0]) - rad), min(img.shape[0], int(r[0]) + rad + 1),
               max(0, int(cc[0]) - rad), min(img.shape[1], int(cc[0]) + rad + 1))
    roi = img[box[0]:box[1], box[2]:box[3]]
    disc_px = max(box[1] - box[0], box[3] - box[2])
    main_diam = 2 * math.sqrt(bl[0]["npix"] / math.pi) if bl else disc_px
    out["main_diam_px"] = main_diam
    lat = lattice(roi, px, disc_px) if main_diam >= 15 else None
    if lat is None or lat["period_px"] < 4.0 or lat["period_px"] > disc_px:
        if out["kind"] == "spots":
            return out
        out.update(kind="blob", ok=True, c=None if pc is None else pc.copy(), A=pA)
        if out["c"] is not None:
            out["c"] = out["c"] - out["c"][0] + cen
        else:
            out["c"] = np.tile(cen, (5, 1))
        return out
    A0 = lat["A0"]
    # disc radius check against the lattice magnification
    M0, _ = A_mag_rot(A0)
    # absolute rotation: the 4 candidates A0 R(90k); registration against the disc-and-grating template
    cands = []
    for k in range(4):
        Ak = A0 @ rot(k * np.pi / 2)
        guess = cen - Ak @ _centroid_offset(il)
        c0, sc = register(img, px, Ak, il, guess, box)
        cands.append((sc, k, Ak, c0))
    cands.sort(key=lambda t: -t[0])
    sc, k, Ak, c0 = cands[0]
    conf = sc - cands[1][0]
    confident = sc > 0.6 and conf > 0.08
    Mk, rk = A_mag_rot(Ak)
    if pc is not None:
        d = (pc[1:] - pc[0])
        # rotate/scale the predicted copy offsets with the change of A (B ~ scaled rotation as well)
        if pA is not None:
            T = Ak @ np.linalg.inv(pA)
            d = d @ T.T
        c = np.vstack([c0, c0 + d])
    else:
        c = np.tile(c0, (5, 1))
    if out["kind"] == "spots":                        # keep the separated-spot offsets
        c[1:] = c0 + (out["c"][1:] - out["c"][0])
    if not confident:
        # lattice only: magnification and rotation mod 90 deg; c0 from the centroid
        c = c - c[0] + (cen - Ak @ _centroid_offset(il))
        if out["kind"] == "spots":
            out.update(M=Mk, rot=rk, lattice_snr=lat["snr"], period_px=lat["period_px"], A_lattice=Ak)
            return out
        out.update(kind="lattice", ok=True, A=Ak, c=c, M=Mk, rot=rk, abs_rot=False, lattice_snr=lat["snr"],
                   period_px=lat["period_px"], reg_score=sc, reg_margin=conf,
                   cands=[(round(t[0], 3), t[1]) for t in cands])
        return out
    out.update(kind="grating" if out["kind"] != "spots" else "spots+grating", ok=True, A=Ak, c=c, M=Mk, rot=rk,
               abs_rot=True,
               lattice_snr=lat["snr"], period_px=lat["period_px"], reg_score=sc, reg_margin=conf,
               cands=[(round(t[0], 3), t[1]) for t in cands])
    return out


_CO_CACHE = {}
_VAR_CACHE = {}


def _spec_var(il, n=400):
    """Trace of the covariance (m^2) of the transmitted disc x grating at the specimen (75 % transmitted beam;
    the diffracted copies lie on top of it in imaging conditions)."""
    key = round(il.radius, 15)
    if key in _VAR_CACHE:
        return _VAR_CACHE[key]
    g = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(g, g)
    u = np.c_[X.ravel(), Y.ravel()]
    u = u[np.sum(u ** 2, 1) <= 1]
    x = u @ il.R.T
    xa = x + il.x_ref
    m = _mask(xa[:, 0], xa[:, 1])
    mu = (x * m[:, None]).sum(0) / m.sum()
    v = float(np.sum(m * np.sum((x - mu) ** 2, 1)) / m.sum())
    _VAR_CACHE[key] = v
    return v


def _centroid_offset(il, n=400):
    """Centroid (specimen offset from x_ref, m) of the transmitted disc x grating (exact numbers, known specimen)."""
    key = (round(il.radius, 15), tuple(np.round(il.x_ref, 15)))
    if key in _CO_CACHE:
        return _CO_CACHE[key]
    g = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(g, g)
    u = np.c_[X.ravel(), Y.ravel()]
    inside = np.sum(u ** 2, 1) <= 1
    x = u[inside] @ il.R.T
    xa = x + il.x_ref
    m = _mask(xa[:, 0], xa[:, 1])
    co = (x * m[:, None]).sum(0) / m.sum()
    _CO_CACHE[key] = co
    return co


# ------------------------------------------------------------------------------------------------ map shifting
def shift_maps(mp, A_new=None, c_new=None):
    """Re-anchor a features.SettingMaps object so that its first-order features become (A_new, c_new) while
    keeping the predicted distortion shape: P_j'(s) = c_j' + T (P_j(s) - P_j(0)), T = A_new A_pred^-1.
    Modifies mp in place and returns it."""
    from features import feature_vector, _EXPS
    A_old = mp.features["A"]
    c_old = mp.features["c"]
    T = np.eye(2) if A_new is None else np.asarray(A_new) @ np.linalg.inv(A_old)
    if c_new is None:
        c_new = c_old.copy()
    i0 = _EXPS.index((0, 0))
    for j in range(5):
        coef = mp.coef[j].copy()                      # (nterms, 2): u = F(s) @ coef
        const = coef[i0].copy()
        coef = coef @ T.T
        coef[i0] = c_new[j] + (coef[i0] - const @ T.T)
        mp.coef[j] = coef
    mp.features = dict(A=T @ A_old, c=np.asarray(c_new, float).copy())
    mp.vec = feature_vector(mp.features)
    return mp
