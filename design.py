"""
Experiment design for L1: the organisers' default design (37 settings) and our improved design, with a
realistic noise model of OUR features (from the image-fit studies: A ~2e-4 relative per element, c0 ~0.02 px,
diffracted-copy offsets d ~0.1-0.3 px, all per image at a binning that makes the illuminated disc ~64 px wide).

    settings = get_design()                  # list of {"lens": {...}, "deflector": {...}, "n_img": k}
    I = feature_info(model, il, st)          # 14x14 information of one setting (n_img images averaged)
"""
from __future__ import annotations

import math

import numpy as np

import features as F
from fm import L1_LENSES

# per-image 1-sigma of the features (relative for A, pixels for positions)
SIG_A_REL = 2e-4
SIG_C0_PX = 0.015
SIG_D_PX_FOCUS = 0.5         # copies on top of the main image (|d| < 2 px): weakly determined
SIG_D_PX_SEP = 0.05          # copies separated from the main image
SIG_A_REL_TINY = 0.05        # disc of only a few pixels: A barely measurable


BEAM_DEFL = ("beam_deflector_upper", "beam_deflector_lower")


class TiltIllumination(F.Illumination):
    """features.Illumination with the (exactly nominal) upstream beam deflectors set: tilted illumination."""

    def __init__(self, model, upstream_lens=None, upstream_deflector=None):
        self._ud = dict(upstream_deflector or {})
        orig = model.set_commands

        def patched(lens=None, deflector=None):
            d = dict(self._ud)
            d.update(deflector or {})
            orig(lens, d)
        model.set_commands = patched
        try:
            super().__init__(model, upstream_lens)
        finally:
            model.set_commands = orig
        self.upstream_deflector = self._ud


class IllumBank:
    """Illumination per upstream (beam-deflector) configuration of a setting; plain features.Illumination
    when no beam deflector is used. bank.for_setting(st) -> Illumination."""

    def __init__(self, model, base=None):
        self.model = model
        self.base = base or F.Illumination(model)
        self.cache = {}

    def for_setting(self, st):
        ud = {k: tuple(v) for k, v in st.get("deflector", {}).items() if k in BEAM_DEFL and np.any(np.asarray(v) != 0)}
        if not ud:
            return self.base
        key = tuple(sorted(ud.items()))
        if key not in self.cache:
            x = self.model.vector()
            self.cache[key] = TiltIllumination(self.model, None, ud)
            self.model.set_params(x)
        return self.cache[key]

    def tilt_units(self):
        """Beam-deflector units (upper, lower) per mrad of pure tilt along x and along y (no shift)."""
        m = self.model
        il0 = self.base
        out = {}
        for ax in (0, 1):
            cols = []
            for d in BEAM_DEFL:
                v = [0.0, 0.0]; v[ax] = 1.0
                il = TiltIllumination(m, None, {d: tuple(v)})
                cols.append(np.r_[il.x_ref - il0.x_ref, il.theta_ref - il0.theta_ref])
            Mx = np.c_[cols[0][[ax, 2 + ax]], cols[1][[ax, 2 + ax]]]
            out[ax] = np.linalg.solve(Mx, [0.0, 1e-3])
        return out


def tilt_setting(units, ax, mrad):
    """Deflector commands for a pure illumination tilt of `mrad` along axis ax (0 = x, 1 = y)."""
    u = units[ax] * mrad
    vu, vl = [0.0, 0.0], [0.0, 0.0]
    vu[ax], vl[ax] = float(u[0]), float(u[1])
    return {"beam_deflector_upper": tuple(vu), "beam_deflector_lower": tuple(vl)}


def binning_for(A, radius):
    diam1 = 2 * radius * math.sqrt(abs(np.linalg.det(A))) / 14e-6
    b = 1
    while b < 8 and diam1 / (2 * b) >= 64:
        b *= 2
    return b


def feature_info(model, il, st, n_img=None, f=None):
    """Diagonal 14x14 information of the features of setting st (prediction f, or computed)."""
    if hasattr(il, "for_setting"):
        il = il.for_setting(st)
    if f is None:
        f = F.predict_vec(model, il, st)
    A = f[:4].reshape(2, 2)
    M = math.sqrt(abs(np.linalg.det(A)))
    b = binning_for(A, il.radius)
    px = 14e-6 * b
    diam_px = 2 * il.radius * M / px
    n = st.get("n_img", 1) if n_img is None else n_img
    sA = (SIG_A_REL if diam_px > 16 else SIG_A_REL_TINY) * M
    sd = []
    for j in range(4):
        dj = f[6 + 2 * j:8 + 2 * j]
        sep = np.hypot(*dj) / px
        sd += [(SIG_D_PX_SEP if sep > 2 * diam_px / 2 + 2 else SIG_D_PX_FOCUS) * px] * 2
    sig = np.array([sA] * 4 + [SIG_C0_PX * px] * 2 + sd)
    return np.diag(n / sig ** 2), b


def default_design():
    """The organisers' identifiability.default_design('L1', rich=True), re-created (37 settings)."""
    steps = (-0.1, -0.03, 0.03, 0.1)
    out = [dict(lens={}, deflector={})]
    for n in L1_LENSES:
        for s in steps:
            out.append(dict(lens={n: 1 + s}, deflector={}))
    for d in ("image_deflector_upper", "image_deflector_lower"):
        for xy in ((0.3, 0.0), (0.0, 0.3)):
            out.append(dict(lens={}, deflector={d: xy}))
            for n in ("diffraction_lens", "intermediate_lens"):
                for s in (-0.1, 0.1):
                    out.append(dict(lens={n: 1 + s}, deflector={d: xy}))
    return out


def tilt_design(units, n_img=4, mrad=20.0, lens_steps=(-0.2, -0.1, 0.1, 0.2), defl_units=1.0,
                defl_lens_steps=(-0.1, 0.1)):
    """Lens steps x illumination tilts (+-x, +-y): c0 = P(x_ref, theta) measures B (defocus) per setting to
    ~0.015 px, the main z information; plus image-deflector settings with every downstream lens stepped."""
    out = []
    bases = [{}] + [{n: 1 + s} for n in L1_LENSES for s in lens_steps]
    for lens in bases:
        out.append(dict(lens=dict(lens), deflector={}))
        for ax in (0, 1):
            for sg in (1, -1):
                out.append(dict(lens=dict(lens), deflector=tilt_setting(units, ax, sg * mrad)))
    for d in ("image_deflector_upper", "image_deflector_lower"):
        for xy in ((defl_units, 0.0), (0.0, defl_units)):
            out.append(dict(lens={}, deflector={d: xy}))
            for n in L1_LENSES:
                for s in defl_lens_steps:
                    out.append(dict(lens={n: 1 + s}, deflector={d: xy}))
    for st in out:
        st["n_img"] = n_img
    return out


def get_design(n_img=4, units=None, tilt_mrad=20.0, tilt_bases=None):
    """RECOMMENDED design: nontilt_design + illumination tilts (+-x, +-y) on nominal and on every hidden lens
    at +-0.2 (c0 = B tilt measures the defocus B). units: from IllumBank.tilt_units(); without units the
    nontilt design is returned. 109 settings x n_img images (4 -> 436 images, ~31 min at 4 s/image)."""
    out = nontilt_design(n_img)
    if units is None:
        return out
    bases = tilt_bases if tilt_bases is not None else [{}] + [{n: 1 + s} for n in L1_LENSES for s in (-0.2, 0.2)]
    for lens in bases:
        for ax in (0, 1):
            for sg in (1, -1):
                out.append(dict(lens=dict(lens), deflector=tilt_setting(units, ax, sg * tilt_mrad), n_img=n_img))
    return out


def nontilt_design(n_img=4):
    """Improved design without beam tilt: wide lens steps, lens pairs, image deflectors x every lens step."""
    out = [dict(lens={}, deflector={})]
    # every hidden lens stepped over a wider range (both imaging and towards diffraction-like conditions)
    for n in L1_LENSES:
        for s in (-0.3, -0.2, -0.1, -0.03, 0.03, 0.1, 0.2):
            out.append(dict(lens={n: 1 + s}, deflector={}))
    # pairs of lenses changed together (decorrelate position / width / gain)
    for a, b in (("diffraction_lens", "intermediate_lens"), ("intermediate_lens", "projector_lens_1"),
                 ("projector_lens_1", "projector_lens_2")):
        for s in (-0.1, 0.1):
            out.append(dict(lens={a: 1 + s, b: 1 - s}, deflector={}))
    # deflectors: larger excitation, alone and with every downstream lens changed
    for d in ("image_deflector_upper", "image_deflector_lower"):
        for xy in ((1.0, 0.0), (0.0, 1.0)):
            out.append(dict(lens={}, deflector={d: xy}))
            for n in L1_LENSES:
                for s in (-0.1, 0.1):
                    out.append(dict(lens={n: 1 + s}, deflector={d: xy}))
        # the two deflectors together (lever arm between them)
    out.append(dict(lens={}, deflector={"image_deflector_upper": (1.0, 0.0), "image_deflector_lower": (-1.0, 0.0)}))
    out.append(dict(lens={}, deflector={"image_deflector_upper": (0.0, 1.0), "image_deflector_lower": (0.0, -1.0)}))
    for st in out:
        st["n_img"] = n_img
    return out


def design_cost(settings, model=None, il=None):
    """(images, budget in full acquisitions, estimated oracle seconds)."""
    imgs = sum(st.get("n_img", 1) for st in settings)
    budget = 0.0
    for st in settings:
        b = 2
        if model is not None:
            _, b = feature_info(model, il, st)
        budget += st.get("n_img", 1) / math.sqrt(b)
    return imgs, budget, imgs * 2.0 + len(settings) * 1.0
