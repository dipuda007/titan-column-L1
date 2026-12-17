"""
Our own forward model of the Titan 300 column (challenge 2.4, level L1).

Built ONLY from emtwin (EDMORE vendor/emtwin) and the public nominal design
(EDMORE vendor/talos-twin/nexus/titan_3217_tem.yaml) plus the public numbers the column API returns from
`nominal()`. Nothing from the oracle module is imported or read.

Conventions (public, from the challenge README / API):
  * lens excitation e  ->  peak field = B_nominal(at e=1) * e * gain
  * deflector command (x, y) units -> field of g * R(rotation) (x, y), g in T per unit (nominal 0.1 mT)
  * camera: BM-Ceta 4096 x 4096 px of 14 um, centre on the column axis, rows run towards -y
  * calibration specimen: cross grating 463 nm, bars 35 %, Au [001] film, 25 % into the four {200} beams
"""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

import numpy as np

GRATING_PERIOD_M = 463e-9
GRATING_BAR_FRACTION = 0.35
CRYSTAL_D_M = 0.2039e-9
CRYSTAL_SCATTER_FRACTION = 0.25
CAMERA = "bm_ceta"
CAM_PX = 14e-6
CAM_N = 4096

LENSES_ALL = ["c1_lens", "c2_lens", "c3_lens", "mini_condenser", "objective_lens", "diffraction_lens",
              "intermediate_lens", "projector_lens_1", "projector_lens_2"]
DEFLECTORS_ALL = ["gun_deflector", "beam_deflector_upper", "beam_deflector_lower", "image_deflector_upper",
                  "image_deflector_lower"]
L1_LENSES = ["diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]
L1_DEFLECTORS = ["image_deflector_upper", "image_deflector_lower"]
# the 18 hidden parameters, in a fixed order
PARAM_KEYS = [(n, k) for n in L1_LENSES for k in ("z_mm", "half_width_mm", "gain")] + \
             [(n, k) for n in L1_DEFLECTORS for k in ("z_mm", "gain_mT_per_unit", "rotation_deg")]


def edmore_root() -> Path:
    here = Path(__file__).resolve()
    cands = [os.environ.get("EDMORE")] + [str(p / d) for p in here.parents for d in ("EDMORE", "edmore")]
    try:                                       # the organisers' own locator (mlm3.edmore), if importable
        from mlm3 import edmore as _ed
        cands.insert(1, str(_ed.root()))
    except Exception:                          # noqa: BLE001
        pass
    # EDMORE preinstalled elsewhere: find it through its importable packages or the Python path
    try:
        import importlib.util
        for mod, up in (("tem_twin3", 3), ("edmore_emtwin", 2), ("emtwin", 3)):
            spec = importlib.util.find_spec(mod)
            if spec is not None and spec.origin:
                cands.append(str(Path(spec.origin).resolve().parents[up]))
    except Exception:                          # noqa: BLE001
        pass
    for e in sys.path:
        pe = Path(e or ".")
        if pe.name in ("emtwin", "talos-twin", "sem-twin") and pe.parent.name == "vendor":
            cands.append(str(pe.parent.parent))
    cands += [str(Path(c) / d) for c in (Path.cwd(), Path.home(), Path("/opt"), Path("/workspace"), Path("/workspaces"))
              for d in ("EDMORE", "edmore")]
    for c in cands:
        try:
            if c and (Path(c) / "vendor" / "emtwin" / "edmore_emtwin.py").is_file():
                return Path(c).resolve()
        except OSError:
            pass
    raise ImportError("EDMORE not found: set the EDMORE environment variable")


def load_emtwin():
    root = edmore_root()
    p = str(root / "vendor" / "emtwin")
    if p not in sys.path:
        sys.path.insert(0, p)
    import edmore_emtwin
    return edmore_emtwin.load(), root


def prior_sigma(key, nom):
    return {"z_mm": 2.0, "half_width_mm": 0.15 * nom.get("half_width_mm", 1.0), "gain": 0.05,
            "gain_mT_per_unit": 0.10 * nom.get("gain_mT_per_unit", 0.1), "rotation_deg": 5.0}[key]


class ColumnModel:
    """The column with candidate values of the hidden parameters; traces rays with emtwin."""

    def __init__(self, nominal: dict, rtol: float = 1e-8):
        emtwin, root = load_emtwin()
        from emtwin.MicroscopeBuilder import build, load_tree
        from emtwin.RaySim import RaySim, Rays, wavelength
        self.Rays, self.wavelength = Rays, wavelength
        self.nominal = copy.deepcopy(nominal)
        yaml = root / "vendor" / "talos-twin" / "nexus" / "titan_3217_tem.yaml"
        self.scope = build(load_tree(str(yaml)))
        self.rs = RaySim(self.scope, rtol=rtol)
        # every lens excitation from the public nominal() (peak field at excitation 1)
        self.B_nominal = {n: float(nominal[n]["peak_field_T_at_1"]) for n in LENSES_ALL}
        self.z_spec = float(self.scope.sample.z)
        self.z_cam = float(self.scope.detector(CAMERA).z)
        self.E0 = float(self.scope.source.beam_energy)
        self.params = {k: self.nominal_value(k) for k in PARAM_KEYS}
        self.lens = {n: 1.0 for n in LENSES_ALL}
        self.defl = {n: (0.0, 0.0) for n in DEFLECTORS_ALL}
        self._dirty = True

    # ---------------------------------------------------------------- parameters and commands
    def nominal_value(self, k):
        n, key = k
        return {"gain": 1.0, "rotation_deg": 0.0}.get(key, self.nominal[n].get(key, 0.0))

    def prior(self, k):
        return prior_sigma(k[1], self.nominal[k[0]])

    def set_params(self, p):
        """p: dict {(element, key): value} or vector in PARAM_KEYS order."""
        if not isinstance(p, dict):
            p = dict(zip(PARAM_KEYS, np.asarray(p, float)))
        self.params.update(p)
        self._dirty = True

    def vector(self):
        return np.array([self.params[k] for k in PARAM_KEYS])

    def set_commands(self, lens=None, deflector=None):
        self.lens = {n: 1.0 for n in LENSES_ALL}
        self.defl = {n: (0.0, 0.0) for n in DEFLECTORS_ALL}
        for n, v in (lens or {}).items():
            self.lens[n] = float(v)
        for n, v in (deflector or {}).items():
            self.defl[n] = (float(v[0]), float(v[1]))
        self._dirty = True

    def _apply(self):
        if not self._dirty:
            return
        P = self.params
        for n in LENSES_ALL:
            e = self.scope.element(n)
            if n in L1_LENSES:
                e.z = P[(n, "z_mm")] * 1e-3
                e.center = np.array([e.center[0], e.center[1], e.z])
                e.params["half_width"] = P[(n, "half_width_mm")] * 1e-3
                g = P[(n, "gain")]
            else:
                g = 1.0
            e.params["peak_field"] = self.B_nominal[n] * self.lens[n] * g
        for n in DEFLECTORS_ALL:
            e = self.scope.element(n)
            if n in L1_DEFLECTORS:
                e.z = P[(n, "z_mm")] * 1e-3
                e.center = np.array([e.center[0], e.center[1], e.z])
                g = P[(n, "gain_mT_per_unit")] * 1e-3
                r = math.radians(P[(n, "rotation_deg")])
            else:
                g, r = 1e-4, 0.0
            x, y = self.defl[n]
            bx, by = g * (x * math.cos(r) - y * math.sin(r)), g * (x * math.sin(r) + y * math.cos(r))
            e.params["field_y"], e.params["field_x"] = bx, -by        # field_y deflects along x
        self.rs.refresh()
        self._dirty = False

    # ---------------------------------------------------------------- tracing
    def trace(self, z0, z1, states, dE=None):
        self._apply()
        states = np.ascontiguousarray(states, float)
        n = len(states)
        dE = np.zeros(n) if dE is None else np.asarray(dE, float)
        tr = self.rs.trace(self.Rays(z0, states, dE, np.ones(n), np.zeros((n, 2))), planes=[(z1, "out")],
                           apertures=False)
        out, alive = tr.at("out")
        out = np.array(out, float)
        out[~np.asarray(alive, bool)] = np.nan
        return out

    def theta_bragg(self, ht_offset_V=0.0):
        return self.wavelength(self.E0 + ht_offset_V) / CRYSTAL_D_M
