"""
Fast batched PARAXIAL model of the imaging column (specimen -> camera) for many parameter sets at once.

Same field as emtwin (Glaser bell with the smooth tail cutoff of RaySim._axial_B), paraxial ray equation in
the Larmor frame, fixed-step RK4 on a shared z grid, vectorised over (parameter sets x settings).
Used only for the coarse global initialisation of the 18-parameter fit (accuracy ~1e-4 relative is plenty).

    fp = FastPar(model, il)
    Am, Bm = fp.maps(X, settings)        # X (N, 18) parameter vectors; -> (N, S, 2, 2) each, lab frame
    feats  = fp.features(X, settings)    # (N, S, 14) like features.predict_paraxial_vec (no deflectors)
"""
from __future__ import annotations

import math

import numpy as np

import fm
from features import KICK_DIRS
from numba import njit, prange


@njit(cache=True, fastmath=True)
def _bz(zz, z, a, B0, K):
    B = 0.0
    for j in range(z.shape[0]):
        s = zz - z[j]
        if abs(s) < K[j] * a[j]:
            gK = 1.0 / (1.0 + K[j] * K[j])
            B += B0[j] / (1 - gK) * (a[j] * a[j] / (a[j] * a[j] + s * s) - gK)
    return B


@njit(cache=True, parallel=True, fastmath=True)
def _integrate(z, a, B0, K, grid, c):
    M = z.shape[0]
    out = np.empty((M, 6))
    k2 = c * c
    for m in prange(M):
        zm, am, bm = z[m], a[m], B0[m]
        g, gp, h, hp, th = 1.0, 0.0, 0.0, 1.0, 0.0
        Bc = _bz(grid[0], zm, am, bm, K)
        B_start = Bc
        for i in range(grid.shape[0] - 1):
            dz = grid[i + 1] - grid[i]
            Bh = _bz(grid[i] + dz / 2, zm, am, bm, K)
            Bn = _bz(grid[i + 1], zm, am, bm, K)
            w1 = k2 * Bc * Bc
            wh = k2 * Bh * Bh
            wn = k2 * Bn * Bn
            # RK4 for (g, g') and (h, h')
            a1, b1 = gp, -w1 * g
            a2, b2 = gp + dz / 2 * b1, -wh * (g + dz / 2 * a1)
            a3, b3 = gp + dz / 2 * b2, -wh * (g + dz / 2 * a2)
            a4, b4 = gp + dz * b3, -wn * (g + dz * a3)
            g += dz / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            gp += dz / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            a1, b1 = hp, -w1 * h
            a2, b2 = hp + dz / 2 * b1, -wh * (h + dz / 2 * a1)
            a3, b3 = hp + dz / 2 * b2, -wh * (h + dz / 2 * a2)
            a4, b4 = hp + dz * b3, -wn * (h + dz * a3)
            h += dz / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            hp += dz / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            th += dz / 6 * c * (Bc + 4 * Bh + Bn)
            Bc = Bn
        out[m, 0] = g
        out[m, 1] = gp
        out[m, 2] = h
        out[m, 3] = hp
        out[m, 4] = th
        out[m, 5] = B_start
    return out

Q_E = 1.602176634e-19
M_E = 9.1093837015e-31
C_L = 299792458.0
EPS = Q_E / (2 * M_E * C_L ** 2)
ETA = math.sqrt(Q_E / (2 * M_E))


@njit(cache=True, fastmath=True)
def _bfield(x, y, zz, z, a, B0, K):
    Bx = 0.0
    By = 0.0
    Bz = 0.0
    r2 = x * x + y * y
    for j in range(z.shape[0]):
        s = zz - z[j]
        aj = a[j]
        if abs(s) >= K[j] * aj:
            continue
        a2 = aj * aj
        D = a2 + s * s
        gK = 1.0 / (1.0 + K[j] * K[j])
        Bn = B0[j] / (1.0 - gK)
        B1 = -2.0 * a2 * s / (D * D)
        B2 = a2 * (6.0 * s * s - 2.0 * a2) / (D * D * D)
        B3 = 24.0 * a2 * s * (a2 - s * s) / (D * D * D * D)
        Bz += Bn * (a2 / D - gK - 0.25 * r2 * B2)
        Br = Bn * (-0.5 * B1 + r2 * B3 / 16.0)
        Bx += x * Br
        By += y * Br
    return Bx, By, Bz


@njit(cache=True, fastmath=True)
def _acc(zz, x, y, xp, yp, z, a, B0, K, cm0):
    Bx, By, Bz = _bfield(x, y, zz, z, a, B0, K)
    rho = math.sqrt(1.0 + xp * xp + yp * yp)
    cm = cm0 * rho
    return (cm * ((1.0 + xp * xp) * By - yp * Bz - xp * yp * Bx),
            cm * (-(1.0 + yp * yp) * Bx + xp * Bz + xp * yp * By))


@njit(cache=True, parallel=True, fastmath=True)
def _trace_full(z, a, B0, K, grid, S0, cm0):
    """Full (non-paraxial) magnetic ray tracing, fixed-step RK4 on grid. z, a, B0: (M, nl); S0: (R, 4) start
    states (same for every m). Returns (M, R, 4) end states."""
    M = z.shape[0]
    R = S0.shape[0]
    out = np.empty((M, R, 4))
    for idx in prange(M * R):
        m = idx // R
        r = idx % R
        zm, am, bm = z[m], a[m], B0[m]
        x, y, xp, yp = S0[r, 0], S0[r, 1], S0[r, 2], S0[r, 3]
        for i in range(grid.shape[0] - 1):
            h = grid[i + 1] - grid[i]
            z0 = grid[i]
            ax1, ay1 = _acc(z0, x, y, xp, yp, zm, am, bm, K, cm0)
            x2, y2, xp2, yp2 = x + h / 2 * xp, y + h / 2 * yp, xp + h / 2 * ax1, yp + h / 2 * ay1
            ax2, ay2 = _acc(z0 + h / 2, x2, y2, xp2, yp2, zm, am, bm, K, cm0)
            x3, y3, xp3, yp3 = x + h / 2 * xp2, y + h / 2 * yp2, xp + h / 2 * ax2, yp + h / 2 * ay2
            ax3, ay3 = _acc(z0 + h / 2, x3, y3, xp3, yp3, zm, am, bm, K, cm0)
            x4, y4, xp4, yp4 = x + h * xp3, y + h * yp3, xp + h * ax3, yp + h * ay3
            ax4, ay4 = _acc(z0 + h, x4, y4, xp4, yp4, zm, am, bm, K, cm0)
            x += h / 6 * (xp + 2 * xp2 + 2 * xp3 + xp4)
            y += h / 6 * (yp + 2 * yp2 + 2 * yp3 + yp4)
            xp += h / 6 * (ax1 + 2 * ax2 + 2 * ax3 + ax4)
            yp += h / 6 * (ay1 + 2 * ay2 + 2 * ay3 + ay4)
        out[m, r, 0] = x
        out[m, r, 1] = y
        out[m, r, 2] = xp
        out[m, r, 3] = yp
    return out


class FastPar:
    def __init__(self, model: fm.ColumnModel, il, dz_fine=None, dz_coarse=2e-3, sign=1.0, full_frac=6.0,
                 full_coarse=4e-3):
        self.model, self.il = model, il
        x0 = model.vector()
        model.set_commands({}, {})
        model._apply()
        self.names = [e.name for e in model.scope.elements if e.model == "glaser"]
        R = model.rs.rounds.copy()
        model.set_params(x0)
        self.z_spec, self.z_cam = model.z_spec, model.z_cam
        U = float(model.rs.axial_potential(self.z_spec + 1e-4)[0])
        self.U = U
        self.phat = U * (1 + EPS * U)
        # only lenses whose field reaches the specimen -> camera range
        keep = [i for i, r in enumerate(R) if r[0] + r[5] * r[1] > self.z_spec and r[0] - r[5] * r[1] < self.z_cam]
        self.lenses = [self.names[i] for i in keep]
        self.R = R[keep]
        self.hidden = {n: i for i, n in enumerate(self.lenses) if n in fm.L1_LENSES}
        self.B_nom = np.array([model.B_nominal[n] for n in self.lenses])
        self.sign = sign
        # shared z grid: fine near every lens (allow +-8 mm position changes), coarse in between
        pts = [self.z_spec, self.z_cam]
        segs = []
        for r in self.R:
            z, a = r[0], r[1]
            hw = 8 * a + 8e-3 if self.lenses[list(self.R[:, 0]).index(z)] in fm.L1_LENSES else 8 * a
            segs.append((max(self.z_spec, z - hw), min(self.z_cam, z + hw), (dz_fine or a / 12)))
        self.grid = self._make_grid(segs, dz_coarse, 1.0)
        self.grid_full = self._make_grid(segs, full_coarse, 12.0 / full_frac)

    def _make_grid(self, segs, dz_coarse, scale):
        grid = [self.z_spec]
        z = self.z_spec
        while z < self.z_cam - 1e-12:
            h = dz_coarse
            for lo, hi, hf in segs:
                if lo - dz_coarse <= z <= hi:
                    h = min(h, hf * scale)
            z = min(z + h, self.z_cam)
            grid.append(z)
        return np.array(grid)

    # ------------------------------------------------------------------ fields
    def _lens_arrays(self, X, settings):
        """(N*S, nl) arrays z, a, B0 for parameter sets X (N, 18) and settings (S)."""
        X = np.atleast_2d(X)
        N, S, nl = len(X), len(settings), len(self.lenses)
        z = np.tile(self.R[:, 0], (N, S, 1)).astype(float)
        a = np.tile(self.R[:, 1], (N, S, 1)).astype(float)
        B = np.tile(self.B_nom, (N, S, 1)).astype(float)
        for s, st in enumerate(settings):
            for n, v in st.get("lens", {}).items():
                if n in self.lenses:
                    B[:, s, self.lenses.index(n)] *= v
        pk = {k: i for i, k in enumerate(fm.PARAM_KEYS)}
        for n, j in self.hidden.items():
            z[:, :, j] = X[:, None, pk[(n, "z_mm")]] * 1e-3
            a[:, :, j] = X[:, None, pk[(n, "half_width_mm")]] * 1e-3
            B[:, :, j] *= X[:, None, pk[(n, "gain")]]
        K = self.R[:, 5]
        return z.reshape(N * S, nl), a.reshape(N * S, nl), B.reshape(N * S, nl), K

    def _Bz(self, zz, z, a, B0, K):
        s = zz - z
        gK = 1.0 / (1.0 + K * K)
        f = B0 / (1 - gK) * (a * a / (a * a + s * s) - gK)
        f = np.where(np.abs(s) < K * a, f, 0.0)
        return f.sum(1)

    def maps(self, X, settings):
        """Lab-frame paraxial 4x4 maps split into Am (dx_cam/dx_spec) and Bm (dx_cam/dslope_spec)."""
        z, a, B0, K = self._lens_arrays(X, settings)
        M = len(z)
        c = self.sign * ETA / (2 * math.sqrt(self.phat))     # Larmor rate per tesla
        o = _integrate(np.ascontiguousarray(z), np.ascontiguousarray(a), np.ascontiguousarray(B0),
                       np.ascontiguousarray(K, dtype=np.float64), self.grid, c)
        g, hh, th, B_start = o[:, 0], o[:, 2], o[:, 4], o[:, 5]
        # Larmor frame (rotating with theta, theta(z_spec) = 0) -> lab frame.
        # lab slope = Rot(theta) (X' + theta' J X), J = [[0,-1],[1,0]];  at the start X = x, X' = t - th0' J x
        cs, sn = np.cos(th), np.sin(th)
        Rot = np.stack([np.stack([cs, -sn], -1), np.stack([sn, cs], -1)], -2)       # (M, 2, 2)
        J = np.array([[0.0, -1.0], [1.0, 0.0]])
        I2 = np.eye(2)
        w0 = c * B_start
        # X_end = g X0 + h X0' ;  X0 = x, X0' = t - w0 J x  ->  X_end = (g I - h w0 J) x + h t
        Am = Rot @ (g[:, None, None] * I2 - (hh * w0)[:, None, None] * J)
        Bm = Rot * hh[:, None, None]
        N = len(np.atleast_2d(X))
        return Am.reshape(N, len(settings), 2, 2), Bm.reshape(N, len(settings), 2, 2)

    def features(self, X, settings, th_b=None):
        Am, Bm = self.maps(X, settings)
        il = self.il
        th = th_b if th_b is not None else self.model.theta_bragg()
        A = Am + Bm @ il.K
        c0 = Am @ il.x_ref + Bm @ il.theta_ref
        d = np.einsum("nsij,kj->nski", Bm, th * KICK_DIRS)
        N, S = A.shape[:2]
        return np.concatenate([A.reshape(N, S, 4), c0, d.reshape(N, S, 8)], -1)

    def trace_full(self, X, settings, states, sign=1.0):
        """End states (N, S, R, 4) at the camera of start states (R, 4) at the specimen (full equation)."""
        z, a, B0, K = self._lens_arrays(X, settings)
        cm0 = sign * ETA / math.sqrt(self.phat)
        o = _trace_full(np.ascontiguousarray(z), np.ascontiguousarray(a), np.ascontiguousarray(B0),
                        np.ascontiguousarray(K, dtype=np.float64), self.grid_full, np.ascontiguousarray(states, float), cm0)
        N = len(np.atleast_2d(X))
        return o.reshape(N, len(settings), len(states), 4)


class FastSecant:
    """Disc-averaged ("secant") predictions of lens-only settings, comparable with the coarse image measurements
    (solve_draft.predict_coarse): conformal A_sec (complex: magnification e^{i rotation}) and the image second
    moment. Uses the paraxial tangent plus two full rays (0.5 and 1.0 disc radius) per setting:
    u(x) - c0 = f(|x|) x (complex, rotational symmetry), f(rho) = a + D rho^2 + E rho^4."""

    def __init__(self, fp: FastPar, disc_pts, disc_w):
        self.fp = fp
        il = fp.il
        self.rad = il.radius
        x = np.asarray(disc_pts, float)
        w = np.asarray(disc_w, float)
        keep = w > 0
        self.x, self.w = x[keep], w[keep]
        self.xc = self.x[:, 0] + 1j * self.x[:, 1]
        self.rho2 = np.abs(self.xc) ** 2 / self.rad ** 2
        Fm = np.c_[np.ones(len(self.x)), self.x]
        sw = np.sqrt(self.w)[:, None]
        self.P = np.linalg.pinv(Fm * sw) * sw.T          # (3, n): coef = P @ u
        self.S0 = il.states(np.array([[0.0, 0.0], [0.5 * self.rad, 0.0], [self.rad, 0.0]]))

    def predict(self, X, settings):
        fp = self.fp
        Fp = fp.features(X, settings)
        N, S = Fp.shape[:2]
        A = Fp[..., :4].reshape(N, S, 2, 2)
        a = 0.5 * ((A[..., 0, 0] + A[..., 1, 1]) + 1j * (A[..., 1, 0] - A[..., 0, 1]))
        E = fp.trace_full(X, settings, self.S0)                     # (N, S, 3, 4)
        u = E[..., 0] + 1j * E[..., 1]
        f1 = (u[..., 1] - u[..., 0]) / (0.5 * self.rad)
        f2 = (u[..., 2] - u[..., 0]) / self.rad
        # a + D/4 + E/16 = f1 ; a + D + E = f2
        r1, r2 = f1 - a, f2 - a
        Ec = (r2 - 4 * r1) / (1 - 0.25)                              # D = 4 r1 - E/4  ->  4 r1 + 3E/4 = r2
        Dc = 4 * r1 - Ec / 4
        fk = a[..., None] + Dc[..., None] * self.rho2 + Ec[..., None] * self.rho2 ** 2
        uk = fk * self.xc                                            # (N, S, n)
        U = np.stack([uk.real, uk.imag], -1)
        coef = np.einsum("kn,...nj->...kj", self.P, U)              # (N, S, 3, 2)
        As = coef[..., 1:, :].swapaxes(-1, -2)                       # (N, S, 2, 2)
        a_sec = 0.5 * ((As[..., 0, 0] + As[..., 1, 1]) + 1j * (As[..., 1, 0] - As[..., 0, 1]))
        ww = self.w / self.w.sum()
        mu = (uk * ww).sum(-1)
        var = (np.abs(uk - mu[..., None]) ** 2 * ww).sum(-1)
        return dict(a=a, a_sec=a_sec, var=var, D=Dc, E=Ec)
