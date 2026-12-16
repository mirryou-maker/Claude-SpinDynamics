"""Shared model for the layered-stack (pMTJ pillar) user example.

Stack (bottom -> top), circular pillar of diameter D:
  free layer  1.2 nm  CoFeB-like, PMA (bulk Ku), Ms 1.1e6, A 1.5e-11
  spacer      1.0 nm  non-magnetic: Ms = 0, A = 0, K = 0 (per-cell material)
  reference   3.0 nm  Ms 1.0e6, A 1.5e-11, Ku 5e6 J/m^3 (mu0 H_K ~ 10 T: stays fixed)

Grids (same in-plane mesh nx = ny = D/dx):
  L : StructuredGrid.layered(..., [1.2, 1.0, 3.0] nm)          3 layers
  F : uniform dz = 0.2 nm (6 + 5 + 15)                         26 layers  (reference)
  C : uniform dz = 1.0 nm, thicknesses rounded to 1 / 1 / 3 nm  5 layers

CPU float64 module (build/windows-msvc/python). Nothing in src/include/python is changed.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "build", "windows-msvc", "python"))

import numpy as np          # noqa: E402
import micromag as mm       # noqa: E402

MU0 = 4e-7 * np.pi
NM = 1e-9

FREE = dict(Ms=1.1e6, A=1.5e-11, K=9.0e5, alpha=0.01)
REF = dict(Ms=1.0e6, A=1.5e-11, K=5.0e6, alpha=0.01)
D_PILLAR = 48 * NM
DX = 2 * NM

# per grid: list of (layer role, thickness of each z cell)
STACKS = {
    "L": [("free", [1.2]), ("spacer", [1.0]), ("ref", [3.0])],
    "F": [("free", [0.2] * 6), ("spacer", [0.2] * 5), ("ref", [0.2] * 15)],
    "C": [("free", [1.0]), ("spacer", [1.0]), ("ref", [1.0] * 3)],
}


class Model:
    def __init__(self, kind, dx=DX, diameter=D_PILLAR):
        self.kind = kind
        self.n = int(round(diameter / dx))
        roles, dzs = [], []
        for role, cells in STACKS[kind]:
            for t in cells:
                roles.append(role)
                dzs.append(t * NM)
        self.roles = np.array(roles)
        self.dz = np.array(dzs)
        n = self.n
        if np.allclose(self.dz, self.dz[0], rtol=1e-9, atol=0.0):   # atol=0: dz ~ 1e-9
            self.grid = mm.StructuredGrid(n, n, len(dzs), dx, dx, float(self.dz[0]))
        else:
            self.grid = mm.StructuredGrid.layered(n, n, dx, dx, [float(t) for t in dzs])
        self.nz = len(dzs)
        self.ncells = n * n * self.nz
        # disk mask (in-plane)
        c = (np.arange(n) + 0.5) * dx - diameter / 2
        X, Y = np.meshgrid(c, c)                          # [j, i]
        self.disk = (X ** 2 + Y ** 2) <= (diameter / 2) ** 2
        self.free_k = np.flatnonzero(self.roles == "free")
        self.ref_k = np.flatnonzero(self.roles == "ref")
        # material
        base = mm.Material()
        base.Ms, base.A_exchange, base.K_uniaxial, base.alpha = FREE["Ms"], FREE["A"], FREE["K"], 0.5
        base.easy_axis = mm.Vec3(0, 0, 1)
        self.mat = base
        self.matf = self._matfield(include_free=True)
        self.matf_nofree = self._matfield(include_free=False)
        # fields
        self.demag = mm.DemagField(self.grid)
        self.demag.set_material_field(self.matf)
        self.exch = mm.ExchangeField()
        self.exch.set_material_field(self.matf)
        self.ani = mm.UniaxialAnisotropyField()
        self.ani.set_material_field(self.matf)
        self.zee = mm.ZeemanField(mm.Vec3(0, 0, 0))
        self.heff = mm.EffectiveFieldSum()
        for f in (self.demag, self.exch, self.ani, self.zee):
            self.heff.add(f)
        self.demag_nofree = mm.DemagField(self.grid)
        self.demag_nofree.set_material_field(self.matf_nofree)

    def _matfield(self, include_free):
        mf = mm.MaterialField3D(self.grid, self.mat)
        n = self.n
        Ms, A, K, al = mf.Ms_field, mf.A_field, mf.K_field, mf.alpha_field
        for k in range(self.nz):
            role = self.roles[k]
            if role == "free":
                p = FREE if include_free else None
            elif role == "ref":
                p = REF
            else:
                p = None
            for j in range(n):
                for i in range(n):
                    idx = i + n * (j + n * k)
                    if p is None or not self.disk[j, i]:
                        Ms[idx] = 0.0; A[idx] = 0.0; K[idx] = 0.0
                    else:
                        Ms[idx] = p["Ms"]; A[idx] = p["A"]; K[idx] = p["K"]
                    al[idx] = 0.5
        return mf

    # ---- state helpers ---------------------------------------------------
    def m_init(self, free_up=True, ref_up=True, tilt=0.0):
        a = np.zeros((self.nz, self.n, self.n, 3))
        for k in range(self.nz):
            s = 1.0
            if self.roles[k] == "free":
                s = 1.0 if free_up else -1.0
            elif self.roles[k] == "ref":
                s = 1.0 if ref_up else -1.0
            a[k, ..., 0] = np.sin(tilt)
            a[k, ..., 2] = s * np.cos(tilt)
        m = mm.VectorField3D(self.grid)
        mm.from_numpy(m, a)
        return m

    def layer_avg(self, arr, ks):
        """Volume-weighted average of a (nz, n, n, 3) array over layers ks, disk cells."""
        w = self.dz[ks][:, None, None] * self.disk[None]
        return np.einsum("kji,kjic->c", w, arr[ks]) / w.sum()

    def layer_map(self, arr, ks):
        """Thickness-weighted z-average over layers ks -> (n, n, 3) in-plane map."""
        w = self.dz[ks]
        return np.einsum("k,kjic->jic", w, arr[ks]) / w.sum()

    def m_free(self, m):
        return self.layer_avg(mm.to_numpy(m), self.free_k)

    def m_ref(self, m):
        return self.layer_avg(mm.to_numpy(m), self.ref_k)

    def stray_from_ref(self, m):
        """H [A/m] in all cells from the reference layer only (free layer Ms set to 0)."""
        H = mm.VectorField3D(self.grid)
        H.set_uniform(mm.Vec3(0, 0, 0))
        self.demag_nofree.accumulate(m, self.mat, H)
        return mm.to_numpy(H)

    def set_field(self, H, tilt_deg):
        t = np.radians(tilt_deg)
        self.zee.H_ext = mm.Vec3(H * np.sin(t), 0.0, H * np.cos(t))

    def relax(self, m, stop_max_dm=1e-6, max_steps=200000):
        opts = mm.MinimizeBBOptions(stop_max_dm=stop_max_dm, max_steps=max_steps)
        r = mm.minimize_bb(m, self.mat, self.heff, opts, self.matf)
        return r
