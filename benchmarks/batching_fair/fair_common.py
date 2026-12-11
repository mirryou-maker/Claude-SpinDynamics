"""Shared physics + helpers for the fair batching benchmark (2026-12-01).

Physical problem = the NB31 MTJ free layer (CoFeB-like PMA square), the
spatially-resolved case the manuscript uses for batched switching statistics:
  5 x 5 x 1.5 nm cells, Ms = 1.0 MA/m, A = 15 pJ/m, Ku = 1.0 MJ/m^3 (+z),
  alpha = 0.02, Slonczewski STT P = 0.5, Lambda = 1, p = +z, d_free = 1.5 nm,
  T = 300 K, dt = 1e-13 s, demag ON (open BC), H_ext = 0.
An n x n grid is an (5n nm)^2 magnet; n = 16 is the NB31 80 nm free layer.

NOTE: the older benchmarks/batching/bench_batching.py used 2 x 2 x 1 nm cells
with dt = 1e-13 s; that combination is numerically unstable (|<m>| -> 0 even
at T = 0 within a few hundred steps), so it is NOT reused here.
"""
import os
import struct
import sys

import numpy as np

MS, A_EX, KU, ALPHA = 1.0e6, 1.5e-11, 1.0e6, 0.02
P_POL, LAMBDA = 0.5, 1.0
DX = DY = 5e-9
DZ = 1.5e-9
D_FREE = DZ
DT = 1e-13
T_K = 300.0

CSD_PY = os.environ.get("CSD_PY", "/home/cyyou/work/bfair/csd/build/linux-gcc-cuda/python")
MUMAX3 = os.environ.get("MUMAX3", "/home/cyyou/go/bin/mumax3")


def import_mm():
    if CSD_PY not in sys.path:
        sys.path.insert(0, CSD_PY)
    import micromag as mm
    return mm


def make_batched(mm, R, n, J, T=T_K, seed=1, demag=True):
    """R-replica BatchedLLGGPU of an n x n x 1 free layer, m = +z."""
    g = mm.StructuredGrid(n, n, 1, DX, DY, DZ)
    c = mm.BatchedLLGConfig()
    c.Ms, c.alpha, c.A, c.K1 = MS, ALPHA, A_EX, KU
    c.easy = mm.Vec3(0, 0, 1)
    c.p = mm.Vec3(0, 0, 1)
    c.H_ext = mm.Vec3(0, 0, 0)
    c.d_free, c.P, c.Lambda, c.beta = D_FREE, P_POL, LAMBDA, 0.0
    b = mm.BatchedLLGGPU(R, g, c, DT, seed=seed)
    Js = list(J) if hasattr(J, "__len__") else [float(J)] * R
    b.set_J(Js)
    b.set_T([T] * R)
    if demag:
        b.enable_demag()
    b.set_uniform(0.0, 0.0, 1.0)
    return b


def make_macrospin(mm, R, J, T=T_K, seed=1, n_equiv=16):
    """Whole-layer coherent macrospin of the n_equiv x n_equiv layer (NB31)."""
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.K1 = MS, ALPHA, KU
    c.V = (n_equiv * DX) * (n_equiv * DY) * DZ
    c.easy = mm.Vec3(0, 0, 1)
    c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P, c.Lambda = D_FREE, P_POL, LAMBDA
    b = mm.BatchedMacrospinGPU(R, c, DT, seed=seed)
    b.set_J([float(J)] * R)
    b.set_T([T] * R)
    b.set_state([0.0, 0.0, 1.0] * R)
    return b


# --------------------------------------------------------------------------- #
#  mumax3 scripts                                                              #
# --------------------------------------------------------------------------- #

def mx3_script(n, J, seed, steps_warm, steps, tiles=1, gap=0, save_final=False,
               timed=True):
    """mumax3 script: `tiles` x `tiles` copies of an n x n magnet, separated by
    `gap` empty cells (gap = 0 and tiles = 1 -> single isolated magnet).
    Same physics as make_batched; Heun (SetSolver(2)) fixed dt = DT.
    J sign: mumax3 J is current density; the sign that makes P_sw rise with
    J > 0 is fixed by calibration (see JSIGN_MX3)."""
    pitch = n + gap
    N = tiles * pitch          # grid side (trailing gap keeps symmetry)
    lines = [
        f"SetGridsize({N}, {N}, 1)",
        f"SetCellsize({DX}, {DY}, {DZ})",
    ]
    if tiles == 1 and gap == 0:
        lines.append("SetGeom(Universe())")
    else:
        x0 = -N * DX / 2 + (gap // 2 + n / 2) * DX   # whole-cell offset, as in tile_mz
        if os.environ.get("TILE_GEOM") == "repeat":   # same cells, O(1) shape (many tiles)
            lines.append(f"SetGeom(Rect({n*DX}, {n*DY}).Repeat({pitch*DX}, {pitch*DY}, 0)"
                         f".Transl({x0}, {x0}, 0))")
        else:
            lines.append(f"shape := Rect({n*DX}, {n*DY})")
            # magnet centred in each pitch-cell; grid centre at origin
            lines.append(f"geo := Universe().Sub(Universe())")
            lines.append(f"for i := 0; i < {tiles}; i++ {{")
            lines.append(f"  for j := 0; j < {tiles}; j++ {{")
            lines.append(f"    geo = geo.Add(shape.Transl({x0} + i*{pitch*DX}, {x0} + j*{pitch*DY}, 0))")
            lines.append("  }")
            lines.append("}")
            lines.append("SetGeom(geo)")
    lines += [
        f"Msat = {MS}", f"Aex = {A_EX}", f"Ku1 = {KU}", "AnisU = vector(0, 0, 1)",
        f"alpha = {ALPHA}",
        f"Pol = {P_POL}", f"Lambda = {LAMBDA}", "EpsilonPrime = 0",
        "FixedLayer = vector(0, 0, 1)", f"FreeLayerThickness = {D_FREE}",
        f"J = vector(0, 0, {JSIGN_MX3 * J})",
        "m = Uniform(0, 0, 1)",
        f"Temp = {T_K}", f"ThermSeed({seed})",
        "SetSolver(2)", f"FixDt = {DT}",
        f"Steps({steps_warm})",
    ]
    if timed:
        lines += ["t0 := Now()", f"Steps({steps})", 'print("STEADY_S", Since(t0).Seconds())']
    else:
        lines += [f"Steps({steps})"]
    lines.append('print("MZ", m.comp(2).average())')
    if save_final:
        lines.append('SaveAs(m, "mfinal")')
    return "\n".join(lines) + "\n"


JSIGN_MX3 = float(os.environ.get("JSIGN_MX3", "-1"))


def read_ovf2_binary4(path):
    """Return (nx, ny, nz, data[nz,ny,nx,3]) for a mumax3 OVF2 binary-4 file."""
    raw = open(path, "rb").read()
    hdr_end = raw.index(b"# Begin: Data Binary 4\n") + len(b"# Begin: Data Binary 4\n")
    hdr = raw[:hdr_end].decode("latin1")
    dims = {}
    for k in ("xnodes", "ynodes", "znodes"):
        for line in hdr.splitlines():
            if line.startswith(f"# {k}:"):
                dims[k] = int(line.split(":")[1])
    nx, ny, nz = dims["xnodes"], dims["ynodes"], dims["znodes"]
    chk = struct.unpack("<f", raw[hdr_end:hdr_end + 4])[0]
    assert abs(chk - 1234567.0) < 1, chk
    arr = np.frombuffer(raw, dtype="<f4", count=nx * ny * nz * 3, offset=hdr_end + 4)
    return nx, ny, nz, arr.reshape(nz, ny, nx, 3)


def tile_mz(data, n, gap, tiles):
    """Average mz of each magnet in a tiled grid (data[nz,ny,nx,3])."""
    pitch = n + gap
    off = gap // 2
    out = []
    for j in range(tiles):
        for i in range(tiles):
            y0 = j * pitch + off
            x0 = i * pitch + off
            blk = data[0, y0:y0 + n, x0:x0 + n, 2]
            out.append(float(blk.mean()))
    return np.array(out)


def gpu_info():
    import subprocess
    q = ("name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,"
         "power.draw,utilization.gpu,memory.used,memory.total,pstate")
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv"],
                              capture_output=True, text=True, timeout=20).stdout
    except Exception as e:  # pragma: no cover
        return str(e)
