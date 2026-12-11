# Showcase figure: (a) relaxed Neel skyrmion (Co/Pt film, D/Dc=0.68, GPU) and
# (b) DMI edge-canting line-cut, Claude-SD vs mumax3 (SetGeom disk), after the
# Rohart-Thiaville free-boundary-condition implementation.
# Run: py -3 paper/showcase/figure/make_skyrmion_edge.py  (repo root as cwd or not)
import sys, os, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
# Anaconda's MKL numpy and the Claude-SD build each ship a libiomp5md.dll; if both
# load, the Intel OpenMP runtime aborts (OMP Error #15). Preloading the
# interpreter's copy makes the Claude-SD module bind to the same runtime.
_iomp = pathlib.Path(sys.prefix) / "Library" / "bin" / "libiomp5md.dll"
if os.name == "nt" and _iomp.exists():
    import ctypes; ctypes.CDLL(str(_iomp))
sys.path.insert(0, str(ROOT / "build/windows-msvc-cuda/python"))
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
import micromag as mm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- (a) skyrmion relax, p1 configuration ----------------
Ms, A, K, alpha = 800e3, 15e-12, 0.8e6, 0.3
NX = NY = 100; NZ = 1; DX = 2e-9; DZ = 1e-9
D = 3.0e-3  # D/Dc = 0.68
g = mm.StructuredGrid(NX, NY, NZ, DX, DX, DZ)
mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A; mat.K_uniaxial = K
mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = alpha

# proper Neel-skyrmion ansatz (360-deg radial profile, radius R_sk)
R_sk, w = 15e-9, 5e-9
m = mm.VectorField3D(g)
for iy in range(NY):
    for ix in range(NX):
        rx = (ix - NX//2)*DX; ry = (iy - NY//2)*DX
        r = np.hypot(rx, ry)
        th = 2*np.arctan2(np.sinh(R_sk/w), np.sinh(r/w)) if r > 0 else np.pi
        sr = np.sin(th)
        ux, uy = (rx/r, ry/r) if r > 0 else (0.0, 0.0)
        m[ix + NX*iy] = mm.Vec3(sr*ux, sr*uy, np.cos(th))

demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
dmi = mm.InterfacialDMIFieldGPU(g, D); ani = mm.UniaxialAnisotropyFieldGPU(g)
fs = mm.FieldSumGPU(); fs.add(exch); fs.add(dmi); fs.add(ani)
# energy minimizer (the recommended path for topological states near D_c)
# Barzilai-Borwein minimiser (MinimizeBBGPU = mumax3 Minimize(), default stop).
# The minimised state is taken from the recheck run
# (benchmarks/recheck_72ab9b3/skyrmion_edge/recheck_panel_a.py with
# KINDS=minimize_bb, same parameters and seed) when present; otherwise it is
# recomputed here.
REC = ROOT / "benchmarks/recheck_72ab9b3/skyrmion_edge"
if (REC / "m_minimize_bb.npy").exists():
    import json as _json
    m_np = np.load(REC / "m_minimize_bb.npy")
    Q = _json.loads((REC / "panel_a_recheck.json").read_text())["minimize_bb"]["Q"]
else:
    rel = mm.MinimizeBBGPU(g); o = mm.MinimizeBBGPUOptions()
    rel.upload(m); rel.run(mat, demag, fs, o); rel.download(m)
    Q = float(mm.topological_charge_Q(m))
    m_np = mm.to_numpy(m)
mz_map = m_np[0][:, :, 2]

# ---------------- (b) edge canting: CS masked disk vs mumax3 ----------------
nx = ny = 64; dx = 2e-9
g2 = mm.StructuredGrid(nx, ny, 1, dx, dx, 1e-9)
mat2 = mm.Material(); mat2.Ms = 8e5; mat2.A_exchange = 15e-12
mat2.K_uniaxial = 0.8e6; mat2.easy_axis = mm.Vec3(0, 0, 1); mat2.alpha = 1.0
R = 60e-9; cx = nx*dx/2; cy = ny*dx/2
mask = mm.GeomMask(g2)
for j in range(ny):
    for i in range(nx):
        x = (i+0.5)*dx - cx; y = (j+0.5)*dx - cy
        mask[i + nx*j] = 1.0 if (x*x + y*y) < R*R else 0.0
m2 = mm.VectorField3D(g2); m2.set_uniform(mm.Vec3(0, 0, 1)); m2.apply_mask(mask)
exch2 = mm.ExchangeField(); ani2 = mm.UniaxialAnisotropyField()
dmi2 = mm.InterfacialDMIField(2.0e-3)
sum2 = mm.EffectiveFieldSum()
for f in (exch2, ani2, dmi2): sum2.add(f)
integ = mm.RK4Integrator(2e-13)
for k in range(30000):
    integ.step(m2, mat2, sum2)
    m2.apply_mask(mask)
cs = mm.to_numpy(m2)[0]  # (ny,nx,3)

# mumax3 reference (SetGeom Circle) - OVF produced by the validation run
MX3_OVF = pathlib.Path(os.environ.get("MX3_DISK_OVF",
    str(HERE / "_mx3_edge" / "disk.out" / "m000000.ovf")))   # from _mx3_edge/disk.mx3


def read_ovf(path, nx, ny):
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if b"Begin: Data" in line:
                break
        np.fromfile(f, dtype="<f4", count=1)
        data = np.fromfile(f, dtype="<f4", count=3*nx*ny)
    return data.reshape(1, ny, nx, 3)[0]


mx3 = read_ovf(MX3_OVF, nx, ny) if MX3_OVF.exists() else None

plt.rcParams.update({"font.size": 12, "axes.labelsize": 12,
                      "xtick.labelsize": 10.8, "ytick.labelsize": 10.8})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3))
im = ax1.imshow(mz_map, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
                extent=[0, NX*DX*1e9, 0, NY*DX*1e9])
cbar1 = fig.colorbar(im, ax=ax1, label=r"$m_z$")
cbar1.ax.tick_params(labelsize=10.8)
ax1.set_xlabel("x (nm)"); ax1.set_ylabel("y (nm)")
ax1.text(-0.13, 1.05, "(a)", transform=ax1.transAxes, fontsize=15.6, fontweight="bold")

j = ny//2
xs = (np.arange(nx) + 0.5) * dx * 1e9
ax2.plot(xs, cs[j, :, 0], "o-", ms=4.5, lw=1.6, color="#0072B2",
         label="Claude-SD (GeomMask disk)", zorder=2)
if mx3 is not None:
    ax2.plot(xs, mx3[j, :, 0], "^--", ms=3.5, lw=1.3, color="#D55E00",
             label="mumax3 (SetGeom disk)", zorder=3)
ax2.axhline(0, color="gray", lw=0.6)
ax2.set_xlabel("x (nm)"); ax2.set_ylabel(r"$m_x$")
ax2.legend(fontsize=10.2); ax2.grid(alpha=0.3)
ax2.text(-0.13, 1.05, "(b)", transform=ax2.transAxes, fontsize=15.6, fontweight="bold")

fig.tight_layout()
fig.savefig(HERE / "skyrmion_edge_canting.png", dpi=200, bbox_inches="tight")
print(f"wrote skyrmion_edge_canting.png  Q={Q:.3f}")
if mx3 is not None:
    import json
    inside = (cs**2).sum(axis=-1) > 0.5
    diff = np.abs(cs - mx3)[inside]
    edge = np.abs(cs[j, :, 0])
    res = {"max_abs_diff_all_components_disk": float(diff.max()),
           "max_abs_mx_linecut_cs": float(edge.max()),
           "max_abs_diff_mx_linecut": float(np.abs(cs[j, :, 0] - mx3[j, :, 0]).max()),
           "relative_to_max_edge_canting": float(np.abs(cs[j, :, 0] - mx3[j, :, 0]).max() / edge.max()),
           "n_cells_disk": int(inside.sum())}
    (HERE / "skyrmion_edge_metrics.json").write_text(json.dumps(res, indent=1))
    np.savetxt(HERE / "skyrmion_edge_linecut.csv",
               np.column_stack([xs, cs[j, :, 0], mx3[j, :, 0]]), delimiter=",",
               header="x_nm,mx_claude_sd,mx_mumax3", comments="")
    print(json.dumps(res, indent=1))
