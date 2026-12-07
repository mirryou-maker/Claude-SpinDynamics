"""Showcase figure: spatially-resolved MTJ switching vs macrospin (NB31).
CoFeB PMA free layer 80x80x1.5 nm on a 16x16 mesh (exchange+demag) vs the
coherent whole-layer macrospin, P_sw(J) at 300 K, each normalised by own Jc0.
BatchedLLGGPU + enable_demag. Caches to mtj_switching_cache.json. GPU, ~90s."""
import os, sys, json, time
from pathlib import Path
os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64")
sys.path.insert(0, r"D:\Claude-Code-R\Claude-SpinDynamics\build\windows-msvc-cuda\python")
import numpy as np, micromag as mm
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = Path(__file__).parent
mu0, kB = 4e-7*np.pi, 1.380649e-23
Ms, A, Ku, alpha, P = 1.0e6, 1.5e-11, 1.0e6, 0.02, 0.5
nx = ny = 16; dx = dy = 5e-9; dz = 1.5e-9
grid = mm.StructuredGrid(nx, ny, 1, dx, dy, dz)
V_cell, V_tot = dx*dy*dz, dx*dy*dz*nx*ny
dt, t_max = 1e-13, 2.0e-9; nstep = int(t_max/dt)
N_TR = 96
Jfac = np.round(np.arange(0.6, 1.351, 0.05), 4)

def llg_cfg():
    c = mm.BatchedLLGConfig(); c.Ms, c.alpha, c.A, c.K1 = Ms, alpha, A, Ku
    c.easy = mm.Vec3(0,0,1); c.p = mm.Vec3(0,0,1); c.d_free, c.P, c.Lambda = dz, P, 1.0
    return c
# Shape anisotropy of the whole-layer macrospin: for a uniaxial (z) macrospin with
# Nx = Ny the prism demag energy (mu0 Ms^2/2) sum_i N_i m_i^2 equals an effective
# anisotropy K_eff = Ku - (mu0 Ms^2/2)(Nz - Nx) up to a constant. N_i are the
# Newell factors of the 80x80x1.5 nm prism (single-cell DemagField, same code).
def prism_N():
    g1 = mm.StructuredGrid(1, 1, 1, dx*nx, dy*ny, dz)
    mat = mm.Material(); mat.Ms = Ms; dm = mm.DemagField(g1); out = []
    for k, v in enumerate([(1,0,0), (0,1,0), (0,0,1)]):
        m = mm.VectorField3D(g1); m.set_uniform(mm.Vec3(*v))
        H = mm.VectorField3D(g1); H.set_uniform(mm.Vec3(0,0,0)); dm.accumulate(m, mat, H)
        out.append(-[H[0].x, H[0].y, H[0].z][k] / Ms)
    return out
Nxyz = prism_N()
K_eff = Ku - 0.5*mu0*Ms**2*(Nxyz[2] - Nxyz[0])
def mac_cfg():
    c = mm.BatchedMacrospinConfig(); c.Ms, c.alpha, c.V, c.K1 = Ms, alpha, V_tot, K_eff
    c.easy = mm.Vec3(0,0,1); c.p = mm.Vec3(0,0,1); c.d_free, c.P, c.Lambda = dz, P, 1.0
    return c

CACHE = HERE / "mtj_switching_cache.json"
if CACHE.exists():
    d = json.loads(CACHE.read_text())
    Jc0_mc, Jc0_ma = d["Jc0_mc"], d["Jc0_ma"]; P_mc = np.array(d["P_mc"]); P_ma = np.array(d["P_ma"])
else:
    t0 = time.time()
    # own Jc0 (2% tilt, T=0)
    Jg = np.arange(0.01e12, 3.001e12, 0.01e12); R = len(Jg)
    b = mm.BatchedLLGGPU(R, grid, llg_cfg(), dt, seed=1); b.enable_demag()
    b.set_J(list(Jg)); b.set_T([0.0]*R); b.set_uniform(0.02,0,np.sqrt(1-0.02**2)); b.run(int(6e-9/dt))
    mz = np.array(b.get_avg_m()).reshape(R,3)[:,2]; Jc0_mc = float(Jg[np.where(mz<-0.5)[0][0]])
    bm = mm.BatchedMacrospinGPU(R, mac_cfg(), dt, seed=1); bm.set_J(list(Jg)); bm.set_T([0.0]*R)
    tilt = np.tile([0.02,0,np.sqrt(1-0.02**2)],(R,1)); bm.set_state(list(tilt.reshape(-1))); bm.run(int(6e-9/dt))
    mz = np.array(bm.get_mz()); Jc0_ma = float(Jg[np.where(mz<-0.5)[0][0]])
    # P_sw(J/own Jc0) at 300 K
    Jrep = np.repeat(Jfac*Jc0_mc, N_TR); R = len(Jrep)
    b = mm.BatchedLLGGPU(R, grid, llg_cfg(), dt, seed=2024); b.enable_demag()
    b.set_J(list(Jrep)); b.set_T([300.0]*R); b.set_uniform(0,0,1); b.run(nstep)
    P_mc = (np.array(b.get_avg_m()).reshape(len(Jfac),N_TR,3)[:,:,2] < -0.5).mean(axis=1)
    Jrep = np.repeat(Jfac*Jc0_ma, N_TR)
    bm = mm.BatchedMacrospinGPU(R, mac_cfg(), dt, seed=2024); bm.set_J(list(Jrep)); bm.set_T([300.0]*R)
    bm.run(nstep); P_ma = (np.array(bm.get_mz()).reshape(len(Jfac),N_TR) < -0.5).mean(axis=1)
    CACHE.write_text(json.dumps(dict(Jc0_mc=Jc0_mc, Jc0_ma=Jc0_ma, Jf=Jfac.tolist(), N_prism=Nxyz, K_eff=K_eff, macrospin_shape_anisotropy=True,
                                     P_mc=P_mc.tolist(), P_ma=P_ma.tolist(), N=N_TR)))
    print(f"done in {time.time()-t0:.1f}s  Jc0_mc={Jc0_mc/1e12:.2f} Jc0_ma={Jc0_ma/1e12:.2f}")

fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.errorbar(Jfac, P_mc, yerr=np.sqrt(P_mc*(1-P_mc)/N_TR), fmt='o-', color='C0', ms=5, capsize=3,
            label=fr'multi-cell 16$\times$16 (exchange+demag), $J_{{c0}}${"="}{Jc0_mc/1e12:.2f}e12')
ax.errorbar(Jfac, P_ma, yerr=np.sqrt(P_ma*(1-P_ma)/N_TR), fmt='s--', color='C1', ms=5, capsize=3,
            label=fr'macrospin (coherent), $J_{{c0}}${"="}{Jc0_ma/1e12:.2f}e12')
ax.axhline(0.5, color='0.6', ls=':', lw=0.8); ax.axvline(1.0, color='C3', ls='--', lw=1, alpha=0.5)
ax.set_xlabel(r'$J/J_{c0}^\mathrm{own}$'); ax.set_ylabel(r'$P_\mathrm{sw}$ (2\,ns, 300\,K)')
ax.set_title('Spatially-resolved MTJ vs coherent macrospin\n80$\\times$80$\\times$1.5 nm CoFeB PMA, batched')
ax.set_ylim(-0.05, 1.1); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(HERE / "mtj_switching.png", dpi=150); print("wrote mtj_switching.png")
