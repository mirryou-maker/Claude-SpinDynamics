# One K-row of the dynamics-matched D-K phase diagram (alpha both sides).
#   Claude-SD RK45IntegratorGPU (real LLG, mat.alpha)  vs  mumax3 real LLG
# Both integrate the FULL Landau-Lifshitz-Gilbert equation (precession +
# damping) at the SAME Gilbert alpha for the SAME physical time RUN_T, from
# a Neel-skyrmion seed of radius ~12 nm. NOTE: the seeds have OPPOSITE core
# polarity (Claude-SD core +z, mumax3 NeelSkyrmion(1,-1) core -z); at zero field
# m -> -m is a symmetry, so the states are equivalent and Q flips sign. RelaxGPU is deliberately NOT used: it is a
# [RECHECK 2026-12-06] The note above is WRONG: neel_seed_np() is core +z with
# in-plane OUTWARD, while -(mumax3 seed) is core +z with in-plane INWARD, i.e. the
# opposite chirality (disfavoured by D>0). This copy therefore seeds Claude-SD with
# the exact mumax3 NeelSkyrmion(1,-1) state (SEED=mx3, default; SEED=cs = old seed).
# damping-only descent that ignores mat.alpha (uses opts.alpha_relax), so it
# cannot represent alpha=0.05 dynamics.
#
# Usage (PBS): IK=<0..7>  GPU_IDX=<free phys gpu>  python make_phase_dyn_chunk.py
# Writes phase_dyn_part_<IK>.json = {"ik":IK,"cs":[...8],"mx":[...8],"alpha":a}.
import sys, os, pathlib, subprocess, json
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# [v1.3.1 recheck] repo root and module dir from the environment (PBS cluster run)
ROOT = pathlib.Path(os.environ.get("CSD_ROOT", r"D:/Claude-Code-R/Claude-SpinDynamics"))
if os.environ.get("CSD_PYDIR"):
    sys.path.insert(0, os.environ["CSD_PYDIR"])
else:
    sys.path.insert(0, str(ROOT))
    from micromag_locate import add_micromag_to_path
    add_micromag_to_path()
import micromag as mm

Ms, A = 580e3, 15e-12
NX = NY = 64; DX = 3e-9
D_values = np.linspace(0.5e-3, 5.0e-3, 8)
K_values = np.linspace(0.2e6, 1.2e6, 8)
ALPHA = float(os.environ.get("ALPHA", "0.05"))
MX3 = os.environ.get("MX3_EXE", "mumax3")
RUN_T = float(os.environ.get("RUN_T", "30e-9"))       # LLG integration time [s]
IK = int(os.environ["IK"])
GPU_IDX = os.environ.get("GPU_IDX", "0")
MODE = os.environ.get("MODE", "both")   # "cs" | "mx" | "both"


def neel_seed_np(R=12e-9):
    a = np.zeros((1, NY, NX, 3)); c = (NX - 1) / 2.0
    for iy in range(NY):
        for ix in range(NX):
            rx = (ix - c) * DX; ry = (iy - c) * DX; r = np.hypot(rx, ry)
            if r < 1e-20:
                a[0, iy, ix, 2] = -1.0
            else:
                th = np.pi * (1 - r / R) if r < R else 0.0
                a[0, iy, ix] = [np.sin(th) * rx / r, np.sin(th) * ry / r, -np.cos(th)]
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def topo_Q_np(m):
    dxm = np.gradient(m, axis=1); dym = np.gradient(m, axis=0)
    return (m * np.cross(dxm, dym)).sum(-1).sum() / (4 * np.pi)


def read_ovf(path):
    with open(path, "rb") as f:
        while True:
            if b"Begin: Data" in f.readline():
                break
        np.fromfile(f, dtype="<f4", count=1)
        d = np.fromfile(f, dtype="<f4", count=3 * NX * NY)
    return d.reshape(NY, NX, 3)


SEED = os.environ.get("SEED", "mx3")
SEED_OVF = HERE / "mumax3_NeelSkyrmion_1_m1_seed_64x64_3nm.ovf"


def cs_row(ik):
    g = mm.StructuredGrid(NX, NY, 1, DX, DX, DX)
    seed = read_ovf(SEED_OVF)[None].astype(float) if SEED == "mx3" else neel_seed_np()
    m0 = mm.VectorField3D(g); mm.from_numpy(m0, seed)
    demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
    ani = mm.UniaxialAnisotropyFieldGPU(g); dmi = mm.InterfacialDMIFieldGPU(g, 1e-3)
    fs = mm.FieldSumGPU()
    for f in (exch, ani, dmi):
        fs.add(f)
    opt = mm.RK45GPUOptions(); opt.dt_max = 1e-12
    K = K_values[ik]; out = np.full(len(D_values), np.nan)
    for jd, D in enumerate(D_values):
        mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A
        mat.K_uniaxial = K; mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = ALPHA
        dmi.D = D
        integ = mm.RK45IntegratorGPU(g, opt); integ.upload(m0)
        t = 0.0; nstep = 0
        while t < RUN_T:
            t += integ.step(mat, demag, fs); nstep += 1
        v = mm.VectorField3D(g); integ.download(v)
        out[jd] = mm.topological_charge_Q(v)
        print(f"  CS ik={ik} jd={jd} D={D*1e3:.2f} t={t*1e9:.1f}ns steps={nstep}"
              f" Q={out[jd]:+.3f}", flush=True)
    return out


def mx_row(ik):
    SPD = HERE / f"_mx3_dyn_{ik}"; SPD.mkdir(exist_ok=True)
    cache = HERE / f"_mxcache_{ik}"; cache.mkdir(exist_ok=True)
    env = dict(os.environ); env.pop("CUDA_VISIBLE_DEVICES", None)  # let -gpu select
    K = K_values[ik]; out = np.full(len(D_values), np.nan)
    for jd, D in enumerate(D_values):
        scr = SPD / "p.mx3"
        scr.write_text(f"""SetGridSize({NX}, {NY}, 1)
SetCellSize({DX:.1e}, {DX:.1e}, {DX:.1e})
Msat = {Ms}
Aex = {A}
Ku1 = {K}
anisU = vector(0, 0, 1)
Dind = {D}
alpha = {ALPHA}
m = NeelSkyrmion(1, -1)
Run({RUN_T})
save(m)
""")
        od = SPD / f"p_{jd}.out"
        r = subprocess.run([MX3, "-gpu", GPU_IDX, "-cache", str(cache),
                            "-o", str(od), str(scr)], capture_output=True, env=env)
        ovf = sorted(od.glob("m*.ovf"))
        if ovf:
            out[jd] = topo_Q_np(read_ovf(ovf[-1]))
        else:
            print("   mumax stderr:", r.stderr.decode()[-300:], flush=True)
        print(f"  MX ik={ik} jd={jd} D={D*1e3:.2f} Q={out[jd]:+.3f}", flush=True)
    return out


print(f"=== row IK={IK} mode={MODE} alpha={ALPHA} RUN_T={RUN_T} GPU_IDX={GPU_IDX} ===",
      flush=True)
if MODE == "cs":
    cs = cs_row(IK)
    p = HERE / f"phase_dyn_cs_{IK}_seed{SEED}.json"
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()
    p.write_text(json.dumps({"ik": IK, "cs": cs.tolist(), "alpha": ALPHA, "seed": SEED,
                             "float32": bool(mm.gpu_float32()),
                             "repo_head": head, "run_t": RUN_T}))
    print("wrote", p.name)
elif MODE == "mx":
    mx = mx_row(IK)
    p = HERE / f"phase_dyn_mx_{IK}.json"
    p.write_text(json.dumps({"ik": IK, "mx": mx.tolist(), "alpha": ALPHA}))
    print("wrote", p.name)
else:
    cs = cs_row(IK); mx = mx_row(IK)
    p = HERE / f"phase_dyn_part_{IK}.json"
    p.write_text(json.dumps({"ik": IK, "cs": cs.tolist(), "mx": mx.tolist(),
                             "alpha": ALPHA}))
    print("wrote", p.name)
