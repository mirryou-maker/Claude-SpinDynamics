"""Re-run the SI S8 operator-mismatch comparison (Claude-SD RelaxGPU / MinimizeGPU
vs mumax3 Minimize) with the current code. Same sweep as
paper/showcase/figure/make_phase_cmp_relaxed.py / make_phase_cmp_matched.py
(Pt/Co, 64x64x1, 3 nm, Ms=580 kA/m, A=15 pJ/m, 8x8 D-K grid, Neel seed).

mumax3 side: mumax3_minimize_phase_cache_20260725.json (copy of the July cache;
mumax3 output does not depend on Claude-SD code).
Usage: [KINDS=relax,minimize,bb] python phase_relax_minimize.py <build_python_dir> <out_json>
(bb = MinimizeBBGPU, the mumax3 Minimize() algorithm, at mumax3 default stop settings)
"""
import os, sys, json, subprocess, pathlib
import numpy as np
build_dir, out_json = sys.argv[1], sys.argv[2]
if os.name == "nt":
    os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, build_dir)
import micromag as mm
HERE = pathlib.Path(__file__).resolve().parent

Ms, A = 580e3, 15e-12
NX = NY = 64; DX = 3e-9
D_values = np.linspace(0.5e-3, 5.0e-3, 8)
K_values = np.linspace(0.2e6, 1.2e6, 8)
RLX_THR, RLX_STEPS = 0.05, int(os.environ.get("RLX_STEPS", "2000000"))
MIN_THR, MIN_STEPS = 1.0, 200000
BB_STEPS = 2000000
KINDS = os.environ.get("KINDS", "relax,minimize").split(",")


def neel_seed_np(R=12e-9):   # verbatim from make_phase_cmp_relaxed.py / _matched.py
    a = np.zeros((1, NY, NX, 3))
    cx = cy = (NX - 1) / 2.0
    for iy in range(NY):
        for ix in range(NX):
            rx = (ix - cx) * DX; ry = (iy - cy) * DX
            r = np.hypot(rx, ry)
            if r < 1e-20:
                a[0, iy, ix, 2] = -1.0
            else:
                th = np.pi * (1 - r / R) if r < R else 0.0
                a[0, iy, ix] = [np.sin(th) * rx / r, np.sin(th) * ry / r,
                                -np.cos(th)]
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def read_ovf(path):   # mumax3 binary-4 OVF -> (1, NY, NX, 3)
    with open(path, "rb") as f:
        while b"Begin: Data" not in f.readline():
            pass
        np.fromfile(f, dtype="<f4", count=1)
        d = np.fromfile(f, dtype="<f4", count=3 * NX * NY)
    return d.reshape(1, NY, NX, 3).astype(float)


# SEED=cs  : neel_seed_np() (core +z, background -z, in-plane OUTWARD) — this is
#            NOT the mumax3 seed: it has the chirality disfavoured by D>0.
# SEED=mx3 : the exact mumax3 NeelSkyrmion(1,-1) state on this grid
#            (mumax3_seed.mx3 -> mumax3_NeelSkyrmion_1_m1_seed_64x64_3nm.ovf).
SEED = os.environ.get("SEED", "mx3")
SEED_ARR = (read_ovf(HERE / "mumax3_NeelSkyrmion_1_m1_seed_64x64_3nm.ovf") if SEED == "mx3"
            else neel_seed_np())


def sweep(kind):
    g = mm.StructuredGrid(NX, NY, 1, DX, DX, DX)
    m0 = mm.VectorField3D(g); mm.from_numpy(m0, SEED_ARR)
    demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
    ani = mm.UniaxialAnisotropyFieldGPU(g); dmi = mm.InterfacialDMIFieldGPU(g, 1e-3)
    fs = mm.FieldSumGPU(); fs.add(exch); fs.add(ani); fs.add(dmi)
    if kind == "relax":
        solver = mm.RelaxGPU(g); o = mm.RelaxGPUOptions()
        o.threshold = RLX_THR; o.max_steps = RLX_STEPS; o.check_every = 2000; cap = RLX_STEPS
    elif kind == "bb":   # mumax3 Minimize() algorithm, default MinimizerStop/Samples
        solver = mm.MinimizeBBGPU(g); o = mm.MinimizeBBGPUOptions()
        o.max_steps = BB_STEPS; cap = BB_STEPS
    else:
        solver = mm.MinimizeGPU(g); o = mm.MinimizeGPUOptions()
        o.threshold = MIN_THR; o.max_steps = MIN_STEPS; o.check_every = 100; cap = MIN_STEPS
    rows = []
    for ik, K in enumerate(K_values):
        for jd, D in enumerate(D_values):
            mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A
            mat.K_uniaxial = K; mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = 1.0
            dmi.D = D
            solver.upload(m0); n = int(solver.run(mat, demag, fs, o))
            out = mm.VectorField3D(g); solver.download(out)
            r = {"ik": ik, "jd": jd, "K": K, "D": D, "steps": n, "hit_max": n >= cap,
                 "Q": float(mm.topological_charge_Q(out)),
                 # same estimator as mumax3 ext_topologicalcharge (for cross-code Q)
                 "Q_mumax3": float(mm.topological_charge_Q_mumax3(out))}
            if kind == "bb":
                r["converged"] = bool(solver.converged)
                r["max_torque_Am"] = float(solver.max_torque)
            if kind == "relax":
                r["dt_used"] = solver.last_dt
                r["max_torque_Am"] = float(solver.max_torque_now(mat, demag, fs))
            rows.append(r); print(kind, json.dumps(r), flush=True)
    return rows


def phase_of(Q):
    aQ = np.abs(np.asarray(Q)); return np.where(aQ >= 0.7, 2, np.where(aQ >= 0.3, 1, 0))


mx = np.array(json.load(open(HERE / "mumax3_minimize_phase_cache_20260725.json"))["mx_min"])
res = {"build_dir": build_dir,
       "repo_head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=os.environ.get("CSD_ROOT", str(HERE)),
                                   capture_output=True, text=True).stdout.strip(),
       "repo_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "include", "python"],
                                         cwd=os.environ.get("CSD_ROOT", str(HERE)), capture_output=True, text=True).stdout.strip()),
       "mumax3_source": "mumax3_minimize_phase_cache_20260725.json (mx_min)",
       "seed": SEED, "float32": bool(mm.gpu_float32())}
for kind in KINDS:
    rows = sweep(kind)
    Q = np.zeros((8, 8)); Q4 = np.zeros((8, 8))
    for r in rows: Q[r["ik"], r["jd"]] = r["Q"]; Q4[r["ik"], r["jd"]] = r["Q_mumax3"]
    agree = float(np.mean(phase_of(Q) == phase_of(mx)))
    res[kind] = {"rows": rows, "Q": Q.tolist(), "phase_agreement_vs_mumax3_minimize": agree,
                 "n_Q_within_0.05": int(np.sum(np.abs(Q - mx) <= 0.05)),
                 # NB: the mumax3 cache Q was computed with a numpy 2nd-order central
                 # difference on mumax3's final OVF (make_phase_cmp_matched.py topo_Q),
                 # i.e. the same estimator family as topological_charge_Q -> compare "Q".
                 # Q_mumax3_estimator (ext_topologicalcharge stencil) is informational.
                 "Q_mumax3_estimator": Q4.tolist(),
                 "median_abs_dQ": float(np.median(np.abs(Q - mx))),
                 "n_hit_max": int(sum(r["hit_max"] for r in rows))}
    print(f"{kind}: agreement {agree*100:.1f}%  hit_max {res[kind]['n_hit_max']}/64", flush=True)
json.dump(res, open(out_json, "w"), indent=1)
