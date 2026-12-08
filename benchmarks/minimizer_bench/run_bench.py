"""Minimizer benchmark (v1.3.0, plan phase D / C8): Claude-SD vs mumax3 on the
same tasks, same seeds, same field schedules.

Solvers
  csd_bb_f64 / csd_bb_f32   MinimizeBBGPU, default options (mumax3 MinimizerStop
                            1e-6, MinimizerSamples 10)
  csd_relax_f64             RelaxGPU, threshold 1 A/m
  csd_relax_f32             RelaxGPU, threshold 5 A/m (float32 default stall stop)
  csd_min_f64               MinimizeGPU (monotone), default options
  mx_minimize / mx_relax    mumax3 Minimize() / Relax()

Timing is solver-only (field set-up and FFT plans excluded on both sides:
Claude-SD times run(); mumax3 times the calls with now()/since()); the
whole-process time is also recorded. Every final state is re-evaluated by ONE
float64 evaluator (Claude-SD f64 GPU fields): E at the final field, max|m x H|,
and RMS|dm| against mumax3 Minimize().

Usage (on the benchmark host, inside a bench_guard lock):
  python run_bench.py csd  <build_python_dir> <out_dir>      # one Claude-SD build
  python run_bench.py mx3  <mumax3_exe> <out_dir>
  python run_bench.py eval <f64_build_python_dir> <out_dir>  # writes results.json
"""
import json, math, os, pathlib, re, subprocess, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases as C

mode, arg, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
_sel = os.environ.get("BENCH_CASES")          # optional comma list (smoke tests)
if _sel:
    C.CASES = [c for c in C.CASES if c["name"] in _sel.split(",")]
out.mkdir(parents=True, exist_ok=True)


def read_ovf(path, shape):
    nx, ny, nz = shape
    with open(path, "rb") as f:
        while b"Begin: Data" not in f.readline():
            pass
        chk = np.fromfile(f, "<f4", 1)[0]
        assert abs(chk - 1234567.0) < 1e-3
        d = np.fromfile(f, "<f4", 3 * nx * ny * nz)
    return d.reshape(nz, ny, nx, 3).astype(float)


def load_mm(build_dir):
    if os.name == "nt":
        os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
    sys.path.insert(0, build_dir)
    import micromag as mm
    assert mm.cuda_available()
    return mm


def setup(mm, c):
    g = mm.StructuredGrid(*c["grid"], *c["cell"])
    mat = mm.Material(); mat.Ms = c["Ms"]; mat.A_exchange = c["A"]; mat.alpha = 0.5
    fs = mm.FieldSumGPU(); keep = []
    ex = mm.ExchangeFieldGPU(g); fs.add(ex); keep.append(ex)
    if c["Ku"]:
        mat.K_uniaxial = c["Ku"]; mat.easy_axis = mm.Vec3(0, 0, 1)
        an = mm.UniaxialAnisotropyFieldGPU(g); fs.add(an); keep.append(an)
    if c["D"]:
        dmi = mm.InterfacialDMIFieldGPU(g, c["D"]); fs.add(dmi); keep.append(dmi)
    zee = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0)); fs.add(zee); keep.append(zee)
    return g, mat, mm.DemagFieldGPU(g), fs, zee, keep


def initial(mm, g, c):
    m = mm.VectorField3D(g)
    kind, v = c["m0"]
    if kind == "uniform":
        m.set_uniform(mm.Vec3(*v)); m.normalize()
    else:
        a = read_ovf(HERE / v, c["grid"]); a /= np.linalg.norm(a, axis=-1, keepdims=True)
        mm.from_numpy(m, a)
    return m


def run_csd(build_dir):
    mm = load_mm(build_dir)
    f32 = bool(mm.gpu_float32()); tag = "f32" if f32 else "f64"
    solvers = ["bb", "relax"] + ([] if f32 else ["min"])
    for c in C.CASES:
        for s in solvers:
            name = f"csd_{s}_{tag}"; d = out / c["name"] / name; d.mkdir(parents=True, exist_ok=True)
            T0 = time.perf_counter()
            g, mat, demag, fs, zee, keep = setup(mm, c)
            m = initial(mm, g, c)
            if s == "bb":
                sol = mm.MinimizeBBGPU(g); opt = mm.MinimizeBBGPUOptions()
            elif s == "relax":
                sol = mm.RelaxGPU(g); opt = mm.RelaxGPUOptions()
                opt.threshold = 5.0 if f32 else 1.0; opt.max_steps = 20_000_000
            else:
                sol = mm.MinimizeGPU(g); opt = mm.MinimizeGPUOptions()
            stages = []
            for B in c["stages"]:
                zee.H_ext = mm.Vec3(*(b / C.MU0 for b in B))
                sol.upload(m)
                t0 = time.perf_counter(); n = int(sol.run(mat, demag, fs, opt)); t = time.perf_counter() - t0
                sol.download(m)
                conv = (bool(sol.converged) if s in ("bb", "relax") else n < opt.max_steps)
                stages.append(dict(steps=n, solver_s=t, converged=conv))
            np.save(d / "m_final.npy", np.asarray(mm.to_numpy(m)))
            rec = dict(case=c["name"], solver=name, stages=stages,
                       solver_s=sum(x["solver_s"] for x in stages),
                       steps=sum(x["steps"] for x in stages),
                       all_converged=all(x["converged"] for x in stages),
                       process_s=time.perf_counter() - T0)
            (d / "run.json").write_text(json.dumps(rec, indent=1))
            print(json.dumps({k: rec[k] for k in ("case", "solver", "solver_s", "steps", "all_converged")}),
                  flush=True)


def run_mx3(exe):
    for c in C.CASES:
        seed = (HERE / c["m0"][1]).resolve().as_posix() if c["m0"][0] == "ovf" else None
        for s, call in (("mx_minimize", "Minimize"), ("mx_relax", "Relax")):
            d = out / c["name"] / s; d.mkdir(parents=True, exist_ok=True)
            scr = d / "run.mx3"; scr.write_text(C.mx3_script(c, call, seed))
            T0 = time.perf_counter()
            p = subprocess.run([exe, "-f", "-cache", str(out / "kcache"), "-o", str(d / "run.out"), str(scr)],
                               capture_output=True, text=True, timeout=36000)
            txt = p.stdout + p.stderr
            st = [dict(solver_s=float(a), steps=int(float(b)))
                  for a, b in re.findall(r"//STAGE\s+\d+\s+(\S+)\s+(\S+)", txt)]
            rec = dict(case=c["name"], solver=s, stages=st,
                       solver_s=float(re.search(r"//SOLVER_S\s+(\S+)", txt).group(1)),
                       steps=sum(x["steps"] for x in st), process_s=time.perf_counter() - T0,
                       version=(re.search(r"//mumax (\S+)", txt) or [None, None])[1])
            a = read_ovf(d / "run.out" / "m_final.ovf", c["grid"])
            np.save(d / "m_final.npy", a)
            (d / "run.json").write_text(json.dumps(rec, indent=1))
            print(json.dumps({k: rec[k] for k in ("case", "solver", "solver_s", "steps")}), flush=True)


def evaluate(build_dir):
    mm = load_mm(build_dir); assert not mm.gpu_float32()
    res = []
    for c in C.CASES:
        g, mat, demag, fs, zee, keep = setup(mm, c)
        zee.H_ext = mm.Vec3(*(b / C.MU0 for b in c["stages"][-1]))
        probe = mm.RelaxGPU(g)
        ref = out / c["name"] / "mx_minimize" / "m_final.npy"
        a_ref = np.load(ref) if ref.exists() else None
        if a_ref is not None:
            a_ref = a_ref / np.linalg.norm(a_ref, axis=-1, keepdims=True)
        for d in sorted((out / c["name"]).iterdir()):
            if not (d / "run.json").exists():
                continue
            rec = json.loads((d / "run.json").read_text())
            a = np.load(d / "m_final.npy"); a = a / np.linalg.norm(a, axis=-1, keepdims=True)
            m = mm.VectorField3D(g); mm.from_numpy(m, a)
            E = sum(f.energy(m, mat) for f in [demag] + keep)
            probe.upload(m); tq = float(probe.max_torque_now(mat, demag, fs))
            rec.update(E_J=float(E), max_torque_Apm=tq,
                       rms_dm_vs_mx_minimize=(float(np.sqrt(((a - a_ref) ** 2).sum(-1).mean()))
                                              if a_ref is not None else None),
                       Q=float(mm.topological_charge_Q(m)) if c["D"] else None)
            res.append(rec)
            print(f"{c['name']:14s} {rec['solver']:14s} solver {rec['solver_s']:8.2f} s  steps {rec['steps']:8d}"
                  f"  |mxH| {tq:9.3g}  E {E:.9e}  RMS {rec['rms_dm_vs_mx_minimize']}", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))


{"csd": run_csd, "mx3": run_mx3, "eval": evaluate}[mode](arg)
