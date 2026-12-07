"""Driver (2026-12-01 regeneration): run walker_worker.py once per Linux GPU
build (cuFFT/VkFFT x f64/f32) and write out/walker/cs_velocities_multifft.json
in the same schema as paper/showcase/figure/cs_velocities_multifft.json plus a
"_provenance" entry per build.
Usage: python run_walker.py <src_root> <name>=<build_python_dir> ...
"""
import json, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = sys.argv[1]
builds = dict(a.split("=", 1) for a in sys.argv[2:])
OUT = HERE / "out" / "walker"; OUT.mkdir(parents=True, exist_ok=True)
outf = OUT / "cs_velocities_multifft.json"
results = json.loads(outf.read_text()) if outf.exists() else {}
for name, bdir in builds.items():
    if name in results:
        print(name, "done"); continue
    t0 = time.time()
    p = subprocess.run([sys.executable, "-u", str(HERE / "walker_worker.py"), bdir, src],
                       capture_output=True, text=True, timeout=6 * 3600)
    rows, pv = {}, None
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            _, J, v = line.split(); rows[f"{float(J):.3e}"] = float(v)
        elif line.startswith("PROV "):
            pv = json.loads(line[5:])
    if not rows:
        print(f"{name} FAILED\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}"); continue
    results[name] = rows
    results.setdefault("_provenance", {})[name] = dict(
        pv or {}, wall_s=time.time() - t0, dt=2e-14, t_window=1e-9, fit_skip="first 50%",
        Nx=200, Ny=10, Nz=1, dx=5e-9, Ms=860e3, A=13e-12, alpha=0.05, xi=0.5, P=0.5,
        thiaville_u=True, integrator="RK4IntegratorGPU")
    outf.write_text(json.dumps(results, indent=1))
    print(f"{name}: {len(rows)} points ({time.time()-t0:.0f}s)", flush=True)
