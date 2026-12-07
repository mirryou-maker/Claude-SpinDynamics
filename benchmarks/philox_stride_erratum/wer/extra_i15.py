"""Discriminating check for the i = 1.5, dt = 1e-13 WER excess (2.8-4.9 % in the
manuscript, gone after the Philox fix). 8 more independent WE runs with NEW
seeds (5000+k), same G, Rg, tau, grid, run with a given build:
  python extra_i15.py <build_python_dir> <src_root> <tag> [seed0=5000] [nrun=8]
Used with the fixed build (405189c) and with the pre-fix build (36b9c95, stt_regen)
to tell a systematic (bug) excess from a fluctuation. Writes
results_extra/<tag>.csv (+ provenance json). Not a manuscript record by itself.
"""
import csv, json, sys, time, socket, subprocess
from pathlib import Path
import numpy as np
build, src, tag = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
SEED0 = int(sys.argv[4]) if len(sys.argv) > 4 else 5000
NRUN = int(sys.argv[5]) if len(sys.argv) > 5 else 8
sys.path.insert(0, build)
import micromag as mm
from micromag import rare_event
sys.path.insert(0, str(src / "benchmarks" / "stt_fp"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "batched_finite_T" / "wer"))
from fp_wer import macrospin_params
Ms, K, alpha, P, d, V, T = 580e3, 0.5e6, 0.02, 0.5, 10e-9, 1e-24, 300.0
JC0 = macrospin_params(Ms, K, alpha, V, T, P, d)["Jc0"]
i, dt, tau = 1.5, 1e-13, 25e-12
ts = np.round(np.arange(1.0, 4.26, 0.25), 3)
out = Path(__file__).resolve().parent / "results_extra"; out.mkdir(exist_ok=True)
rows = []
for k in range(NRUN):
    seed = SEED0 + k
    c = mm.BatchedMacrospinConfig()
    c.Ms, c.alpha, c.V, c.K1 = Ms, alpha, V, K
    c.easy = mm.Vec3(0, 0, 1); c.p = mm.Vec3(0, 0, 1)
    c.d_free, c.P, c.Lambda, c.beta = d, P, 1.0, 0.0
    e = mm.BatchedMacrospinGPU(256 * 256, c, dt, seed=seed)
    e.set_J([i * JC0] * (256 * 256)); e.set_T([T] * (256 * 256))
    t0 = time.time()
    r = rare_event.weighted_ensemble(e, 256, ts * 1e-9, dt, tau, x_thr=-0.5, seed=seed)
    m, s = r.mean(), r.sem()
    for t, a, b in zip(ts, m, s):
        rows.append(dict(tag=tag, seed=seed, i=i, dt=dt, t_ns=t, mean=a, sem=b))
    print(f"{tag} k={k} {time.time()-t0:.1f}s", flush=True)
with open(out / f"{tag}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
commit = (src / "SOURCE_COMMIT").read_text().strip() if (src / "SOURCE_COMMIT").exists() else "?"
(out / f"{tag}_prov.json").write_text(json.dumps(dict(
    source_commit=commit, micromag_version=mm.__version__, micromag_file=mm.__file__,
    host=socket.gethostname(), gpu=subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader",
    shell=True, capture_output=True, text=True).stdout.strip(), seeds=[SEED0 + k for k in range(NRUN)],
    G=256, Rg=256, dt=dt, tau=tau, i=i, date=time.strftime("%Y-%m-%d %H:%M")), indent=1))
