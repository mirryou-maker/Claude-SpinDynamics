"""Crosstalk test for narrow tiling gaps: P_sw of the 16x16 NB31 free layer in mumax3 tiles
against isolated replicas (Claude-SD batched, no coupling between replicas by construction).

P_sw = P[<m_z>(2 ns) < -0.5], J = 2.5, 2.6, 2.7e11 A/m^2, 300 K, dt = 1e-13 s.
Tiled mumax3: R = 1024 per run, SEEDS runs, gap 0.25, 0.5, 1 (and 3, 2 runs) magnet sizes.
Usage: CSD_PY=<f32 module> TILE_GEOM=repeat python psw_gap.py out.json
"""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import fair_common as fc

N, STEPS, JS = 16, 20000, (2.5e11, 2.6e11, 2.7e11)
out = Path(sys.argv[1]); res = {"n": N, "steps": STEPS, "J": JS, "started": time.strftime("%F %T"), "rows": []}


def add(src, gap, J, mz, t):
    mz = np.asarray(mz); r = {"src": src, "gap": gap, "J": J, "trials": int(mz.size), "switched": int((mz < -0.5).sum()),
                              "wall_s": round(t, 1), "mz_mean": float(mz.mean())}
    res["rows"].append(r); out.write_text(json.dumps(res, indent=1)); print(r, flush=True)


def csd(J):
    mm = fc.import_mm(); R = 4096; t = time.time(); b = fc.make_batched(mm, R, N, J, seed=20261211)
    b.run(STEPS); a = np.asarray(b.get_avg_m(), float).reshape(-1)
    mz = a.reshape(R, 3)[:, 2] if a.size == 3 * R else None
    assert mz is not None, a.size
    add("csd_batched_f32", None, J, mz, time.time() - t)


def mx(J, gap, seed, R=1024):
    t = time.time(); tiles = int(round(R ** .5)); wd = Path(tempfile.mkdtemp(prefix="psw_", dir=os.environ.get("MX3_TMP", "/tmp")))
    s = fc.mx3_script(N, J, seed, STEPS - 1, 1, tiles=tiles, gap=gap, save_final=True, timed=False)
    (wd / "r.mx3").write_text(s)
    p = subprocess.run([fc.MUMAX3, "-http", "", "-cache", "/tmp/mx3cache_fair", "r.mx3"], cwd=wd, capture_output=True, text=True)
    f = list(wd.rglob("mfinal*.ovf")); assert f, (p.stdout + p.stderr)[-800:]
    d = fc.read_ovf2_binary4(f[0])[3]; add("mx3_tiled", gap, J, fc.tile_mz(d, N, gap, tiles), time.time() - t)
    for x in f: x.unlink()


for J in JS: csd(J)
for seed in range(1, int(os.environ.get("SEEDS", "4")) + 1):
    for gap in (4, 8, 16):
        for J in JS: mx(J, gap, 1000 * seed + gap)
for seed in (1, 2):
    for J in JS: mx(J, 48, 1000 * seed + 48)
print("PSW_DONE")
