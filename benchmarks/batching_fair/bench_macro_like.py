"""Macrospin ensembles, like for like: Claude-SD BatchedMacrospinGPU (float32) against
mumax3 with one magnet per cell and everything a macrospin does not need switched off
(EnableDemag = false, Aex = 0, no gap, Universe geometry).  Same physics in both codes:
the 80 x 80 x 1.5 nm^3 free layer of fair_common.make_macrospin as ONE cell (so that the
thermal-field volume agrees), uniaxial anisotropy, Slonczewski torque, 300 K, dt = 1e-13 s.
mumax3 has no switch for the exchange kernel itself; Aex = 0 makes its field zero.

Run under the bench_guard lock:  python bench_macro_like.py <out.json>
"""
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fair_common as fc  # noqa: E402
import bench_csd as bc  # noqa: E402
import bench_mx3 as bm  # noqa: E402

R_LIST = [int(x) for x in os.environ.get("R_LIST", "256,1024,4096,16384,65536,262144").split(",")]
J_LIST = [2.2e11, 2.6e11, 3.0e11]
R_PHYS, N_PHYS = 65536, 20000          # 2 ns
REPEATS, CHUNKS = 5, 10
SIDE = 16 * fc.DX


def script(R, J, seed, body):
    nx = int(round(R ** 0.5))
    assert nx * nx == R, R
    return "\n".join([
        f"SetGridsize({nx}, {nx}, 1)", f"SetCellsize({SIDE}, {SIDE}, {fc.DZ})",
        "EnableDemag = false", "Aex = 0",
        f"Msat = {fc.MS}", f"Ku1 = {fc.KU}", "AnisU = vector(0, 0, 1)", f"alpha = {fc.ALPHA}",
        f"Pol = {fc.P_POL}", f"Lambda = {fc.LAMBDA}", "EpsilonPrime = 0",
        "FixedLayer = vector(0, 0, 1)", f"FreeLayerThickness = {fc.D_FREE}",
        f"J = vector(0, 0, {fc.JSIGN_MX3 * J})", "m = Uniform(0, 0, 1)",
        f"Temp = {fc.T_K}", f"ThermSeed({seed})", "SetSolver(2)", f"FixDt = {fc.DT}", body]) + "\n"


def wd():
    return Path(tempfile.mkdtemp(prefix="ml_", dir=bm.TMP))


def timed(nc, chunks):
    return (f'Steps({bm.WARM})\nprint("TC", Now().UnixNano())\n'
            f'for c := 0; c < {chunks}; c++ {{\n  Steps({nc})\n  print("TC", Now().UnixNano())\n}}')


def main(out):
    mm = fc.import_mm()
    res = {"what": "macrospin_like_for_like", "csd_version": mm.__version__,
           "mumax3": "EnableDemag=false, Aex=0, 1 cell per magnet, gap 0",
           "gpu_before": fc.gpu_info(), "timing": {}, "physics": []}
    for R in R_LIST:
        o = fc.make_macrospin(mm, R, bc.J_BENCH)
        n, _ = bc.pick_steps(o, target=2.0)
        ours = [R * n / t for t in bc.time_obj(o, n)]
        del o
        st = bm.run_script(script(R, bc.J_BENCH, 1, timed(500, 3)), wd())
        nc = max(50, int(2.0 / ((st[-1] - st[1]) / 1000) / CHUNKS))
        theirs = []
        for r in range(REPEATS):
            st = bm.run_script(script(R, bc.J_BENCH, 10 + r, timed(nc, CHUNKS)), wd())
            theirs.append(R * nc * CHUNKS / (st[-1] - st[0]))
        a, b = statistics.median(ours), statistics.median(theirs)
        res["timing"][str(R)] = {"csd_all": ours, "mx3_all": theirs, "csd_steps": n,
                                 "mx3_steps": nc * CHUNKS, "csd": a, "mx3": b, "ratio": a / b,
                                 "csd_iqr": bc.iqr(ours), "mx3_iqr": bc.iqr(theirs)}
        print(f"R={R:7d} csd {a:.3e} mx3 {b:.3e} ratio {a/b:.2f}", flush=True)
    for J in J_LIST:                    # same switching statistics?
        o = fc.make_macrospin(mm, R_PHYS, J, seed=5)
        o.run(N_PHYS)
        mz = [float(v) for v in o.get_mz()]
        del o
        d = wd()
        (d / "run.mx3").write_text(script(R_PHYS, J, 5, f'Steps({N_PHYS})\nSaveAs(m, "mfinal")'))
        import subprocess
        subprocess.run([fc.MUMAX3, "-cache", bm.CACHE, "-http", "", "run.mx3"], cwd=d,
                       capture_output=True, check=True)
        mz3 = fc.read_ovf2_binary4(next(d.glob("run.out/mfinal*.ovf")))[3][..., 2].ravel()
        p, q = sum(v < 0 for v in mz) / R_PHYS, float((mz3 < 0).mean())
        se = ((p * (1 - p) + q * (1 - q)) / R_PHYS) ** 0.5
        res["physics"].append({"J": J, "R": R_PHYS, "steps": N_PHYS, "P_csd": p, "P_mx3": q,
                               "z": (p - q) / se if se else 0.0,
                               "mean_mz_csd": sum(mz) / R_PHYS, "mean_mz_mx3": float(mz3.mean())})
        print(res["physics"][-1], flush=True)
    res["gpu_after"] = fc.gpu_info()
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
