"""Run the 18 distributed .mx3 scripts through Claude-SD's mx3 runner and mumax3,
and compare the outputs the scripts write (table rows and saved m files).

Functional record run (not a timing benchmark). Wall times are logged only so a
reader can see how long each script took; they are not performance claims.

Usage (from repo root):
    D:\\anaconda3\\python.exe benchmarks/mx3_compat_20261230/run_compat.py [--only name ...]
        [--mumax PATH] [--skip-mumax] [--skip-csd]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNS = os.path.join(HERE, "runs")

SCRIPTS = [
    "examples/mx3/bext_ac.mx3", "examples/mx3/disk.mx3", "examples/mx3/loop_test.mx3",
    "examples/mx3/regions.mx3", "examples/mx3/relax_demo.mx3", "examples/mx3/sp4.mx3",
    "notebooks/mx3/dw_motion.mx3", "notebooks/mx3/fmr_macrospin.mx3",
    "notebooks/mx3/skyrmion_sot.mx3", "notebooks/mx3/sot_thermal.mx3",
    "notebooks/mx3/sp1_phase.mx3", "notebooks/mx3/sp3_hysteresis.mx3",
    "notebooks/mx3/sp3_llg.mx3", "notebooks/mx3/sp4_field_a.mx3",
    "notebooks/mx3/stt_switching.mx3", "notebooks/mx3/test_etotal.mx3",
    "notebooks/mx3/test_tbl.mx3", "notebooks/mx3/walker_breakdown.mx3",
]

# Tolerances for the verdict (stated in README.md)
TOL_M = 0.01      # absolute, on every table <m_i> entry and on saved-state <m_i>
TOL_E = 1e-2      # relative, on energy columns


def read_ovf(path):
    """OVF 2.0 reader (text, Binary 4, Binary 8). Returns array (nz, ny, nx, 3)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    hdr = {}
    pos = 0
    while True:
        end = raw.index(b"\n", pos)
        line = raw[pos:end].decode("latin-1").strip()
        pos = end + 1
        low = line.lower()
        m = re.match(r"#\s*([a-z0-9_]+)\s*:\s*(.*)", low)
        if m:
            hdr[m.group(1)] = m.group(2).strip()
        if low.startswith("# begin: data"):
            kind = low.split("data", 1)[1].strip()
            break
    nx, ny, nz = int(hdr["xnodes"]), int(hdr["ynodes"]), int(hdr["znodes"])
    n = nx * ny * nz * 3
    if kind.startswith("binary 4"):
        arr = np.frombuffer(raw, dtype="<f4", count=n + 1, offset=pos)[1:]
    elif kind.startswith("binary 8"):
        arr = np.frombuffer(raw, dtype="<f8", count=n + 1, offset=pos)[1:]
    else:
        txt = raw[pos:].decode("latin-1")
        txt = txt.split("# End: Data")[0].split("# end: data")[0]
        arr = np.array(txt.split(), dtype=float)[:n]
    return arr.astype(float).reshape(nz, ny, nx, 3)


def read_table(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.readline().lstrip("#").strip()
    cols = [c.strip() for c in re.split(r"\t", head) if c.strip()]
    data = np.loadtxt(path, comments="#", ndmin=2)
    return cols, data


def norm_col(c):
    c = c.split("(")[0].strip()
    return c


def run_mumax(mumax, script, wd, gpu=0):
    os.makedirs(wd, exist_ok=True)
    dst = os.path.join(wd, os.path.basename(script))
    shutil.copy(os.path.join(REPO, script), dst)
    outd = os.path.splitext(dst)[0] + ".out"
    if os.path.isdir(outd):
        shutil.rmtree(outd)
    cache = os.path.join(RUNS, "_mumax_kernel_cache")
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    p = subprocess.run([mumax, "-gpu", str(gpu), "-cache", cache, "-f",
                        os.path.basename(dst)], cwd=wd,
                       capture_output=True, text=True, errors="replace")
    wall = time.time() - t0
    with open(os.path.join(wd, "mumax_stdout.txt"), "w", encoding="utf-8") as fh:
        fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    return {"rc": p.returncode, "wall_s": round(wall, 1), "outdir": outd,
            "tail": (p.stdout + p.stderr).strip().splitlines()[-3:]}


def run_csd(script, wd):
    """Run in a subprocess so a crash/exception in one script is isolated."""
    os.makedirs(wd, exist_ok=True)
    outd = os.path.join(wd, "csd.out")
    if os.path.isdir(outd):
        shutil.rmtree(outd)
    code = (
        "import os,sys\n"
        "os.add_dll_directory(r'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64')\n"
        f"sys.path.insert(0, r'{REPO}/build/windows-msvc-cuda/python')\n"
        "import micromag as mm\n"
        "print('micromag', getattr(mm,'__version__','?'), 'cuda', mm.cuda_available())\n"
        f"eng = mm.run_mx3(r'{os.path.join(REPO, script)}', outdir=r'{outd}', strict=True)\n"
        "print('FINAL_AVG_M', *mm.mean_magnetization(eng.m))\n"
    )
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", code], cwd=wd, capture_output=True,
                       text=True, errors="replace")
    wall = time.time() - t0
    with open(os.path.join(wd, "csd_stdout.txt"), "w", encoding="utf-8") as fh:
        fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    err = [l for l in (p.stdout + p.stderr).splitlines()
           if "Mx3" in l or "Error" in l or "error" in l]
    return {"rc": p.returncode, "wall_s": round(wall, 1), "outdir": outd,
            "error_lines": err[-3:]}


def compare(name, mx_out, cs_out):
    res = {"tables": None, "ovf": []}
    # tables
    mt = os.path.join(mx_out, "table.txt")
    ct = None
    if os.path.isdir(cs_out):
        for f in sorted(os.listdir(cs_out)):
            if f.endswith(".txt"):
                ct = os.path.join(cs_out, f)
    if os.path.exists(mt) or ct:
        if not (os.path.exists(mt) and ct):
            res["tables"] = {"error": f"table only in one code: mumax={os.path.exists(mt)} csd={bool(ct)}"}
        else:
            mc, md = read_table(mt)
            cc, cd = read_table(ct)
            mcn = [norm_col(c) for c in mc]
            ccn = [norm_col(c) for c in cc]
            t = {"rows_mumax": int(md.shape[0]), "rows_csd": int(cd.shape[0]),
                 "cols_mumax": mc, "cols_csd": cc}
            nr = min(md.shape[0], cd.shape[0])
            per = {}
            for c in ccn:
                if c == "t" or c not in mcn:
                    continue
                a = md[:nr, mcn.index(c)]
                b = cd[:nr, ccn.index(c)]
                if c in ("mx", "my", "mz"):
                    per[c] = {"max_abs_diff": float(np.max(np.abs(a - b))),
                              "row_of_max": int(np.argmax(np.abs(a - b)))}
                else:
                    rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-300)
                    per[c] = {"max_rel_diff": float(np.max(rel)),
                              "row_of_max": int(np.argmax(rel)),
                              "mumax_at_max": float(a[np.argmax(rel)]),
                              "csd_at_max": float(b[np.argmax(rel)])}
            tm = md[:nr, mcn.index("t")]
            tc = cd[:nr, ccn.index("t")]
            t["max_abs_dt_s"] = float(np.max(np.abs(tm - tc))) if nr else None
            t["per_column_rowwise"] = per
            # Time-dependent tables: when the row times differ (adaptive steps
            # overshoot the output time differently, or one code skips a row),
            # compare at equal t by interpolating the CSD trace onto mumax3's
            # times. Static tables (all t equal, e.g. minimize() loops) stay row-wise.
            tma, tca = md[:, mcn.index("t")], cd[:, ccn.index("t")]
            timed = np.ptp(tma) > 0 and np.ptp(tca) > 0
            if timed and (md.shape[0] != cd.shape[0] or t["max_abs_dt_s"] > 1e-15):
                al = {}
                for c in ("mx", "my", "mz"):
                    if c in mcn and c in ccn:
                        a = md[:, mcn.index(c)]
                        b = np.interp(tma, tca, cd[:, ccn.index(c)])
                        al[c] = {"max_abs_diff": float(np.max(np.abs(a - b))),
                                 "row_of_max": int(np.argmax(np.abs(a - b)))}
                t["aligned_by_time"] = True
                t["per_column"] = al
            else:
                t["aligned_by_time"] = False
                t["per_column"] = per
            res["tables"] = t
    # saved m files (same names in both)
    if os.path.isdir(mx_out) and os.path.isdir(cs_out):
        for f in sorted(os.listdir(mx_out)):
            if f.endswith(".ovf") and os.path.exists(os.path.join(cs_out, f)):
                a = read_ovf(os.path.join(mx_out, f))
                b = read_ovf(os.path.join(cs_out, f))
                if a.shape != b.shape:
                    res["ovf"].append({"file": f, "error": f"shape {a.shape} vs {b.shape}"})
                    continue
                na = np.linalg.norm(a, axis=-1) > 0
                nb = np.linalg.norm(b, axis=-1) > 0
                msk = na & nb
                avg_a = a[msk].mean(axis=0) if msk.any() else np.zeros(3)
                avg_b = b[msk].mean(axis=0) if msk.any() else np.zeros(3)
                d = np.linalg.norm(a - b, axis=-1)[msk]
                res["ovf"].append({
                    "file": f, "shape": list(a.shape),
                    "geometry_mask_equal": bool(np.array_equal(na, nb)),
                    "avg_m_mumax": avg_a.tolist(), "avg_m_csd": avg_b.tolist(),
                    "max_abs_avg_diff": float(np.max(np.abs(avg_a - avg_b))),
                    "cell_dm_max": float(d.max()) if d.size else None,
                    "cell_dm_median": float(np.median(d)) if d.size else None,
                    "frac_cells_dm_gt_0p1": float(np.mean(d > 0.1)) if d.size else None})
            elif f.endswith(".ovf"):
                res["ovf"].append({"file": f, "error": "not written by CSD"})
    return res


def verdict(cmp):
    reasons = []
    ok = True
    t = cmp.get("tables")
    if t:
        if "error" in t:
            return "MISMATCH", [t["error"]]
        if t["rows_mumax"] != t["rows_csd"]:
            if not t.get("aligned_by_time"):
                ok = False
            reasons.append(f"row count {t['rows_mumax']} vs {t['rows_csd']}"
                           + (" (compared at equal t)" if t.get("aligned_by_time") else ""))
        for c, v in t["per_column"].items():
            if "max_abs_diff" in v and v["max_abs_diff"] > TOL_M:
                ok = False
                reasons.append(f"table {c} |d|={v['max_abs_diff']:.3g} at row {v['row_of_max']}")
            if "max_rel_diff" in v and v["max_rel_diff"] > TOL_E:
                ok = False
                reasons.append(f"table {c} rel={v['max_rel_diff']:.3g}")
    for o in cmp.get("ovf", []):
        if "error" in o:
            ok = False
            reasons.append(f"{o['file']}: {o['error']}")
            continue
        if o["max_abs_avg_diff"] > TOL_M:
            ok = False
            reasons.append(f"{o['file']} <m> |d|={o['max_abs_avg_diff']:.3g}")
        if not o["geometry_mask_equal"]:
            ok = False
            reasons.append(f"{o['file']} geometry mask differs")
    if not t and not cmp.get("ovf"):
        return "NO_OUTPUT", ["no table or ovf to compare"]
    return ("MATCH" if ok else "MISMATCH"), reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--mumax", default=r"D:/Claude-Code-R/mumax3/mumax3.exe")
    ap.add_argument("--skip-mumax", action="store_true")
    ap.add_argument("--skip-csd", action="store_true")
    args = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    resfile = os.path.join(HERE, "results.json")
    allres = {}
    if os.path.exists(resfile):
        allres = json.load(open(resfile, encoding="utf-8"))
    for s in SCRIPTS:
        name = os.path.splitext(os.path.basename(s))[0]
        if args.only and name not in args.only:
            continue
        wd = os.path.join(RUNS, name)
        rec = allres.get(name, {"script": s})
        print(f"### {name}", flush=True)
        try:
            if not args.skip_mumax:
                rec["mumax"] = run_mumax(args.mumax, s, wd)
                print("  mumax", rec["mumax"]["rc"], rec["mumax"]["wall_s"], "s", flush=True)
            if not args.skip_csd:
                rec["csd"] = run_csd(s, wd)
                print("  csd  ", rec["csd"]["rc"], rec["csd"]["wall_s"], "s",
                      rec["csd"]["error_lines"], flush=True)
            mx_out = os.path.join(wd, name + ".out")
            cs_out = os.path.join(wd, "csd.out")
            if rec.get("csd", {}).get("rc", 1) != 0:
                rec["verdict"], rec["reasons"] = "CSD_ERROR", rec["csd"]["error_lines"]
                rec["compare"] = None
            elif rec.get("mumax", {}).get("rc", 1) != 0:
                rec["verdict"], rec["reasons"] = "MUMAX_ERROR", rec["mumax"]["tail"]
                rec["compare"] = None
            else:
                rec["compare"] = compare(name, mx_out, cs_out)
                rec["verdict"], rec["reasons"] = verdict(rec["compare"])
        except Exception:
            rec["verdict"] = "DRIVER_ERROR"
            rec["reasons"] = [traceback.format_exc()[-500:]]
        print("  ->", rec["verdict"], rec.get("reasons"), flush=True)
        allres[name] = rec
        json.dump(allres, open(resfile, "w", encoding="utf-8"), indent=1)
    # CSV summary
    with open(os.path.join(HERE, "results.csv"), "w", encoding="utf-8") as fh:
        fh.write("script,csd_status,mumax_status,quantities_compared,max_abs_diff_m,"
                 "max_rel_diff_energy,verdict,reasons\n")
        for name, r in allres.items():
            c = r.get("compare") or {}
            q, dm, de = [], [], []
            t = c.get("tables")
            if t and "per_column" in t:
                for k, v in t["per_column"].items():
                    q.append("table:" + k)
                    if "max_abs_diff" in v:
                        dm.append(v["max_abs_diff"])
                    else:
                        de.append(v["max_rel_diff"])
            for o in c.get("ovf", []):
                if "max_abs_avg_diff" in o:
                    q.append("ovf<m>:" + o["file"])
                    dm.append(o["max_abs_avg_diff"])
            cs = r.get("csd", {})
            mx = r.get("mumax", {})
            fh.write(",".join([
                r["script"],
                "ok" if cs.get("rc") == 0 else f"error(rc={cs.get('rc')})",
                "ok" if mx.get("rc") == 0 else f"error(rc={mx.get('rc')})",
                " ".join(q),
                f"{max(dm):.3e}" if dm else "",
                f"{max(de):.3e}" if de else "",
                r.get("verdict", ""),
                '"' + "; ".join(str(x) for x in r.get("reasons", [])).replace('"', "'") + '"',
            ]) + "\n")


if __name__ == "__main__":
    main()
