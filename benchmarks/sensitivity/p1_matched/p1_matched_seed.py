"""P1 cross-code check with bit-identical seeds (2026-12-08, v1.3.0).

Seed A ("cs20"):  m_z=-1 for cells with (ix-50)^2+(iy-50)^2 < (10 cells)^2, i.e. the
                  20 nm-radius disk of _p1_worker*.py, +z elsewhere.
Seed B ("mx10"):  mumax3 circle(20e-9) region (DIAMETER 20 nm, centred on the mesh),
                  i.e. the seed of skyrmion_Q.mx3 used for p1_mumax3_*.json.
Both seeds are written as OVF and loaded by mumax3 (m.LoadFile) and Claude-SD alike.
mumax3 Q is ext_topologicalcharge (4th-order stencil); Claude-SD reports both its default
2nd-order Q and topological_charge_Q_mumax3 (same stencil as mumax3) -- compare like with like.
Solvers: mumax3 Minimize() and Relax(); Claude-SD MinimizeBBGPU (default stop),
RelaxGPU (threshold 1e-4 Ms, 300000 steps, as P1).
Usage: python p1_matched_seed.py <build_python_dir> <out_json>
"""
import os, sys, json, math, subprocess, pathlib, shutil, re
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
build_dir, out_json = sys.argv[1], sys.argv[2]
os.add_dll_directory(r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64")
sys.path.insert(0, build_dir)
import micromag as mm
EXE = r"D:/Mumax3/mumax3.exe"
Ms, A, K, alpha = 800e3, 15e-12, 0.8e6, 0.3
NX, NY, DX, DZ = 100, 100, 2e-9, 1e-9
DC = 4 * math.sqrt(A * K) / math.pi
DD = [0.50, 0.68, 0.79, 0.91, 1.00]


def seed_cs20():
    a = np.zeros((1, NY, NX, 3)); a[..., 2] = 1.0
    for iy in range(NY):
        for ix in range(NX):
            rx = (ix - NX // 2) * DX; ry = (iy - NY // 2) * DX
            if rx * rx + ry * ry < (20e-9) ** 2:
                a[0, iy, ix, 2] = -1.0
    return a


def seed_mx10():   # mumax3 circle(d): cell centres x=(i-(N-1)/2)*dx, inside if x^2+y^2 <= (d/2)^2
    a = np.zeros((1, NY, NX, 3)); a[..., 2] = 1.0
    for iy in range(NY):
        for ix in range(NX):
            x = (ix - (NX - 1) / 2) * DX; y = (iy - (NY - 1) / 2) * DX
            if x * x + y * y <= (10e-9) ** 2:
                a[0, iy, ix, 2] = -1.0
    return a


def write_ovf(path, a):
    hdr = ["# OOMMF OVF 2.0", "# Segment count: 1", "# Begin: Segment", "# Begin: Header",
           "# Title: m", "# meshtype: rectangular", "# meshunit: m",
           "# xmin: 0", "# ymin: 0", "# zmin: 0",
           f"# xmax: {NX*DX:.6e}", f"# ymax: {NY*DX:.6e}", f"# zmax: {DZ:.6e}",
           "# valuedim: 3", "# valuelabels: m_x m_y m_z", "# valueunits: 1 1 1",
           "# Desc: seed", f"# xbase: {DX/2:.6e}", f"# ybase: {DX/2:.6e}", f"# zbase: {DZ/2:.6e}",
           f"# xnodes: {NX}", f"# ynodes: {NY}", "# znodes: 1",
           f"# xstepsize: {DX:.6e}", f"# ystepsize: {DX:.6e}", f"# zstepsize: {DZ:.6e}",
           "# End: Header", "# Begin: Data Text"]
    body = "\n".join(f"{v[0]:g} {v[1]:g} {v[2]:g}" for v in a.reshape(-1, 3))
    # LF only: write_text emits CRLF on Windows and mumax3 rejects "\r" in OVF headers
    path.write_bytes(("\n".join(hdr) + "\n" + body + "\n# End: Data Text\n# End: Segment\n").encode())


def run_mx3(seed_ovf, D, solver, tag):
    src = f"""SetGridSize({NX}, {NY}, 1)
SetCellSize({DX:.3e}, {DX:.3e}, {DZ:.3e})
Msat = {Ms:.6e}
Aex = {A:.6e}
Ku1 = {K:.6e}
anisU = vector(0, 0, 1)
alpha = {alpha}
Dind = {D:.6e}
m.LoadFile("{seed_ovf.as_posix()}")
{solver}()
print("QRESULT", ext_topologicalcharge.Get(), m.Average().Z())
"""
    p = HERE / f"_{tag}.mx3"; out = HERE / f"_{tag}.out"
    p.write_text(src)
    r = subprocess.run([EXE, "-f", "-cache", str(HERE / "kcache"), "-o", str(out), str(p)],
                       capture_output=True, text=True, timeout=1800)
    txt = r.stdout + r.stderr
    m = re.search(r"QRESULT\s+(\S+)\s+(\S+)", txt)
    shutil.rmtree(out, ignore_errors=True); p.unlink(missing_ok=True)
    if not m:
        raise RuntimeError(txt[-1500:])
    return float(m.group(1)), float(m.group(2))


def run_cs(a, D, solver):
    g = mm.StructuredGrid(NX, NY, 1, DX, DX, DZ)
    mat = mm.Material(); mat.Ms = Ms; mat.A_exchange = A; mat.K_uniaxial = K
    mat.easy_axis = mm.Vec3(0, 0, 1); mat.alpha = alpha
    demag = mm.DemagFieldGPU(g); exch = mm.ExchangeFieldGPU(g)
    dmi = mm.InterfacialDMIFieldGPU(g, D); ani = mm.UniaxialAnisotropyFieldGPU(g)
    fs = mm.FieldSumGPU(); fs.add(exch); fs.add(dmi); fs.add(ani)
    m = mm.VectorField3D(g); mm.from_numpy(m, a)
    if solver == "minimize_bb":
        r = mm.MinimizeBBGPU(g); o = mm.MinimizeBBGPUOptions()
        r.upload(m); n = int(r.run(mat, demag, fs, o)); conv = bool(r.converged)
    else:
        r = mm.RelaxGPU(g); o = mm.RelaxGPUOptions(); o.max_steps = 300000; o.threshold = 1e-4 * Ms
        r.upload(m); n = int(r.run(mat, demag, fs, o)); conv = n < o.max_steps
    r.download(m)
    arr = np.asarray(mm.to_numpy(m))
    return (float(mm.topological_charge_Q(m)), float(mm.topological_charge_Q_mumax3(m)),
            float(arr[..., 2].mean()), n, conv)


res = {"Dc": DC, "DD": DD, "float32": bool(mm.gpu_float32()),
       "repo_head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                                   capture_output=True, text=True).stdout.strip(), "seeds": {}}
for sname, a in (("cs20", seed_cs20()), ("mx10", seed_mx10())):
    ovf = HERE / f"seed_{sname}.ovf"; write_ovf(ovf, a)
    rows = []
    for dd in DD:
        D = round(dd * DC, 6)
        row = {"DD": dd, "D": D}
        for s in ("Minimize", "Relax"):
            row[f"mumax3_{s}"] = run_mx3(ovf, D, s, f"{sname}_{dd}_{s}")
        for s in ("minimize_bb", "relax"):
            q, q4, mz, n, cv = run_cs(a, D, s)
            # Q_mumax3 = same estimator as mumax3 ext_topologicalcharge (the mumax3 Q here)
            row[f"csd_{s}"] = {"Q": q, "Q_mumax3": q4, "mz": mz, "steps": n, "converged": cv}
        rows.append(row); print(sname, json.dumps(row), flush=True)
    res["seeds"][sname] = {"n_down_cells": int((a[..., 2] < 0).sum()), "rows": rows}
pathlib.Path(out_json).write_text(json.dumps(res, indent=1))
print("wrote", out_json)
