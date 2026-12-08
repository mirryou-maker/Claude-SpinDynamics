# Run-to-run spread of mumax3 Minimize() from identical OVF seeds at the P1 points where
# Claude-SD BB and mumax3 Minimize ended in different textures (p1_matched_f64.json).
import re, subprocess, pathlib, shutil, json, math
HERE = pathlib.Path(__file__).resolve().parent
Ms, A, K, alpha = 800e3, 15e-12, 0.8e6, 0.3
DC = 4 * math.sqrt(A * K) / math.pi
N = 6
pts = [("cs20", 0.50), ("cs20", 0.91), ("cs20", 1.00), ("mx10", 0.91)]
res = {}
for seed, dd in pts:
    D = round(dd * DC, 6); qs = []
    for i in range(N):
        src = f"""SetGridSize(100, 100, 1)
SetCellSize(2e-9, 2e-9, 1e-9)
Msat = {Ms:e}
Aex = {A:e}
Ku1 = {K:e}
anisU = vector(0, 0, 1)
alpha = {alpha}
Dind = {D:e}
m.LoadFile("{(HERE / f'seed_{seed}.ovf').as_posix()}")
Minimize()
print("QRESULT", ext_topologicalcharge.Get())
"""
        p = HERE / "_rep.mx3"; out = HERE / "_rep.out"; p.write_text(src)
        t = subprocess.run([r"D:/Mumax3/mumax3.exe", "-f", "-o", str(out), str(p)],
                           capture_output=True, text=True).stdout
        qs.append(float(re.search(r"QRESULT\s+(\S+)", t).group(1)))
        shutil.rmtree(out, ignore_errors=True); p.unlink()
    res[f"{seed}_{dd:.2f}"] = qs; print(seed, dd, [round(q, 3) for q in qs], flush=True)
(HERE / "mumax3_minimize_repeats.json").write_text(json.dumps({"N": N, "Q": res}, indent=1))
