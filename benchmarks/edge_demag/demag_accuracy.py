"""Does mumax3's demag-kernel accuracy explain the with-demag difference of run_edge_demag.py?
Minimize() of the chiral disk in mumax3 with DemagAccuracy = 6 (default), 10, 14, 20, against the
stored Claude-SD float64 state (edge_states.npz)."""
import json, os, pathlib, subprocess, tempfile
import numpy as np
H = pathlib.Path(__file__).resolve().parent; MX3 = os.environ.get("MUMAX3_EXE", "D:/Mumax3/mumax3.exe")
src = (H / "run_edge_demag.py").read_text().split("def ovf")[1].split("\n\n\n")[0]
exec("def ovf" + src)
ref = np.load(H / "edge_states.npz")["gpu_f64_min_true"]; txt = (H / "disk_min_demag_true.mx3").read_text(); out = {}
for acc in (6, 10, 14, 20):
    d = pathlib.Path(tempfile.mkdtemp(prefix="edge_")); s = d / "disk.mx3"; s.write_text(f"DemagAccuracy = {acc}\n" + txt)
    p = subprocess.run([MX3, "-http", "", "-f", "-cache", "", "-o", str(d / "o"), str(s)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = ovf(next((d / "o").glob("final*.ovf"))); out[acc] = float(np.abs(m - ref).max()); print(acc, out[acc], flush=True)
(H / "demag_accuracy.json").write_text(json.dumps(out, indent=1))
