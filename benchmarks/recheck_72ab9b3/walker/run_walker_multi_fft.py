"""Driver: run _walker_worker.py once per Claude-SD GPU build (cuFFT/VkFFT
x f32/f64) via subprocess (avoids re-importing the compiled micromag
module twice in one process), collecting the dense Zhang-Li Walker-
breakdown v(J) sweep for each. Writes cs_velocities_multifft.json =
{"cuFFT_f64": {...}, "cuFFT_f32": {...}, "VkFFT_f64": {...}, "VkFFT_f32": {...}}.
"""
import json, subprocess, pathlib

HERE = pathlib.Path(__file__).parent
ROOT = pathlib.Path(r"D:/Claude-Code-R/Claude-SpinDynamics")
PY = r"D:/anaconda3/python.exe"
CUDA_BIN = r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64"

BUILDS = {
    "cuFFT_f64": ROOT / "build/windows-msvc-cuda/python",
    "cuFFT_f32": ROOT / "build/windows-msvc-cuda-f32/python",
    "VkFFT_f64": ROOT / "build/windows-msvc-cuda-vkfft/python",
    "VkFFT_f32": ROOT / "build/windows-msvc-cuda-vkfft-f32/python",
}

results = {}
for name, py_dir in BUILDS.items():
    if not py_dir.exists():
        print(f"{name}: build missing, skip"); continue
    print(f"--- {name} ---", flush=True)
    p = subprocess.run([PY, "-u", str(HERE / "_walker_worker.py"), str(py_dir), CUDA_BIN],
                       capture_output=True, text=True, timeout=3600)
    rows = {}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            _, J, v = line.split()
            rows[f"{float(J):.3e}"] = float(v)
    if not rows:
        print(f"  FAILED:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        continue
    results[name] = rows
    print(f"  {len(rows)} points")

out = HERE / "cs_velocities_multifft.json"
out.write_text(json.dumps(results, indent=1))
print(f"wrote {out}")
