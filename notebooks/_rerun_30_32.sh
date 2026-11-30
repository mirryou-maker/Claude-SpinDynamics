#!/bin/bash
cd "d:/Claude-Code-R/Claude-SpinDynamics"
PY=D:/anaconda3/python.exe
for s in notebooks/30_thermal_stt_batched_gpu.py notebooks/31_mtj_batched_switching_gpu.py notebooks/32_mtj_mesh_convergence_gpu.py notebooks/32c_psw_vs_jnorm_by_cellsize.py notebooks/32d_psw_switching_fine.py paper/showcase/figure/make_mtj_switching.py; do
  echo ">>> $s $(date +%T)"; t0=$SECONDS
  (cd "$(dirname $s)" && $PY -u "$(basename $s)") 2>&1 | tail -25
  echo "-> rc=${PIPESTATUS[0]} $((SECONDS-t0))s"
done
