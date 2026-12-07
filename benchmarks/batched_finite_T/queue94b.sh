#!/bin/bash
# ubuntu94 (RTX 2060) queue B: small/launch-bound runs. Resumable.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
cd ~/work/rng_fix/scripts
S=~/work/rng_fix/csd; B=$S/build/cuda-f64/python; B32=$S/build/cuda-f32/python
export CSD_SRC=$S
# 1) batching accuracy P_sw (S10): f32 batched (RTX 2060, as published), f64 batched, f64 R=1 singles
(cd psw_acc && CSD_PY=$B32 PSW_TAG=_f32 python -u psw_crosstalk.py csd_batched)
(cd psw_acc && CSD_PY=$B python -u psw_crosstalk.py csd_batched)
(cd psw_acc && CSD_PY=$B python -u psw_crosstalk.py csd_singles 8)
# 2) NB32 meshes 8/16/32: T=0 3-ns thresholds (control: must equal stt_regen), 300 K sweeps, dt checks
R() { python -u run_mesh.py $B $S "$@"; }
ALL=0.200,0.210,0.220,0.230,0.240,0.250,0.260,0.270,0.280,0.290,0.300,0.310,0.320,0.330,0.340
R t0 8; R t0 16; R t0 32
R sweep 8  $ALL; R sweep 16 $ALL
R sweep 32 0.200,0.210,0.220,0.230,0.240,0.250,0.260,0.270,0.280,0.290
R sweep 8  $ALL 1e-13; R sweep 8  $ALL 5e-14
R sweep 16 $ALL 1e-13; R sweep 16 $ALL 5e-14
R sweep 32 0.220,0.230,0.240,0.250,0.260 2.5e-14
R sweep 32 0.230,0.240 1.25e-14
# 3) layered-z finite-T check (S12)
(cd layered && CSD_PY=$B python -u det_check.py > det_log.txt 2>&1; CSD_PY=$B python -u psw_stats.py; CSD_PY=$B python -u psw_extra.py; CSD_PY=$B python -u psw_cubic.py)
# 4) F2 device-variation demo (not in manuscript; replica_params)
(cd f2 && [ -f psw_macrospin.csv ] || CSD_PY=$B python -u run_demo.py macrospin --trials 5000; [ -f psw_mtj16.csv ] || CSD_PY=$B python -u run_demo.py mtj16 --trials 64)
echo QUEUE94B_DONE
