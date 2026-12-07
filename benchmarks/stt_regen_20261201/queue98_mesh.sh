#!/bin/bash
# ubuntu98 (RTX 3070 Ti) queue for the NB32 mesh regeneration. Resumable:
# every record is skipped if present.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate csdb
cd ~/work/stt_regen/scripts
B=~/work/stt_regen/csd/build/cuda-f64/python; S=~/work/stt_regen/csd
R() { python -u run_mesh.py $B $S "$@"; }
ALL=0.200,0.210,0.220,0.230,0.240,0.250,0.260,0.270,0.280,0.290,0.300,0.310,0.320,0.330,0.340
# 1) T=0 3-ns thresholds (dt rule)
R t0 8; R t0 16; R t0 32
# 2) 300 K sweeps at the dt rule, R=256
R sweep 8  $ALL; R sweep 16 $ALL
R sweep 32 0.200,0.210,0.220,0.230,0.240,0.250,0.260,0.270,0.280,0.290
# 3) dt-halving on 8/16 (dt/2, dt/4) and 32 (dt/2)
R sweep 8  $ALL 1e-13; R sweep 8  $ALL 5e-14
R sweep 16 $ALL 1e-13; R sweep 16 $ALL 5e-14
R sweep 32 0.220,0.230,0.240,0.250,0.260 2.5e-14
# 4) finest mesh
R t0 64
R sweep 64 0.220,0.230,0.240,0.250,0.260,0.270
R sweep 64 0.210
echo QUEUE98_DONE
