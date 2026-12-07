#!/bin/bash
# ubuntu98 side job: deterministic (T=0) dt-convergence of the switching time
# t_sw(J) on 32x32 and 64x64 (dt rule and dt/2, dt/4), 4 ns, 0.01 ns sampling.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate csdb
cd ~/work/stt_regen/scripts
B=~/work/stt_regen/csd/build/cuda-f64/python; S=~/work/stt_regen/csd
for a in "64 1.25e-14" "64 6.25e-15" "32 5e-14" "32 2.5e-14" "64 3.125e-15"; do
  python -u run_jc0.py $B $S $a 4 0.01
done
echo T0DT_DONE
