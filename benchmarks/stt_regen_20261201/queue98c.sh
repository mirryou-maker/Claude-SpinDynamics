#!/bin/bash
# ubuntu98 side job: 32x32 at dt/4 (1.25e-14) for J=0.230, 0.240 (R=256), to see
# whether the 2.5 nm mesh also shifts when dt is reduced below dt/2 -- the
# 64x64 dt/2 point shifted strongly (31/128 -> 65/128) while 32x32 dt/2 did not.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate csdb
cd ~/work/stt_regen/scripts
B=~/work/stt_regen/csd/build/cuda-f64/python; S=~/work/stt_regen/csd
python -u run_mesh.py $B $S sweep 32 0.230,0.240 1.25e-14 256
echo QUEUE98C_DONE
