#!/bin/bash
# ubuntu94 (RTX 2060) queue A: large-kernel 64x64 dt/2 runs (R=128), same seeds rule as stt_regen.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
cd ~/work/rng_fix/scripts
S=~/work/rng_fix/csd; B=$S/build/cuda-f64/python
R() { python -u run_mesh.py $B $S "$@"; }
R sweep 64 0.230 6.25e-15 128
R sweep 64 0.220,0.240,0.250 6.25e-15 128
echo QUEUE94A_DONE
