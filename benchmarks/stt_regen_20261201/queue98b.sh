#!/bin/bash
# ubuntu98, after queue98_mesh.sh: 64x64 dt-halving point J=0.220 (R=128).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate csdb
cd ~/work/stt_regen/scripts
while pgrep -f "^bash queue98_mesh.sh" > /dev/null || pgrep -f "^bash resume98.sh" > /dev/null; do sleep 60; done
B=~/work/stt_regen/csd/build/cuda-f64/python; S=~/work/stt_regen/csd
python -u run_mesh.py $B $S sweep 64 0.220 6.25e-15 128
echo QUEUE98B_DONE
