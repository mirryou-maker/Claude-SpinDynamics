#!/bin/bash
# ubuntu94 follow-up: dt-halving check on the finest (64x64, 1.25 nm) mesh,
# dt = 6.25e-15 s (half the rule value), R = 128, at the two J points that
# bracket P_sw = 0.5. Starts after queue94.sh has finished.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
export PATH=/usr/local/cuda/bin:$PATH
cd ~/work/stt_regen/scripts
while pgrep -f "^bash queue94.sh" > /dev/null; do sleep 60; done
S=~/work/stt_regen/csd; B=$S/build/cuda-f64/python
python -u run_mesh.py $B $S sweep 64 0.230,0.240 6.25e-15 128
echo QUEUE94B_DONE
