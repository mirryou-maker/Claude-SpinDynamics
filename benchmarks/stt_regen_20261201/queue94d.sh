#!/bin/bash
# ubuntu94, after queue94c.sh: 64x64 dt-halving point J=0.250 (R=128).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
export PATH=/usr/local/cuda/bin:$PATH
cd ~/work/stt_regen/scripts
while pgrep -f "^bash queue94c.sh" > /dev/null; do sleep 60; done
S=~/work/stt_regen/csd; B=$S/build/cuda-f64/python
python -u run_mesh.py $B $S sweep 64 0.250 6.25e-15 128
echo QUEUE94D_DONE
