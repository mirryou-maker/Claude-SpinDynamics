#!/bin/bash
# ubuntu94 follow-up after the 64x64 dt-halving point J=0.230 disagreed with the
# dt-rule point from ubuntu98 (65/128 vs 68/256):
#  (1) cross-host determinism check: J=0.230, dt=1.25e-14 (rule), R=128, SAME
#      seed as the ubuntu98 record -> replicas 0..127 should reproduce ubuntu98's
#      first 128 final <m_z> if the result is host/build independent;
#  (2) dt-halving at J=0.240 (R=128).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
export PATH=/usr/local/cuda/bin:$PATH
cd ~/work/stt_regen/scripts
S=~/work/stt_regen/csd; B=$S/build/cuda-f64/python
RUN_TAG=_host94 python -u run_mesh.py $B $S sweep 64 0.230 1.25e-14 128
python -u run_mesh.py $B $S sweep 64 0.240 6.25e-15 128
echo QUEUE94C_DONE
