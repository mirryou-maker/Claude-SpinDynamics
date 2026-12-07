#!/bin/bash
# ubuntu98 (RTX 3070 Ti) main queue, priority order. Resumable (records skipped if present).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
cd ~/work/rng_fix/scripts
S=~/work/rng_fix/csd; B=$S/build/cuda-f64/python
# 1) Fig. 6a FP comparison
[ -f out/stt_fp_compare.json ] || python -u run_fp.py $B $S
# 2) F1 WER (Fig. 6b,c / S11)  -- fpref.csv copied from wer_splitting (FP only, RNG-independent)
(cd wer && MICROMAG_BUILD=$B CSD_SRC=$S python -u run_wer_splitting.py mc fp dt calib calibdt kill0)
# 3) NB32 64x64: the dt-halving check first (rule dt R=256 here; dt/2 R=128 runs on ubuntu94)
R() { python -u run_mesh.py $B $S "$@"; }
R sweep 64 0.230
R sweep 64 0.220,0.240,0.250,0.260
R sweep 64 0.210,0.270
echo QUEUE98_DONE
