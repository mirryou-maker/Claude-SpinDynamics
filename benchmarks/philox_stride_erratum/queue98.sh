#!/bin/bash
# ubuntu98 (RTX 3070 Ti) main queue, priority order. Resumable (records skipped if present).
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
cd ~/work/rng_fix/scripts
S=~/work/rng_fix/csd; B=$S/build/cuda-f64/python
# 1) Fig. 6a FP comparison
[ -f out/stt_fp_compare.json ] || python -u run_fp.py $B $S
# 2) F1 WER (Fig. 6b,c / S11)  -- fpref.csv copied from wer_splitting (FP only, RNG-independent)
(cd wer && MICROMAG_BUILD=$B CSD_SRC=$S python -u run_wer_splitting.py mc fp dt calib calibdt kill0)
# 2b) 1.5 Jc0 dt=1e-13 excess across builds (diagnostic, new seeds): fdd90d9 x16, 36b9c95 (stt_regen build) x8 more
(cd wer && python -u extra_i15.py $B $S fixed_fdd90d9 5000 8 && python -u extra_i15.py $B $S fixed_fdd90d9_s6000 6000 8    && python -u extra_i15.py ~/work/stt_regen/csd/build/cuda-f64/python ~/work/stt_regen/csd prefix_36b9c95_s6000 6000 8) > extra_i15.log 2>&1
# 3) NB32 64x64: the dt-halving check first (rule dt R=256 here; dt/2 R=128 runs on ubuntu94)
R() { python -u run_mesh.py $B $S "$@"; }
R sweep 64 0.230
R sweep 64 0.220,0.240,0.250,0.260
R sweep 64 0.210,0.270
echo QUEUE98_DONE
