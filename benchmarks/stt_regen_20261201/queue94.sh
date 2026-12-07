#!/bin/bash
# ubuntu94 (RTX 2060) queue: Fig. 6a FP comparison, SP#5, Walker (4 builds),
# T=0 switching-time curves for the J_c0 analysis. Resumable.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
export PATH=/usr/local/cuda/bin:$PATH
cd ~/work/stt_regen/scripts
S=~/work/stt_regen/csd; BB=$S/build
B=$BB/cuda-f64/python
[ -f out/stt_fp_compare.json ] || python -u run_fp.py $B $S
python -u run_jc0.py $B $S 1 1e-13 200 0.05
[ -f out/sp5/core_double.json ]  || python -u run_sp5.py $B $S double
[ -f out/sp5/core_float32.json ] || python -u run_sp5.py $BB/cuda-f32/python $S float32
while ! grep -q BUILD_DONE ~/work/stt_regen/build.log; do sleep 30; done
python -u run_walker.py $S cuFFT_f64=$BB/cuda-f64/python cuFFT_f32=$BB/cuda-f32/python \
    VkFFT_f64=$BB/cuda-vk-f64/python VkFFT_f32=$BB/cuda-vk-f32/python
python -u run_jc0.py $B $S 16 1e-13 30 0.05
python -u run_jc0.py $B $S 32 5e-14 30 0.05
echo QUEUE94_DONE
