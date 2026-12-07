#!/bin/sh
#PBS -N dyn__MODE___IK__
#PBS -q P100q
#PBS -l select=1:ncpus=4:ngpus=1
#PBS -l walltime=05:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
source /home/cyyou68/csd_env.sh
FREE=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 100 {print $1; exit}')
export CUDA_VISIBLE_DEVICES=$FREE
export GPU_IDX=$FREE
export PYTHONPATH=$CSD:$CSD/build/linux-gcc-cuda/python:$PYTHONPATH
export MX3_EXE=$MUMAX3 ALPHA=0.05 RUN_T=30e-9 IK=__IK__ MODE=__MODE__
echo "== node $(hostname) GPU=$CUDA_VISIBLE_DEVICES IK=__IK__ MODE=__MODE__ =="
python make_phase_dyn_chunk.py
