#!/bin/bash
#PBS -N __NAME__
#PBS -q P100q
#PBS -l select=1:ncpus=4:ngpus=1
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -r n
# v1.3.1 recheck of the SI skyrmion D-K phase diagram (Claude-SD side only;
# the mumax3 side does not depend on the Claude-SD version and is reused).
cd $PBS_O_WORKDIR
source $HOME/csd_env.sh   # site environment: CUDA, compilers, conda env
# Two jobs can land on one node at once and both see the same idle GPU, so
# each job claims its GPU with a node-local lock held for the whole job.
FREE=""
for try in 1 2 3 4 5 6; do
  for i in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '$2 < 100 {print $1}'); do
    exec 9>/tmp/csd_v131_gpu$i.lock
    if flock -n 9; then FREE=$i; break 2; fi
  done
  sleep $((10 + RANDOM % 20))
done
[ -z "$FREE" ] && { echo "no free GPU"; exit 1; }
export CUDA_VISIBLE_DEVICES=$FREE
export CSD_ROOT=$HOME/repos/csd_v131
export CSD_PYDIR=$CSD_ROOT/build/v131-__PREC__/python
export PYTHONPATH=$CSD_PYDIR:$PYTHONPATH
echo "== $(hostname) GPU=$CUDA_VISIBLE_DEVICES prec=__PREC__ $(date) =="
python -c "import micromag as mm; print('cuda', mm.cuda_available(), 'float32', mm.gpu_float32())"
__CMD__
echo "== done $(date) =="
