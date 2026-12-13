#!/bin/sh
# Run on the PBS login node inside the scratch copy of this folder.
cd "$(dirname "$0")"; mkdir -p jobs logs
mk() { sed -e "s|__NAME__|$1|" -e "s|__PREC__|$2|" -e "s|__CMD__|$3|" job_tmpl.sh > jobs/$1.sh; qsub -o logs/$1.log jobs/$1.sh; }
for ik in 0 1 2 3 4 5 6 7; do
  mk v131dyn$ik f64 "IK=$ik MODE=cs SEED=mx3 python make_phase_dyn_chunk.py"
done
mk v131bb64 f64 "KINDS=bb,relax SEED=mx3 python phase_relax_minimize.py \$CSD_PYDIR phase_v131_mx3seed_f64.json"
mk v131bb32 f32 "KINDS=bb SEED=mx3 python phase_relax_minimize.py \$CSD_PYDIR phase_v131_mx3seed_f32.json"
