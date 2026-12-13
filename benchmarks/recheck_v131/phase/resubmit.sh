#!/bin/sh
# Resubmit jobs by name (after a failure), e.g.: sh resubmit.sh v131dyn1 v131bb32
cd "$(dirname "$0")"
for n in "$@"; do
  case $n in
    v131dyn*) ik=${n#v131dyn}; prec=f64; cmd="IK=$ik MODE=cs SEED=mx3 python make_phase_dyn_chunk.py";;
    v131bb64) prec=f64; cmd="KINDS=bb,relax SEED=mx3 python phase_relax_minimize.py \$CSD_PYDIR phase_v131_mx3seed_f64.json";;
    v131bb32) prec=f32; cmd="KINDS=bb SEED=mx3 python phase_relax_minimize.py \$CSD_PYDIR phase_v131_mx3seed_f32.json";;
  esac
  mv -f logs/$n.log logs/$n.failed.log 2>/dev/null
  sed -e "s|__NAME__|$n|" -e "s|__PREC__|$prec|" -e "s|__CMD__|$cmd|" job_tmpl.sh > jobs/$n.sh
  qsub -o logs/$n.log jobs/$n.sh
done
