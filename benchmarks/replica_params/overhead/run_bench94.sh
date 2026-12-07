source ~/miniforge3/etc/profile.d/conda.sh; conda activate femsd
export PATH=/usr/local/cuda/bin:$PATH
cd ~/work/f2bench
out=results_$(date +%Y%m%d_%H%M).jsonl
: > $out
for rep in 1 2 3 4 5; do
  for wl in macro llg llg_demag; do
    python bench_f2.py ~/work/f2bench/base default $wl >> $out
    python bench_f2.py ~/work/f2bench/f2 default $wl >> $out
    python bench_f2.py ~/work/f2bench/f2 hetero $wl >> $out
  done
done
echo "$out"
echo BENCH_DONE
