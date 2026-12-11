# Figure scripts of the Scientific Reports manuscript

Copies of the figure-generation scripts and their small inputs. The manuscript
sources live in `paper/`, which is not part of the public repository; these
copies are. Paths are rewritten so that every script runs from this folder
(any working directory). Figures are written next to the script.
Run with `MPLBACKEND=Agg python <script>`.

| Figure | Script | Input data |
|---|---|---|
| Fig. 1 | `figure/make_f0.py` | none (schematic) |
| Fig. 2 | `figure/make_f2.py` | `showcase/figure/sp1_crosscheck.json`, `benchmarks/sp2/`, `benchmarks/sp4_trajectory_cs.csv`, `benchmarks/sp5/core_double.txt` |
| Fig. 3a,b | `figure/make_f3.py` | `benchmarks/results/all_solvers_v130_20261209.json` |
| Fig. 4 | `figure/make_f8_precision.py` | `benchmarks/precision/steady_*.json` |
| Fig. 5 | `figure/make_f6.py` | none (schematic) |
| Fig. 6, Fig. S11 | `figure/make_f6_wer.py` | `benchmarks/stt_fp/stt_fp_compare.json`, `benchmarks/wer_splitting/results/` |
| Fig. S1 | `benchmarks/sp2/plot_sp2.py`, `benchmarks/sp2/sp2_crosssolver.py` | `benchmarks/sp2/` |
| Fig. S2 (DMI edge) | `showcase/figure/make_skyrmion_edge.py` | `showcase/figure/_mx3_edge/` (needs a Claude-SD GPU build) |
| Fig. S3 (Walker) | `showcase/figure/make_walker_cmp.py` (data: `run_walker_multi_fft.py` + `_walker_worker.py`) | `cs_velocities_multifft.json`, `_mx3_walker/` |
| Fig. S4 (SP#1) | `showcase/figure/make_sp1_cmp.py`, `make_sp1_states.py` (data: `sp1_crosscheck.py`) | `sp1_crosscheck.json` |
| Fig. S5 (SP#4) | `showcase/figure/make_sp4_cmp.py` | `benchmarks/sp4/` |
| Fig. S6 (FMR) | `showcase/figure/make_fmr.py` | `_mx3_fmr/` (needs a Claude-SD build) |
| Fig. S7 (dispersion) | `showcase/figure/make_dispersion.py` | runs Claude-SD and mumax3 (`MX3_EXE`) |
| Fig. S8 (phase diagram) | `showcase/figure/make_phase_cmp_recheck.py` (data of panels a, b: `make_phase_dyn_chunk.py`, `run_dyn_tmpl.sh`) | `benchmarks/recheck_72ab9b3/phase_dyn/`, `benchmarks/basin_audit/phase_bb_v130_mx3seed_f64.json` |
| Fig. S9 | `figure/make_f5.py` | none |
| Fig. S10 | `showcase/figure/make_mtj_mesh.py` | `showcase/figure/mtj_mesh_cache.json` (from `notebooks/32b`) |

Scripts that only plot (Figs. 1--6, S3, S4 diagram, S5, S8--S11) were re-run
from this folder on 2026-12-01; the PNGs checked (Figs. 3a, 4, 6) are
byte-identical to the manuscript figures. Figs. 3a,b,
S2, S4 (diagram) and S8 were re-run on 2026-12-11 after the switch to the v1.3.0 data; the PNGs
of Figs. S2, S4 and S8 are byte-identical to the manuscript figures. mumax3 log files are omitted.
