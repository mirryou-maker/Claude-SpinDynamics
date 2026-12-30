# FMR and spin-wave dispersion peak record (SI Figs. S6/S7) — 2026-12-30

Audit item B3 (`paper/review/full_audit_20261230.md`): the Claude-SD peaks behind
main L314–317 and the SI FMR / dispersion paragraphs were computed live by the
figure scripts and never stored. This folder now stores them.

- Command (repo root, Windows, local PC, RTX 5060 Ti host; CPU-only computation):
  `D:\anaconda3\python.exe benchmarks/paper_figs/scirep/showcase/figure/fmr_dispersion_peaks.py`
- Commit `17e9310`, branch `fix/audit-20261230`; module found by `micromag_locate`
  (`build/windows-msvc-cuda/python`, built 2026-12-30 after the last source commit; only
  the CPU classes `RK4Integrator`, `DemagField`, `ExchangeField` are used, as in the figure scripts).
- Outputs: `fmr_dispersion_peaks.json` (all numbers), `fmr_dispersion_peaks.log`,
  `fmr_cs_mz_timeseries.npy` (CS ⟨m_z⟩(t), 40 001 samples, 0.5 ps),
  `disp_cs_my_xt.npy` (CS m_y(x,t), 200 frames × 200 cells).
- The Claude-SD side was recomputed with the identical code and parameters as
  `paper/showcase/figure/make_fmr.py` / `make_dispersion.py` (the scripts that wrote the SI
  PNGs `paper/showcase/figure/fmr_thinfilm_refined.png`, `dispersion_cmp.png`).
  The mumax3 side was **not** rerun: it is read from the stored outputs
  `paper/showcase/figure/_mx3_fmr/fmr_thinfilm.out/table.txt` (mumax3 3.11.1, ee077035;
  the copy in `./_mx3_fmr` is the same data with CRLF line ends and gives the same peak) and
  `paper/showcase/figure/_mx3_disp/disp.out/m*.ovf` (mumax3 3.12, 6e5c98bb; 201 OVFs).

## Results

FMR (80×80×4 nm Py island, 20 ns record, Δf = 0.05 GHz):
CS peak 1.9500 GHz (bin 39), mumax3 peak 1.9500 GHz (bin 39), same bin;
infinite-film Kittel 4.011 GHz.

Dispersion (200-cell chain, 2 ns record): 99 k-columns pass the ridge rule in both codes.
CS bins 0.500 GHz (200 frames), mumax3 bins 0.4975 GHz (201 frames).
Largest deviation from the FD lattice dispersion: CS 0.36 GHz (0.72 bin), mumax3 0.26 GHz
(0.52 bin); all 99 peaks of each code lie within one bin of the FD curve.
CS vs mumax3 at the same k: same frequency at 90 of 99 k, one bin apart at the other 9
(largest 0.55 GHz, because the two frequency grids differ slightly).

## Figure attribution

SI Fig. S6 (`fmr_thinfilm_refined.png`) is made by `paper/showcase/figure/make_fmr.py`
("NB13 part B, refined") with the mumax3 run `_mx3_fmr/fmr_thinfilm.mx3`. It is the refined
version of notebook 13 part B (`notebooks/13_fmr_spectrum.py`, 20×20×1 cells of 4 nm,
B = 20 mT ∥ x, 20 ns). Notebook 48 (`notebooks/48_fmr_comparison.py`, `48_results.json`)
is the 1-cell 50 mT macrospin Larmor test and is not the source of this figure.
