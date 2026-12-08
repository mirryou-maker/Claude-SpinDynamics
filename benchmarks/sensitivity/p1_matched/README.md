# P1 cross-code check with identical seeds and one Q estimator (2026-12-08, v1.3.0)

- `p1_matched_seed.py` — writes two seeds as OVF (`seed_cs20.ovf`: the 20 nm-radius
  m_z=-1 disk of `_p1_worker*.py`; `seed_mx10.ovf`: mumax3 `circle(20e-9)`, which is a
  DIAMETER, i.e. the 10 nm-radius seed of `skyrmion_Q.mx3`), loads them into mumax3
  (`m.LoadFile`) and Claude-SD, and relaxes with mumax3 `Minimize()`/`Relax()` and
  Claude-SD `MinimizeBBGPU`/`RelaxGPU`. Result: `p1_matched_f64.json`.
- mumax3 Q is `ext_topologicalcharge` (4th-order stencil); compare with Claude-SD
  `Q_mumax3` (`topological_charge_Q_mumax3`, same stencil), not with the default `Q`.
- `q_definition_check.py` — Claude-SD estimators evaluated on mumax3's own relaxed
  states (`q_definition_check.json`): the mumax3-stencil estimator reproduces
  mumax3's Q to 5e-8; the default 2nd-order one differs by up to 0.075.
- Earlier run of the same script (before `Q_mumax3` was recorded) gave different
  mumax3 `Minimize()` Q at two points (mx10 D/Dc=0.91: -0.868 then -4.163; cs20 1.00:
  -0.846 then -1.453): mumax3 Minimize is not run-to-run deterministic there.
