# Seed energy of the skx_K5_D2 case (SI L689) — 2026-12-30

Audit item B8: "the seed's (−7.47×10⁻¹⁷ J)" had no stored source.

- Command (repo root): `D:\anaconda3\python.exe benchmarks/minimizer_bench/seed_energy_20261230/seed_energy.py`
- Commit `17e9310`, branch `fix/audit-20261230`, local Windows PC, RTX 5060 Ti,
  module `build/windows-msvc-cuda/python` (float64 cuFFT, built 2026-12-30 after the last source commit).
- Setup: exactly the `eval` evaluator of `../perturb/perturb_seed.py` — 64×64×1 cells of 3 nm,
  Ms = 580 kA/m, A = 15 pJ/m, K = 0.2e6 + 5e6/7 = 9.142857e5 J/m³ (+z),
  D = 0.5e-3 + 9e-3/7 = 1.785714e-3 J/m², demag + exchange + uniaxial + interfacial DMI.
- Seed: `benchmarks/basin_audit/mumax3_NeelSkyrmion_1_m1_seed_64x64_3nm.ovf`
  (mumax3 `NeelSkyrmion(1,-1)`), and the 100 perturbed seeds `../perturb/seed_*.npy`.

Result (`seed_energy.json`): seed E = −7.474987e-17 J (demag +2.088e-17, exchange +1.735e-18,
anisotropy −9.524e-17, DMI −2.123e-18; ⟨m_z⟩ = 0.920). The 100 perturbed seeds give
−7.4749875e-17 to −7.4749873e-17 J. The SI value −7.47e-17 J holds.
