# Case study: a user-style feature request implemented by an AI coding agent

**Question.** Can a coding agent, given only a researcher-style request and the
repository's own instruction file (`CLAUDE.md`), add a new physics term to
Claude-SD end to end (CPU, GPU, Python, tests) without human intervention?

**Feature.** Anisotropic interfacial DMI with separate constants Dx, Dy
(D2d-type DMI for antiskyrmions when Dx = -Dy). Requested by mumax3 users in
mumax3 GitHub issue #151 ("Anisotropic DMI", open since 2018); not present in
Claude-SD v1.3.1.

## Protocol (2026-12-16)
- Base: master `63ca55d` (v1.3.1 + docs). Isolated git worktree, own build directories.
- Agent: Claude Code subagent, model **Claude Sonnet 5.5**, fresh context (no
  knowledge of the session that launched it). It received only the request text
  (energy density, required scope: CPU + GPU + Python + FieldSumGPU + tests,
  "follow CLAUDE.md", build-tool locations, "do not ask questions").
- Caveat: the agent ran in the developers' environment, so it also saw the
  developers' global Claude Code instructions, not only the repository's `CLAUDE.md`.
- Human interventions during the run: **0**.

## Result
- Active time: 11:46:40 – 12:03:41 (**17 min**, by `date` in the agent;
  harness-reported active duration 1 044 927 ms). 79 tool calls, ~2.0×10^5 tokens.
  (The agent's own report says the build "took hours"; that is wrong: the
  build artefacts are time-stamped 11:50–11:58.)
- One commit `28a3799`: 12 files,
  +813/-6 lines. `AnisotropicInterfacialDMIField` (CPU), `AnisotropicInterfacialDMIFieldGPU`
  (CUDA kernel, `IEffectiveFieldGPU`, graph revision bumps), Python bindings,
  `examples/antiskyrmion_d2d.py`, CLAUDE.md row.
- Tests added: 6 CPU + 4 GPU (`[aniso_dmi]`): Dx=Dy equals the existing
  interfacial DMI to 1e-12 (both BC modes), field = -dE/dm by finite differences,
  GPU = CPU, FieldSumGPU + RK4IntegratorGPU run.
- Full suites after the change (agent, and **re-run independently** by the
  launching session): CPU 278/278 test cases, GPU 188/188.

## Independent verification (launching session, not the agent)
1. `aniso_dmi_ek_check.py` → `ek_check_output.txt`: interior energy density of
   imposed cycloids (exchange + DMI) versus signed wavevector k. The minimum sits at
   |k| = 1.000e8 1/m vs discrete-lattice theory 0.99917e8 (grid step 1e6), with
   w_min = -1.500e5 J/m^3 = -D^2/(4A); the sign of k flips for the y axis when
   Dy = -Dx (antiskyrmion chirality); Dy is inert for an x-cycloid (Dx = 0 gives k = 0).
2. `aniso_dmi_spiral_check.py` → `spiral_relax_output_10ns.txt`: damped relaxation
   of 1-D chains. Chirality is correct in every case and x/y results mirror each
   other, but the period depends on the seed (twists leave a free-ended chain only at
   the ends, so the chains stay metastable); not used as a period test.

## Not done
- Merged into master via pull request #15 (merge commit `e1053e5`); the agent commit is `28a3799`, followed by `a7889fb`, which moved the agent report from the repo root to this folder. Not part of release v1.3.1.
- No mx3 keyword, no per-cell D on GPU (agent's stated choices).
- One feature, one agent run: this shows feasibility, not a success rate.
