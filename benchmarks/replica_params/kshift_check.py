"""Sanity check for the demo: P_sw(J/Jc0) of a UNIFORM K shift (all replicas K = f*K0,
f = 0.85, 1.0, 1.15; 2000 trials, seed 5). Shows how strongly the curve moves with K in
this regime (it moves ~0.1 Jc0 per 15 %), which bounds the visible effect of a K spread.
Columns: f, then P_sw at J/Jc0 = 0.8, 0.9, ..., 2.4."""
import sys, math
sys.path.insert(0, r"D:/Claude-Code-R/Claude-SpinDynamics/benchmarks/replica_params")
import os
os.environ["MICROMAG_ROOT"] = r"D:/Claude-Code-R/Claude-SD-f2"
import numpy as np
import run_demo as d
mm = d.mm
V = math.pi * (d.DIAM / 2) ** 2 * d.D_FREE
K0 = d.DELTA0 * d.KB * d.T_K / V
Jc = d.jc0(K0)
jr = np.round(np.linspace(0.8, 2.4, 17), 3); tr = 2000; R = len(jr) * tr
cfg = mm.BatchedMacrospinConfig()
cfg.Ms, cfg.alpha, cfg.V, cfg.K1 = d.MS, d.ALPHA, V, K0
cfg.d_free, cfg.P, cfg.Lambda = d.D_FREE, d.P_POL, 1.0
for f in (0.85, 1.0, 1.15):
    b = mm.BatchedMacrospinGPU(R, cfg, 1e-13, 5)
    b.set_K1([K0 * f] * R); b.set_T([300.0] * R); b.set_J([0.0] * R)
    b.run(10000); b.enable_retire(-0.5); b.set_J(list(np.repeat(jr * Jc, tr))); b.run(50000)
    sw = (np.array(b.get_reason()) == 1).reshape(len(jr), tr).mean(1)
    print(f, " ".join(f"{p:.3f}" for p in sw))
