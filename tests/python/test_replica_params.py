"""Smoke tests for the F2 per-replica material-parameter Python API.

GPU-only (skipped on CPU builds); the physics is verified by the C++
[replica_params] suite (tests/test_replica_params_gpu.cpp).
"""
import numpy as np
import pytest

import micromag as mm

pytestmark = pytest.mark.skipif(
    not getattr(mm, "cuda_available", lambda: False)()
    or not hasattr(mm, "BatchedMacrospinGPU"),
    reason="GPU build required")


def test_macrospin_setters_roundtrip_and_bitwise():
    cfg = mm.BatchedMacrospinConfig()
    R = 8
    a = mm.BatchedMacrospinGPU(R, cfg, 1e-13, 5)
    b = mm.BatchedMacrospinGPU(R, cfg, 1e-13, 5)
    b.set_Ms([cfg.Ms] * R); b.set_K1(np.full(R, cfg.K1)); b.set_alpha([cfg.alpha] * R)
    b.set_d_free([cfg.d_free] * R); b.set_V([cfg.V] * R)
    b.set_easy_axis(np.tile([0.0, 0.0, 1.0], (R, 1)))
    for x in (a, b):
        x.set_J([1e11] * R); x.set_T([300.0] * R); x.run(500)
    assert a.get_state() == b.get_state()
    assert b.K1_r == pytest.approx([cfg.K1] * R)
    b.set_easy_axis([0, 0, 2] * R)
    assert b.easy_r[2] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        b.set_Ms([1e6] * (R - 1))
    with pytest.raises(ValueError):
        b.set_alpha([-0.1] * R)


def test_llg_setters():
    g = mm.StructuredGrid(4, 4, 1, 2e-9, 2e-9, 1e-9)
    b = mm.BatchedLLGGPU(2, g, mm.BatchedLLGConfig(), 1e-14, 1)
    b.enable_demag()
    b.set_Ms([8e5, 9e5]); b.set_K1([1e5, 2e5]); b.set_alpha([0.02, 0.03])
    b.set_d_free([1e-9, 2e-9]); b.set_easy_axis(np.array([[0, 0, 1], [0.1, 0, 1]]))
    b.set_rng_offset(0)
    b.run(10)
    assert b.Ms_r == pytest.approx([8e5, 9e5])
    assert not hasattr(b, "set_V")
