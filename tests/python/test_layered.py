"""Smoke tests for the non-uniform layer thickness (Method A) Python API.

CPU-only; the physics is verified by the C++ [layered] suite.
"""
import numpy as np
import pytest

import micromag as mm


def test_layered_grid_properties():
    g = mm.StructuredGrid.layered(4, 3, 2e-9, 2e-9, [1e-9, 3e-9])
    assert (g.nx, g.ny, g.nz) == (4, 3, 2)
    assert not g.is_uniform_z
    assert g.dz_layers == pytest.approx([1e-9, 3e-9])
    assert g.dz_k(1) == pytest.approx(3e-9)
    assert g.z_lower(1) == pytest.approx(1e-9)
    assert g.z_lower(2) == pytest.approx(4e-9)
    assert g.cell_center(0, 0, 1).z == pytest.approx(2.5e-9)
    assert g.cell_volume_layer(1) == pytest.approx(12e-27, rel=1e-9, abs=0)
    assert g.total_volume == pytest.approx(4 * 3 * 4e-9 * 4e-27 / 1e-9, rel=1e-9, abs=0)
    # scalar dz / cell_volume are undefined on a layered grid → raise
    with pytest.raises(RuntimeError):
        _ = g.dz
    with pytest.raises(RuntimeError):
        _ = g.cell_volume
    # overloaded constructor; equal layers give a uniform grid
    g2 = mm.StructuredGrid(4, 3, 2e-9, 2e-9, [2e-9, 2e-9])
    assert g2.is_uniform_z and g2.dz == pytest.approx(2e-9)
    with pytest.raises(ValueError):
        mm.StructuredGrid.layered(4, 3, 2e-9, 2e-9, [1e-9, -1e-9])


def test_layered_demag_matches_fine_grid_average():
    nx, ny, h = 6, 5, 1e-9
    gl = mm.StructuredGrid.layered(nx, ny, 2e-9, 2e-9, [3 * h, h])
    gf = mm.StructuredGrid(nx, ny, 4, 2e-9, 2e-9, h)
    mat = mm.Material.permalloy()
    rng = np.random.default_rng(1)
    a = rng.normal(size=(2, ny, nx, 3))
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    ml, mf = mm.VectorField3D(gl), mm.VectorField3D(gf)
    mm.from_numpy(ml, a)
    mm.from_numpy(mf, np.concatenate([a[[0, 0, 0]], a[[1]]], axis=0))
    Hl, Hf = mm.VectorField3D(gl), mm.VectorField3D(gf)
    Hl.set_uniform(mm.Vec3(0, 0, 0)); Hf.set_uniform(mm.Vec3(0, 0, 0))
    mm.DemagField(gl).accumulate(ml, mat, Hl)
    mm.DemagField(gf).accumulate(mf, mat, Hf)
    hl, hf = mm.to_numpy(Hl), mm.to_numpy(Hf)
    havg = np.stack([hf[0:3].mean(axis=0), hf[3]])
    assert np.max(np.abs(hl - havg)) / np.max(np.abs(havg)) < 1e-10


def test_layered_mean_magnetization_is_thickness_weighted():
    g = mm.StructuredGrid.layered(2, 2, 2e-9, 2e-9, [1e-9, 3e-9])
    m = mm.VectorField3D(g)
    arr = np.zeros((2, 2, 2, 3))
    arr[0, ..., 2] = 1.0     # 1 nm layer along z
    arr[1, ..., 0] = 1.0     # 3 nm layer along x
    mm.from_numpy(m, arr)
    mx, my, mz = mm.mean_magnetization(m)
    assert mx == pytest.approx(0.75) and mz == pytest.approx(0.25)


def test_demag_far_field_switch_api():
    # Global switch (demag_tensor.hpp): default 8, 0 = legacy pure Newell.
    rho0 = mm.demag_far_field_rho()
    assert rho0 == pytest.approx(8.0)
    g = mm.StructuredGrid(48, 32, 1, 4e-9, 4e-9, 1e-9)
    try:
        mm.set_demag_far_field_rho(0.0)
        assert mm.DemagField(g).far_field_rho == 0.0
    finally:
        mm.set_demag_far_field_rho(rho0)
    assert mm.DemagField(g).far_field_rho == pytest.approx(8.0)
    # Far element (rho ~ 300): legacy Newell is cancellation-limited, the
    # switched tensor is the accurate dipole quadrature.
    legacy = np.array(mm.demag_pair_tensor(300, 40, 0, 1e-9, 1e-9, 1e-9, 0.0))
    new = np.array(mm.demag_pair_tensor(300, 40, 0, 1e-9, 1e-9, 1e-9, 8.0))
    r = np.array([300.0, 40.0, 0.0])
    d = np.linalg.norm(r)
    dip = (np.eye(3) / d**3 - 3 * np.outer(r, r) / d**5) / (4 * np.pi)   # point dipole, V = 1
    dip6 = np.array([dip[0, 0], dip[1, 1], dip[2, 2], dip[0, 1], dip[0, 2], dip[1, 2]])
    assert np.max(np.abs(new - dip6)) / np.max(np.abs(dip6)) < 1e-4    # finite-size ~ (1/R)^2
    assert np.max(np.abs(legacy - new)) / np.max(np.abs(new)) > 1e-6     # legacy noise


@pytest.mark.skipif(not hasattr(mm, "BatchedLLGGPU"), reason="GPU build only")
def test_batched_llg_accepts_layered_grid():
    g = mm.StructuredGrid.layered(4, 4, 3e-9, 3e-9, [1e-9, 2e-9])
    cfg = mm.BatchedLLGConfig()
    cfg.Ms = 1e6; cfg.K1 = 1e6; cfg.A = 1.5e-11
    b = mm.BatchedLLGGPU(8, g, cfg, 5e-15, seed=1)
    b.enable_demag()
    assert b.demag_enabled and b.N == 32
    b.set_J([0.0] * 8); b.set_T([0.0] * 8)
    b.set_uniform(0, 0, 1)
    b.run(10)
    avg = np.array(b.get_avg_m()).reshape(8, 3)
    assert np.allclose(avg[:, 2], 1.0, atol=1e-6)
