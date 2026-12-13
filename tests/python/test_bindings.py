"""Fast CPU-only tests for the Python binding surface + utility layer.

The C++ suite (232 cases) covers the physics; these cover what it cannot — the
pybind11 boundary, the NumPy bridge, file I/O round-trips, and the pure-Python
utilities in python/micromag/. Everything here must run in seconds without a
GPU (GPU-only APIs are exercised only for graceful-absence).
"""
import math
import os
import tempfile

import numpy as np
import pytest

import micromag as mm


# ---------------------------------------------------------------------------
# Core types
# ---------------------------------------------------------------------------
def test_grid_basics():
    g = mm.StructuredGrid(8, 4, 2, 2e-9, 3e-9, 4e-9)
    assert (g.nx, g.ny, g.nz) == (8, 4, 2)
    assert g.size == 8 * 4 * 2
    assert g.dx == pytest.approx(2e-9)


def test_vec3_and_material():
    v = mm.Vec3(1.0, 2.0, 3.0)
    assert (v.x, v.y, v.z) == (1.0, 2.0, 3.0)
    py = mm.Material.permalloy()
    assert py.Ms == pytest.approx(8.0e5, rel=0.2)
    assert py.A_exchange > 0


def test_field_set_uniform_and_indexing():
    g = mm.StructuredGrid(4, 4, 1, 5e-9, 5e-9, 5e-9)
    m = mm.VectorField3D(g)
    m.set_uniform(mm.Vec3(0, 0, 1))
    assert m[0].z == 1.0
    m[3] = mm.Vec3(1, 0, 0)          # __setitem__
    assert m[3].x == 1.0 and m[3].z == 0.0


# ---------------------------------------------------------------------------
# NumPy bridge
# ---------------------------------------------------------------------------
def test_to_from_numpy_roundtrip():
    g = mm.StructuredGrid(6, 5, 2, 5e-9, 5e-9, 5e-9)
    m = mm.VectorField3D(g)
    rng = np.random.default_rng(42)
    arr = rng.normal(size=(2, 5, 6, 3))
    arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
    mm.from_numpy(m, arr)
    back = np.asarray(mm.to_numpy(m))
    assert back.shape == (2, 5, 6, 3)
    np.testing.assert_allclose(back, arr, atol=1e-14)


def test_from_numpy_rejects_bad_shape():
    g = mm.StructuredGrid(4, 4, 1, 5e-9, 5e-9, 5e-9)
    m = mm.VectorField3D(g)
    with pytest.raises(Exception):
        mm.from_numpy(m, np.zeros((4, 4, 3)))      # missing z axis


def test_normalize_field():
    g = mm.StructuredGrid(4, 4, 1, 5e-9, 5e-9, 5e-9)
    m = mm.VectorField3D(g)
    m.set_uniform(mm.Vec3(3.0, 4.0, 0.0))          # |m| = 5
    mm.normalize_field(m)
    norms = np.linalg.norm(np.asarray(mm.to_numpy(m)).reshape(-1, 3), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Physics smoke (fast): fields, energy, one integrator step
# ---------------------------------------------------------------------------
def test_zeeman_energy_sign():
    """E_zeeman = -mu0*Ms*(m . H)*V < 0 when m || H."""
    g = mm.StructuredGrid(4, 4, 1, 5e-9, 5e-9, 5e-9)
    mat = mm.Material.permalloy()
    m = mm.VectorField3D(g)
    m.set_uniform(mm.Vec3(0, 0, 1))
    zee = mm.ZeemanField(mm.Vec3(0, 0, 1e5))
    heff = mm.EffectiveFieldSum()
    heff.add(zee)
    assert heff.total_energy(m, mat) < 0


def test_rk4_step_preserves_norm():
    g = mm.StructuredGrid(8, 8, 1, 5e-9, 5e-9, 5e-9)
    mat = mm.Material.permalloy()
    m = mm.VectorField3D(g)
    m.set_uniform(mm.Vec3(1, 0.2, 0.1))
    m.normalize()
    heff = mm.EffectiveFieldSum()
    heff.add(mm.ExchangeField())
    heff.add(mm.ZeemanField(mm.Vec3(0, 0, 8e4)))
    rk4 = mm.RK4Integrator(1e-13)
    for _ in range(20):
        rk4.step(m, mat, heff)
    norms = np.linalg.norm(np.asarray(mm.to_numpy(m)).reshape(-1, 3), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_demag_uniform_thin_film():
    """Uniformly magnetized flat film: H_demag ~ -Ms*mz (N_zz -> 1)."""
    g = mm.StructuredGrid(32, 32, 1, 5e-9, 5e-9, 5e-9)
    mat = mm.Material.permalloy()
    m = mm.VectorField3D(g)
    m.set_uniform(mm.Vec3(0, 0, 1))
    demag = mm.DemagField(g)
    H = mm.VectorField3D(g)
    H.set_uniform(mm.Vec3(0, 0, 0))
    demag.accumulate(m, mat, H)
    hz_centre = H[g.size // 2].z
    assert hz_centre < -0.6 * mat.Ms          # mostly -Ms, edge effects allowed


def test_skyrmion_topological_charge():
    g = mm.StructuredGrid(40, 40, 1, 4e-9, 4e-9, 4e-9)
    m = mm.neel_skyrmion(g, 30e-9, charge=1, pol=-1)
    Q = mm.topological_charge_Q(m)
    assert abs(abs(Q) - 1.0) < 0.2


# ---------------------------------------------------------------------------
# I/O round-trips
# ---------------------------------------------------------------------------
def test_ovf_roundtrip(tmp_path):
    g = mm.StructuredGrid(8, 4, 2, 5e-9, 5e-9, 5e-9)
    m = mm.uniform_mag(g, mm.Vec3(0.6, 0.0, 0.8))
    path = str(tmp_path / "m.ovf")
    mm.save_ovf(path, m)
    m2 = mm.load_ovf(path)
    np.testing.assert_allclose(np.asarray(mm.to_numpy(m2)),
                               np.asarray(mm.to_numpy(m)), atol=1e-6)


def test_profile_roundtrip(tmp_path):
    g = mm.StructuredGrid(16, 4, 1, 5e-9, 5e-9, 5e-9)
    m = mm.uniform_mag(g, mm.Vec3(0, 0, 1))
    path = str(tmp_path / "prof.csv")
    mm.save_profile(m, path, component="z", axis=0)
    pos, vals = mm.load_profile(path)
    assert len(pos) == 16
    np.testing.assert_allclose(vals, 1.0, atol=1e-9)


def test_vtk_write(tmp_path):
    g = mm.StructuredGrid(4, 4, 2, 5e-9, 5e-9, 5e-9)
    m = mm.uniform_mag(g, mm.Vec3(1, 0, 0))
    path = str(tmp_path / "m.vtk")
    mm.write_vtk_legacy(path, m, "m")
    assert os.path.getsize(path) > 100


# ---------------------------------------------------------------------------
# Geometry / per-cell materials
# ---------------------------------------------------------------------------
def test_geom_mask_rect():
    g = mm.StructuredGrid(10, 10, 1, 5e-9, 5e-9, 5e-9)
    m = mm.uniform_mag(g, mm.Vec3(0, 0, 1))
    m.apply_mask(mm.rect(g, 25e-9, 50e-9))     # centered 25x50 nm region
    arr = np.asarray(mm.to_numpy(m))[0, :, :, 2]
    assert arr[:, 4:6].min() > 0.9             # centre columns: kept
    assert abs(arr[:, 0]).max() < 1e-12        # edge columns: zeroed
    assert abs(arr[:, -1]).max() < 1e-12


def test_material_field_percell():
    g = mm.StructuredGrid(4, 4, 1, 5e-9, 5e-9, 5e-9)
    matf = mm.MaterialField3D(g, mm.Material.permalloy())
    co = mm.Material.cobalt()
    matf[0] = co
    assert matf.Ms_field[0] == pytest.approx(co.Ms, rel=1e-6)
    assert matf.Ms_field[1] == pytest.approx(mm.Material.permalloy().Ms, rel=1e-6)


# ---------------------------------------------------------------------------
# Utility layer (pure Python)
# ---------------------------------------------------------------------------
def test_parameter_sweep_serial():
    res = mm.parameter_sweep(lambda D, K: D * K,
                             {"D": [1.0, 2.0], "K": [10.0, 20.0]}, n_jobs=1)
    vals = sorted(r["result"] for r in res)
    assert vals == [10.0, 20.0, 20.0, 40.0]


def test_recommend_integrator_runs():
    mat = mm.Material.permalloy(); mat.alpha = 0.5
    rec = mm.recommend_integrator(mat, T_K=0.0, goal="relax", verbose=False)
    assert isinstance(rec, dict) and "integrator" in rec


@pytest.mark.parametrize("kw, integ, mx3, idx", [
    (dict(T_K=0.0, goal="relax"),               "RelaxGPU",          "Relax()",      None),
    (dict(T_K=0.0, goal="converge"),            "RelaxGPU",          "Relax()",      None),
    (dict(T_K=0.0, goal="minimize"),            "MinimizeBBGPU",     "Minimize()",   None),
    (dict(T_K=300.0),                           "DepondtMertensGPU", "SetSolver(2)", 2),
    (dict(T_K=300.0, spin_torque=True),         "HeunIntegratorGPU", "SetSolver(2)", 2),
    (dict(T_K=300.0, goal="minimize"),          "DepondtMertensGPU", "SetSolver(2)", 2),
])
def test_recommend_integrator_rules(kw, integ, mx3, idx):
    mat = mm.Material.permalloy(); mat.alpha = 0.02
    rec = mm.recommend_integrator(mat, verbose=False, **kw)
    assert rec["integrator"] == integ
    assert rec["mumax3"] == mx3
    assert rec["mumax_solver"] == idx


@pytest.mark.parametrize("alpha, dt, integ, idx", [
    (0.5,  None,  "HeunIntegratorGPU", 2),   # overdamped
    (0.1,  None,  "RK4IntegratorGPU",  4),   # moderate, no dt
    (0.1,  1e-13, "HeunIntegratorGPU", 2),   # moderate, small phase error
    (0.1,  1e-11, "RK4IntegratorGPU",  4),   # moderate, large phase error
    (0.01, None,  "RK45IntegratorGPU", 5),   # low damping
])
def test_recommend_integrator_dynamics(alpha, dt, integ, idx):
    mat = mm.Material.permalloy(); mat.alpha = alpha
    rec = mm.recommend_integrator(mat, T_K=0.0, goal="dynamics", dt=dt,
                                  verbose=False)
    assert rec["integrator"] == integ
    assert rec["mumax_solver"] == idx and rec["mumax3"] == f"SetSolver({idx})"


def test_recommend_integrator_uses_solver_gamma():
    """Phase-error estimate uses the solvers' gamma_0, not mumax3's 1.7595e11."""
    import math
    mat = mm.Material.permalloy(); mat.alpha = 0.1
    dt, B = 1e-13, 0.1
    rec = mm.recommend_integrator(mat, T_K=0.0, goal="dynamics", dt=dt,
                                  B_eff_T=B, verbose=False)
    expect = math.degrees((mm.gamma_0 * B) ** 3 * dt ** 2 * 1e-9 / 6.0)
    assert rec["phase_err_deg"] == pytest.approx(expect, rel=1e-12)


def test_recommend_integrator_minimize_is_bb_not_cg():
    """mumax3 Minimize() is Barzilai-Borwein steepest descent, not CG."""
    mat = mm.Material.permalloy()
    rec = mm.recommend_integrator(mat, T_K=0.0, goal="minimize", verbose=False)
    text = (rec["reason"] + rec["warning"]).lower()
    assert "barzilai" in text
    assert "conjugate" not in text
    assert "MinimizeBBGPU" in rec["usage"]


# ---------------------------------------------------------------------------
# Barzilai-Borwein minimiser (mumax3 Minimize())
# ---------------------------------------------------------------------------
def _single_cell(direction=(1.0, 0.0, 0.2)):
    g = mm.StructuredGrid(1, 1, 1, 5e-9, 5e-9, 5e-9)
    m = mm.VectorField3D(g)
    m.set_uniform(mm.Vec3(*direction))
    m.normalize()
    heff = mm.EffectiveFieldSum()
    heff.add(mm.ZeemanField(mm.Vec3(0.0, 1e5, 0.0)))
    return g, m, heff


def test_minimize_bb_options_defaults():
    o = mm.MinimizeBBOptions()
    assert o.stop_max_dm == pytest.approx(1e-6)
    assert o.samples == 10
    assert o.h_init == pytest.approx(4e-7 * math.pi * 1e-4, rel=1e-12, abs=0)   # 1e-4 /T in m/A
    o2 = mm.MinimizeBBOptions(stop_max_dm=1e-5, samples=4, record_history=True)
    assert o2.samples == 4 and o2.record_history


def test_minimize_bb_cpu_converges():
    g, m, heff = _single_cell()
    mat = mm.Material.permalloy()
    res = mm.minimize_bb(m, mat, heff, mm.MinimizeBBOptions(record_history=True))
    assert isinstance(res, mm.MinimizeBBResult)
    assert res.converged and res.steps >= 10
    assert res.window_max_dm <= 1e-6
    assert m[0].y > 1 - 1e-9
    assert len(res.history) == res.steps
    assert res.history[0].h_used == pytest.approx(4e-7 * math.pi * 1e-4, rel=1e-12, abs=0)


def test_minimize_bb_samples_honoured():
    g, m, heff = _single_cell()
    res = mm.minimize_bb(m, mm.Material.permalloy(), heff,
                         mm.MinimizeBBOptions(stop_max_dm=10.0, samples=7))
    assert res.converged and res.steps == 7


def _mx3_engine(src, gpu=False):
    from micromag import mx3
    it = mx3.Interpreter(mx3.Engine(gpu=gpu, outdir=tempfile.mkdtemp()))
    it.run_source(src)
    return it.eng


_MX3_BASE = """
SetGridSize(4, 4, 1)
SetCellSize(5e-9, 5e-9, 3e-9)
Msat = 800e3
Aex = 13e-12
m = uniform(1, 0.2, 0)
B_ext = vector(0, 0.1, 0)
"""


def test_mx3_minimize_uses_bb_and_honours_minimizer_stop():
    e = _mx3_engine(_MX3_BASE + "MinimizerStop = 10\nMinimizerSamples = 3\nminimize()\n")
    assert e.minimizer_stop == 10.0 and e.minimizer_samples == 3
    assert e.minimize_steps == 3 and e.minimize_converged

    e2 = _mx3_engine(_MX3_BASE + "minimize()\n")
    assert e2.minimize_converged and e2.minimize_steps > 3
    assert e2.m[0].y > 0.99


@pytest.mark.skipif(not hasattr(mm, "MinimizeBBGPU"),
                    reason="GPU module not built")
def test_mx3_minimize_gpu_uses_bb_and_honours_minimizer_stop():
    """GPU mx3 path (open BC) goes through MinimizeBBGPU, same as the CPU path."""
    e = _mx3_engine(_MX3_BASE + "MinimizerStop = 10\nMinimizerSamples = 3\nminimize()\n",
                    gpu=True)
    assert e.minimize_steps == 3 and e.minimize_converged

    e2 = _mx3_engine(_MX3_BASE + "minimize()\n", gpu=True)
    assert e2.minimize_converged and e2.minimize_steps > 3
    assert e2.m[0].y > 0.99


@pytest.mark.skipif(not hasattr(mm, "MinimizeBBGPU"), reason="GPU module not built")
def test_mx3_relax_gpu_reports_status():
    """GPU relax() records steps/convergence; RelaxGPU exposes stall-stop state."""
    e = _mx3_engine(_MX3_BASE + "relax()\n", gpu=True)
    assert e.relax_converged is True and e.relax_steps >= 0
    assert e.m[0].y > 0.99
    opts = mm.RelaxGPUOptions()
    assert opts.stall_checks == (50 if mm.gpu_float32() else 0)


@pytest.mark.skipif(not hasattr(mm, "MinimizeBBGPU"), reason="GPU module not built")
def test_mx3_gpu_energy_after_relax_includes_demag():
    """E_total after a GPU relax()/minimize() must include demag (the solver's
    stream used to be destroyed under the fields -> demag term silently 0)."""
    for cmd in ("relax()", "minimize()"):
        e = _mx3_engine(_MX3_BASE + cmd + "\n", gpu=True)
        e_tot = e.field_energy("total")
        e_dem = e.field_energy("demag")
        assert math.isfinite(e_tot) and math.isfinite(e_dem)
        assert e_dem > 0.0
        fresh = mm.DemagFieldGPU(e.grid).energy(e.m, e.mat)
        assert e_dem == pytest.approx(fresh, rel=1e-5, abs=0)


def test_mx3_minimize_energy_guard(capsys):
    """minimize() flags a final energy above the starting one (BB can stop on a
    saddle); a normal descent does not trip it."""
    e = _mx3_engine(_MX3_BASE + "minimize()\n", gpu=False)
    assert e.minimize_energy_rose is False
    vals = iter([0.0, 1.0])
    e.field_energy = lambda which: next(vals)       # start 0 J, end 1 J
    capsys.readouterr()
    e.minimize()
    assert e.minimize_energy_rose is True
    out = capsys.readouterr()
    assert "energy rose" in (out.out + out.err)


_MX3_REGIONS = """
SetGridSize(16, 16, 1)
SetCellSize(4e-9, 4e-9, 5e-9)
Msat = 800e3
Aex = 13e-12
defregion(1, circle(32e-9))
m = uniform(1, 0, 0)
m.SetRegion(1, uniform(0, 0, 1))
Msat.SetRegion(1, 400e3)
Ku1.SetRegion(1, 5e5)
anisU.SetRegion(1, vector(0, 0, 1))
"""


@pytest.mark.skipif(not hasattr(mm, "MinimizeBBGPU"), reason="GPU module not built")
def test_mx3_gpu_region_msat_matches_cpu():
    """Msat.SetRegion reaches the GPU demag (per-cell Ms) and region-only Ku1
    is part of E_total: GPU energies equal the CPU ones on the same state."""
    src = _MX3_REGIONS.replace("uniform(0, 0, 1))", "uniform(1, 0, 1))")  # tilt: E_anis != 0
    cpu = _mx3_engine(src, gpu=False)
    gpu = _mx3_engine(src, gpu=True)
    gpu.m = cpu.m                       # same state for both evaluators
    for term in ("demag", "exch", "anis", "total"):
        assert gpu.field_energy(term) == pytest.approx(cpu.field_energy(term), rel=1e-4 if mm.gpu_float32() else 1e-6, abs=0), term
    assert cpu.field_energy("anis") != 0.0


def test_mx3_skyrmion_seed_follows_mumax3():
    """NeelSkyrmion/BlochSkyrmion are seeded as in mumax3 engine/config.go
    (core = pol, |Q| ~ 1), no longer as uniform +z."""
    base = "SetGridSize(64, 64, 1)\nSetCellSize(1e-9, 1e-9, 1e-9)\nMsat = 5.8e5\nAex = 15e-12\n"
    for kind in ("NeelSkyrmion", "BlochSkyrmion"):
        for pol in (1, -1):
            e = _mx3_engine(base + f"m = {kind}(1, {pol})\n")
            arr = mm.to_numpy(e.m).reshape(64, 64, 3)
            assert np.sign(arr[32, 32, 2]) == pol           # core
            assert np.sign(arr[0, 0, 2]) == -pol            # far field
            assert abs(mm.topological_charge_Q(e.m)) > 0.8


def test_mx3_minimize_method_descent_keeps_old_path():
    e = _mx3_engine(_MX3_BASE + 'MinimizeMethod = "descent"\nminimize()\n')
    assert e.minimize_method == "descent"
    assert e.minimize_steps is None        # BB path not taken


def test_recommend_integrator_bad_goal():
    mat = mm.Material.permalloy()
    with pytest.raises(ValueError):
        mm.recommend_integrator(mat, goal="anneal", verbose=False)


def test_bloch_dw_width():
    """Analytic tanh wall must be measured at ~ its own width."""
    g = mm.StructuredGrid(200, 1, 1, 1e-9, 1e-9, 1e-9)
    lam_true = 10e-9
    x0 = 100e-9
    m = mm.VectorField3D(g)
    arr = np.zeros((1, 1, 200, 3))
    x = (np.arange(200) + 0.5) * 1e-9
    arr[0, 0, :, 2] = np.tanh((x - x0) / lam_true)
    arr[0, 0, :, 1] = 1.0 / np.cosh((x - x0) / lam_true)
    mm.from_numpy(m, arr)
    lam, x_meas = mm.bloch_dw_width(m, axis=0, comp=2)
    # Lilley definition: lambda = pi / max|dm_z/dx| = pi * lambda_tanh
    assert lam == pytest.approx(math.pi * lam_true, rel=0.15)
    assert x_meas == pytest.approx(x0, abs=3e-9)


# ---------------------------------------------------------------------------
# GPU absence handling
# ---------------------------------------------------------------------------
def test_cuda_flag_is_bool():
    assert isinstance(mm.cuda_available(), bool)


@pytest.mark.skipif(not hasattr(mm, "DemagFieldGPU"),
                    reason="CPU-only build: GPU classes not exported")
def test_gpu_classes_present_when_cuda():
    assert mm.cuda_available()


@pytest.mark.skipif(not hasattr(mm, "MinimizeBBGPU"), reason="GPU module not built")
def test_mx3_gpu_setgeom_minimize_matches_cpu():
    """setgeom on GPU: minimize() masks the empty cells (m = 0 there) and
    reaches the CPU state; run() refuses instead of producing NaN."""
    src = ("SetGridSize(32, 32, 1)\nSetCellSize(4e-9, 4e-9, 4e-9)\nMsat = 800e3\n"
           "Aex = 13e-12\nsetgeom(circle(100e-9))\nm = vortex(1, 1)\nminimize()\n")
    cpu = _mx3_engine(src, gpu=False)
    gpu = _mx3_engine(src, gpu=True)
    a = mm.to_numpy(cpu.m).reshape(-1, 3)
    b = mm.to_numpy(gpu.m).reshape(-1, 3)
    outside = np.linalg.norm(a, axis=1) < 0.5
    assert outside.any() and np.all(np.linalg.norm(b[outside], axis=1) == 0.0)
    assert np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))) < 1e-3
    # run() is refused: an error by default; in lenient mode the statement is
    # skipped and the state stays finite and unchanged.
    from micromag import mx3
    with pytest.raises(mx3.Mx3Error, match="CPU backend"):
        _mx3_engine(src + "run(1e-12)\n", gpu=True)
    it = mx3.Interpreter(mx3.Engine(gpu=True, outdir=tempfile.mkdtemp(), strict=False))
    it.run_source(src + "run(1e-12)\n")
    e = it.eng
    c = mm.to_numpy(e.m).reshape(-1, 3)
    assert np.all(np.isfinite(c)) and e.t == 0.0
    assert np.array_equal(c, b)
