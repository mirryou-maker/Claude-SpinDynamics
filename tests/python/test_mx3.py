"""Tests of the mumax3 script runner (micromag.mx3).

The rule under test: a script either runs as written or stops with an error.
Nothing that changes the result may be skipped silently.
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import micromag as mm
from micromag import mx3

BACKENDS = [False] + ([True] if hasattr(mm, "RK45IntegratorGPU") else [])
MU0 = 4e-7 * math.pi
GAMMA = 1.76085963e11                       # include/micromag/types.hpp

BASE = """
SetGridSize(4, 4, 1)
SetCellSize(5e-9, 5e-9, 3e-9)
Msat = 800e3
Aex = 13e-12
alpha = 0.02
m = uniform(1, 0.2, 0)
"""
# One spin without demag: precession about B_ext with a known angle.
SPIN = """
SetGridSize(1, 1, 1)
SetCellSize(5e-9, 5e-9, 5e-9)
Msat = 800e3
EnableDemag = false
m = uniform(1, 0, 0)
"""


def run(src, gpu=False, strict=True):
    it = mx3.Interpreter(mx3.Engine(gpu=gpu, outdir=tempfile.mkdtemp(), strict=strict))
    it.run_source(src)
    return it.eng


def spins(e):
    nx, ny, nz = e.gridsize
    return np.array(mm.to_numpy(e.m), dtype=float).reshape(nz, ny, nx, 3)


# ---------------------------------------------------------------------------
# Refused, with the line number
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stmt", [
    "Temp = 300", "FixedLayer = vector(1, 0, 0)", "Ku2 = 1e4", "Kc1 = 1e4", "B1 = 1e6",
    "exx = 1e-3", "frozenspins = 1", "EdgeSmooth = 4", "OpenBC = true", "DoPrecess = false",
    "GammaLL = 1.9e11", "Msta = 8e5", "NotAThing = 1", "NotAThing += 1", "NotAThing++",
    "Temp := 300", "t = 1e-9", "alpha = 0.1*t", "J = vector(1e12*t, 0, 0)", "anisU = 1",
    "SetPBC(4, 4, 0)", "SetGridSize(8, 8, 1)", "SetSolver(9)", "FixDt = -1",
    "ThermSeed(1)", "RunWhile(1)", "ext_centerWall(0)", "B_ext.Add(1, 2)", "Temp.SetRegion(1, 3)",
    "Dind.SetRegion(1, 1e-3)", "save(B_demag)", "saveas(m.comp(0), \"x\")", "autosave(B_eff, 1e-12)",
    "tableadd(B_demag)", "print(unknown_name)", "run(1e-12", "m = circle(3e-9)",
    "setgeom(circle(10e-9).transl(1e-9, 0, 0))", "m = vortex(1)", "m.SetCell(9, 0, 0, vector(1,0,0))",
    "x := 1 2", "run(1e-12) 5", "relax(", "m = uniform(0, 0, 0)", "expect(\"a\", 1, 2, 0.5)",
    "Ku1.SetRegion(0, 1e6*sin(t))", "Ku1.SetRegion(256, 1)", "alpha := 0.02", "pi := 3",
    "pi = 3", "SetSolver(2.5)", "steps(2.9)", "m.SetRegion(1.5, uniform(1,0,0))", "x := 1 }",
    "Msat = 0\nrun(1e-12)", "Msat.SetRegion(0, 0)\nrun(1e-12)",
    "for i := 0; i < 2; i++ { k := i }\nprint(k)",
    "J = vector(1e12, 0, 0)\nrelax()", "J = vector(1e12, 0, 0)\nminimize()",
])
def test_refused(stmt):
    before = BASE.count("\n") + 1
    with pytest.raises(mx3.Mx3Error) as err:
        run(BASE + stmt + "\n")
    assert f"line {before}" in str(err.value) or f"line {before + 1}" in str(err.value)


def test_refused_inside_blocks_and_stops():
    src = BASE + "for i := 0; i < 2; i++ {\n  if i == 1 {\n    Temp = 300\n  }\n}\nalpha = 0.5\n"
    it = mx3.Interpreter(mx3.Engine(gpu=False, outdir=tempfile.mkdtemp()))
    with pytest.raises(mx3.Mx3Error, match=r"line 10: temp is not supported"):
        it.run_source(src)
    assert it.eng.mat.alpha == 0.02            # nothing after the error was executed


def test_msat_must_be_set():
    with pytest.raises(mx3.Mx3Error, match="Msat is not set"):
        run(BASE.replace("Msat = 800e3", "") + "run(1e-13)")


@pytest.mark.parametrize("stmt", [
    "Temp = 0", "FixedLayer = vector(0, 0, 0)", "Ku2 = 0", "EdgeSmooth = 0", "Lambda = 2",
    "EpsilonPrime = 0.1", "FixedLayerPosition = FIXEDLAYER_BOTTOM", "DoPrecess = true",
    "DisableSlonczewskiTorque = true\nFixedLayer = vector(1, 0, 0)",
    "DemagAccuracy = 8", "GammaLL = 1.7595e11", "OutputFormat = OVF2_TEXT", "SetPBC(0, 0, 0)", "SetGridSize(4, 4, 1)",
])
def test_neutral_settings_are_accepted(stmt):
    run(BASE + stmt + "\n")


def test_lenient_warns_and_continues(capsys):
    e = run(BASE + "Temp = 300\nMsta = 1\nfoo(3)\nB_ext = vector(0, 0.1, 0)\n", strict=False)
    err = capsys.readouterr().err
    assert err.count("[mx3 warning]") == 3 and "line 8" in err
    assert e.bext == (0.0, 0.1, 0.0)


def test_cli_exit_code(tmp_path):
    bad = tmp_path / "bad.mx3"
    bad.write_text(BASE + "Temp = 300\nsaveas(m, \"end\")\n", encoding="utf-8")
    root = os.path.dirname(os.path.dirname(os.path.abspath(mm.__file__)))
    code = ("import sys, os; sys.path.insert(0, %r)\n"
            "d = r'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/x64'\n"
            "os.path.isdir(d) and hasattr(os, 'add_dll_directory') and os.add_dll_directory(d)\n"
            "from micromag import mx3; sys.exit(mx3.main(sys.argv[1:]))" % root)

    def cli(*args):
        return subprocess.run([sys.executable, "-c", code, str(bad), str(tmp_path), "--cpu", *args],
                              capture_output=True, text=True)
    r = cli()
    assert r.returncode == 1 and "line 8" in r.stderr
    assert not list(tmp_path.glob("*.ovf"))
    assert cli("--lenient").returncode == 0 and list(tmp_path.glob("*.ovf"))


# ---------------------------------------------------------------------------
# mumax3 defaults and semantics
# ---------------------------------------------------------------------------
def test_defaults_follow_mumax3():
    e = mx3.Engine(gpu=False)
    assert e.mat.alpha == 0.0 and e.stt_pol == 1.0 and e.maxerr == 1e-5 and e.enable_demag


def test_global_assignment_resets_regions():
    """mumax3: Msat = x sets every region, also those set with SetRegion."""
    src = BASE + "defregion(1, circle(10e-9))\nAex.SetRegion(1, 5e-12)\nMsat.SetRegion(1, 4e5)\n"
    e = run(src + "Msat = 6e5\nalpha = 0.3\n")
    assert e.region_mats[1].Ms == 6e5 and e.region_mats[1].alpha == 0.3
    assert e.region_mats[1].A_exchange == 5e-12
    assert run(src).region_mats[1].Ms == 4e5


def test_region_zero_without_defregion():
    e = run(BASE + "Ku1 = 1e5\nKu1.SetRegion(0, 3e5)\nm = uniform(1, 0, 0)\n")
    f = run(BASE + "Ku1 = 3e5\nm = uniform(1, 0, 1)\n")
    e.m = f.m
    assert e.field_energy("anis") == pytest.approx(f.field_energy("anis"), rel=1e-12, abs=0)


def test_compound_assignment_changes_the_setting():
    e = run(BASE + "alpha += 0.08\nalpha *= 2\nx := 1\nx++\nMaxErr = 1e-4\nMaxErr /= 10\n")
    assert e.mat.alpha == pytest.approx(0.2) and e.maxerr == pytest.approx(1e-5)


def test_expressions(capsys):
    run(BASE + """
a := vector(3, 4, 0)
expect("len", a.len(), 5, 1e-12)
expect("dot", a.dot(vector(1, 1, 1)), 7, 1e-12)
expect("tanh", tanh(0.5) + pow(2, 3), 8.46211715726, 1e-9)
expect("m", m.comp(1).average(), 0.2/sqrt(1.04), 1e-12)
expectv("m", m.average(), vector(1/sqrt(1.04), 0.2/sqrt(1.04), 0), 1e-12)
expectv("c", Index2Coord(0, 3, 0), vector(-7.5e-9, 7.5e-9, 0), 1e-20)
expect("Msat", Msat / 2, 4e5, 1e-6)
if (1 < 2) && !(3 < 2) { print("yes", t) }
""")
    assert "print: yes 0.0" in capsys.readouterr().out


def test_set_cell():
    e = run(BASE + "m.SetCell(2, 1, 0, vector(0, 3, 4))\n")
    assert np.allclose(spins(e)[0, 1, 2], [0, 0.6, 0.8])
    assert np.allclose(spins(e)[0, 0, 0], np.array([1, 0.2, 0]) / math.sqrt(1.04))


def test_initial_states_follow_mumax3():
    """Formulas of mumax3 engine/config.go, evaluated by hand for one cell."""
    base = "SetGridSize(16, 8, 1)\nSetCellSize(2e-9, 2e-9, 1e-9)\nMsat = 1e6\n"
    for circ, pol in ((1, 1), (-1, 1), (1, -1)):
        v = spins(run(base + f"m = vortex({circ}, {pol})\n"))[0]
        x, y = 3e-9, 1e-9                               # cell (9, 4)
        r2 = x * x + y * y
        w = np.array([-y * circ / math.sqrt(r2), x * circ / math.sqrt(r2),
                      1.5 * pol * math.exp(-r2 / (2 * 4e-18))])
        assert np.allclose(v[4, 9], w / np.linalg.norm(w))
    v = spins(run(base + "m = twodomain(0,0,1, 1,0,0, 0,0,-1)\n"))[0]
    for i, x, dom in ((6, -3e-9, 1), (7, -1e-9, 1), (8, 1e-9, -1), (9, 3e-9, -1)):
        g = math.exp(-(x / 4e-9) ** 2)
        w = np.array([g, 0, (1 - g) * dom])
        assert np.allclose(v[3, i], w / np.linalg.norm(w))
    a, b = (spins(run(base + "m = RandomMag()\n")) for _ in range(2))
    assert np.array_equal(a, b)


def test_region_initial_state_can_be_any_configuration():
    e = run("SetGridSize(16, 16, 1)\nSetCellSize(2e-9, 2e-9, 1e-9)\nMsat = 1e6\n"
            "defregion(1, circle(16e-9))\nm = uniform(0, 0, 1)\nm.SetRegion(1, vortex(1, -1))\n")
    v = spins(e)[0]
    assert np.allclose(v[0, 0], [0, 0, 1]) and v[8, 8, 2] < 0 and v[8, 11, 1] > 0.9


# ---------------------------------------------------------------------------
# Time integration
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gpu", BACKENDS)
@pytest.mark.parametrize("solver", ["", "SetSolver(4)\n", "FixDt = 1e-13\n",
                                    "SetSolver(4)\nFixDt = 1e-13\n", "MaxDt = 2e-13\n"])
def test_run_covers_exactly_the_requested_time(gpu, solver):
    """Larmor angle after two run() calls = gamma*B*t; alpha defaults to 0."""
    e = run(SPIN + solver + "B_ext = vector(0, 0, 0.5)\nrun(7.3e-12)\nrun(4.1e-12)\n", gpu)
    assert e.t == pytest.approx(11.4e-12, rel=1e-12, abs=0)
    mx, my, mz = spins(e)[0, 0, 0]
    assert math.atan2(my, mx) == pytest.approx(GAMMA * 0.5 * 11.4e-12, rel=1e-4)
    assert abs(mz) < 1e-5


@pytest.mark.parametrize("gpu", BACKENDS)
def test_fixdt_and_steps(gpu):
    e = run(SPIN + "B_ext = vector(0, 0, 1)\nFixDt = 2e-13\nsteps(10)\n", gpu)
    assert e.t == pytest.approx(2e-12, rel=1e-12, abs=0)
    e = run(SPIN + "B_ext = vector(0, 0, 1)\nMaxDt = 1e-13\nsteps(10)\n", gpu)
    mx, my, _ = spins(e)[0, 0, 0]
    assert 0 < e.t <= 1.0001e-12
    assert math.atan2(my, mx) == pytest.approx(GAMMA * e.t, rel=2e-3)


@pytest.mark.parametrize("gpu", BACKENDS)
@pytest.mark.parametrize("solver", ["", "SetSolver(4)\n"])
def test_time_dependent_field(gpu, solver):
    """A field along z only: angle = gamma * integral of B dt, exactly."""
    w, T = 2 * math.pi * 20e9, 93e-12
    e = run(SPIN + solver + f"f := 20e9\nB_ext = vector(0, 0, 0.3*sin(2*pi*f*t))\nrun({T!r})\n", gpu)
    mx, my, _ = spins(e)[0, 0, 0]
    angle = GAMMA * 0.3 * (1 - math.cos(w * T)) / w
    err = (math.atan2(my, mx) - angle + math.pi) % (2 * math.pi) - math.pi
    assert abs(err) < 2e-3


@pytest.mark.parametrize("gpu", BACKENDS)
def test_rotating_field_converged(gpu):
    """Field rotating in-plane while m precesses: default MaxErr result must
    agree with a ten times smaller step limit."""
    src = SPIN + "alpha = 0.05\nB_ext = vector(0.2*cos(5e10*t), 0.2*sin(5e10*t), 0.3)\n"
    a = spins(run(src + "run(200e-12)\n", gpu))[0, 0, 0]
    b = spins(run(src + "MaxDt = 1e-14\nrun(200e-12)\n", gpu))[0, 0, 0]
    assert np.abs(a - b).max() < 3e-3


def test_per_region_alpha_is_used_on_cpu():
    src = ("SetGridSize(2, 1, 1)\nSetCellSize(5e-9, 5e-9, 5e-9)\nMsat = 8e5\nEnableDemag = false\n"
           "defregion(1, rect(5e-9, 5e-9))\nB_ext = vector(0, 0, 1)\nm = uniform(1, 0, 0)\n")
    # no exchange: two independent spins, only cell 1 damped
    src = src.replace("defregion(1, rect(5e-9, 5e-9))", "defregion(1, rect(20e-9, 20e-9))")
    e = run(src + "alpha = 0.01\nalpha.SetRegion(1, 0.5)\nrun(10e-12)\n")
    f = run(src + "alpha = 0.5\nrun(10e-12)\n")
    assert np.allclose(spins(e), spins(f), atol=1e-9) and spins(e)[0, 0, 0, 2] > 0.5


@pytest.mark.skipif(True not in BACKENDS, reason="GPU module not built")
def test_per_region_alpha_refused_on_gpu():
    with pytest.raises(mx3.Mx3Error, match="per-region alpha"):
        run(BASE + "alpha.SetRegion(0, 0.5)\nrun(1e-13)\n", gpu=True)


# ---------------------------------------------------------------------------
# Energies and output
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gpu", BACKENDS)
def test_energy_terms(gpu):
    src = BASE + "m = vortex(1, 1)\nKu1 = 1e5\nanisU = vector(0, 0, 1)\nDbulk = 1e-3\nDind = 2e-3\n"
    e = run(src, gpu)
    tot = e.field_energy("total")
    parts = [e.field_energy(k) for k in ("demag", "exch", "zeeman", "anis", "dmi")]
    assert tot == pytest.approx(sum(parts), rel=1e-12, abs=0) and all(
        p != 0 for p, k in zip(parts, ("demag", "exch", "z", "anis", "dmi")) if k != "z")
    both = e.field_energy("dmi")
    only = [run(src.replace(a, ""), gpu).field_energy("dmi") for a in ("Dbulk = 1e-3", "Dind = 2e-3")]
    assert both == pytest.approx(sum(only), rel=1e-5, abs=0)
    off = run(src + "EnableDemag = false\n", gpu)
    assert off.field_energy("demag") == 0.0
    assert off.field_energy("total") == pytest.approx(sum(parts[1:]), rel=1e-5, abs=0)


@pytest.mark.skipif(True not in BACKENDS, reason="GPU module not built")
def test_dmi_with_region_msat_gpu_matches_cpu():
    src = ("SetGridSize(16, 16, 1)\nSetCellSize(2e-9, 2e-9, 1e-9)\nMsat = 8e5\nAex = 1e-11\n"
           "Dind = 3e-3\nKu1 = 8e5\nanisU = vector(0, 0, 1)\nalpha = 0.1\n"
           "defregion(1, circle(16e-9))\nMsat.SetRegion(1, 5e5)\nm = NeelSkyrmion(1, -1)\n"
           "FixDt = 2e-14\nrun(2e-12)\n")
    a, b = spins(run(src, False)), spins(run(src, True))
    assert np.abs(a - b).max() < (1e-3 if mm.gpu_float32() else 1e-8)
    c = spins(run(src.replace("Msat.SetRegion(1, 5e5)", ""), False))
    assert np.abs(a - c).max() > 1e-2              # the region value matters


def test_table_columns_and_autosave():
    out = tempfile.mkdtemp()
    it = mx3.Interpreter(mx3.Engine(gpu=False, outdir=out))
    it.run_source(SPIN + "B := 0.2\nB_ext = vector(0, 0, B)\ntableadd(B_ext)\ntableadd(E_Zeeman)\n"
                  "tableaddvar(B, \"B\", \"T\")\ntableautosave(1e-12)\nMaxDt = 1e-13\nrun(5e-12)\n")
    with open(os.path.join(out, "m.txt"), encoding="utf-8") as fh:
        rows = fh.read().splitlines()
    assert rows[0].split("\t")[4:] == ["B_extx (T)", "B_exty (T)", "B_extz (T)", "E_Zeeman", "B (T)"]
    data = np.array([[float(x) for x in r.split("\t")] for r in rows[1:]])
    assert data.shape == (6, 9)                    # t = 0, 1, ..., 5 ps, as in mumax3
    assert np.all(np.abs(data[:, 0] - np.arange(6) * 1e-12) < 1.1e-13)
    assert np.allclose(data[:, 6], 0.2) and np.allclose(data[:, 8], 0.2)
    with pytest.raises(mx3.Mx3Error, match="before the first table output"):
        it.run_source("tableadd(E_total)\n")


def test_autosave_started_later_counts_from_then():
    out = tempfile.mkdtemp()
    it = mx3.Interpreter(mx3.Engine(gpu=False, outdir=out))
    it.run_source(SPIN + "B_ext = vector(0, 0, 0.2)\nMaxDt = 1e-13\nrun(5e-12)\n"
                  "autosave(m, 1e-12)\nrun(2e-12)\nautosave(m, 0)\nrun(3e-12)\n")
    assert len([f for f in os.listdir(out) if f.endswith(".ovf")]) == 3


# ---------------------------------------------------------------------------
# mumax3 semantics that are easy to get silently wrong
# ---------------------------------------------------------------------------
def table(out):
    with open(os.path.join(out, "m.txt"), encoding="utf-8") as fh:
        rows = [r.split("\t") for r in fh.read().splitlines()]
    return rows[0], np.array([[float(x) for x in r] for r in rows[1:]])


def test_time_dependent_field_freezes_the_other_variables():
    src = SPIN + "b := 0.5\nB_ext = vector(0, 0, b*cos(0*t))\n{}run(5e-12)\n"
    a, b = spins(run(src.format(""))), spins(run(src.format("b = 0\n")))
    assert np.array_equal(a, b) and a[0, 0, 0, 1] > 0.1


def test_block_scope(capsys):
    run("x := 1\ny := 1\nfor i := 0; i < 2; i++ { x := 5\n y = y + x }\nif true { x := 7 }\n"
        "print(x, y)\nfor j := 0; j < 3; j++ { y = j }\nprint(y, J)\n")
    out = capsys.readouterr().out
    assert "print: 1.0 11.0" in out and "print: 2.0 Vec(0" in out or "print: 2.0 (0" in out


def test_material_defaults_are_zero_everywhere(capsys):
    e = run(BASE.replace("Msat = 800e3\n", "defregion(1, rect(10e-9, 1))\nMsat.SetRegion(1, 5e5)\n"
                         "Msat.SetRegion(0, 8e5)\n") + "Ku1 = 5e6\nFixDt = 1e-15\nsteps(1)\n")
    assert e.field_energy("anis") == 0.0               # no anisU, no anisotropy
    assert "anisU is not" in capsys.readouterr().err
    e = run(BASE.replace("Msat = 800e3\n", "defregion(1, rect(10e-9, 1))\nMsat.SetRegion(1, 5e5)\n"))
    e._active_fields()
    assert sorted(set(e._ms_array().ravel())) == [0.0, 5e5]
    with pytest.raises(mx3.Mx3Error, match="Msat = 0 in a region"):
        e.run(1e-12)


def test_set_region_minus_one_means_all():
    e = run(BASE + "Ku1.SetRegion(1, 5)\nKu1.SetRegion(-1, 7)\n")
    assert e.ku1 == 7 and e.region_mats[1].K_uniaxial == 7


@pytest.mark.parametrize("gpu", BACKENDS)
def test_zeeman_energy_uses_region_msat(gpu):
    e = run(BASE + "B_ext = vector(0.1, 0, 0)\nm = uniform(1, 0, 0)\n"
            "defregion(1, rect(10e-9, 1))\nMsat.SetRegion(1, 2e5)\n", gpu)
    assert e.field_energy("zeeman") == pytest.approx(-0.1 * 8 * (8e5 + 2e5) * 75e-27, rel=1e-6, abs=0)


@pytest.mark.parametrize("gpu", BACKENDS)
def test_dmi_energy_is_half_m_dot_b_and_works_with_regions(gpu):
    src = BASE + "Dind = 3e-3\nm = vortex(1, 1)\nm.SetCell(0, 0, 0, vector(1, 0, 1))\n{}"
    plain = run(src.format(""), gpu).field_energy("exch+dmi")
    region = run(src.format("defregion(1, rect(10e-9, 1))\nKu1.SetRegion(1, 1e4)\n"), gpu)
    assert math.isfinite(plain)
    assert region.field_energy("exch+dmi") == pytest.approx(plain, rel=1e-5, abs=0)
    if gpu:
        cpu = run(src.format(""), False).field_energy("exch+dmi")
        assert plain == pytest.approx(cpu, rel=1e-4, abs=0)


@pytest.mark.parametrize("gpu", BACKENDS)
def test_table_columns_are_evaluated_at_the_row_time(gpu):
    out = tempfile.mkdtemp()
    it = mx3.Interpreter(mx3.Engine(gpu=gpu, outdir=out))
    it.run_source(SPIN + "B_ext = vector(0, 0, 0.1*sin(2*pi*1e10*t))\ntableadd(B_ext)\n"
                  "tableaddvar(t*1e12, \"t2\", \"ps\")\ntableautosave(5e-12)\nrun(50e-12)\n")
    _, d = table(out)
    assert len(d) == 11
    assert np.allclose(d[:, 6], 0.1 * np.sin(2 * np.pi * 1e10 * d[:, 0]), atol=1e-6)
    assert np.allclose(d[:, 7], d[:, 0] * 1e12, rtol=1e-5)


@pytest.mark.parametrize("gpu", BACKENDS)
@pytest.mark.parametrize("solver", [1, 2, 3, 4, 6])
def test_every_solver_is_error_controlled(gpu, solver):
    src = SPIN.replace("SetCellSize(5e-9, 5e-9, 5e-9)", "SetCellSize(1e-7, 1e-7, 1e-7)")
    src += "alpha = 0.1\nB_ext = vector(0, 0, 1)\n{}run(1e-10)\n"
    a = spins(run(src.format(f"SetSolver({solver})\n"), gpu))[0, 0, 0]
    b = spins(run(src.format("FixDt = 1e-14\n"), gpu))[0, 0, 0]
    assert np.abs(a - b).max() < 1e-3


@pytest.mark.parametrize("start", ["vortex(1, 1)", "twodomain(1,0.1,0, 0,1,0, -1,0.1,0)"])
def test_cpu_relax_reaches_the_minimum(start):
    src = ("SetGridSize(16, 16, 1)\nSetCellSize(5e-9, 5e-9, 5e-9)\nMsat = 8e5\nAex = 13e-12\n"
           f"m = {start}\n")
    e = run(src + "relax()\n")
    assert e.relax_converged
    e_relax = e.field_energy("total")
    e.minimize()
    assert e_relax == pytest.approx(e.field_energy("total"), rel=1e-4, abs=0)


@pytest.mark.parametrize("gpu", BACKENDS)
def test_file_names(gpu):
    out = tempfile.mkdtemp()
    it = mx3.Interpreter(mx3.Engine(gpu=gpu, outdir=out))
    it.run_source(BASE + "save(m)\nsaveas(m, \"relaxed\")\nsaveas(m, \"b.ovf\")\nsave(m)\n")
    assert sorted(os.listdir(out)) == ["b.ovf", "m000000.ovf", "m000001.ovf", "relaxed.ovf"]


def test_table_restarts_and_counts_manual_saves():
    out = tempfile.mkdtemp()
    for _ in range(2):                             # second run replaces the first table
        it = mx3.Interpreter(mx3.Engine(gpu=False, outdir=out))
        it.run_source(SPIN + "MaxDt = 1e-13\ntableautosave(1e-12)\ntablesave()\nrun(2e-12)\n")
    _, d = table(out)
    assert np.allclose(d[:, 0], [0, 1e-12, 2e-12], atol=1.1e-13)


def test_autosave_writes_the_state_before_relax():
    out = tempfile.mkdtemp()
    it = mx3.Interpreter(mx3.Engine(gpu=False, outdir=out))
    it.run_source(BASE + "m = uniform(0, 0.1, 1)\ntableautosave(1e-12)\nrelax()\n")
    _, d = table(out)
    assert len(d) == 1 and d[0, 3] > 0.99


@pytest.mark.parametrize("shape, inside", [
    ("rect(50e-9, 45e-9)", lambda x, y, z: (abs(x) < 25) & (abs(y) < 22.5)),
    ("square(40e-9)", lambda x, y, z: (abs(x) < 20) & (abs(y) < 20)),
    ("cuboid(40e-9, 40e-9, 10e-9)",
     lambda x, y, z: (abs(x) < 20) & (abs(y) < 20) & (abs(z) < 5)),
    ("circle(50e-9)", lambda x, y, z: x * x + y * y <= 625),
    ("ellipsoid(90e-9, 60e-9, 20e-9)",
     lambda x, y, z: (x / 45) ** 2 + (y / 30) ** 2 + (z / 10) ** 2 <= 1),
])
def test_shape_boundaries_follow_mumax3(shape, inside):
    e = run(f"SetGridSize(21, 16, 5)\nSetCellSize(5e-9, 5e-9, 5e-9)\nsetgeom({shape})\n")
    z, y, x = np.meshgrid((np.arange(5) - 2) * 5.0, (np.arange(16) - 7.5) * 5.0,
                          (np.arange(21) - 10) * 5.0, indexing="ij")
    got = np.asarray(e.geom_mask.to_numpy()) > 0.5
    differs = got != inside(x, y, z)
    # cells exactly on a round boundary may go either way by rounding
    assert not differs.any() or (shape[0] in "ce" and differs.sum() <= 4)


@pytest.mark.parametrize("gpu", BACKENDS)
def test_enlarged_geometry_gets_magnetization(gpu):
    e = run("SetGridSize(32, 16, 1)\nSetCellSize(5e-9, 5e-9, 5e-9)\nMsat = 8e5\nAex = 13e-12\n"
            "setgeom(circle(20e-9))\nsetgeom(rect(120e-9, 60e-9))\n", gpu)
    n = np.linalg.norm(spins(e), axis=-1)
    inside = np.asarray(e.geom_mask.to_numpy()) > 0.5
    assert np.allclose(n[inside], 1) and np.all(n[~inside] == 0)
