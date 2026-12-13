# mumax3 `.mx3` script runner

`micromag.mx3` parses and executes a practical subset of the
[mumax3](https://mumax.github.io/) scripting language on top of the micromag
engine. It picks the GPU backend when CUDA is available, otherwise CPU.

## Usage

```bash
# CLI
python -m micromag.mx3 examples/mx3/sp4.mx3 [output_dir]
```

```python
import micromag as mm
eng = mm.run_mx3("examples/mx3/sp4.mx3", outdir="out")
print(mm.mean_magnetization(eng.m))     # final <m>
```

A ready-to-run script (auto-selects the GPU or CPU build) is
[`examples/run_mx3_example.py`](../run_mx3_example.py):

```bash
python examples/run_mx3_example.py                 # runs sp4.mx3
python examples/run_mx3_example.py examples/mx3/disk.mx3
```

> `micromag.mx3` runs these mumax3-syntax scripts **on the Claude-SD engine** — it does not call the
> mumax3 program, and mumax3 need not be installed.

(GPU module: call `os.add_dll_directory(r"...CUDA/vXX.Y/bin/x64")` before
`import micromag`.)

## Supported subset

| Category | Commands |
|----------|----------|
| Grid     | `SetGridSize`, `SetCellSize`, `SetMesh` |
| Material | `Msat`, `Aex`, `alpha`, `Ku1`, `anisU`, `Dind`, `Dbulk`, `B_ext`, `EnableDemag` |
| Current  | `J`, `Pol`, `xi` (Zhang–Li torque) |
| Init `m` | `uniform`, `vortex`, `antivortex`, `twodomain`, `NeelSkyrmion`, `BlochSkyrmion`, `RandomMag`, `m.SetCell`, `m.LoadFile` |
| Geometry | `setgeom(ellipse/circle/rect/square/cylinder/cuboid/ellipsoid(...))` |
| Regions  | `defregion(id, shape)`, `Msat/Aex/Ku1/anisU/alpha.SetRegion(id, val)`, `m.SetRegion(id, <initial state>)` |
| Excite   | time-dependent `B_ext = vector(... t ...)` |
| Solver   | `MaxErr`, `MaxDt`, `MinDt`, `FixDt`, `SetSolver` |
| Control  | `for init; cond; post { ... }`, `if cond { ... } else { ... }` |
| Run      | `relax()`, `minimize()`, `run(t)`, `steps(n)` |
| Output   | `save(m)`, `saveas(m, "name")`, `autosave(m, dt)`, `tableSave`, `tableAutoSave`, `tableAdd(E_*, B_ext)`, `tableAddVar`, `print`, `expect`, `expectV` |
| Operators| `+ - * /`, `< > <= >= == !=`, `&& \|\| !`, `++ -- += -= *= /=` |
| Exprs    | numbers, `vector(...)`, math functions, `pi`, `mu0`, `name := expr`, parameter and `E_*` names, `t`, `m.comp(i).average()` |

Control flow uses Go-style braces, e.g. a hysteresis sweep:

```
for i := 0; i < 21; i++ {
    B := -0.1 + 0.01*i
    B_ext = vector(B, 0, 0)
    minimize()
    tableSave()
}
```

Identifiers are case-insensitive (as in mumax3). **A statement that cannot be honoured stops the script**
with the line number and exit code 1, so a script that reaches its end was executed completely.
`--lenient` (Python: `strict=False`) prints a warning and skips such statements instead; the result can then
differ from mumax3. Output is written as OVF 2.0 files (`<name>NNNNNN.ovf`) and a tab-separated table
(`<basename>.txt`).

**Geometry note:** on the GPU backend `setgeom(...)` works with `relax()` and `minimize()`; `run()` and
`steps()` need the CPU backend (`--cpu`, or `run_mx3(..., gpu=False)`).

See the `micromag.mx3` module docstring for the full reference.

## Examples

- **`sp4.mx3`** — µMAG Standard Problem 4 (field A). Relaxes to the S-state,
  then reverses under B = (−24.6, 4.3, 0) mT for 1 ns. Produces
  ⟨mₓ⟩(1 ns) = −0.983 (µMAG submissions: −0.9812 to −0.9863).
- **`relax_demo.mx3`** — small smoke test (16×16×1 square): `minimize()` then a
  short field run.
- **`loop_test.mx3`** — `for` / `if`-`else` / `:=` / `++` / comparison demo.
- **`disk.mx3`** — `setgeom(circle(...))` vortex in a 120 nm disk (run with
  `gpu=False`).
- **`bext_ac.mx3`** — time-dependent `B_ext = vector(B*sin(2*pi*f*t), 0, 0)`
  driving mₓ to oscillate.
- **`regions.mx3`** — `defregion` + `Msat/Ku1/anisU.SetRegion` + `m.SetRegion`
  for a central disk with its own material and initial state.

## Not supported

Finite temperature (`Temp`), Slonczewski torque (`FixedLayer`), periodic boundaries as in mumax3, cubic
anisotropy, saving quantities other than `m`, shape methods, user-defined functions. Each of these is an
error. Complete table, with the Python API alternative:
[User Guide, Appendix A](../../docs/USER_GUIDE.md#appendix-a--mumax3-mx3-api-coverage).
