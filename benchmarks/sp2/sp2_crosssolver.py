"""SP#2 cross-solver: run mumax3 over the full d/lex sweep (same grids and the
same 21-point [1,1,1] field protocol as run_sp2_claude_sd.py) and compare the
remanent <mx>/Ms, <my>/Ms with Claude-SD and with published µMAG submissions.

Saves (2026-11-27; previously the mumax3 output was deleted and only printed):
  sp2_mumax3_remanence.csv   d/lex, grid, <mx>,<my>,<mz> at H=0, Hc/Ms, wall
  sp2_mumax3_sweeps/         raw mumax3 table.txt per d/lex (full +-Hsat sweep)
  fig_sp2_crosssolver.png    overlay (Claude-SD, mumax3, published)

Run: D:/anaconda3/python.exe benchmarks/sp2/sp2_crosssolver.py [d_over_lex ...]
"""
import os, math, subprocess, shutil, pathlib, time, sys
import numpy as np

HERE = pathlib.Path(__file__).parent
EXE = r"D:/Mumax3/mumax3.exe"
MU0 = 4e-7 * math.pi
Ms, A = 8e5, 13e-12
LEX = math.sqrt(2 * A / (MU0 * Ms * Ms))
# Must match run_sp2_claude_sd.py (SP2_CPL / SP2_MAXCELLS defaults)
CPL, MAXCELLS = 1.5, 100000
NPTS = 21
I_REM = (NPTS - 1) // 2
SWEEP_DIR = HERE / "sp2_mumax3_sweeps"

TPL = """SetGridSize({nx}, {ny}, {nz})
SetCellSize({dx:.6e}, {dy:.6e}, {dz:.6e})
Msat = 8e5
Aex  = 13e-12
alpha = 0.5
m = uniform(1, 1, 1)
Bsat := 0.5 * mu0 * 8e5
u    := 1.0 / sqrt(3.0)
NPTS := {npts}
for i := 0; i < NPTS; i++ {{
    amp := Bsat - 2.0*Bsat*i/(NPTS-1)
    B_ext = vector(amp*u, amp*u, amp*u)
    relax()
    tablesave()
}}
"""

# Published µMAG SP#2 remanence (ctcms.nist.gov/~rdm/std2/results.html)
PUBLISHED = {
    "Donahue et al. (OOMMF 1.1)": [(0.125, 1.0000, 0.0000), (1, 1.0000, 0.0000),
                                   (5, 1.0000, 0.0000), (10, 0.9989, 0.0000),
                                   (15, 0.9784, 0.0795), (30, 0.9627, 0.0756)],
    "Streibl et al. (FE)": [(1, 0.999, 0.029), (5, 0.999, 0.006), (10, 0.998, 0.020),
                            (20, 0.973, 0.081), (30, 0.963, 0.078)],
    "Bjork et al. (MagTense)": [(3.0, 1.0, 0.00087), (10.71, 0.9962, 0.034),
                                (14.57, 0.9803, 0.077), (18.43, 0.9727, 0.081),
                                (30.0, 0.9633, 0.075)],
}


def make_grid(dl):
    d = dl * LEX; L = 5*d; t = 0.1*d; dx = LEX/CPL
    nx, ny, nz = max(2, round(L/dx)), max(2, round(d/dx)), max(1, round(t/dx))
    while nx*ny*nz > MAXCELLS:
        nx = max(2, nx//2); ny = max(2, ny//2); nz = max(1, nz//2)
    return nx, ny, nz, L/nx, d/ny, t/nz


def run_mumax3(dl):
    nx, ny, nz, dx, dy, dz = make_grid(dl)
    SWEEP_DIR.mkdir(exist_ok=True)
    mx3 = SWEEP_DIR / f"sp2_d{dl:g}.mx3"
    out = SWEEP_DIR / f"sp2_d{dl:g}.out"
    mx3.write_text(TPL.format(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz, npts=NPTS))
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    t0 = time.perf_counter()
    subprocess.run([EXE, "-f", "-cache", str(SWEEP_DIR / "kcache"), "-o", str(out), str(mx3)],
                   capture_output=True, text=True, timeout=7200)
    wall = time.perf_counter() - t0
    tbl = out / "table.txt"
    rows = np.array([[float(x) for x in l.split()] for l in tbl.read_text().splitlines()
                     if l.strip() and not l.startswith("#")])
    shutil.copy(tbl, SWEEP_DIR / f"table_d{dl:g}.txt")
    # columns: t, mx, my, mz, B_extx, B_exty, B_extz
    mx, my, mz = rows[I_REM, 1:4]
    amp = 0.5 * Ms * (1 - 2 * np.arange(len(rows)) / (NPTS - 1))
    proj = rows[:, 1:4].sum(axis=1) / math.sqrt(3)
    hc = float("nan")
    for i in range(len(rows) - 1):
        if (proj[i] > 0) != (proj[i + 1] > 0):
            f = -proj[i] / (proj[i + 1] - proj[i])
            hc = (amp[i] + f * (amp[i + 1] - amp[i])) / Ms
            break
    shutil.rmtree(out, ignore_errors=True)     # raw table kept above
    return (nx, ny, nz), mx, my, mz, hc, wall


DEFAULT_SWEEP = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]

# Fine coercivity protocol (shared with run_sp2_claude_sd.py SP2_MODE=coercivity):
# the same 11-point descent +0.5Ms -> 0, then H = -k*HC_STEP*Ms, k = 1..HC_N.
HC_STEP, HC_N = 0.002, 40
TPL_HC = """SetGridSize({nx}, {ny}, {nz})
SetCellSize({dx:.6e}, {dy:.6e}, {dz:.6e})
Msat = 8e5
Aex  = 13e-12
alpha = 0.5
m = uniform(1, 1, 1)
Bsat := 0.5 * mu0 * 8e5
u    := 1.0 / sqrt(3.0)
for i := 0; i <= 10; i++ {{
    amp := Bsat - Bsat*i/10
    B_ext = vector(amp*u, amp*u, amp*u)
    relax()
    tablesave()
}}
for k := 1; k <= {hcn}; k++ {{
    amp := -{hcstep} * mu0 * 8e5 * k
    B_ext = vector(amp*u, amp*u, amp*u)
    relax()
    tablesave()
}}
"""


def hc_from_fine(proj):
    """proj: m.[111] at the 11 descent points + HC_N fine points. Returns
    (Hc/Ms magnitude, bracket half-width) from the first sign change."""
    fine = np.concatenate([[proj[10]], proj[11:]])
    for k in range(len(fine) - 1):
        if (fine[k] > 0) != (fine[k + 1] > 0):
            f = fine[k] / (fine[k] - fine[k + 1])
            return (k + f) * HC_STEP, HC_STEP / 2
    return float("nan"), float("nan")


def run_coercivity(sweep):
    out_csv = HERE / "sp2_mumax3_coercivity.csv"
    rows = {}
    if out_csv.exists():
        for r in np.atleast_2d(np.loadtxt(out_csv, delimiter=",", skiprows=1)):
            rows[round(r[0], 3)] = r
    SWEEP_DIR.mkdir(exist_ok=True)
    for dl in sweep:
        nx, ny, nz, dx, dy, dz = make_grid(dl)
        mx3 = SWEEP_DIR / f"sp2hc_d{dl:g}.mx3"; out = SWEEP_DIR / f"sp2hc_d{dl:g}.out"
        mx3.write_text(TPL_HC.format(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz,
                                     hcn=HC_N, hcstep=HC_STEP))
        t0 = time.perf_counter()
        subprocess.run([EXE, "-f", "-cache", str(SWEEP_DIR / "kcache"), "-o", str(out), str(mx3)],
                       capture_output=True, text=True, timeout=14400)
        wall = time.perf_counter() - t0
        tbl = out / "table.txt"
        t = np.array([[float(x) for x in l.split()] for l in tbl.read_text().splitlines()
                      if l.strip() and not l.startswith("#")])
        shutil.copy(tbl, SWEEP_DIR / f"table_hc_d{dl:g}.txt")
        shutil.rmtree(out, ignore_errors=True)
        hc, err = hc_from_fine(t[:, 1:4].sum(axis=1) / math.sqrt(3))
        rows[round(dl, 3)] = np.array([dl, hc, err, wall])
        print(f"[mumax3 Hc] d/lex={dl:g}  Hc/Ms={hc:.4f} +- {err:.4f}  {wall:.0f}s", flush=True)
        arr = np.array([rows[k] for k in sorted(rows)])
        np.savetxt(out_csv, arr, delimiter=",", fmt="%.8g",
                   header="d_over_lex,Hc_over_Ms,Hc_halfbracket,wall_s", comments="")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--coercivity":
        run_coercivity([float(x) for x in args[1:]] or DEFAULT_SWEEP)
        sys.exit(0)
    plot_only = bool(args) and args[0] == "--plot"
    sweep = [] if plot_only else ([float(x) for x in args] or DEFAULT_SWEEP)
    csv = HERE / "sp2_mumax3_remanence.csv"
    done = {}
    if csv.exists():
        for r in np.atleast_2d(np.loadtxt(csv, delimiter=",", skiprows=1)):
            done[round(r[0], 3)] = r
    print(f"SP#2 mumax3 relax() sweep (lex={LEX*1e9:.3f} nm, cells/lex={CPL}, NPTS={NPTS})")
    for dl in sweep:
        g, mx, my, mz, hc, wall = run_mumax3(dl)
        done[round(dl, 3)] = np.array([dl, g[0], g[1], g[2], mx, my, mz, hc, wall])
        print(f"{dl:>6.2f} {g[0]}x{g[1]}x{g[2]:<4} mx={mx:.4f} my={my:.4f} mz={mz:.4f} "
              f"Hc/Ms={hc:.4f}  {wall:.0f}s", flush=True)
    arr = np.array([done[k] for k in sorted(done)])
    np.savetxt(csv, arr, delimiter=",", fmt="%.8g",
               header="d_over_lex,nx,ny,nz,mx_over_Ms,my_over_Ms,mz_over_Ms,Hc_over_Ms,wall_s",
               comments="")
    print("wrote", csv)

    # Overlay figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cs = np.loadtxt(HERE / "sp2_remanence_double.csv", delimiter=",", skiprows=1)
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.semilogx(cs[:, 0], cs[:, 1], "o-", color="#0072B2", label=r"Claude-SD $\langle m_x\rangle$")
    ax.semilogx(cs[:, 0], cs[:, 2], "s-", color="#D55E00", label=r"Claude-SD $\langle m_y\rangle$")
    ax.semilogx(arr[:, 0], arr[:, 4], "o", color="k", mfc="none", ms=9, label=r"mumax3 $\langle m_x\rangle$")
    ax.semilogx(arr[:, 0], arr[:, 5], "s", color="k", mfc="none", ms=9, label=r"mumax3 $\langle m_y\rangle$")
    mk = {"Donahue et al. (OOMMF 1.1)": "^", "Streibl et al. (FE)": "v", "Bjork et al. (MagTense)": "D"}
    for name, pts in PUBLISHED.items():
        p = np.array(pts)
        ax.semilogx(p[:, 0], p[:, 1], mk[name], color="0.5", ms=5, label=f"µMAG: {name}")
        ax.semilogx(p[:, 0], p[:, 2], mk[name], color="0.5", ms=5)
    ax.set_xlabel(r"$d/\ell_{ex}$"); ax.set_ylabel(r"remanent $\langle m\rangle/M_s$")
    ax.set_title("SP#2 remanence: Claude-SD vs mumax3 (same grids, relax protocol)", fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.4); ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout(); fig.savefig(HERE / "fig_sp2_crosssolver.png", dpi=150)
    print("wrote fig_sp2_crosssolver.png")
