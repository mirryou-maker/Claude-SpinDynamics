"""mx3 — a mumax3-compatible ``.mx3`` script runner for micromag.

Parses and executes a practical subset of the mumax3 scripting language on
top of the micromag engine (GPU when ``cuda_available()``, else CPU). The goal
is drop-in execution of the common standard-problem / example scripts, not full
language coverage — unsupported statements emit a warning and are skipped so a
partially-supported script still runs as far as it can.

Supported subset
----------------
Geometry / grid
    SetGridSize(nx, ny, nz)
    SetCellSize(cx, cy, cz)
    SetPBC(px, py, pz)                 # periodic image counts (non-zero -> periodic)

Material parameters (mumax3 settable quantities)
    Msat = <expr>                      # A/m
    Aex  = <expr>                      # J/m
    alpha = <expr>
    Ku1  = <expr>                      # J/m^3   (uniaxial)
    anisU = vector(x, y, z)            # easy axis
    Dind = <expr>                      # interfacial DMI  [J/m^2]
    Dbulk = <expr>                     # bulk DMI         [J/m^2]
    B_ext = vector(bx, by, bz)         # Tesla -> H = B/mu0
    EnableDemag = true|false

Magnetization initial state
    m = uniform(x, y, z)
    m = vortex(circ, pol)
    m = random()
    m = twodomain(ax,ay,az, wx,wy,wz, bx,by,bz)   # approx (left/right halves)

Solver controls
    MaxErr = <expr>;  MaxDt = <expr>;  MinDt = <expr>
    SetSolver(n)                       # accepted; 5/6 -> adaptive RK45, else RK4

Geometry (CPU backend only — the GPU solver lacks empty-cell handling)
    setgeom(ellipse(dx, dy) | circle(d) | rect(lx, ly) | square(s) |
            cylinder(d, h) | cuboid(lx, ly, lz) | ellipsoid(dx, dy, dz))

Regions (per-region material / initial magnetisation; both backends)
    defregion(id, shape)
    Msat.SetRegion(id, val) / Aex.SetRegion / Ku1.SetRegion / alpha.SetRegion
    anisU.SetRegion(id, vector(...))
    m.SetRegion(id, uniform(x, y, z))

Time-dependent excitation
    B_ext = vector(B0*sin(2*pi*f*t), 0, 0)   # any expr in `t` is re-evaluated
                                             # before every integration step

Control flow (Go-style braces)
    for init; cond; post { ... }       # e.g. for i := 0; i < N; i++ { ... }
    if cond { ... } else { ... }
    operators: < > <= >= == != && || !  and  ++ -- += -= *= /=

Run / relax
    relax()
    minimize()                         # Barzilai-Borwein steepest descent
                                       # (mumax3 Minimize(); see below)
    MinimizerStop = 1e-6               # stop: max|dm| over the last
    MinimizerSamples = 10              #       MinimizerSamples steps
    MinimizeWallClockTime = -1         # seconds; <0 off, 0 = no step
    MinimizeMethod = "descent"         # pre-1.3.0 minimize() (energy line
                                       # search); default "bb"
    run(t)
    steps(n)

Output
    save(m)                            # -> <basename>NNNNNN.ovf
    saveas(m, "name")
    tableSave()                        # append averaged m to <basename>.txt
    autosave(m, interval)              # periodic save during run()
    tableautosave(interval)
    print(...)

Expressions: numbers (1e-9 etc.), + - * /, unary -, parentheses, vector(...),
math functions sqrt/sin/cos/tan/exp/abs/pow, constants pi and mu0, and
user variables declared with ``name := expr``.

CLI:  python -m micromag.mx3 script.mx3
"""

from __future__ import annotations

import math
import os
import re
import sys

import micromag as mm

MU0 = 4.0e-7 * math.pi


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"""
      (?P<NUMBER>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
    | (?P<IDENT>[A-Za-z_]\w*)
    | (?P<STRING>"[^"]*")
    | (?P<OP>:=|\+\+|--|\+=|-=|\*=|/=|==|!=|<=|>=|&&|\|\||[-+*/(){},.<>=!;])
    | (?P<WS>[ \t\r]+)
""", re.VERBOSE)


class Token:
    __slots__ = ("kind", "value")

    def __init__(self, kind, value):
        self.kind = kind
        self.value = value

    def __repr__(self):
        return f"{self.kind}:{self.value!r}"


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.DOTALL)   # block comments
    src = re.sub(r"//[^\n]*", "", src)                       # line comments
    src = re.sub(r"#[^\n]*", "", src)                        # '#' comments (tolerated)
    return src


def tokenize_line(line: str):
    """Tokenize a single logical line. Identifiers are lower-cased (mumax3 is
    case-insensitive); string contents are preserved."""
    toks = []
    pos = 0
    while pos < len(line):
        m = _TOKEN_RE.match(line, pos)
        if not m:
            raise SyntaxError(f"cannot tokenize near: {line[pos:pos+20]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "WS":
            continue
        val = m.group()
        if kind == "NUMBER":
            toks.append(Token("NUMBER", float(val)))
        elif kind == "IDENT":
            toks.append(Token("IDENT", val.lower()))
        elif kind == "STRING":
            toks.append(Token("STRING", val[1:-1]))
        else:  # OP
            toks.append(Token("OP", val))
    return toks


def tokenize(src):
    """Tokenize a whole source into one flat token list, emitting NEWLINE
    statement terminators (suppressed inside unbalanced parentheses so
    multi-line calls work) and a trailing EOF token."""
    src = _strip_comments(src)
    out, depth = [], 0
    for line in src.split("\n"):
        lt = tokenize_line(line)
        for t in lt:
            if t.kind == "OP" and t.value == "(":
                depth += 1
            elif t.kind == "OP" and t.value == ")":
                depth -= 1
            out.append(t)
        if depth <= 0 and lt:
            out.append(Token("NEWLINE", "\n"))
    out.append(Token("EOF", None))
    return out


# ---------------------------------------------------------------------------
# Values produced by expression evaluation
# ---------------------------------------------------------------------------
class Vec(tuple):
    """A 3-vector value (subclass of tuple so it prints nicely)."""
    def __new__(cls, x, y, z):
        return super().__new__(cls, (float(x), float(y), float(z)))


class Config:
    """A magnetization initial-state config, e.g. uniform / vortex / random."""
    def __init__(self, kind, args):
        self.kind = kind
        self.args = args


# ---------------------------------------------------------------------------
# Expression parser / evaluator (recursive descent, eager)
# ---------------------------------------------------------------------------
class _ExprParser:
    def __init__(self, toks, env):
        self.toks = toks
        self.i = 0
        self.env = env          # user variable dict (name -> value)

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def _accept(self, kind, value=None):
        t = self._peek()
        if t and t.kind == kind and (value is None or t.value == value):
            self.i += 1
            return t
        return None

    def parse(self):
        v = self._or()
        if self.i != len(self.toks):
            raise SyntaxError(f"trailing tokens in expression: {self.toks[self.i:]}")
        return v

    def _or(self):
        v = self._and()
        while self._peek() and self._peek().value == "||":
            self._next(); r = self._and()
            v = 1.0 if (_truth(v) or _truth(r)) else 0.0
        return v

    def _and(self):
        v = self._equality()
        while self._peek() and self._peek().value == "&&":
            self._next(); r = self._equality()
            v = 1.0 if (_truth(v) and _truth(r)) else 0.0
        return v

    def _equality(self):
        v = self._relational()
        while self._peek() and self._peek().value in ("==", "!="):
            op = self._next().value; r = self._relational()
            v = 1.0 if ((v == r) == (op == "==")) else 0.0
        return v

    def _relational(self):
        v = self._expr()
        while self._peek() and self._peek().value in ("<", ">", "<=", ">="):
            op = self._next().value; r = self._expr()
            v = 1.0 if _cmp(op, v, r) else 0.0
        return v

    def _expr(self):           # additive
        v = self._term()
        while True:
            t = self._peek()
            if t and t.kind == "OP" and t.value in "+-":
                self._next()
                r = self._term()
                v = _binop(t.value, v, r)
            else:
                return v

    def _term(self):           # multiplicative
        v = self._unary()
        while True:
            t = self._peek()
            if t and t.kind == "OP" and t.value in "*/":
                self._next()
                r = self._unary()
                v = _binop(t.value, v, r)
            else:
                return v

    def _unary(self):
        t = self._peek()
        if t and t.kind == "OP" and t.value == "-":
            self._next()
            return _neg(self._unary())
        if t and t.kind == "OP" and t.value == "+":
            self._next()
            return self._unary()
        if t and t.kind == "OP" and t.value == "!":
            self._next()
            return 0.0 if _truth(self._unary()) else 1.0
        return self._atom()

    def _atom(self):
        t = self._next()
        if t.kind == "NUMBER":
            return t.value
        if t.kind == "STRING":
            return t.value
        if t.kind == "OP" and t.value == "(":
            v = self._expr()
            if not self._accept("OP", ")"):
                raise SyntaxError("missing ')'")
            return v
        if t.kind == "IDENT":
            name = t.value
            if self._accept("OP", "("):       # function call
                args = self._arglist()
                return _call_func(name, args)
            # bare identifier: constant or user variable
            if name in _CONSTS:
                return _CONSTS[name]
            if name in self.env:
                return self.env[name]
            raise NameError(f"unknown identifier '{name}'")
        raise SyntaxError(f"unexpected token {t}")

    def _arglist(self):
        args = []
        if self._accept("OP", ")"):
            return args
        while True:
            args.append(self._expr())
            if self._accept("OP", ","):
                continue
            if self._accept("OP", ")"):
                break
            raise SyntaxError("expected ',' or ')' in argument list")
        return args


_CONSTS = {"pi": math.pi, "mu0": MU0, "true": 1.0, "false": 0.0, "inf": math.inf}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _binop(op, a, b):
    if _is_num(a) and _is_num(b):
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b
    raise TypeError(f"cannot apply '{op}' to {a!r}, {b!r}")


def _neg(a):
    if _is_num(a):
        return -a
    raise TypeError(f"cannot negate {a!r}")


def _truth(v):
    return bool(v) if not _is_num(v) else v != 0.0


def _cmp(op, a, b):
    return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]


def _call_func(name, args):
    if name == "vector":
        if len(args) != 3:
            raise TypeError("vector() takes 3 arguments")
        return Vec(*args)
    if name in ("uniform", "vortex", "random", "randommag", "twodomain",
                "neelskyrmion", "blochskyrmion"):
        return Config(name, args)
    if name in ("ellipse", "circle", "rect", "cylinder", "square",
                "cuboid", "ellipsoid"):
        return Config("shape:" + name, args)
    fn = _MATH_FUNCS.get(name)
    if fn is not None:
        return fn(*args)
    raise NameError(f"unknown function '{name}()'")


_MATH_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "exp": math.exp, "abs": abs, "pow": pow, "log": math.log, "floor": math.floor,
    "ceil": math.ceil,
}


def eval_expr(toks, env):
    return _ExprParser(toks, env).parse()


# ---------------------------------------------------------------------------
# Engine — backend abstraction (GPU preferred, CPU fallback)
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self, gpu=None, outdir="."):
        self.gpu = mm.cuda_available() if gpu is None else gpu
        self.outdir = outdir
        self.grid = None
        self.gridsize = None        # (nx, ny, nz)
        self.cellsize = None        # (cx, cy, cz)
        self.pbc = (0, 0, 0)
        self.mat = mm.Material()
        self.mat.alpha = 0.5
        self.m = None               # CPU master VectorField3D

        # field parameters
        self.aex = 0.0
        self.ku1 = 0.0
        self.anisU = (0.0, 0.0, 1.0)
        self.dind = 0.0
        self.dbulk = 0.0
        self.bext = (0.0, 0.0, 0.0)
        self.bext_func = None       # optional B_ext(t) -> (bx,by,bz) [T], time-dependent
        self.enable_demag = True

        # solver options
        self.maxerr = 1e-5
        self.maxdt = 0.0
        self.mindt = 0.0
        self.solver = 5             # 5/6 -> adaptive RK45; else RK4

        # minimize() (mumax3 Minimize(): Barzilai-Borwein steepest descent)
        self.minimizer_stop = 1e-6      # MinimizerStop
        self.minimizer_samples = 10     # MinimizerSamples
        self.minimize_wallclock = -1.0  # MinimizeWallClockTime [s]
        self.minimize_method = "bb"     # MinimizeMethod: "bb" | "descent"
        self.minimize_converged = None  # result of the last minimize()
        self.minimize_steps = None
        self.minimize_energy_rose = None  # True if the last minimize() ended above its start energy
        self.relax_converged = None     # result of the last GPU relax()
        self.relax_steps = None

        # built objects (lazy)
        self._fields_built = False
        self._demag = self._exch = self._aniso = self._dmi = self._zeeman = None
        self._dmi_bulk = None
        self.geom_mask = None       # optional GeomMask (setgeom)
        self.region_map = None      # optional RegionMap (defregion)
        self.region_mats = {}       # region id -> Material (per-region params)
        self._matf = None           # MaterialField3D kept alive while attached

        # spin-transfer torque (Zhang-Li)
        self.stt_J = (0.0, 0.0, 0.0)   # current density [A/m^2]
        self.stt_pol = 0.5             # spin polarisation
        self.stt_xi = 0.0              # non-adiabaticity
        self._stt = None

        self.table_energy_cols = []    # [(label, which)] extra energy columns (tableAdd)

        # time + outputs
        self.t = 0.0
        self.table_path = None
        self.table_started = False
        self.save_counter = 0
        self.autosaves = []         # list of [kind, interval, next_t]
        self.basename = "m"

    # -- grid --------------------------------------------------------------
    def _maybe_build_grid(self):
        if self.gridsize and self.cellsize and self.grid is None:
            nx, ny, nz = self.gridsize
            cx, cy, cz = self.cellsize
            self.grid = mm.StructuredGrid(nx, ny, nz, cx, cy, cz)
            self.m = mm.VectorField3D(self.grid)
            self.m.set_uniform(mm.Vec3(1, 0, 0))

    def set_gridsize(self, nx, ny, nz):
        self.gridsize = (int(nx), int(ny), int(nz))
        self._maybe_build_grid()

    def set_cellsize(self, cx, cy, cz):
        self.cellsize = (float(cx), float(cy), float(cz))
        self._maybe_build_grid()

    def _require_grid(self):
        if self.grid is None:
            raise RuntimeError("grid not defined — call SetGridSize and SetCellSize first")

    # -- geometry ----------------------------------------------------------
    def set_geom(self, cfg):
        self._require_grid()
        mask = self._build_mask(cfg)
        # GPU backend (v1.3.0): empty cells get m = 0 and Ms = 0 (no moment in
        # the demag, no exchange bond, vacuum for the DMI boundary condition)
        # and are frozen by MinimizeBBGPU.set_mask. Only the BB minimiser has a
        # mask on GPU, so minimize()/relax() work there; run()/steps() need the
        # CPU backend (the GPU integrators would normalise the m = 0 cells).
        self.geom_mask = mask
        if self.m is not None:
            self._apply_geom()

    def _build_mask(self, cfg):
        g = self.grid
        if not (isinstance(cfg, Config) and cfg.kind.startswith("shape:")):
            raise TypeError("setgeom expects a shape, e.g. ellipse(dx, dy)")
        shape = cfg.kind.split(":", 1)[1]
        a = cfg.args
        # mumax3 shapes take full diameters/lengths; micromag ellipse/circle/
        # cylinder use semi-axes/radii, so halve those.
        if shape == "ellipse":
            return mm.ellipse(g, a[0] / 2, a[1] / 2)
        if shape == "circle":
            return mm.circle(g, a[0] / 2)
        if shape == "cylinder":
            return mm.cylinder(g, a[0] / 2, a[1])
        if shape == "ellipsoid":
            return mm.ellipsoid(g, a[0] / 2, a[1] / 2, a[2] / 2)
        if shape == "rect":
            return mm.rect(g, a[0], a[1])
        if shape == "square":
            return mm.square(g, a[0])
        if shape == "cuboid":
            return mm.cuboid(g, a[0], a[1], a[2])
        raise ValueError(f"unsupported shape '{shape}'")

    def _apply_geom(self):
        if self.geom_mask is not None:
            self.m.apply_mask(self.geom_mask)

    # -- regions (per-region material / magnetization) ---------------------
    def def_region(self, rid, shape_cfg):
        self._require_grid()
        if self.region_map is None:
            self.region_map = mm.RegionMap(self.grid)
        self.region_map.def_region(int(rid), self._build_mask(shape_cfg))

    def _base_material(self):
        mat = mm.Material()
        mat.Ms = self.mat.Ms
        mat.A_exchange = self.aex
        mat.K_uniaxial = self.ku1
        mat.alpha = self.mat.alpha
        mat.easy_axis = mm.Vec3(*self.anisU)
        return mat

    def _region_material(self, rid):
        rid = int(rid)
        if rid not in self.region_mats:
            self.region_mats[rid] = self._base_material()
        return self.region_mats[rid]

    def set_region_param(self, q, rid, val):
        mat = self._region_material(rid)
        if q == "msat":
            mat.Ms = float(val)
        elif q == "aex":
            mat.A_exchange = float(val)
        elif q in ("ku1", "k1"):
            mat.K_uniaxial = float(val)
        elif q == "alpha":
            mat.alpha = float(val)
        elif q == "anisu":
            mat.easy_axis = mm.Vec3(*_as_vec(val))
        else:
            _warn(f"{q}.SetRegion not supported")

    def set_region_m(self, rid, cfg):
        self._require_grid()
        if self.region_map is None:
            self.region_map = mm.RegionMap(self.grid)
        v = _config_to_vec(cfg)
        self.region_map.set_magnetization(int(rid), self.m, mm.Vec3(*v))
        self.m.normalize()

    def load_m(self, path):
        """m.LoadFile(path): fill m from an OVF file (mumax3 semantics: the
        mesh must match; relative paths resolve against the working directory).
        Non-zero vectors are renormalised; the geometry mask is re-applied."""
        self._require_grid()
        g = mm.load_ovf_grid(path)
        got = (g.nx, g.ny, g.nz)
        want = (self.grid.nx, self.grid.ny, self.grid.nz)
        if got != want:
            raise ValueError(f"LoadFile: {path} has mesh {got}, script mesh is {want}")
        mm.load_ovf_into(path, self.m)
        import numpy as np
        a = np.asarray(mm.to_numpy(self.m), dtype=float)
        n = np.linalg.norm(a, axis=-1, keepdims=True)
        a = np.where(n > 0, a / np.where(n > 0, n, 1.0), 0.0)
        mm.from_numpy(self.m, a)
        if self.geom_mask is not None:
            self._apply_geom()

    def _gpu_geom(self):
        return self.gpu and self.geom_mask is not None

    def _region_matfield(self):
        has_regions = self.region_map is not None and bool(self.region_mats)
        if not has_regions and not self._gpu_geom():
            return None
        matf = mm.MaterialField3D(self.grid, self._base_material())
        if has_regions:
            for rid, mat in self.region_mats.items():
                self.region_map.set_material(int(rid), matf, mat)
        if self._gpu_geom():
            import numpy as np
            ms = matf.Ms_field
            outside = np.flatnonzero(np.asarray(self.geom_mask.to_numpy()).ravel() < 0.5)
            for i in outside.tolist():
                ms[int(i)] = 0.0
        return matf

    def _attach_regions(self):
        if (self.region_map is None or not self.region_mats) and not self._gpu_geom():
            return
        self._matf = self._region_matfield()
        for fld in (self._demag, self._exch, self._aniso):
            if fld is None:
                continue
            if not _call_method(fld, "set_material_field", self._matf):
                # Never silently fall back to the uniform material (warn once).
                warned = self.__dict__.setdefault("_region_warned", set())
                name = type(fld).__name__
                if name not in warned:
                    warned.add(name)
                    _warn(f"{name}: per-region parameters not supported here; "
                          f"this term uses the global values")

    # -- energy ------------------------------------------------------------
    def field_energy(self, which):
        # Same field set-up as the solvers (_active_fields): synced global
        # parameters, geometry mask and per-region materials. Without the
        # region attach, E_* evaluated before any solve ignored SetRegion.
        self._active_fields()
        m, mat = self.m, self.mat

        def term(name, fld):
            # A field that fails to evaluate is reported, never silently
            # dropped from E_total (v1.3.0; previously `except: pass`).
            try:
                return fld.energy(m, mat)
            except Exception as e:  # noqa: BLE001
                _warn(f"E_{name}: energy evaluation failed "
                      f"({type(e).__name__}: {e}); term reported as NaN")
                return float("nan")

        single = {"exch": self._exch, "demag": self._demag, "anis": self._aniso,
                  "zeeman": self._zeeman, "dmi": self._dmi}.get(which)
        if single is not None:
            return term(which, single)
        if which == "total":
            e = 0.0
            for name, ff in (("demag", self._demag), ("exch", self._exch),
                             ("zeeman", self._zeeman)):
                if ff is not None:
                    e += term(name, ff)
            region_ku = any(abs(getattr(rm, "K_uniaxial", 0.0)) > 0
                            for rm in (self.region_mats or {}).values())
            if (abs(self.ku1) > 0 or region_ku) and self._aniso is not None:
                e += term("anis", self._aniso)
            if abs(self.dind) > 0 and self._dmi is not None:
                e += term("dmi", self._dmi)
            return e
        return 0.0

    # -- spin-transfer torque ----------------------------------------------
    def _active_torques(self):
        if not any(self.stt_J):
            return None
        self._build_fields()
        if self.gpu:
            self._stt = mm.ZhangLiSTTGPU(self.grid, mm.Vec3(*self.stt_J),
                                         self.stt_pol, self.stt_xi)
            ts = mm.SpinTorqueSumGPU()
        else:
            self._stt = mm.ZhangLiSTT(mm.Vec3(*self.stt_J), self.stt_pol, self.stt_xi)
            ts = mm.SpinTorqueSum()
        # mumax3 semantics: Zhang-Li u includes Thiaville's 1/(1+xi^2).
        self._stt.thiaville_u = True
        ts.add(self._stt)
        return ts

    # -- time-dependent excitation -----------------------------------------
    def set_bext_func(self, f):
        """Register a B_ext(t) -> 3-vector [T] callable (re-evaluated each step)."""
        self.bext_func = f

    def _update_bext(self, sim_t):
        if self.bext_func is None:
            return
        bx, by, bz = _as_vec(self.bext_func(sim_t))
        _set(self._zeeman, "H_ext", "set_H_ext",
             mm.Vec3(bx / MU0, by / MU0, bz / MU0))

    # -- fields ------------------------------------------------------------
    def _build_fields(self):
        if self._fields_built:
            return
        self._require_grid()
        g = self.grid
        periodic = any(self.pbc)
        if self.gpu:
            self._demag = (mm.DemagFieldPeriodicGPU(g) if periodic
                           else mm.DemagFieldGPU(g))
            self._exch = mm.ExchangeFieldGPU(g)
            self._aniso = mm.UniaxialAnisotropyFieldGPU(g)
            self._zeeman = mm.ZeemanFieldGPU(g, mm.Vec3(0, 0, 0))
            self._dmi = mm.InterfacialDMIFieldGPU(g, 0.0)
            self._dmi_bulk = mm.BulkDMIFieldGPU(g, 0.0)
        else:
            # CPU fields are stateless w.r.t. the grid (read it from the field
            # at accumulate time); only demag needs the grid for FFT setup.
            self._demag = (mm.DemagFieldPeriodic(g) if periodic
                           else mm.DemagField(g))
            self._exch = mm.ExchangeField()
            self._aniso = mm.UniaxialAnisotropyField()
            self._zeeman = mm.ZeemanField(mm.Vec3(0, 0, 0))
            self._dmi = mm.InterfacialDMIField(0.0)
            self._dmi_bulk = mm.BulkDMIField(0.0)
        self._fields_built = True

    def _sync_params(self):
        """Push current scalar/vector parameters into Material + field objects."""
        self.mat.A_exchange = self.aex
        self.mat.K_uniaxial = self.ku1
        self.mat.easy_axis = mm.Vec3(*self.anisU)
        # Time-dependent B_ext: evaluate at the current sim time for static ops.
        if self.bext_func is not None:
            self.bext = _as_vec(self.bext_func(self.t))
        # Zeeman: B [T] -> H [A/m]  (H_ext is a read/write property)
        H = mm.Vec3(self.bext[0] / MU0, self.bext[1] / MU0, self.bext[2] / MU0)
        _set(self._zeeman, "H_ext", "set_H_ext", H)
        # DMI strength (D is a read/write property)
        _set(self._dmi, "D", "set_D", self.dind)
        # Bulk DMI now uses the mumax3 Dbulk convention directly (D_CS = D_mumax3),
        # so the .mx3 Dbulk maps with no sign change.
        _set(self._dmi_bulk, "D", "set_D", self.dbulk)

    def _active_fields(self):
        """Return (demag_or_None, field_sum_or_effsum) with current params synced."""
        self._build_fields()
        self._sync_params()
        if self.geom_mask is not None:
            _call_method(self._exch, "set_mask", self.geom_mask)   # CPU only; GPU no-op
        self._attach_regions()
        use_dmi = abs(self.dind) > 0
        use_bulk = abs(self.dbulk) > 0
        # Include anisotropy if a global OR any per-region Ku1 is set.
        use_ani = abs(self.ku1) > 0 or \
            any(m.K_uniaxial != 0 for m in self.region_mats.values())
        if self.gpu:
            fs = mm.FieldSumGPU()
            fs.add(self._exch)
            if use_ani:
                fs.add(self._aniso)
            if use_dmi:
                fs.add(self._dmi)
            if use_bulk:
                fs.add(self._dmi_bulk)
            fs.add(self._zeeman)
            if self.enable_demag:
                demag = self._demag
            else:
                # EnableDemag=false: null demag keeps the GPU relax/run APIs
                # usable (previously None made relax() a silent no-op).
                if getattr(self, "_zero_demag", None) is None:
                    self._zero_demag = mm.ZeroDemagGPU()
                demag = self._zero_demag
            return demag, fs
        else:
            fs = mm.EffectiveFieldSum()
            if self.enable_demag:
                fs.add(self._demag)
            fs.add(self._exch)
            if use_ani:
                fs.add(self._aniso)
            if use_dmi:
                fs.add(self._dmi)
            if use_bulk:
                fs.add(self._dmi_bulk)
            fs.add(self._zeeman)
            return None, fs

    # -- magnetization init ------------------------------------------------
    def set_m(self, cfg):
        self._require_grid()
        if isinstance(cfg, Vec):
            cfg = Config("uniform", list(cfg))
        if not isinstance(cfg, Config):
            raise TypeError(f"cannot assign {cfg!r} to m")
        k = cfg.kind
        if k == "uniform":
            self.m.set_uniform(mm.Vec3(*cfg.args))
            self.m.normalize()
        elif k == "vortex":
            cx = self.gridsize[0] * self.cellsize[0] * 0.5
            cy = self.gridsize[1] * self.cellsize[1] * 0.5
            core = 3.0 * min(self.cellsize[0], self.cellsize[1])
            self.m.set_vortex(cx, cy, core)
        elif k in ("random", "randommag"):
            self._set_random()
        elif k == "twodomain":
            self._set_twodomain(cfg.args)
        elif k in ("neelskyrmion", "blochskyrmion"):
            self._set_skyrmion(k, cfg.args)
        else:
            _warn(f"unsupported m initialiser '{k}', leaving m unchanged")
        self._apply_geom()

    def _set_skyrmion(self, kind, args):
        """mumax3 NeelSkyrmion / BlochSkyrmion (engine/config.go): centred on
        the mesh, w = 8*dx, mz = 2*pol*(exp(-r^2/w^2) - 1/2),
        in-plane = charge*(x,y)/r (Neel) or charge*(-y,x)/r (Bloch) times
        (1 - |mz|); the centre cell (r = 0) is (0, 0, pol). Coordinates are
        cell centres measured from the mesh centre, as in mumax3."""
        import numpy as np
        charge = int(args[0]) if len(args) > 0 else 1
        pol = int(args[1]) if len(args) > 1 else -1
        nx, ny, nz = self.gridsize
        dx, dy, _ = self.cellsize
        w2 = (8.0 * dx) ** 2
        x = (np.arange(nx) + 0.5) * dx - 0.5 * nx * dx
        y = (np.arange(ny) + 0.5) * dy - 0.5 * ny * dy
        X, Y = np.meshgrid(x, y)                      # (ny, nx)
        r2 = X * X + Y * Y
        r = np.sqrt(r2)
        mz = 2.0 * pol * (np.exp(-r2 / w2) - 0.5)
        with np.errstate(invalid="ignore", divide="ignore"):
            if kind == "neelskyrmion":
                mx = X * charge / r * (1 - np.abs(mz))
                my = Y * charge / r * (1 - np.abs(mz))
            else:
                mx = -Y * charge / r * (1 - np.abs(mz))
                my = X * charge / r * (1 - np.abs(mz))
        bad = ~np.isfinite(mx) | ~np.isfinite(my)
        mx[bad] = 0.0; my[bad] = 0.0; mz[bad] = float(pol)
        v = np.stack([mx, my, mz], axis=-1)           # (ny, nx, 3)
        v = np.broadcast_to(v, (nz, ny, nx, 3)).copy()
        mm.from_numpy(self.m, v)
        self.m.normalize()

    def _set_random(self):
        import numpy as np
        nx, ny, nz = self.gridsize
        v = np.random.normal(size=(nz, ny, nx, 3))
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        mm.from_numpy(self.m, v)

    def _set_twodomain(self, args):
        # twodomain(ax,ay,az, wx,wy,wz, bx,by,bz): domain a | wall w | domain b.
        # mumax3 seeds a wall of magnetization w between the two domains — the
        # transverse core is essential: a pure a|b step (w ignored) is a
        # symmetric saddle the relaxer cannot widen, leaving an under-relaxed
        # 1-cell wall. We interpolate a tanh domain profile with a sech-weighted
        # core so the relaxer has a symmetry-breaking seed.
        import math
        a = args[0:3]; w = args[3:6]; b = args[6:9]
        nx, ny, nz = self.gridsize
        x0 = 0.5 * nx
        width = max(2.0, 0.05 * nx)          # seed width in cells (relaxer refines)
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    s = ((i + 0.5) - x0) / width
                    f = 0.5 * (1.0 + math.tanh(s))       # 0 (domain a) -> 1 (b)
                    core = 1.0 / math.cosh(s)            # peaks at the wall centre
                    vx = (1 - f) * a[0] + f * b[0] + core * w[0]
                    vy = (1 - f) * a[1] + f * b[1] + core * w[1]
                    vz = (1 - f) * a[2] + f * b[2] + core * w[2]
                    self.m[i + nx * (j + ny * k)] = mm.Vec3(vx, vy, vz)
        self.m.normalize()

    # -- solvers -----------------------------------------------------------
    def relax(self):
        if self._gpu_geom():
            if not self.__dict__.get("_warned_geom_relax"):
                self._warned_geom_relax = True
                _warn("relax() with setgeom on the GPU backend uses the BB "
                      "minimiser (RelaxGPU has no geometry mask); use gpu=False "
                      "for the damped-LLG relax")
            return self.minimize()
        demag, fs = self._active_fields()
        if self.gpu and demag is not None and not any(self.pbc):
            relax = mm.RelaxGPU(self.grid)
            opts = mm.RelaxGPUOptions()
            opts.dt = self._safe_dt()
            relax.upload(self.m)
            self.relax_steps = int(relax.run(self.mat, demag, fs, opts))
            relax.download(self.m)
            self.relax_converged = bool(relax.converged)
            if relax.stopped_by_stall:
                _warn(f"relax(): torque stopped decreasing at max|m x H| = "
                      f"{relax.last_max_torque:.3g} A/m (> {opts.threshold:g} A/m "
                      f"threshold; precision floor) after {self.relax_steps} steps")
            elif not relax.converged:
                _warn(f"relax(): not converged after {self.relax_steps} steps "
                      f"(max|m x H| = {relax.last_max_torque:.3g} A/m)")
        else:
            self._relax_via_stepping()

    def minimize(self):
        """mumax3 Minimize(): Barzilai-Borwein steepest descent.

        Paths (MinimizeMethod = "bb", the default since v1.3.0):
          * GPU backend, open BC   -> MinimizeBBGPU (FieldSumGPU fields)
          * CPU backend (open/PBC) -> CPU minimize_bb (float64 reference);
                                      per-region Ms = 0 cells are excluded
          * GPU backend with PBC   -> unchanged fallback (high-damping RK4
                                      stepping, as relax()); BB is not used
                                      there because the GPU relax/minimize
                                      paths have never been wired to PBC.
        MinimizerStop / MinimizerSamples / MinimizeWallClockTime are honoured
        by both BB paths. MinimizeMethod = "descent" restores the pre-1.3.0
        behaviour (MinimizeGPU energy line search on GPU, stepping fallback
        otherwise).
        """
        method = str(self.minimize_method).strip().lower()
        if method in ("descent", "linesearch", "legacy"):
            return self._minimize_descent()
        if method not in ("bb", "barzilai-borwein", "barzilaiborwein"):
            _warn(f"MinimizeMethod '{self.minimize_method}' unknown; using \"bb\"")
        demag, fs = self._active_fields()
        # Energy guard (not in mumax3): BB is non-monotone and stops on max|dm|,
        # so it can end on a stationary point that is not a minimum (measured:
        # an in-plane flux-closure saddle of a PMA film, 4/100 float32 runs here
        # and 1/100 in mumax3 Minimize() from perturbed seeds). A final energy
        # above the starting one exposes that; warn instead of returning silently.
        e_start = self._energy_or_none()
        if self.gpu and demag is not None and not any(self.pbc):
            mini = mm.MinimizeBBGPU(self.grid)
            if self._matf is not None:
                # Ms = 0 regions carry no moment: keep them out of the descent
                # and the stopping criterion, as the CPU minimize_bb does.
                mini.set_Ms_field(self._matf.Ms_field)
            if self.geom_mask is not None:
                mini.set_mask(self.geom_mask)
            opts = mm.MinimizeBBGPUOptions()
            opts.stop_max_dm = float(self.minimizer_stop)
            opts.samples = int(self.minimizer_samples)
            opts.wall_clock_s = float(self.minimize_wallclock)
            mini.upload(self.m)
            mini.run(self.mat, demag, fs, opts)
            mini.download(self.m)
            self.minimize_converged = bool(mini.converged)
            self.minimize_steps = int(mini.steps)
        elif not self.gpu:
            opts = mm.MinimizeBBOptions()
            opts.stop_max_dm = float(self.minimizer_stop)
            opts.samples = int(self.minimizer_samples)
            opts.wall_clock_s = float(self.minimize_wallclock)
            res = mm.minimize_bb(self.m, self.mat, fs, opts, self._matf)
            self.minimize_converged = bool(res.converged)
            self.minimize_steps = int(res.steps)
        else:
            self._relax_via_stepping()
            self.minimize_converged = None
            self.minimize_steps = None
            return
        if not self.minimize_converged and float(self.minimize_wallclock) != 0.0:
            _warn(f"minimize(): not converged after {self.minimize_steps} steps")
        e_end = self._energy_or_none()
        self.minimize_energy_rose = (e_start is not None and e_end is not None
                                     and e_end - e_start > 1e-5 * max(abs(e_start), abs(e_end)))
        if self.minimize_energy_rose:
            _warn(f"minimize(): total energy rose from {e_start:.6e} J to {e_end:.6e} J; "
                  "the descent stopped at a stationary point that is not a minimum "
                  "(e.g. a saddle). relax() first, or restart from a perturbed state.")

    def _energy_or_none(self):
        try:
            e = float(self.field_energy("total"))
        except Exception:  # noqa: BLE001  (guard must never break minimize)
            return None
        return e if math.isfinite(e) else None

    def _minimize_descent(self):
        """Pre-1.3.0 minimize(): MinimizeGPU (energy line search) on GPU."""
        self.minimize_converged = None
        self.minimize_steps = None
        demag, fs = self._active_fields()
        if self.gpu and demag is not None and not any(self.pbc):
            mini = mm.MinimizeGPU(self.grid)
            opts = mm.MinimizeGPUOptions()
            sdt = self._safe_dt()
            opts.dt_init = sdt
            opts.dt_max = sdt * 20
            opts.dt_min = sdt * 1e-4
            mini.upload(self.m)
            mini.run(self.mat, demag, fs, opts)
            mini.download(self.m)
        else:
            self._relax_via_stepping()

    def _relax_via_stepping(self):
        """Backend-agnostic relax: high-damping RK4 until <m> stops moving."""
        save_alpha = self.mat.alpha
        self.mat.alpha = 1.0
        dt = self._default_dt()
        integ, stepper = self._make_rk4(dt)
        prev = None
        for it in range(400):
            for _ in range(25):
                stepper()
            self._download(integ)
            cur = self._avg_m()
            if prev is not None and max(abs(cur[i] - prev[i]) for i in range(3)) < 1e-5:
                break
            prev = cur
        else:
            _warn("relax/minimize (stepping fallback): <m> still changing after "
                  "10000 steps; state is not converged")
        self._download(integ)
        self.mat.alpha = save_alpha

    def _require_no_gpu_geom(self, what):
        if self._gpu_geom():
            raise RuntimeError(f"{what} with setgeom needs the CPU backend "
                               f"(gpu=False): the GPU integrators have no geometry mask")

    def run(self, t):
        self._require_no_gpu_geom("run()")
        demag, fs = self._active_fields()
        torques = self._active_torques()
        if self.gpu:
            self._run_gpu(demag, fs, t, torques)
        else:
            self._run_cpu(fs, t, torques)
        self.t += t

    def steps(self, n):
        self._require_no_gpu_geom("steps()")
        demag, fs = self._active_fields()
        torques = self._active_torques()
        dt = self._default_dt()
        integ, stepper = self._make_rk4(dt, torques)
        for _ in range(int(n)):
            stepper()
            self.t += dt
        self._download(integ)

    def _rk45_opts(self):
        """Build RK45 GPU options from MaxErr (with a tiny dt_min so fine,
        stiff meshes don't bail with 'step size reached minimum')."""
        if not hasattr(mm, "RK45GPUOptions"):
            return None
        sdt = self._safe_dt()
        o = mm.RK45GPUOptions()
        o.rtol = self.maxerr if self.maxerr > 0 else 1e-5
        o.atol = o.rtol * 0.1
        o.dt_min = self.mindt if self.mindt > 0 else sdt * 1e-4
        o.dt_max = self.maxdt if self.maxdt > 0 else sdt * 50
        o.dt_init = sdt
        return o

    def _run_gpu(self, demag, fs, t, torques=None):
        adaptive = self.solver in (5, 6) and demag is not None
        if adaptive:
            o = self._rk45_opts()
            integ = mm.RK45IntegratorGPU(self.grid, o) if o is not None \
                else mm.RK45IntegratorGPU(self.grid)
            integ.upload(self.m)
            elapsed = 0.0
            while elapsed < t * (1 - 1e-9):
                self._update_bext(self.t + elapsed)
                if torques is not None:
                    dt = integ.step(self.mat, demag, fs, torques)
                else:
                    dt = integ.step(self.mat, demag, fs)
                elapsed += dt
                self._handle_autosave(integ, elapsed)
            integ.download(self.m)
        else:
            dt = self._default_dt()
            integ = mm.RK4IntegratorGPU(self.grid, dt)
            integ.upload(self.m)
            n = max(1, int(round(t / dt)))
            for k in range(n):
                self._update_bext(self.t + k * dt)
                if torques is not None:
                    integ.step(self.mat, demag, fs, torques)
                else:
                    integ.step(self.mat, demag, fs)
                self._handle_autosave(integ, (k + 1) * dt)
            integ.download(self.m)

    def _run_cpu(self, fs, t, torques=None):
        dt = self._default_dt()
        integ = mm.RK45Integrator()       # adaptive DOPRI5 (default tolerances)
        elapsed = 0.0
        guard = 0
        while elapsed < t * (1 - 1e-9):
            self._update_bext(self.t + elapsed)
            adv = integ.step(self.m, self.mat, fs, torques)
            elapsed += (adv if adv else dt)
            guard += 1
            if guard > 10_000_000:
                break

    # -- integrator helpers (for stepping-based relax/steps) ---------------
    def _make_rk4(self, dt, torques=None):
        demag, fs = self._active_fields()
        if self.gpu:
            integ = mm.RK4IntegratorGPU(self.grid, dt)
            integ.upload(self.m)
            if torques is not None:
                stepper = lambda: integ.step(self.mat, demag, fs, torques)
            else:
                stepper = lambda: integ.step(self.mat, demag, fs)
        else:
            integ = mm.RK4Integrator(dt)
            if torques is not None:
                stepper = lambda: integ.step(self.m, self.mat, fs, torques)
            else:
                stepper = lambda: integ.step(self.m, self.mat, fs)
        return integ, stepper

    def _download(self, integ):
        if self.gpu:
            integ.download(self.m)

    def _max_angle(self, integ):
        if self.gpu and hasattr(integ, "max_angle_gpu"):
            return integ.max_angle_gpu()
        return None

    def _safe_dt(self):
        """Exchange-limited stable explicit timestep for the current grid/material.
        Without this, the relax/RK4 fixed dt (tuned for ~5 nm cells) diverges on
        fine, stiff meshes (e.g. 2 nm) — the dominant rate scales as 1/dx^2."""
        g = self.grid
        dmin = min(g.dx, g.dy, g.dz)
        A = self.aex if self.aex > 0 else 1.3e-11
        Ms = self.mat.Ms if self.mat.Ms > 0 else 8e5
        gamma0 = 1.7595e11
        omega = gamma0 * (2.0 * A / Ms) * 4.0 / (dmin * dmin)
        return 0.2 / omega

    def _default_dt(self):
        if self.maxdt and self.maxdt > 0:
            return self.maxdt
        return self._safe_dt()

    # -- outputs -----------------------------------------------------------
    def _avg_m(self):
        return mm.mean_magnetization(self.m)

    def save(self, basename=None):
        name = basename or self.basename
        path = os.path.join(self.outdir, f"{name}{self.save_counter:06d}.ovf")
        mm.save_ovf(path, self.m)
        self.save_counter += 1
        print(f"  saved {path}")

    def table_save(self, at=None):
        if self.table_path is None:
            self.table_path = os.path.join(self.outdir, f"{self.basename}.txt")
        t = self.t if at is None else at
        new = not self.table_started
        with open(self.table_path, "a", encoding="utf-8") as fh:
            if new:
                cols = "".join(f"\t{lbl}" for lbl, _ in self.table_energy_cols)
                fh.write("# t (s)\tmx\tmy\tmz" + cols + "\n")
                self.table_started = True
            mx, my, mz = self._avg_m()
            row = f"{t:.6e}\t{mx:.6e}\t{my:.6e}\t{mz:.6e}"
            for _lbl, which in self.table_energy_cols:
                row += f"\t{self.field_energy(which):.6e}"
            fh.write(row + "\n")

    def add_autosave(self, interval):
        self.autosaves.append(["save", float(interval), float(interval)])

    def add_tableautosave(self, interval):
        self.autosaves.append(["table", float(interval), float(interval)])

    def _handle_autosave(self, integ, elapsed):
        if not self.autosaves:
            return
        cur = self.t + elapsed
        for entry in self.autosaves:
            kind, interval, nxt = entry
            if cur + 1e-18 >= nxt:
                if self.gpu:
                    integ.download(self.m)
                if kind == "save":
                    self.save()
                else:
                    self.table_save(at=cur)
                entry[2] = nxt + interval


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _as_vec(v):
    if isinstance(v, (Vec, tuple, list)) and len(v) == 3:
        return (float(v[0]), float(v[1]), float(v[2]))
    raise TypeError(f"expected a 3-vector, got {v!r}")


def _has_ident(toks, name):
    return any(t.kind == "IDENT" and t.value == name for t in toks)


def _config_to_vec(cfg):
    if isinstance(cfg, Config) and cfg.kind == "uniform":
        return tuple(float(x) for x in cfg.args[:3])
    if isinstance(cfg, (Vec, tuple, list)) and len(cfg) == 3:
        return tuple(float(x) for x in cfg)
    raise TypeError(f"expected uniform(...) or vector(...), got {cfg!r}")


def _call_method(obj, method, *args):
    """Call obj.method(*args) if it exists; return False if absent/failed."""
    fn = getattr(obj, method, None)
    if callable(fn):
        try:
            fn(*args)
            return True
        except Exception:
            return False
    return False


def _set(obj, prop, method, val):
    """Set a value via a pybind property (preferred) or a setter method."""
    try:
        setattr(obj, prop, val)
        return True
    except Exception:
        pass
    fn = getattr(obj, method, None)
    if callable(fn):
        try:
            fn(val)
            return True
        except Exception:
            return False
    return False


def _warn(msg):
    print(f"[mx3 warning] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Interpreter — dispatch parsed statements onto the Engine
# ---------------------------------------------------------------------------
_OUTPUT_FUNCS = {"save", "saveas", "autosave", "tableadd", "tableaddvar", "print"}

# mumax3 energy quantity (lower-cased) -> (column label, Engine.field_energy key)
_ENERGY_MAP = {
    "e_total": ("E_total", "total"),
    "e_exch": ("E_exch", "exch"), "e_exchange": ("E_exch", "exch"),
    "e_demag": ("E_demag", "demag"),
    "e_zeeman": ("E_Zeeman", "zeeman"),
    "e_anis": ("E_anis", "anis"),
    "e_dmi": ("E_dmi", "dmi"),
}


def _split_args(toks):
    """Split a flat token list by top-level commas (respecting nested parens)."""
    groups, cur, depth = [], [], 0
    for t in toks:
        if t.kind == "OP" and t.value == "(":
            depth += 1; cur.append(t)
        elif t.kind == "OP" and t.value == ")":
            depth -= 1; cur.append(t)
        elif t.kind == "OP" and t.value == "," and depth == 0:
            groups.append(cur); cur = []
        else:
            cur.append(t)
    if cur:
        groups.append(cur)
    return groups


class Interpreter:
    def __init__(self, engine=None, outdir="."):
        self.eng = engine or Engine(outdir=outdir)
        self.env = {}            # user variables (name := expr)

    def run_source(self, src):
        try:
            nodes = _Parser(tokenize(src)).parse_program()
        except Exception as e:
            _warn(f"parse error: {type(e).__name__}: {e}")
            return
        self._exec_block(nodes)

    def _exec_block(self, nodes):
        for node in nodes:
            try:
                self._exec_node(node)
            except Exception as e:
                _warn(f"{type(e).__name__}: {e}  [{_node_str(node)}]")

    def _exec_node(self, node):
        kind = node[0]
        if kind == "assign":
            self._do_assign(node[1], node[2], node[3])
        elif kind == "call":
            self._do_call(node[1], node[2])
        elif kind == "for":
            self._exec_for(node)
        elif kind == "if":
            self._exec_if(node)
        elif kind == "method":
            self._do_method(node[1], node[2], node[3])
        elif kind == "nop":
            pass
        else:
            _warn(f"unrecognised statement: {_node_str(node)}")

    def _exec_for(self, node):
        _, init, cond, post, body = node
        self._exec_node(init)
        guard = 0
        while _truth(eval_expr(cond, self.env)):
            self._exec_block(body)
            self._exec_node(post)
            guard += 1
            if guard > 1_000_000:
                _warn("for loop exceeded 1e6 iterations, aborting")
                break

    def _exec_if(self, node):
        _, cond, then_body, else_body = node
        if _truth(eval_expr(cond, self.env)):
            self._exec_block(then_body)
        else:
            self._exec_block(else_body)

    def _get_var(self, name):
        if name in self.env:
            return self.env[name]
        e = self.eng
        return {"msat": e.mat.Ms, "aex": e.aex, "alpha": e.mat.alpha,
                "ku1": e.ku1, "dind": e.dind, "dbulk": e.dbulk,
                "maxerr": e.maxerr, "maxdt": e.maxdt, "mindt": e.mindt,
                "minimizerstop": e.minimizer_stop,
                "minimizersamples": e.minimizer_samples,
                "minimizewallclocktime": e.minimize_wallclock}.get(name, 0.0)

    def _do_assign(self, name, op, rhs_toks):
        if op in ("++", "--"):
            self.env[name] = self._get_var(name) + (1.0 if op == "++" else -1.0)
            return
        # Time-dependent B_ext: defer the expression and re-evaluate it (with the
        # current sim time bound to `t`) before every integration step.
        if name == "b_ext" and op in ("=", ":=") and _has_ident(rhs_toks, "t"):
            toks, env = list(rhs_toks), self.env
            self.eng.set_bext_func(lambda tt: eval_expr(toks, dict(env, t=tt)))
            return
        val = eval_expr(rhs_toks, self.env)
        if op in ("+=", "-=", "*=", "/="):
            cur = self._get_var(name)
            if op == "+=":
                val = cur + val
            elif op == "-=":
                val = cur - val
            elif op == "*=":
                val = cur * val
            else:
                val = cur / val
        e = self.eng
        if name == "msat":
            e.mat.Ms = float(val)
        elif name == "aex":
            e.aex = float(val)
        elif name == "alpha":
            e.mat.alpha = float(val)
        elif name in ("ku1", "k1"):
            e.ku1 = float(val)
        elif name == "anisu":
            e.anisU = tuple(val) if isinstance(val, Vec) else (0, 0, 1)
        elif name == "dind":
            e.dind = float(val)
        elif name == "dbulk":
            e.dbulk = float(val)
        elif name == "b_ext":
            e.bext = tuple(val) if isinstance(val, Vec) else (0, 0, 0)
            e.bext_func = None
        elif name == "j":
            e.stt_J = tuple(val) if isinstance(val, Vec) else (0, 0, 0)
        elif name == "pol":
            e.stt_pol = float(val)
        elif name == "xi":
            e.stt_xi = float(val)
        elif name == "enabledemag":
            e.enable_demag = bool(val)
        elif name == "maxerr":
            e.maxerr = float(val)
        elif name == "maxdt":
            e.maxdt = float(val)
        elif name == "mindt":
            e.mindt = float(val)
        elif name == "minimizerstop":
            e.minimizer_stop = float(val)
        elif name == "minimizersamples":
            if int(val) < 1:
                raise ValueError("MinimizerSamples must be >= 1")
            e.minimizer_samples = int(val)
        elif name == "minimizewallclocktime":
            e.minimize_wallclock = float(val)
        elif name == "minimizemethod":
            e.minimize_method = str(val)
        elif name == "m":
            e.set_m(val)
        else:
            self.env[name] = val      # user variable / unknown global

    def _do_call(self, name, inner_toks):
        e = self.eng
        if name in _OUTPUT_FUNCS:
            self._do_output(name, _split_args(inner_toks))
            return
        args = [eval_expr(g, self.env) for g in _split_args(inner_toks)] if inner_toks else []
        if name == "setgridsize":
            e.set_gridsize(*args)
        elif name == "setcellsize":
            e.set_cellsize(*args)
        elif name == "setpbc":
            e.pbc = tuple(int(a) for a in args)
            if any(e.pbc):
                _warn("SetPBC: approximated — the demag becomes periodic along ALL "
                      "three axes with the k=0 (uniform) mode removed (no thin-film "
                      "N_z), the repetition counts are ignored, and exchange/DMI "
                      "keep Neumann boundaries; results can differ from mumax3")
        elif name == "setsolver":
            e.solver = int(args[0])
        elif name == "relax":
            print("relax()..."); e.relax(); self._report()
        elif name == "minimize":
            print("minimize()..."); e.minimize(); self._report()
        elif name == "run":
            print(f"run({args[0]:.3e})..."); e.run(float(args[0])); self._report()
        elif name == "steps":
            print(f"steps({int(args[0])})..."); e.steps(int(args[0])); self._report()
        elif name == "tablesave":
            e.table_save()
        elif name == "tableautosave":
            e.add_tableautosave(float(args[0]))
        elif name == "setgeom":
            e.set_geom(args[0])
        elif name == "defregion":
            e.def_region(int(args[0]), args[1])
        elif name in ("edgesmooth", "tablesaveafter"):
            _warn(f"'{name}(...)' not supported, skipped")
        else:
            _warn(f"unknown command '{name}(...)', skipped")

    def _do_output(self, name, arg_groups):
        e = self.eng
        if name == "print":
            vals = []
            for g in arg_groups:
                try:
                    vals.append(eval_expr(g, self.env))
                except Exception:
                    vals.append(" ".join(str(t.value) for t in g))
            print("print:", *vals)
        elif name == "save":
            e.save()
        elif name == "saveas":
            sname = _first_string(arg_groups[1:]) or e.basename
            e.save(sname)
        elif name == "autosave":
            interval = eval_expr(arg_groups[-1], self.env)
            e.add_autosave(float(interval))
        elif name in ("tableadd", "tableaddvar"):
            for g in arg_groups:
                ident = next((t.value for t in g if t.kind == "IDENT"), None)
                col = _ENERGY_MAP.get(ident)
                if col and col not in self.eng.table_energy_cols:
                    self.eng.table_energy_cols.append(col)

    def _do_method(self, obj, method, inner):
        if obj == "m" and method == "loadfile":
            path = next((t.value for t in inner if t.kind == "STRING"), None)
            if path is None:
                _warn("m.LoadFile needs a file name")
                return
            self.eng.load_m(path)
            return
        if method != "setregion":
            _warn(f"method '{obj}.{method}(...)' not supported, skipped")
            return
        args = [eval_expr(g, self.env) for g in _split_args(inner)]
        if len(args) < 2:
            _warn(f"{obj}.SetRegion needs (id, value)")
            return
        rid, val = int(args[0]), args[1]
        if obj == "m":
            self.eng.set_region_m(rid, val)
        elif obj in ("msat", "aex", "ku1", "k1", "alpha", "anisu"):
            self.eng.set_region_param(obj, rid, val)
        else:
            _warn(f"SetRegion on '{obj}' not supported")

    def _report(self):
        mx, my, mz = self.eng._avg_m()
        print(f"  t={self.eng.t:.4e}s  <m>=({mx:+.4f}, {my:+.4f}, {mz:+.4f})")


def _matched_inner(toks, open_idx):
    """Return tokens strictly inside the parens that open at toks[open_idx]."""
    depth = 0
    for k in range(open_idx, len(toks)):
        if toks[k].kind == "OP" and toks[k].value == "(":
            depth += 1
        elif toks[k].kind == "OP" and toks[k].value == ")":
            depth -= 1
            if depth == 0:
                return toks[open_idx + 1:k]
    raise SyntaxError("unbalanced parentheses")


def _first_string(arg_groups):
    for g in arg_groups:
        for t in g:
            if t.kind == "STRING":
                return t.value
    return None


# ---------------------------------------------------------------------------
# Statement parser — token stream -> statement AST (supports for / if / else)
# ---------------------------------------------------------------------------
class _Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0

    def _peek(self):
        return self.toks[self.i]

    def _next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def _skip_terms(self):
        while self._peek().kind == "NEWLINE" or \
                (self._peek().kind == "OP" and self._peek().value == ";"):
            self.i += 1

    def parse_program(self):
        stmts = []
        self._skip_terms()
        while self._peek().kind != "EOF":
            stmts.append(self._statement())
            self._skip_terms()
        return stmts

    def _block(self):
        if not (self._peek().kind == "OP" and self._peek().value == "{"):
            raise SyntaxError("expected '{'")
        self._next()
        stmts = []
        self._skip_terms()
        while not (self._peek().kind == "OP" and self._peek().value == "}"):
            if self._peek().kind == "EOF":
                raise SyntaxError("unclosed '{'")
            stmts.append(self._statement())
            self._skip_terms()
        self._next()                       # consume '}'
        return stmts

    def _statement(self):
        t = self._peek()
        if t.kind == "IDENT" and t.value == "for":
            return self._for()
        if t.kind == "IDENT" and t.value == "if":
            return self._if()
        return _parse_simple(self._collect())

    def _collect(self):
        """Collect tokens until a top-level NEWLINE / ';' / '}' terminator."""
        toks, depth = [], 0
        while True:
            t = self._peek()
            if t.kind == "EOF":
                break
            if depth == 0 and (t.kind == "NEWLINE" or
                               (t.kind == "OP" and t.value in (";", "}"))):
                break
            if t.kind == "OP" and t.value == "(":
                depth += 1
            elif t.kind == "OP" and t.value == ")":
                depth -= 1
            toks.append(self._next())
        return toks

    def _header(self):
        """Collect tokens up to the top-level '{' that opens a block."""
        toks, depth = [], 0
        while True:
            t = self._peek()
            if t.kind == "EOF":
                raise SyntaxError("expected '{'")
            if depth == 0 and t.kind == "OP" and t.value == "{":
                break
            if t.kind == "OP" and t.value == "(":
                depth += 1
            elif t.kind == "OP" and t.value == ")":
                depth -= 1
            toks.append(self._next())
        return toks

    def _for(self):
        self._next()                       # 'for'
        header = self._header()
        body = self._block()
        parts = _split_semicolons(header)
        if len(parts) == 3:
            return ("for", _parse_simple(parts[0]), parts[1],
                    _parse_simple(parts[2]), body)
        if len(parts) == 1:                # for <cond> { ... }
            return ("for", ("nop",), parts[0], ("nop",), body)
        raise SyntaxError("malformed 'for' header")

    def _if(self):
        self._next()                       # 'if'
        cond = self._header()
        then_body = self._block()
        else_body = []
        save = self.i
        self._skip_terms()
        if self._peek().kind == "IDENT" and self._peek().value == "else":
            self._next()
            self._skip_terms()
            if self._peek().kind == "IDENT" and self._peek().value == "if":
                else_body = [self._if()]
            else:
                else_body = self._block()
        else:
            self.i = save                  # no else — don't swallow terminators
        return ("if", cond, then_body, else_body)


def _split_semicolons(toks):
    groups, cur, depth = [], [], 0
    for t in toks:
        if t.kind == "OP" and t.value == "(":
            depth += 1; cur.append(t)
        elif t.kind == "OP" and t.value == ")":
            depth -= 1; cur.append(t)
        elif t.kind == "OP" and t.value == ";" and depth == 0:
            groups.append(cur); cur = []
        else:
            cur.append(t)
    groups.append(cur)
    return groups


def _parse_simple(toks):
    if not toks:
        return ("nop",)
    if len(toks) == 2 and toks[0].kind == "IDENT" and toks[1].value in ("++", "--"):
        return ("assign", toks[0].value, toks[1].value, [])
    if len(toks) >= 2 and toks[0].kind == "IDENT" and toks[1].kind == "OP" \
            and toks[1].value in ("=", ":=", "+=", "-=", "*=", "/="):
        return ("assign", toks[0].value, toks[1].value, toks[2:])
    if len(toks) >= 2 and toks[0].kind == "IDENT" and toks[1].value == "(":
        return ("call", toks[0].value, _matched_inner(toks, 1))
    if len(toks) >= 4 and toks[0].kind == "IDENT" and toks[1].value == "." \
            and toks[2].kind == "IDENT" and toks[3].value == "(":
        return ("method", toks[0].value, toks[2].value, _matched_inner(toks, 3))
    return ("unknown", toks)


def _node_str(node):
    return f"<{node[0]} {node[1] if len(node) > 1 else ''}>"


def _logical_lines(src):
    """Yield (lineno, statement), joining physical lines while parens are
    unbalanced so multi-line calls work, then splitting on ';'."""
    src = _strip_comments(src)
    buf, depth, start = "", 0, 0
    for n, phys in enumerate(src.split("\n"), 1):
        if not buf:
            start = n
        buf += (" " if buf else "") + phys.strip()
        depth += phys.count("(") - phys.count(")")
        if depth <= 0 and buf.strip():
            for part in buf.split(";"):
                if part.strip():
                    yield start, part.strip()
            buf, depth = "", 0
    if buf.strip():
        yield start, buf.strip()


# ---------------------------------------------------------------------------
# Public entry point + CLI
# ---------------------------------------------------------------------------
def run_mx3(path, outdir=None, gpu=None):
    """Parse and execute a .mx3 script file. Returns the Engine (with final m)."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    if outdir is None:
        outdir = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(outdir, exist_ok=True)
    eng = Engine(gpu=gpu, outdir=outdir)
    backend = "GPU" if eng.gpu else "CPU"
    print(f"=== mx3: running {path}  (backend: {backend}) ===")
    Interpreter(eng).run_source(src)
    print("=== mx3: done ===")
    return eng


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("usage: python -m micromag.mx3 <script.mx3> [outdir]", file=sys.stderr)
        return 2
    run_mx3(argv[0], outdir=(argv[1] if len(argv) > 1 else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
