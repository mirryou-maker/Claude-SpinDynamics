"""mx3 — a mumax3-compatible ``.mx3`` script runner for micromag.

Parses and executes a subset of the mumax3 scripting language on top of the
micromag engine (GPU when ``cuda_available()``, else CPU). Defaults, units and
initial configurations follow mumax3.

A statement that this runner cannot honour stops the script with ``Mx3Error``
and the line number (CLI exit code 1), so a script that runs to the end was
executed completely. ``run_mx3(..., strict=False)`` / ``--lenient`` prints a
warning and skips the statement instead; the result can then differ from mumax3.

Supported subset
----------------
Geometry / grid
    SetGridSize(nx, ny, nz), SetCellSize(cx, cy, cz), SetMesh(..., 0, 0, 0)
    SetPBC(px, py, pz)                 # non-zero: lenient mode only (approximate)

Material parameters (mumax3 settable quantities)
    Msat [A/m], Aex [J/m], alpha, Ku1 [J/m^3], anisU = vector(x, y, z)
                                       # defaults 0, as in mumax3 (no anisU: no anisotropy)
    Dind (interfacial DMI), Dbulk (bulk DMI) [J/m^2]
    B_ext = vector(bx, by, bz)         # Tesla
    EnableDemag = true|false

Current (Zhang-Li torque)
    J = vector(jx, jy, jz), Pol, xi, DisableZhangLiTorque
    # set J after relax()/minimize(): mumax3 includes the torque there

Magnetization initial state (formulas of mumax3 engine/config.go)
    m = uniform(x, y, z) | vortex(circ, pol) | antivortex(circ, pol)
      | twodomain(ax,ay,az, wx,wy,wz, bx,by,bz)
      | NeelSkyrmion(charge, pol) | BlochSkyrmion(charge, pol)
      | RandomMag() | RandomMagSeed(n) # other random numbers than mumax3
    m.SetCell(ix, iy, iz, vector(...)), m.LoadFile("file.ovf")

Solver controls
    MaxErr, MaxDt, MinDt, FixDt
    SetSolver(n)                       # 5 = Dormand-Prince RK45 (default), used for
                                       # every n; with FixDt, 1, 2 and 4 use RK4

Geometry (GPU: relax()/minimize() only; run()/steps() need the CPU backend)
    setgeom(ellipse(dx, dy) | circle(d) | rect(lx, ly) | square(s) |
            cylinder(d, h) | cuboid(lx, ly, lz) | ellipsoid(dx, dy, dz))

Regions (per-region material / initial magnetisation)
    defregion(id, shape)
    Msat | Aex | Ku1 | anisU | alpha .SetRegion(id, val)   # alpha: CPU backend;
                                       # id -1 = all regions
    m.SetRegion(id, <initial state>)

Time-dependent excitation
    B_ext = vector(B0*sin(2*pi*f*t), 0, 0)   # any expression in `t`; the other
                                       # variables keep the value they have here

Control flow (Go-style braces)
    for init; cond; post { ... }       # e.g. for i := 0; i < N; i++ { ... }
    if cond { ... } else { ... }
    variables declared inside a block end with it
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
    saveas(m, "name")                  # -> name.ovf
    autosave(m, interval), tableautosave(interval)
    tableSave()                        # append averaged m to <basename>.txt
    tableAdd(E_total | E_exch | E_demag | E_Zeeman | E_anis | B_ext)
    tableAddVar(x, "name", "unit")
    print(...), expect(msg, have, want, err), expectv(...)

Expressions: numbers, + - * /, parentheses, vector(...), the usual math
functions, constants pi and mu0, user variables (``name := expr``), parameter
and energy names, t, m.average(), m.comp(i).average(), Index2Coord(i, j, k).

E_exch includes the DMI energy, as in mumax3 (-1/2 sum M.B dV).

The Zhang-Li derivative in the outermost cells is one-sided here, (m1-m0)/dx;
mumax3 uses (m1-m0)/(2 dx) there. The gyromagnetic ratio is 1.76086e11 rad/(T s); mumax3 uses 1.7595e11, so
precession here is 0.08 % faster.

Not supported (an error, not silently ignored): Temp, FixedLayer (Slonczewski
torque), Ku2, cubic anisotropy, magnetoelastic terms, frozen spins, moving
window, saving quantities other than m, shape methods (.transl, .sub, ...), and
everything else not listed above.

CLI:  python -m micromag.mx3 script.mx3 [outdir] [--lenient] [--cpu]
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import sys

import micromag as mm

MU0 = 4.0e-7 * math.pi


class Mx3Error(RuntimeError):
    """A script statement failed or is not supported (strict mode)."""


class Mx3Unsupported(Mx3Error):
    """A mumax3 feature this runner does not implement."""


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
    __slots__ = ("kind", "value", "line")

    def __init__(self, kind, value, line=0):
        self.kind = kind
        self.value = value
        self.line = line

    def __repr__(self):
        return f"{self.kind}:{self.value!r}"


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/",                               # block comments
                 lambda m: " " + "\n" * m.group().count("\n"), src, flags=re.DOTALL)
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
    n = 0
    for n, line in enumerate(src.split("\n"), 1):
        try:
            lt = tokenize_line(line)
        except SyntaxError as e:
            raise SyntaxError(f"line {n}: {e}") from None
        for t in lt:
            t.line = n
            if t.kind == "OP" and t.value == "(":
                depth += 1
            elif t.kind == "OP" and t.value == ")":
                depth -= 1
            out.append(t)
        if depth <= 0 and lt:
            out.append(Token("NEWLINE", "\n", n))
    out.append(Token("EOF", None, n))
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


class _MagRef:
    """The identifier `m` (or m.comp(i)) used inside an expression."""
    def __init__(self, eng, comp=None):
        self.eng, self.comp = eng, comp


class _Env(dict):
    """User variables of one scope. Names not declared here are looked up in the
    enclosing scopes (`for` and `if` open one, as in mumax3) and then through
    `resolve` (material parameters, energies, time)."""
    def __init__(self, *a, resolve=None, parent=None):
        super().__init__(*a)
        self.parent = parent
        self.resolve = resolve if parent is None else parent.resolve

    def _owner(self, name):
        scope = self
        while scope is not None and not dict.__contains__(scope, name):
            scope = scope.parent
        return scope

    def __contains__(self, name):
        return self._owner(name) is not None

    def __getitem__(self, name):
        owner = self._owner(name)
        if owner is None:
            raise KeyError(name)
        return dict.__getitem__(owner, name)

    def assign(self, name, val):
        """`name = val`: changes the variable in the scope that declared it."""
        owner = self._owner(name)
        dict.__setitem__(self if owner is None else owner, name, val)


def _member(obj, name, args):
    """obj.name(args) inside an expression (the subset of mumax3 methods that
    return a value)."""
    if isinstance(obj, _MagRef):
        if name == "comp" and obj.comp is None and len(args) == 1:
            c = _as_int(args[0], "m.comp")
            if c not in (0, 1, 2):
                raise ValueError("m.comp(i): i must be 0, 1 or 2")
            return _MagRef(obj.eng, c)
        if name == "average" and not args:
            obj.eng._require_grid()
            v = Vec(*obj.eng._avg_m())
            return v if obj.comp is None else v[obj.comp]
    if isinstance(obj, Vec):
        if name in ("x", "y", "z") and not args:
            return obj["xyz".index(name)]
        if name == "len" and not args:
            return math.sqrt(sum(c * c for c in obj))
        if name in ("add", "sub") and len(args) == 1:
            s = 1.0 if name == "add" else -1.0
            return Vec(*(a + s * b for a, b in zip(obj, _as_vec(args[0]))))
        if name == "mul" and len(args) == 1:
            return Vec(*(a * float(args[0]) for a in obj))
        if name == "dot" and len(args) == 1:
            return sum(a * b for a, b in zip(obj, _as_vec(args[0])))
    raise Mx3Unsupported(f"method '.{name}()' is not supported here")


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
        v = self._primary()
        while self._accept("OP", "."):           # method call on a value
            t = self._accept("IDENT")
            if t is None or not self._accept("OP", "("):
                raise SyntaxError("expected .method(...)")
            v = _member(v, t.value, self._arglist())
        return v

    def _primary(self):
        if self._peek() is None:
            raise SyntaxError("expression expected")
        t = self._next()
        if t.kind == "NUMBER":
            return t.value
        if t.kind == "STRING":
            return t.value
        if t.kind == "OP" and t.value == "(":
            v = self._or()
            if not self._accept("OP", ")"):
                raise SyntaxError("missing ')'")
            return v
        if t.kind == "IDENT":
            name = t.value
            if self._accept("OP", "("):       # function call
                args = self._arglist()
                if name == "index2coord":
                    return self.env.resolve("m").eng.index2coord(*args)
                return _call_func(name, args)
            # bare identifier: constant or user variable
            if name in self.env:
                return self.env[name]
            if name in _CONSTS:
                return _CONSTS[name]
            resolve = getattr(self.env, "resolve", None)
            if resolve is not None:
                return resolve(name)
            raise NameError(f"unknown identifier '{name}'")
        raise SyntaxError(f"unexpected token {t}")

    def _arglist(self):
        args = []
        if self._accept("OP", ")"):
            return args
        while True:
            args.append(self._or())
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
    want = _CONFIG_NARGS.get(name, _SHAPE_NARGS.get(name))
    if want is not None:
        if len(args) != want:
            raise TypeError(f"{name}() takes {want} argument(s), got {len(args)}")
        return Config(name if name in _CONFIG_NARGS else "shape:" + name, args)
    fn = _MATH_FUNCS.get(name)
    if fn is not None:
        return fn(*args)
    raise NameError(f"unknown function '{name}()'")


# Initial configurations and shapes: number of arguments.
_CONFIG_NARGS = {"uniform": 3, "vortex": 2, "antivortex": 2, "random": 0,
                 "randommag": 0, "randommagseed": 1, "twodomain": 9,
                 "neelskyrmion": 2, "blochskyrmion": 2}
_SHAPE_NARGS = {"ellipse": 2, "circle": 1, "rect": 2, "cylinder": 2, "square": 1,
                "cuboid": 3, "ellipsoid": 3}

_MATH_FUNCS = {
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "asinh": math.asinh, "acosh": math.acosh, "atanh": math.atanh,
    "exp": math.exp, "expm1": math.expm1, "log": math.log, "log10": math.log10,
    "log2": math.log2, "log1p": math.log1p, "abs": abs, "pow": pow,
    "floor": math.floor, "ceil": math.ceil, "trunc": math.trunc,
    "min": min, "max": max, "mod": math.fmod, "hypot": math.hypot,
    "erf": math.erf, "erfc": math.erfc,
    "heaviside": lambda x: 1.0 if x > 0 else (0.0 if x < 0 else 0.5),
    "sinc": lambda x: 1.0 if x == 0 else math.sin(x) / x,
}


def eval_expr(toks, env):
    return _ExprParser(toks, env).parse()


# ---------------------------------------------------------------------------
# Engine — backend abstraction (GPU preferred, CPU fallback)
# ---------------------------------------------------------------------------
class Engine:
    """Simulation state and solvers behind the interpreter.

    strict=True (default): a setting that cannot be honoured raises
    Mx3Unsupported. strict=False prints a warning and carries on without it.
    """

    def __init__(self, gpu=None, outdir=".", strict=True):
        self.gpu = mm.cuda_available() if gpu is None else gpu
        self.strict = strict
        self.line = 0               # script line being executed (for messages)
        self.outdir = outdir
        self.grid = None
        self.gridsize = None        # (nx, ny, nz)
        self.cellsize = None        # (cx, cy, cz)
        self.pbc = (0, 0, 0)
        self.mat = mm.Material()
        self.mat.alpha = 0.0        # mumax3 default
        self.mat.Ms = 0.0           # mumax3 default
        self.m = None               # CPU master VectorField3D

        # field parameters
        self.aex = 0.0
        self.ku1 = 0.0
        self.anisU = (0.0, 0.0, 0.0)    # mumax3 default: no axis, no anisotropy
        self.dind = 0.0
        self.dbulk = 0.0
        self.bext = (0.0, 0.0, 0.0)
        self.bext_func = None       # optional B_ext(t) -> (bx,by,bz) [T], time-dependent
        self.enable_demag = True

        # solver options
        self.maxerr = 1e-5
        self.maxdt = 0.0
        self.mindt = 0.0
        self.fixdt = 0.0            # FixDt: > 0 -> fixed time step
        self.solver = 5             # only matters with FixDt: 1/2/4/-1 -> RK4, else RK45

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
        self._vacuum = False        # some cell inside the geometry has Msat = 0

        # spin-transfer torque (Zhang-Li)
        self.stt_J = (0.0, 0.0, 0.0)   # current density [A/m^2]
        self.stt_pol = 1.0             # spin polarisation (mumax3 default)
        self.disable_zhangli = False   # DisableZhangLiTorque
        self.stt_xi = 0.0              # non-adiabaticity
        self._stt = None

        self.table_energy_cols = []    # [(label, which)] extra energy columns (tableAdd)

        # time + outputs
        self.t = 0.0
        self.table_path = None
        self.table_started = False
        self.save_counter = 0
        self.autosaves = []         # list of [kind, interval, start, next count]
        self.basename = "m"

    def unsupported(self, msg):
        """Raise (strict) or warn (lenient) about something not honoured."""
        if self.strict:
            raise Mx3Unsupported(msg)
        _warn(f"line {self.line}: {msg}" if self.line else msg)

    # -- grid --------------------------------------------------------------
    def _maybe_build_grid(self):
        if self.gridsize and self.cellsize and self.grid is None:
            nx, ny, nz = self.gridsize
            cx, cy, cz = self.cellsize
            self.grid = mm.StructuredGrid(nx, ny, nz, cx, cy, cz)
            self.m = mm.VectorField3D(self.grid)
            self.m.set_uniform(mm.Vec3(1, 0, 0))

    def set_gridsize(self, nx, ny, nz):
        self._set_mesh("gridsize", tuple(_as_int(n, "SetGridSize") for n in (nx, ny, nz)))

    def set_cellsize(self, cx, cy, cz):
        self._set_mesh("cellsize", (float(cx), float(cy), float(cz)))

    def _set_mesh(self, which, val):
        if self.grid is not None and getattr(self, which) != val:
            raise Mx3Unsupported("changing the mesh after it was created is not supported")
        setattr(self, which, val)
        self._maybe_build_grid()

    def set_pbc(self, px, py, pz):
        pbc = tuple(_as_int(n, "SetPBC") for n in (px, py, pz))
        if any(pbc):
            self.unsupported(
                "SetPBC is only approximated here: the demag becomes periodic along all "
                "three axes with the uniform (k = 0) mode removed, the repetition counts "
                "are ignored, and exchange/DMI keep open boundaries; results differ from "
                "mumax3")
        if pbc != self.pbc:
            self.pbc = pbc
            self._fields_built = False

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
        import numpy as np
        shape = cfg.kind.split(":", 1)[1]
        a = [float(v) for v in cfg.args]
        # Formulas of mumax3 engine/shape.go, evaluated at the cell centres
        # (full diameters and side lengths; <= for round shapes, < for boxes).
        x, y, z = (np.array([c * (i - 0.5 * (n - 1)) for i in range(n)])
                   for c, n in zip(self.cellsize, self.gridsize))
        z, y, x = np.meshgrid(z, y, x, indexing="ij")
        if shape in ("rect", "square", "cuboid"):
            sides = (a[0], a[0]) if shape == "square" else a
            inside = np.ones(x.shape, dtype=bool)
            for u, side in zip((x, y, z), sides):
                inside &= (u < side / 2) & (u > -side / 2)
        elif shape in ("ellipse", "ellipsoid"):
            inside = sum((u / d) ** 2 for u, d in zip((x, y, z), a)) <= 0.25
        elif shape in ("circle", "cylinder"):
            inside = (x / a[0]) ** 2 + (y / a[0]) ** 2 <= 0.25
            if shape == "cylinder":
                inside &= (z <= a[1] / 2) & (z >= -a[1] / 2)
        else:
            raise ValueError(f"unsupported shape '{shape}'")
        mask = mm.GeomMask(g)
        mask.set_uniform(0.0)
        for i in np.flatnonzero(inside.ravel()).tolist():
            mask[i] = 1.0
        return mask

    def _apply_geom(self):
        if self.geom_mask is None:
            return
        import numpy as np
        a = np.array(mm.to_numpy(self.m), dtype=float)
        inside = np.asarray(self.geom_mask.to_numpy()).reshape(a.shape[:-1]) > 0.5
        # As in mumax3: cells that a new geometry adds start with random m.
        new = inside & ~a.any(axis=-1)
        if new.any():
            v = np.random.default_rng(0).normal(size=(int(new.sum()), 3))
            a[new] = v / np.linalg.norm(v, axis=-1, keepdims=True)
        a[~inside] = 0.0
        mm.from_numpy(self.m, a)

    # -- regions (per-region material / magnetization) ---------------------
    def def_region(self, rid, shape_cfg):
        self._require_grid()
        if self.region_map is None:
            self.region_map = mm.RegionMap(self.grid)
        self.region_map.def_region(_region_id(rid), self._build_mask(shape_cfg))

    def _base_material(self):
        mat = mm.Material()
        mat.Ms = self.mat.Ms
        mat.A_exchange = self.aex
        mat.K_uniaxial = self.ku1
        mat.alpha = self.mat.alpha
        mat.easy_axis = mm.Vec3(*self.anisU)
        return mat

    @staticmethod
    def _solver_material(mat):
        """Material for the solvers: no anisotropy without an axis (mumax3)."""
        if any((mat.easy_axis.x, mat.easy_axis.y, mat.easy_axis.z)):
            return mat
        out = mm.Material()
        out.Ms, out.A_exchange, out.alpha = mat.Ms, mat.A_exchange, mat.alpha
        out.K_uniaxial = 0.0
        out.easy_axis = mm.Vec3(0, 0, 1)
        return out

    def _region_material(self, rid):
        if rid not in self.region_mats:
            self.region_mats[rid] = self._base_material()
        return self.region_mats[rid]

    @staticmethod
    def _set_mat(mat, q, val):
        if q == "msat":
            mat.Ms = float(val)
        elif q == "aex":
            mat.A_exchange = float(val)
        elif q == "ku1":
            mat.K_uniaxial = float(val)
        elif q == "alpha":
            mat.alpha = float(val)
        elif q == "anisu":
            mat.easy_axis = mm.Vec3(*_as_vec(val))
        else:
            raise Mx3Unsupported(f"{q}.SetRegion is not supported")

    def set_param(self, q, val):
        """Global assignment. As in mumax3 it applies to every region, i.e. it
        replaces values set earlier with SetRegion."""
        if q == "msat":
            self.mat.Ms = float(val)
        elif q == "aex":
            self.aex = float(val)
        elif q == "ku1":
            self.ku1 = float(val)
        elif q == "alpha":
            self.mat.alpha = float(val)
        elif q == "anisu":
            self.anisU = _as_vec(val)
        else:
            raise KeyError(q)
        for mat in self.region_mats.values():
            self._set_mat(mat, q, val)

    def _regions_differ(self, attr, glob):
        return any(getattr(rm, attr) != glob for rm in self.region_mats.values())

    def set_region_param(self, q, rid, val):
        self._require_grid()
        if rid == -1:                        # mumax3: all regions
            self.set_param(q, val)
            return
        if self.region_map is None:          # region 0 = everything
            self.region_map = mm.RegionMap(self.grid)
        self._set_mat(self._region_material(_region_id(rid)), q, val)

    def set_region_m(self, rid, cfg):
        self._require_grid()
        if self.region_map is None:
            self.region_map = mm.RegionMap(self.grid)
        import numpy as np
        new = self._config_array(cfg)
        sel = np.asarray(self.region_map.region_mask(_region_id(rid)).to_numpy()).reshape(
            new.shape[:3]) > 0.5
        a = np.array(mm.to_numpy(self.m), dtype=float).reshape(new.shape)
        a[sel] = new[sel]
        mm.from_numpy(self.m, a)
        self._apply_geom()

    def set_cell_m(self, ix, iy, iz, v):
        """m.SetCell(ix, iy, iz, vector): normalised; empty cells stay empty."""
        self._require_grid()
        ix, iy, iz = (_as_int(i, "m.SetCell") for i in (ix, iy, iz))
        nx, ny, nz = self.gridsize
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            raise IndexError(f"m.SetCell: cell ({ix}, {iy}, {iz}) is outside the mesh")
        x, y, z = _as_vec(v)
        n = math.sqrt(x * x + y * y + z * z)
        if n == 0.0:
            raise ValueError("m.SetCell: zero vector")
        self.m[ix + nx * (iy + ny * iz)] = mm.Vec3(x / n, y / n, z / n)
        self._apply_geom()

    def index2coord(self, ix, iy, iz):
        self._require_grid()
        return Vec(*(c * (i - 0.5 * (n - 1)) for c, i, n in
                     zip(self.cellsize, (ix, iy, iz), self.gridsize)))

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
        matf = mm.MaterialField3D(self.grid, self._solver_material(self._base_material()))
        if has_regions:
            for rid, mat in self.region_mats.items():
                self.region_map.set_material(int(rid), matf, self._solver_material(mat))
        if self._gpu_geom():
            import numpy as np
            ms = matf.Ms_field
            outside = np.flatnonzero(np.asarray(self.geom_mask.to_numpy()).ravel() < 0.5)
            for i in outside.tolist():
                ms[int(i)] = 0.0
        return matf

    def _attach_regions(self):
        self._vacuum = False
        if (self.region_map is None or not self.region_mats) and not self._gpu_geom():
            return
        self._matf = self._region_matfield()
        empty = self._ms_array() == 0.0
        if self.geom_mask is not None:
            import numpy as np
            empty &= np.asarray(self.geom_mask.to_numpy()).reshape(empty.shape) > 0.5
        self._vacuum = bool(empty.any())
        flds = [self._demag, self._exch, self._aniso]
        # DMI takes a per-cell Ms but one exchange constant (in its edge
        # condition); the geometry mask alone needs no per-cell material.
        for fld, d in ((self._dmi, self.dind), (self._dmi_bulk, self.dbulk)):
            if d == 0.0 or not self.region_mats:
                continue
            if self._regions_differ("A_exchange", self.aex):
                self.unsupported("DMI together with a per-region Aex is not supported")
            flds.append(fld)
        for fld in flds:
            if fld is not None and not _call_method(fld, "set_material_field", self._matf):
                # Never silently fall back to the uniform material.
                self.unsupported(f"{type(fld).__name__}: per-region parameters are not "
                                 f"supported here; this term would use the global values")

    # -- energy ------------------------------------------------------------
    def field_energy(self, which):
        # Same field set-up as the solvers (_active_fields): synced global
        # parameters, geometry mask and per-region materials. Without the
        # region attach, E_* evaluated before any solve ignored SetRegion.
        self._active_fields()
        m, mat = self.m, self.mat

        def term(name, fn):
            # A field that fails to evaluate is reported, never silently
            # dropped from E_total.
            try:
                return fn()
            except Exception as e:  # noqa: BLE001
                self.unsupported(f"E_{name}: energy evaluation failed "
                                 f"({type(e).__name__}: {e})")
                return float("nan")

        def half_mb(*flds):
            """-1/2 sum(M.B) dV, the mumax3 definition, from the field itself."""
            H = mm.VectorField3D(self.grid)
            H.set_uniform(mm.Vec3(0, 0, 0))
            for fld in flds:
                fld.accumulate(m, mat, H)
            return -0.5 * MU0 * self._moment_dot(mm.to_numpy(H))

        if which == "demag":
            return term(which, lambda: self._demag.energy(m, mat)) if self.enable_demag else 0.0
        if which == "anis":
            return term(which, lambda: self._aniso.energy(m, mat)) if self._uses_anis() else 0.0
        if which == "exch":
            return term(which, lambda: self._exch.energy(m, mat))
        if which == "zeeman":
            return term(which, lambda: -self._moment_dot(self.bext))
        if which == "dmi":
            flds = [f for f, d in ((self._dmi, self.dind), (self._dmi_bulk, self.dbulk))
                    if d != 0.0]
            return term(which, lambda: half_mb(*flds)) if flds else 0.0
        if which == "exch+dmi":                # mumax3 E_exch
            return self.field_energy("exch") + self.field_energy("dmi")
        if which == "total":
            return sum(self.field_energy(w)
                       for w in ("demag", "exch", "zeeman", "anis", "dmi"))
        raise KeyError(f"unknown energy term '{which}'")

    def _uses_anis(self):
        k = [rm for rm in [self._base_material(), *self.region_mats.values()]
             if rm.K_uniaxial != 0.0]
        use = any(self._solver_material(rm).K_uniaxial != 0.0 for rm in k)
        if k and not use and not self.__dict__.get("_warned_axis"):
            self._warned_axis = True
            _warn("Ku1 is set but anisU is not: no anisotropy (as in mumax3)")
        return use

    def _ms_array(self):
        """Msat per cell, (nz, ny, nx)."""
        import numpy as np
        nx, ny, nz = self.gridsize
        if self._matf is not None and (self.region_mats or self._gpu_geom()):
            return np.array(mm.to_numpy_scalar(self._matf.Ms_field),
                            dtype=float).reshape(nz, ny, nx)
        return np.full((nz, ny, nx), float(self.mat.Ms))

    def _moment_dot(self, v):
        """Sum over cells of (Msat m dV) . v, v uniform or per cell."""
        import numpy as np
        m = np.array(mm.to_numpy(self.m), dtype=float)
        dv = self.cellsize[0] * self.cellsize[1] * self.cellsize[2]
        mv = (m * np.asarray(v, dtype=float)).sum(axis=-1)
        return float((mv * self._ms_array().reshape(mv.shape)).sum() * dv)

    # -- spin-transfer torque ----------------------------------------------
    def _active_torques(self):
        if not self._torque_on():
            return None
        if self._regions_differ("Ms", self.mat.Ms):
            self.unsupported("a current (J) together with a per-region Msat is not supported; "
                             "the torque would use the global Msat everywhere")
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

    def _torque_on(self):
        return any(self.stt_J) and self.stt_pol != 0.0 and not self.disable_zhangli

    def _require_no_torque(self, what):
        if self._torque_on():
            self.unsupported(f"{what} with a current: mumax3 includes the spin-transfer "
                             f"torque here, this runner does not; set J after {what}")

    # -- time-dependent excitation -----------------------------------------
    def set_bext_func(self, f):
        """Register a B_ext(t) -> 3-vector [T] callable (re-evaluated each step)."""
        self.bext_func = f

    def _bext_step(self, t, dt, adaptive):
        """Set B_ext for the step [t, t + dt] and return the step to take.

        The field is held at its midpoint value during a step (second order).
        Error control of the integrator cannot see the time dependence, so an
        adaptive step is shortened until the field contributes less than MaxErr:
        the midpoint quadrature error of the precession angle, and the leading
        (Magnus) correction for a field that changes while m precesses."""
        if self.bext_func is None:
            return dt

        def B(tt):
            return _as_vec(self.bext_func(tt))

        tol = self.maxerr if self.maxerr > 0 else 1e-5
        gamma = 1.7595e11
        b0, floor = B(t), dt / 4096.0
        while True:
            bm, b1 = B(t + 0.5 * dt), B(t + dt)
            if not adaptive or dt <= floor:
                break
            curv = math.sqrt(sum((p - 2 * q + r) ** 2 for p, q, r in zip(b0, bm, b1)))
            slope = math.sqrt(sum((r - p) ** 2 for p, r in zip(b0, b1)))
            size = math.sqrt(sum(q * q for q in bm)) + MU0 * self.mat.Ms
            phi = gamma * dt
            if phi * curv / 6.0 + phi * phi * slope * size / 12.0 <= tol:
                break
            dt *= 0.5
        _set(self._zeeman, "H_ext", "set_H_ext", mm.Vec3(*(b / MU0 for b in bm)))
        return dt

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
        eff = self._solver_material(self._base_material())
        self.mat.K_uniaxial = eff.K_uniaxial
        self.mat.easy_axis = eff.easy_axis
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
        use_ani = self._uses_anis()      # global or any per-region Ku1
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
        mm.from_numpy(self.m, self._config_array(cfg))
        self._apply_geom()

    def _config_array(self, cfg):
        """(nz, ny, nx, 3) unit vectors of an initial configuration, with the
        formulas of mumax3 engine/config.go. x, y are cell centres measured
        from the mesh centre."""
        import numpy as np
        if isinstance(cfg, Vec):
            cfg = Config("uniform", list(cfg))
        if not isinstance(cfg, Config) or cfg.kind not in _CONFIG_NARGS:
            raise TypeError(f"{getattr(cfg, 'kind', cfg)!r} is not a magnetization configuration")
        k, a = cfg.kind, [float(v) for v in cfg.args]
        nx, ny, nz = self.gridsize
        dx, dy, _ = self.cellsize
        x = (np.arange(nx) - 0.5 * (nx - 1)) * dx
        y = (np.arange(ny) - 0.5 * (ny - 1)) * dy
        X, Y = np.meshgrid(x, y)                      # (ny, nx)
        r2 = X * X + Y * Y
        r = np.sqrt(r2)
        if k == "uniform":
            v = np.broadcast_to(np.array(a), (ny, nx, 3))
        elif k in ("random", "randommag", "randommagseed"):
            # mumax3 RandomMag() is RandomMagSeed(0): the same state every time
            # (a different generator here, so not the same spins as mumax3).
            rng = (np.random if k == "random"
                   else np.random.default_rng(int(a[0]) if a else 0))
            v = rng.normal(size=(nz, ny, nx, 3))
        elif k == "twodomain":
            # sharp domains a (x < 0) | b, wall w mixed in as a 2-cell Gaussian
            dom = np.where((X < 0)[..., None], np.array(a[0:3]), np.array(a[6:9]))
            g = np.exp(-(X / (2 * dx)) ** 2)[..., None]
            v = (1 - g) * dom + g * np.array(a[3:6])
        else:
            circ, pol = int(a[0]), int(a[1])          # winding/charge, polarity
            with np.errstate(invalid="ignore", divide="ignore"):
                if k in ("vortex", "antivortex"):
                    ex, ey = (-Y, X) if k == "vortex" else (-X, Y)
                    mz = 1.5 * pol * np.exp(-r2 / (2 * dx * dx))
                    amp = circ / r
                else:
                    ex, ey = (X, Y) if k == "neelskyrmion" else (-Y, X)
                    mz = 2.0 * pol * (np.exp(-r2 / (8.0 * dx) ** 2) - 0.5)
                    amp = circ / r * (1 - np.abs(mz))
                mx, my = ex * amp, ey * amp
            bad = r == 0
            mx[bad], my[bad], mz[bad] = 0.0, 0.0, float(pol)
            v = np.stack([mx, my, mz], axis=-1)
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.any(n == 0):
            raise ValueError(f"{k}(...) gives a zero magnetization vector")
        return np.array(np.broadcast_to(v / n, (nz, ny, nx, 3)))

    # -- solvers -----------------------------------------------------------
    def relax(self):
        self._require_no_torque("relax()")
        self._handle_autosave()
        demag, fs = self._active_fields()
        self._require_moment("relax()")
        if self._gpu_geom() or self._vacuum:
            if not self.__dict__.get("_warned_geom_relax"):
                self._warned_geom_relax = True
                _warn("relax() with " + ("Msat = 0 in a region" if self._vacuum else
                      "setgeom on the GPU backend") + " uses the BB minimiser (the "
                      "damped-LLG relax cannot skip empty cells)")
            self._minimize()
            return
        if self.gpu:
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
            return
        opts = mm.RelaxOptions()
        opts.dt = self._relax_dt()
        opts.limit_dt = False
        self.relax_steps = int(mm.relax(self.m, self.mat, fs, opts))
        self.relax_converged = self.relax_steps < opts.max_steps
        if not self.relax_converged:
            _warn(f"relax(): not converged after {self.relax_steps} steps (max|m x H| = "
                  f"{mm.max_torque(self.m, self.mat, fs):.3g} A/m)")

    def _relax_dt(self):
        """Stable step of the CPU damping-only relax (explicit Euler, alpha = 1):
        1 / (gamma * sum of the field scales), a quarter of the stability limit."""
        lap = 4.0 * sum(1.0 / c ** 2 for c, n in zip(self.cellsize, self.gridsize) if n > 1)
        dmi = 4.0 * (abs(self.dind) + abs(self.dbulk)) / min(self.cellsize)
        scale = max(MU0 * rm.Ms + (2.0 * rm.A_exchange * lap + 2.0 * abs(rm.K_uniaxial)
                                   + dmi) / rm.Ms
                    for rm in [self._base_material(), *self.region_mats.values()] if rm.Ms > 0)
        return 1.0 / (1.7595e11 * (scale + math.sqrt(sum(b * b for b in self.bext))))

    def _require_moment(self, what):
        if not self._ms_array().any():
            self.unsupported(f"{what} without a magnetic moment (Msat is zero everywhere)")

    def minimize(self):
        """mumax3 Minimize(): Barzilai-Borwein steepest descent.

        Paths (MinimizeMethod = "bb", the default since v1.3.0):
          * GPU backend -> MinimizeBBGPU (FieldSumGPU fields)
          * CPU backend -> CPU minimize_bb (float64 reference)
        Cells with Ms = 0 are excluded in both.
        MinimizerStop / MinimizerSamples / MinimizeWallClockTime are honoured
        by both BB paths. MinimizeMethod = "descent" restores the pre-1.3.0
        behaviour (energy line search).
        """
        self._require_no_torque("minimize()")
        self._handle_autosave()
        self._minimize()

    def _minimize(self):
        method = str(self.minimize_method).strip().lower()
        if method in ("descent", "linesearch", "legacy"):
            return self._minimize_descent()
        if method not in ("bb", "barzilai-borwein", "barzilaiborwein"):
            self.unsupported(f"MinimizeMethod '{self.minimize_method}' is unknown")
        demag, fs = self._active_fields()
        self._require_moment("minimize()")
        # Energy guard (not in mumax3): BB is non-monotone and stops on max|dm|,
        # so it can end on a stationary point that is not a minimum (measured:
        # an in-plane flux-closure saddle of a PMA film, 4/100 float32 runs here
        # and 1/100 in mumax3 Minimize() from perturbed seeds). A final energy
        # above the starting one exposes that; warn instead of returning silently.
        e_start = self._energy_or_none()
        if self.gpu:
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
        else:
            opts = mm.MinimizeBBOptions()
            opts.stop_max_dm = float(self.minimizer_stop)
            opts.samples = int(self.minimizer_samples)
            opts.wall_clock_s = float(self.minimize_wallclock)
            res = mm.minimize_bb(self.m, self.mat, fs, opts, self._matf)
            self.minimize_converged = bool(res.converged)
            self.minimize_steps = int(res.steps)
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
        if self._gpu_geom() or self._vacuum:
            raise Mx3Unsupported("MinimizeMethod 'descent' cannot skip empty cells; use \"bb\"")
        if not self.gpu:
            mopts = mm.MinimizeOptions()
            if int(mm.minimize(self.m, self.mat, fs, mopts)) >= mopts.max_steps:
                _warn(f"minimize(): not converged after {mopts.max_steps} steps")
            return
        mini = mm.MinimizeGPU(self.grid)
        opts = mm.MinimizeGPUOptions()
        sdt = self._safe_dt()
        opts.dt_init = sdt
        opts.dt_max = sdt * 20
        opts.dt_min = sdt * 1e-4
        mini.upload(self.m)
        mini.run(self.mat, demag, fs, opts)
        mini.download(self.m)

    def _require_no_gpu_geom(self, what):
        if self._gpu_geom():
            raise RuntimeError(f"{what} with setgeom needs the CPU backend "
                               f"(gpu=False): the GPU integrators have no geometry mask")

    def run(self, t):
        self._advance("run()", duration=float(t))

    def steps(self, n):
        self._advance("steps()", nsteps=_as_int(n, "steps"))

    def _advance(self, what, duration=None, nsteps=None):
        """Integrate the LLG for a duration [s] or a number of steps; self.t
        advances by exactly the time integrated."""
        self._require_no_gpu_geom(what)
        if duration is not None and duration <= 0:
            return
        demag, fs = self._active_fields()
        torques = self._active_torques()
        step, integ, adaptive = self._make_integrator(demag, fs, torques)
        t0, elapsed, k = self.t, 0.0, 0
        eps = 1e-9
        if duration is not None and not adaptive:
            nsteps = max(1, math.ceil(duration / integ.dt - eps))
            # FixDt: whole steps only, as in mumax3 (the end can overshoot by < dt)
        self._handle_autosave(integ)
        while (k < nsteps) if nsteps is not None else (elapsed < duration * (1 - eps)):
            if adaptive:
                dt = integ.dt_current
                if duration is not None:
                    left = duration - elapsed
                    if dt >= left * (1 - eps):
                        dt = left
                    elif 2 * dt > left:        # do not leave a sliver for the last step
                        dt = 0.5 * left
                integ.dt_current = self._bext_step(t0 + elapsed, dt, True)
                elapsed += step()
            else:
                self._bext_step(t0 + elapsed, integ.dt, False)
                step()
                elapsed = (k + 1) * integ.dt
            k += 1
            self.t = t0 + elapsed              # table columns are evaluated at this time
            self._handle_autosave(integ)
        self._download(integ)
        self.t = t0 + (duration if adaptive and duration is not None else elapsed)

    def _make_integrator(self, demag, fs, torques):
        """(step, integrator, adaptive) for the current solver settings."""
        region_alpha = self._regions_differ("alpha", self.mat.alpha)
        self._require_moment("run()/steps()")
        if self._vacuum:
            self.unsupported("run()/steps() with Msat = 0 in a region is not supported; "
                             "use setgeom for empty cells")
        if self.gpu and region_alpha:
            self.unsupported("a per-region alpha needs the CPU backend (gpu=False, --cpu)")
        extra = (torques,) if torques is not None else ()
        # Without FixDt every mumax3 solver is error-controlled by MaxErr.
        adaptive = self.fixdt <= 0
        rk45 = adaptive or self.solver in (3, 5, 6)
        if rk45:
            o = self._rk45_opts()
            integ = (mm.RK45IntegratorGPU(self.grid, o) if self.gpu
                     else mm.RK45Integrator(o))
        else:
            integ = (mm.RK4IntegratorGPU(self.grid, self.fixdt) if self.gpu
                     else mm.RK4Integrator(self.fixdt))
        if self.gpu:
            integ.upload(self.m)

            def step():
                return integ.step(self.mat, demag, fs, *extra)
        else:
            if region_alpha:
                integ.set_material_field(self._matf)

            def step():
                return integ.step(self.m, self.mat, fs, *extra)
        if rk45 and not adaptive:
            return step, _FixedStep(integ, self.fixdt), False
        return step, integ, adaptive

    def _rk45_opts(self):
        """RK45 options from MaxErr / MaxDt / MinDt (with a tiny dt_min so fine,
        stiff meshes don't bail with 'step size reached minimum')."""
        o = mm.RK45GPUOptions() if self.gpu else mm.RK45Options()
        if self.fixdt > 0:                            # error control off
            o.rtol = o.atol = 1e30
            o.dt_min = o.dt_init = o.dt_max = self.fixdt
            return o
        sdt = self._safe_dt()
        o.rtol = self.maxerr if self.maxerr > 0 else 1e-5
        o.atol = o.rtol * 0.1
        o.dt_max = self.maxdt if self.maxdt > 0 else sdt * 50
        o.dt_min = min(self.mindt if self.mindt > 0 else sdt * 1e-4, o.dt_max)
        o.dt_init = min(max(sdt, o.dt_min), o.dt_max)
        return o

    # -- integrator helpers ------------------------------------------------
    def _download(self, integ):
        if self.gpu and integ is not None:
            integ.download(self.m)

    def _safe_dt(self):
        """Exchange-limited stable explicit timestep for the current grid/material.
        Without this, the relax/RK4 fixed dt (tuned for ~5 nm cells) diverges on
        fine, stiff meshes (e.g. 2 nm) — the dominant rate scales as 1/dx^2."""
        g = self.grid
        dmin = min(g.dx, g.dy, g.dz)
        A = self.aex if self.aex > 0 else 1.3e-11
        Ms = self.mat.Ms if self.mat.Ms > 0 else 8e5
        a_over_ms = max([A / Ms] + [rm.A_exchange / rm.Ms      # stiffest region
                                    for rm in self.region_mats.values() if rm.Ms > 0])
        gamma0 = 1.7595e11
        omega = gamma0 * 2.0 * a_over_ms * 4.0 / (dmin * dmin)
        return 0.2 / omega

    # -- outputs -----------------------------------------------------------
    def _avg_m(self):
        return mm.mean_magnetization(self.m)

    def save(self, name=None):
        """save(m): m000000.ovf, m000001.ovf, ...; saveas(m, name): exactly that
        name (".ovf" is added if it has no extension), outside the numbering."""
        if name is None:
            name = f"{self.basename}{self.save_counter:06d}.ovf"
            self.save_counter += 1
        elif not os.path.splitext(name)[1]:
            name += ".ovf"
        path = os.path.join(self.outdir, name)
        mm.save_ovf(path, self.m)
        print(f"  saved {path}")

    def table_save(self):
        if self.table_path is None:
            self.table_path = os.path.join(self.outdir, f"{self.basename}.txt")
        new = not self.table_started
        for a in self.autosaves:               # counts as an automatic one (mumax3)
            if a[0] == "table":
                a[3] += 1
        with open(self.table_path, "w" if new else "a", encoding="utf-8") as fh:
            if new:
                cols = "".join(f"\t{lbl}" for lbl, _ in self.table_energy_cols)
                fh.write("# t (s)\tmx\tmy\tmz" + cols + "\n")
                self.table_started = True
            mx, my, mz = self._avg_m()
            row = f"{self.t:.6e}\t{mx:.6e}\t{my:.6e}\t{mz:.6e}"
            for _lbl, which in self.table_energy_cols:
                val = which() if callable(which) else self.field_energy(which)
                row += f"\t{val:.6e}"
            fh.write(row + "\n")

    # As in mumax3: the first output is written when the next run starts, a new
    # interval replaces the old one, and 0 switches the output off.
    def _set_autosave(self, kind, interval):
        self.autosaves = [a for a in self.autosaves if a[0] != kind]
        if float(interval) > 0:
            self.autosaves.append([kind, float(interval), self.t, 0])

    def add_autosave(self, interval):
        self._set_autosave("save", interval)

    def add_tableautosave(self, interval):
        self._set_autosave("table", interval)

    def _handle_autosave(self, integ=None):
        for entry in self.autosaves:
            kind, interval, start, count = entry
            if self.t - start >= (count - 1e-9) * interval:
                self._download(integ)
                if kind == "save":
                    self.save()
                    entry[3] += 1
                else:
                    self.table_save()


class _FixedStep:
    """RK45 with error control off, seen as a fixed-step integrator."""
    def __init__(self, integ, dt):
        self._i, self.dt = integ, dt

    def download(self, m):
        self._i.download(m)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _as_vec(v):
    if isinstance(v, (Vec, tuple, list)) and len(v) == 3:
        return (float(v[0]), float(v[1]), float(v[2]))
    raise TypeError(f"expected a 3-vector, got {v!r}")


def _as_int(v, what):
    if not _is_num(v) or v != int(v):
        raise TypeError(f"{what}: integer expected, got {v!r}")
    return int(v)


def _region_id(v):
    rid = _as_int(v, "region")
    if not 0 <= rid <= 255:
        raise ValueError(f"region {rid} is outside 0..255")
    return rid


def _has_ident(toks, name):
    return any(t.kind == "IDENT" and t.value == name for t in toks)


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
    if hasattr(type(obj), prop):
        setattr(obj, prop, val)
    else:
        getattr(obj, method)(val)


def _warn(msg):
    print(f"[mx3 warning] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Interpreter — dispatch parsed statements onto the Engine
# ---------------------------------------------------------------------------
_OUTPUT_FUNCS = {"save", "saveas", "autosave", "tableadd", "tableaddvar", "print"}

# mumax3 energy quantity (lower-cased) -> (column label, Engine.field_energy key).
# mumax3 E_exch includes the DMI energy; E_dmi is an extension of this runner.
_ENERGY_MAP = {
    "e_total": ("E_total", "total"),
    "e_exch": ("E_exch", "exch+dmi"), "e_exchange": ("E_exch", "exch+dmi"),
    "e_demag": ("E_demag", "demag"),
    "e_zeeman": ("E_Zeeman", "zeeman"),
    "e_anis": ("E_anis", "anis"),
    "e_dmi": ("E_dmi", "dmi"),
}

_REGION_PARAMS = ("msat", "aex", "ku1", "alpha", "anisu")

# mumax3 settings without an implementation here: name -> value that means "off"
# (the mumax3 default). That value is accepted; anything else is refused.
_OFF_VALUES = {
    "temp": 0.0, "ku2": 0.0, "kc1": 0.0, "kc2": 0.0, "kc3": 0.0, "b1": 0.0, "b2": 0.0,
    "exx": 0.0, "eyy": 0.0, "ezz": 0.0, "exy": 0.0, "exz": 0.0, "eyz": 0.0,
    "frozenspins": 0.0, "nodemagspins": 0.0, "edgesmooth": 0.0, "openbc": 0.0,
    "doprecess": 1.0, "relaxtorquethreshold": -1.0,
    "relaxwallclocktime": -1.0, "totalshift": 0.0, "shiftm": 1.0, "shiftgeom": 1.0,
    "shiftregions": 1.0,
}
# Only act together with one of the refused features above (Slonczewski torque
# needs FixedLayer, anisC1/2 need Kc1), so any value is accepted.
_INERT = {"lambda", "epsilonprime", "fixedlayerposition", "freelayerthickness",
          "anisc1", "anisc2"}
# No effect on the physics: ignored with a warning.
_COSMETIC = {"demagaccuracy", "outputformat", "snapshotformat", "filenameformat",
             "headroom", "dt"}
_COSMETIC_CALLS = {"snapshot", "snapshotas", "autosnapshot", "flush"}
_RESERVED = set(_OFF_VALUES) | _INERT | _COSMETIC | {"fixedlayer", "gammall", "t", "step", "geom", "regions"}
_REFUSED_HINT = {
    "temp": "finite temperature: use the Python API (HeunIntegratorGPU, DepondtMertensGPU)",
    "fixedlayer": "Slonczewski torque: use the Python API (SlonczewskiSTT, SlonczewskiSTTGPU)",
    "ku2": "use the Python API (Material.Ku2)",
    "kc1": "cubic anisotropy: use the Python API (CubicAnisotropyField)",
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
    """Executes a parsed script on an Engine.

    strict (default, taken from the engine): the first statement that fails or
    is not supported stops the script with Mx3Error. With strict=False it is
    reported as a warning and skipped, so the result can differ from mumax3.
    """

    def __init__(self, engine=None, outdir=".", strict=None):
        if engine is None:
            engine = Engine(outdir=outdir, strict=strict is not False)
        elif strict is not None:
            engine.strict = strict
        self.eng = engine
        self.env = _Env(resolve=self._resolve)     # user variables (name := expr)
        self._msat_set = False

    @property
    def strict(self):
        return self.eng.strict

    # -- execution ---------------------------------------------------------
    def run_source(self, src):
        try:
            nodes = _Parser(tokenize(src)).parse_program()
        except Exception as e:
            if self.strict:
                raise Mx3Error(f"parse error: {e}") from e
            _warn(f"parse error: {type(e).__name__}: {e}")
            return
        self._exec_block(nodes)

    def _exec_block(self, nodes):
        for node in nodes:
            self.eng.line = node.line
            try:
                self._exec_node(node)
            except _Located:
                raise
            except Exception as e:
                what = str(e) if isinstance(e, Mx3Error) else f"{type(e).__name__}: {e}"
                msg = f"line {node.line}: {what}  [{_node_str(node)}]"
                if self.strict:
                    raise _Located(msg + "\n(--lenient / strict=False skips such "
                                   "statements; the result may then differ from mumax3)") from e
                _warn(msg)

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
            raise SyntaxError("statement not understood: "
                              + " ".join(str(t.value) for t in node[1]))

    def _exec_for(self, node):
        _, init, cond, post, body = node
        guard = 0
        with self._scope():
            self._exec_node(init)
            while _truth(eval_expr(cond, self.env)):
                self._exec_block(body)
                self._exec_node(post)
                guard += 1
                if guard > 1_000_000:
                    raise RuntimeError("for loop exceeded 1e6 iterations")

    def _exec_if(self, node):
        _, cond, then_body, else_body = node
        with self._scope():
            if _truth(eval_expr(cond, self.env)):
                self._exec_block(then_body)
            else:
                self._exec_block(else_body)

    @contextlib.contextmanager
    def _scope(self):
        outer, self.env = self.env, _Env(parent=self.env)
        try:
            yield
        finally:
            self.env = outer

    # -- names -------------------------------------------------------------
    # script name -> Engine attribute, for settings that are a plain value
    _ATTR = {"dind": ("dind", float), "dbulk": ("dbulk", float),
             "pol": ("stt_pol", float), "xi": ("stt_xi", float),
             "enabledemag": ("enable_demag", lambda v: _truth(v)),
             "disablezhanglitorque": ("disable_zhangli", lambda v: _truth(v)),
             "maxerr": ("maxerr", float), "maxdt": ("maxdt", float),
             "mindt": ("mindt", float), "fixdt": ("fixdt", float),
             "minimizerstop": ("minimizer_stop", float),
             "minimizersamples": ("minimizer_samples", int),
             "minimizewallclocktime": ("minimize_wallclock", float),
             "minimizemethod": ("minimize_method", str)}

    def _is_setting(self, name):
        return (name in self._ATTR or name in _REGION_PARAMS
                or name in ("b_ext", "j", "m", "disableslonczewskitorque"))

    def _resolve(self, name):
        """Value of a name that the script did not declare."""
        e = self.eng
        if name == "m":
            return _MagRef(e)
        if name == "t":
            return e.t
        if name in _ENERGY_MAP:
            return e.field_energy(_ENERGY_MAP[name][1])
        if name == "msat":
            return e.mat.Ms
        if name == "b_ext":
            return Vec(*(_as_vec(e.bext_func(e.t)) if e.bext_func else e.bext))
        simple = {"aex": e.aex, "ku1": e.ku1, "alpha": e.mat.alpha}
        if name in simple:
            return simple[name]
        if name == "anisu":
            return Vec(*e.anisU)
        if name == "j":
            return Vec(*e.stt_J)
        if name in self._ATTR and name != "minimizemethod":
            return float(getattr(e, self._ATTR[name][0]))
        raise NameError(f"unknown identifier '{name}'")

    # -- assignment --------------------------------------------------------
    def _do_assign(self, name, op, rhs_toks):
        e = self.eng
        name = {"k1": "ku1"}.get(name, name)
        if op == ":=":
            # Declares a variable. Inside for/if it may hide a mumax3 name
            # (`for j := 0; ...`); at the top level mumax3 refuses that.
            if self.env.parent is None and (self._is_setting(name) or name in _RESERVED
                                            or name in _CONSTS or name in _ENERGY_MAP):
                raise Mx3Error(f"'{name}' is a mumax3 name and cannot be declared with ':=' "
                               f"(use '=' to set it)")
            self.env[name] = eval_expr(rhs_toks, self.env)
            return
        user = name in self.env
        if not user and name in _CONSTS:
            raise Mx3Error(f"'{name}' is a constant")
        setting = not user and self._is_setting(name)
        if not user and not setting and name in _RESERVED:
            self._assign_reserved(name, op, rhs_toks)
            return
        # Time-dependent B_ext: defer the expression and re-evaluate it (with the
        # current sim time bound to `t`) during the integration.
        if _has_ident(rhs_toks, "t") and "t" not in self.env and setting:
            if name != "b_ext" or op != "=":
                raise Mx3Unsupported(f"a time-dependent {name} is not supported (only B_ext)")
            toks = list(rhs_toks)
            # As in mumax3, everything except t keeps the value it has now.
            frozen = {}
            for i, tk in enumerate(toks):
                if (tk.kind != "IDENT" or tk.value == "t" or (i and toks[i - 1].value == ".")
                        or (i + 1 < len(toks) and toks[i + 1].value == "(")):
                    continue
                val = eval_expr([tk], self.env)
                if not isinstance(val, _MagRef):
                    frozen[tk.value] = val

            def bext(tt, resolve=self.env.resolve):
                return _as_vec(eval_expr(toks, _Env({**frozen, "t": tt}, resolve=resolve)))
            bext(e.t)                           # report errors here, not during run()
            e.set_bext_func(bext)
            return
        if op in ("++", "--"):
            cur = self.env[name] if user else self._resolve(name)
            val = _binop("+" if op == "++" else "-", cur, 1.0)
        else:
            val = eval_expr(rhs_toks, self.env)
            if op in ("+=", "-=", "*=", "/="):
                cur = self.env[name] if user else self._resolve(name)
                val = _binop(op[0], cur, val)
        if setting:
            self._assign_setting(name, val)
        elif user:
            self.env.assign(name, val)
        else:
            # mumax3 rejects this too; most likely a misspelt or unsupported name.
            e.unsupported(f"'{name}' is not a known setting and was not declared with ':='")
            self.env[name] = val

    def _assign_setting(self, name, val):
        e = self.eng
        if name in _REGION_PARAMS:
            e.set_param(name, val)
            self._msat_set |= name == "msat"
        elif name == "m":
            e.set_m(val)
        elif name == "b_ext":
            e.bext = _as_vec(val)
            e.bext_func = None
        elif name == "j":
            e.stt_J = _as_vec(val)
        elif name == "disableslonczewskitorque":
            self._no_slonczewski = _truth(val)
        else:
            attr, conv = self._ATTR[name]
            if name == "minimizersamples" and int(val) < 1:
                raise ValueError("MinimizerSamples must be >= 1")
            if name in ("fixdt", "maxdt", "mindt", "maxerr") and float(val) < 0:
                raise ValueError(f"{name} must not be negative")
            setattr(e, attr, conv(val))

    _no_slonczewski = False

    def _assign_reserved(self, name, op, rhs_toks):
        """A mumax3 name that has no implementation here."""
        e = self.eng
        if name in ("t", "step", "geom", "regions"):
            raise Mx3Unsupported(f"'{name}' is a mumax3 name and cannot be (re)assigned here")
        if name in _INERT:
            return
        if name in _COSMETIC:
            _warn(f"{name} has no effect in this runner, ignored")
            return
        hint = f" ({_REFUSED_HINT[name]})" if name in _REFUSED_HINT else ""
        val = eval_expr(rhs_toks, self.env)
        if name == "fixedlayer":
            if any(_as_vec(val)) and not self._no_slonczewski:
                e.unsupported(f"FixedLayer is not supported{hint}")
            return
        if name == "gammall":
            # a compile-time constant of the engine
            if op != "=" or abs(val / 1.76085963e11 - 1.0) > 1e-3:
                e.unsupported("GammaLL is fixed at 1.76086e11 rad/(T s)")
            elif val != 1.76085963e11:
                _warn("GammaLL is fixed at 1.76086e11 rad/(T s) in this engine; "
                      f"{val:g} differs by less than 0.1 % and is not applied")
            return
        if op != "=" or val != _OFF_VALUES[name]:
            e.unsupported(f"{name} is not supported{hint}")

    # -- calls -------------------------------------------------------------
    def _do_call(self, name, inner_toks):
        e = self.eng
        groups = _split_args(inner_toks) if inner_toks else []
        if name in _OUTPUT_FUNCS:
            self._do_output(name, groups)
            return
        if name in _COSMETIC_CALLS:
            _warn(f"{name}(...) has no effect in this runner, skipped")
            return
        fn = {"setgridsize": (e.set_gridsize, 3), "setcellsize": (e.set_cellsize, 3),
              "setpbc": (e.set_pbc, 3), "setsolver": (self._set_solver, 1),
              "relax": (self._relax, 0), "minimize": (self._minimize, 0),
              "run": (self._run, 1), "steps": (self._steps, 1),
              "tablesave": (e.table_save, 0), "tableautosave": (e.add_tableautosave, 1),
              "setgeom": (e.set_geom, 1), "defregion": (e.def_region, 2),
              "setmesh": (self._set_mesh, 9),
              "expect": (self._expect, 4), "expectv": (self._expectv, 4)}.get(name)
        if fn is None:
            e.unsupported(f"{name}(...) is not supported")
            return
        args = [eval_expr(g, self.env) for g in groups]
        if len(args) != fn[1]:
            raise TypeError(f"{name}() takes {fn[1]} argument(s), got {len(args)}")
        fn[0](*args)

    def _set_mesh(self, nx, ny, nz, cx, cy, cz, px, py, pz):
        self.eng.set_gridsize(nx, ny, nz)
        self.eng.set_cellsize(cx, cy, cz)
        self.eng.set_pbc(px, py, pz)

    def _set_solver(self, n):
        n = _as_int(n, "SetSolver")
        if n not in (-1, 1, 2, 3, 4, 5, 6):
            raise ValueError(f"SetSolver({n}): unknown solver")
        if n != 5:
            _warn(f"SetSolver({n}): integrated with the error-controlled Dormand-Prince "
                  f"RK45 (solver 5)" + ("" if n in (3, 6) else "; with FixDt, with RK4"))
        self.eng.solver = n

    def _need_msat(self):
        if not self._msat_set and not any(rm.Ms > 0 for rm in self.eng.region_mats.values()):
            self.eng.unsupported("Msat is not set (mumax3 default: 0, i.e. no magnet)")

    def _relax(self):
        self._need_msat()
        print("relax()..."); self.eng.relax(); self._report()

    def _minimize(self):
        self._need_msat()
        print("minimize()..."); self.eng.minimize(); self._report()

    def _run(self, t):
        self._need_msat()
        print(f"run({t:.3e})..."); self.eng.run(float(t)); self._report()

    def _steps(self, n):
        self._need_msat()
        print(f"steps({n:g})..."); self.eng.steps(n); self._report()

    def _expect(self, msg, have, want, maxerr):
        if not abs(have - want) <= maxerr:
            raise Mx3Error(f"expect failed: {msg}: have {have}, want {want} +- {maxerr}")
        print(f"{msg}: {have} OK")

    def _expectv(self, msg, have, want, maxerr):
        for c, (h, w) in enumerate(zip(_as_vec(have), _as_vec(want))):
            self._expect(f"{msg}[{c}]", h, w, maxerr)

    # -- output ------------------------------------------------------------
    @staticmethod
    def _require_m(what, group):
        if not (len(group) == 1 and group[0].kind == "IDENT" and group[0].value == "m"):
            q = "".join(str(t.value) for t in group)
            raise Mx3Unsupported(f"{what}({q}): only m can be saved")

    def _do_output(self, name, groups):
        e = self.eng
        want = {"save": 1, "saveas": 2, "autosave": 2, "tableadd": 1, "tableaddvar": 3}.get(name)
        if want is not None and len(groups) != want:
            raise TypeError(f"{name}() takes {want} argument(s), got {len(groups)}")
        if name == "print":
            print("print:", *[eval_expr(g, self.env) for g in groups])
        elif name == "save":
            self._require_m(name, groups[0])
            e.save()
        elif name == "saveas":
            self._require_m(name, groups[0])
            e.save(str(eval_expr(groups[1], self.env)))
        elif name == "autosave":
            self._require_m(name, groups[0])
            e.add_autosave(float(eval_expr(groups[1], self.env)))
        elif name == "tableadd":
            self._table_add(groups[0])
        elif name == "tableaddvar":
            toks = groups[0]
            label = str(eval_expr(groups[1], self.env))
            unit = str(eval_expr(groups[2], self.env))
            env = self.env
            float(eval_expr(toks, env))                 # report errors now
            self._add_column(f"{label} ({unit})" if unit else label,
                             lambda: float(eval_expr(toks, env)))

    def _table_add(self, toks):
        ident = toks[0].value if len(toks) == 1 and toks[0].kind == "IDENT" else None
        if ident == "m":
            return                                      # always in the table
        if ident in _ENERGY_MAP:
            self._add_column(*_ENERGY_MAP[ident])
        elif ident == "b_ext":
            for c in range(3):
                self._add_column(f"B_ext{'xyz'[c]} (T)", lambda c=c: self._resolve("b_ext")[c])
        else:
            raise Mx3Unsupported(f"tableAdd({''.join(str(t.value) for t in toks)}): only m, "
                                 f"B_ext and the energies E_* can be added")

    def _add_column(self, label, which):
        e = self.eng
        if any(lbl == label for lbl, _ in e.table_energy_cols):
            return
        if e.table_started:
            raise RuntimeError("a table column must be added before the first table output")
        e.table_energy_cols.append((label, which))

    # -- methods -----------------------------------------------------------
    def _do_method(self, obj, method, inner):
        e = self.eng
        if (method == "setregion" and obj != "m" and _has_ident(inner, "t")
                and "t" not in self.env):
            raise Mx3Unsupported(f"a time-dependent {obj}.SetRegion is not supported")
        args = [eval_expr(g, self.env) for g in _split_args(inner)]

        def need(n):
            if len(args) != n:
                raise TypeError(f"{obj}.{method}() takes {n} argument(s), got {len(args)}")
        if method == "setregion" and (obj == "m" or obj in _REGION_PARAMS or obj == "k1"):
            need(2)
            rid, val = _as_int(args[0], "SetRegion"), args[1]
            if obj == "m":
                e.set_region_m(rid, val)
            else:
                e.set_region_param("ku1" if obj == "k1" else obj, rid, val)
        elif (obj, method) == ("m", "loadfile"):
            need(1)
            e.load_m(str(args[0]))
        elif (obj, method) == ("m", "setcell"):
            need(4)
            e.set_cell_m(*args)
        elif (obj, method) == ("m", "set"):
            need(1)
            e.set_m(args[0])
        else:
            e.unsupported(f"{obj}.{method}(...) is not supported")

    def _report(self):
        mx, my, mz = self.eng._avg_m()
        print(f"  t={self.eng.t:.4e}s  <m>=({mx:+.4f}, {my:+.4f}, {mz:+.4f})")


class _Located(Mx3Error):
    """Mx3Error that already carries the line of the failing statement."""


def _inner_if_whole(toks, open_idx):
    """Tokens inside the parens opening at toks[open_idx] if they close at the
    end of the statement, else None (something follows the call)."""
    depth = 0
    for k in range(open_idx, len(toks)):
        if toks[k].kind == "OP" and toks[k].value == "(":
            depth += 1
        elif toks[k].kind == "OP" and toks[k].value == ")":
            depth -= 1
            if depth == 0:
                return toks[open_idx + 1:k] if k == len(toks) - 1 else None
    raise SyntaxError("unbalanced parentheses")


# ---------------------------------------------------------------------------
# Statement parser — token stream -> statement AST (supports for / if / else)
# ---------------------------------------------------------------------------
class _Node(tuple):
    """Statement tuple (kind, ...) with the source line it starts on."""
    line = 0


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
            if self._peek().kind == "OP" and self._peek().value == "}":
                raise SyntaxError(f"line {self._peek().line}: unexpected '}}'")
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
        try:
            if t.kind == "IDENT" and t.value == "for":
                node = self._for()
            elif t.kind == "IDENT" and t.value == "if":
                node = self._if()
            else:
                node = _parse_simple(self._collect())
        except SyntaxError as e:
            if str(e).startswith("line "):
                raise
            raise SyntaxError(f"line {t.line}: {e}") from None
        node = _Node(node)
        node.line = t.line
        return node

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
                else_body = [self._statement()]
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
        inner = _inner_if_whole(toks, 1)
        if inner is not None:
            return ("call", toks[0].value, inner)
    if len(toks) >= 4 and toks[0].kind == "IDENT" and toks[1].value == "." \
            and toks[2].kind == "IDENT" and toks[3].value == "(":
        inner = _inner_if_whole(toks, 3)
        if inner is not None:
            return ("method", toks[0].value, toks[2].value, inner)
    return ("unknown", toks)


def _node_str(node):
    if node[0] == "assign":
        return f"{node[1]} {node[2]} ..." if node[3] else f"{node[1]}{node[2]}"
    if node[0] == "call":
        return f"{node[1]}(...)"
    if node[0] == "method":
        return f"{node[1]}.{node[2]}(...)"
    return node[0]


# ---------------------------------------------------------------------------
# Public entry point + CLI
# ---------------------------------------------------------------------------
def run_mx3(path, outdir=None, gpu=None, strict=True):
    """Parse and execute a .mx3 script file. Returns the Engine (with final m).

    strict=True (default) raises Mx3Error at the first statement that fails or
    is not supported. strict=False warns, skips the statement and continues.
    """
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    if outdir is None:
        outdir = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(outdir, exist_ok=True)
    eng = Engine(gpu=gpu, outdir=outdir, strict=strict)
    backend = "GPU" if eng.gpu else "CPU"
    print(f"=== mx3: running {path}  (backend: {backend}) ===")
    Interpreter(eng).run_source(src)
    print("=== mx3: done ===")
    return eng


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m micromag.mx3",
                                 description="Run a mumax3 .mx3 script on the micromag engine.")
    ap.add_argument("script")
    ap.add_argument("outdir", nargs="?", default=None)
    ap.add_argument("--lenient", action="store_true",
                    help="warn about unsupported or failing statements and skip them "
                         "(default: stop; exit code 1)")
    ap.add_argument("--cpu", action="store_true", help="use the CPU backend")
    args = ap.parse_args(argv)
    try:
        run_mx3(args.script, outdir=args.outdir, gpu=False if args.cpu else None,
                strict=not args.lenient)
    except Mx3Error as e:
        print(f"[mx3 error] {args.script}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
