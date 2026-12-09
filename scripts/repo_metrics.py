"""Repository metrics quoted in the SI ("Metrics (git history and current tree)").

Reads everything from git objects at REV (no checkout), so it can be run for any
release: python scripts/repo_metrics.py [REV]   (default HEAD)

Definitions
  commits / merges      git rev-list --count / --merges --count REV
  claude_coauthored     commits whose message has a "Co-Authored-By: Claude" line
  lines_added/removed   git log --no-merges --numstat REV, summed (binary files skipped)
  cpp_core              all lines of src/** and include/** (.cpp .cu .hpp .cuh .h)
  cpp_bindings          all lines of python/*.cpp
  python                all lines of python/**/*.py
  cpp_tests             all lines of tests/** (.cpp .cu .hpp .cuh .h)
  catch2_src_cpu/gpu    TEST_CASE / TEMPLATE_TEST_CASE occurrences in the CPU / GPU
                        test sources (GPU = files whose name contains "gpu"); an
                        upper bound -- the quoted case counts come from the built
                        binaries: unit_tests --list-tests / unit_tests_gpu --list-tests
  field_impls           classes deriving from IEffectiveField in include/**
  apps                  .cpp files in apps/
  notebooks             notebooks/NN*_*.py minus analysis follow-ups (FOLLOWUPS)
  api_examples          examples/*.py
  mx3_scripts           runnable .mx3 examples: examples/mx3/*.mx3 + notebooks/mx3/*.mx3
"""
import re, subprocess, sys
from collections import Counter

REV = sys.argv[1] if len(sys.argv) > 1 else "HEAD"


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=True).stdout


files = git("ls-tree", "-r", "--name-only", REV).splitlines()
CXX = (".cpp", ".cu", ".hpp", ".cuh", ".h")


def lines(paths):
    n = 0
    for p in paths:
        n += git("show", f"{REV}:{p}").count("\n")
    return n


def text(p):
    return git("show", f"{REV}:{p}")


m = {}
m["rev"] = git("rev-parse", "--short", REV).strip()
m["date_first"] = git("log", REV, "--reverse", "--format=%ad", "--date=short").split("\n", 1)[0]
m["date_last"] = git("log", "-1", REV, "--format=%ad", "--date=short").strip()
m["commits"] = int(git("rev-list", "--count", REV))
m["merges"] = int(git("rev-list", "--merges", "--count", REV))
msgs = git("log", REV, "--format=%B%x00").split("\x00")
m["claude_coauthored"] = sum(1 for s in msgs if re.search(r"^Co-Authored-By: Claude", s, re.M))
add = rem = 0
for ln in git("log", REV, "--no-merges", "--numstat", "--format=").splitlines():
    a = ln.split("\t")
    if len(a) == 3 and a[0].isdigit():
        add += int(a[0]); rem += int(a[1])
m["lines_added"], m["lines_removed"] = add, rem

core = [f for f in files if f.split("/")[0] in ("src", "include") and f.endswith(CXX)]
bind = [f for f in files if re.fullmatch(r"python/[^/]+\.cpp", f)]
py = [f for f in files if f.startswith("python/") and f.endswith(".py")]
tst = [f for f in files if f.startswith("tests/") and f.endswith(CXX)]
m["cpp_core"], m["cpp_bindings"] = lines(core), lines(bind)
m["python"], m["cpp_tests"] = lines(py), lines(tst)
tc = re.compile(r"^\s*(TEST_CASE|TEMPLATE_TEST_CASE)\s*\(", re.M)
m["catch2_src_cpu"] = sum(len(tc.findall(text(f))) for f in tst if "gpu" not in f.lower())
m["catch2_src_gpu"] = sum(len(tc.findall(text(f))) for f in tst if "gpu" in f.lower())
inh = re.compile(r"class\s+\w+[^;{]*:\s*public\s+(?:micromag::)?IEffectiveField\b")
m["field_impls"] = sum(len(inh.findall(text(f))) for f in files
                       if f.startswith("include/") and f.endswith(CXX))
m["apps"] = sum(1 for f in files if re.fullmatch(r"apps/[^/]+\.cpp", f))
FOLLOWUPS = {"notebooks/48_fmr_fit.py"}   # damped-sinusoid fit of NB48's stored traces
m["notebooks"] = sum(1 for f in files if re.fullmatch(r"notebooks/\d\d[a-z]?_[^/]*\.py", f)
                     and f not in FOLLOWUPS)
m["api_examples"] = sum(1 for f in files if re.fullmatch(r"examples/[^/]+\.py", f))
m["mx3_scripts"] = sum(1 for f in files if re.fullmatch(r"(examples|notebooks)/mx3/[^/]+\.mx3", f))
m["top_dirs"] = dict(Counter(f.split("/")[0] for f in files if "/" in f).most_common(12))
for k, v in m.items():
    print(f"{k:18s} {v}")
