#!/bin/bash
# Recheck (2026-12-06) of benchmarks/precision Fig.4 data with the current code.
# Same script (benchmarks/precision/dw_steady.py, unchanged) and settings as the
# published runs; outputs ONLY here, never over the old files.
set -e
cd "$(dirname "$0")/../../.."
P=D:/anaconda3/python.exe; O=benchmarks/recheck_72ab9b3/precision; C=$O/control_m10
git rev-parse --short HEAD > $O/repo_head.txt
$P benchmarks/precision/dw_steady.py build/windows-msvc-cuda $O/steady_f64.json > $O/steady_f64.log 2>&1
$P benchmarks/precision/dw_steady.py build/windows-msvc-cuda-f32 $O/steady_f32.json > $O/steady_f32.log 2>&1
DW_COMP=1 $P benchmarks/precision/dw_steady.py build/windows-msvc-cuda-f32 $O/steady_f32comp.json > $O/steady_f32comp.log 2>&1
DW_FIELDS=1 DW_SAVE_RELAXED=$C/f64_relaxed.npy $P benchmarks/precision/dw_steady.py build/windows-msvc-cuda $C/A_f64.json > $C/A.log 2>&1
DW_FIELDS=1 DW_COMP=1 DW_INIT=$C/f64_relaxed.npy $P benchmarks/precision/dw_steady.py build/windows-msvc-cuda-f32 $C/B_f32comp_from_f64.json > $C/B.log 2>&1
DW_FIELDS=1 DW_COMP=1 DW_TRELAX=4e-9 $P benchmarks/precision/dw_steady.py build/windows-msvc-cuda-f32 $C/C_f32comp_relax4ns.json > $C/C.log 2>&1
echo DONE
