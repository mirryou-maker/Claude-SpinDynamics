#!/bin/bash
# Review M10 controls (2026-11-28): is the float32 zero-field drift leftover relaxation?
# A: f64 relax (1 ns) -> save state; B: f32 compensated started from the f64 state;
# C: f32 compensated with 4 ns own relaxation. Fields: 0 and 1 A/m.
set -e
cd "$(dirname "$0")/../../.."
P=D:/anaconda3/python.exe; D=benchmarks/precision/control_m10
DW_FIELDS=1 DW_SAVE_RELAXED=$D/f64_relaxed.npy $P benchmarks/precision/dw_steady.py build/windows-msvc-cuda $D/A_f64.json
DW_FIELDS=1 DW_COMP=1 DW_INIT=$D/f64_relaxed.npy $P benchmarks/precision/dw_steady.py build/windows-msvc-cuda-f32 $D/B_f32comp_from_f64.json
DW_FIELDS=1 DW_COMP=1 DW_TRELAX=4e-9 $P benchmarks/precision/dw_steady.py build/windows-msvc-cuda-f32 $D/C_f32comp_relax4ns.json
echo DONE
