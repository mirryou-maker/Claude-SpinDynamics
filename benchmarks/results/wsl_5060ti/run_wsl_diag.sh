#!/usr/bin/env bash
# Review item A3: is mumax3's slow small-grid step on the Windows PC tied to the Windows process/driver path?
# Same GPU, same mumax3 release (3.11.1, commit ee077035), Windows-native vs WSL2, order Win-WSL-Win (drift check).
# WSL2 still reaches the GPU through the Windows kernel driver, so this is NOT a native-Linux measurement.
# Claude-SD differs in toolkit: Windows CUDA 13.2, WSL CUDA 12.8 (cuFFT version differs).
set -u
export MSYS_NO_PATHCONV=1
cd d:/Claude-Code-R/Claude-SpinDynamics
PYG=D:/anaconda3/python.exe; BG=D:/dev-cache/scripts/bench_guard.py
O=benchmarks/results/wsl_5060ti; LOG=$O/wsl_diag.log; W="wsl -d Ubuntu-24.04 -e"
: > "$LOG"
note(){ echo "$(date -Iseconds) $*" | tee -a "$LOG"; }
others(){ powershell -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object {\$_.Name -match '^python' -and \$_.CommandLine -match 'w3_lee|w4_gpu|a_extra|fpsot|benchmarks/[wvb][0-9]|make_a_figures'} | Measure-Object).Count" | tr -d ' \r'; }
gate(){ local ok=0 i n g
  for i in $(seq 1 720); do
    n=$(others); g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' \r')
    if [ "${n:-1}" = 0 ] && [ "${g:-100}" -le 10 ]; then ok=$((ok+1)); else ok=0; fi
    [ $((i % 10)) = 1 ] && note "gate: other-project jobs=$n gpu=$g%"
    [ $ok -ge 3 ] && { note "gate passed"; return 0; }
    sleep 60
  done; note GATE_TIMEOUT; return 1; }
idle(){ note "idle $1"; $PYG $BG check --host local >> "$LOG" 2>&1; echo "chrome procs: $(tasklist /FO CSV /NH | grep -ci chrome.exe)" >> "$LOG"; }
LOCKED=0; RC_OFF=0
fin(){ [ $LOCKED = 1 ] && $PYG $BG release --host local >> "$LOG" 2>&1
  [ $RC_OFF = 1 ] && powershell -NoProfile -Command "Enable-ScheduledTask rclone-claude-outputs | Out-Null"; note "cleanup done"; }
trap fin EXIT

gate || exit 2
note "build in WSL"
$W bash -s < $O/wsl_build.sh >> "$LOG" 2>&1 || { note BUILD_FAILED; exit 3; }
gate || exit 2
powershell -NoProfile -Command "Disable-ScheduledTask rclone-claude-outputs | Out-Null" && RC_OFF=1
for i in $(seq 1 20); do tasklist /FO CSV /NH | grep -qi '^"rclone.exe' || break; sleep 30; done   # let a running backup finish
$PYG $BG acquire --host local --force --hours 2 --purpose "Claude-SD SP4 Windows-vs-WSL diagnostic" >> "$LOG" 2>&1 || { note LOCK_FAILED; exit 4; }
LOCKED=1
SC="S2 S1 X3 S3"
win(){ note "windows $1"; export CSD_RESULTS_STORE="D:/Claude-Code-R/Claude-SpinDynamics/$O/windows_$1.json"; rm -f "$O/windows_$1.json"
  CSD_TP_BUILDS=cuFFT_f64,cuFFT_f32 py -3.13 -u benchmarks/run_throughput_cs.py $SC >> "$LOG" 2>&1 || note "WIN_CS_FAILED $1"
  py -3.13 -u benchmarks/run_throughput_mumax.py $SC >> "$LOG" 2>&1 || note "WIN_MX_FAILED $1"; }
export CSD_RESULTS_STORE="D:/Claude-Code-R/Claude-SpinDynamics/$O/_t.json"; py -3.13 -c "import sys;sys.path.insert(0,'benchmarks/results');import results_io as r;r.STORE.write_text('[]');r.STORE.unlink()" || { note STORE_TEST_FAILED; exit 5; }
idle start; win a; idle after-win-a
note wsl
$W bash -s < $O/wsl_bench.sh >> "$LOG" 2>&1 || note WSL_FAILED
$W bash -c 'cat ~/work/csd_wsl/wsl.json' > $O/wsl.json
idle after-wsl; win b; idle end
note DIAG_DONE
