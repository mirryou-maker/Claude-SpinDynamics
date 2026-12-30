# macOS build record (SI S5, L379–382) — archived 2026-12-30

Audit item B7: the macOS tool versions and the "17 linker warnings" had no archived source.

## What is here

- `csd_mac_build.sh`, `csd_mac_cfg.log`, `csd_mac_build.log`: copied unchanged from
  `mac:~/work/` (written 2026-12-01 12:51–12:52 KST). The source tree `~/work/csd_mac` was
  extracted from `~/work/csd_head.tgz`, whose `git get-tar-commit-id` is
  `36b9c95804ef958c1e0a0f20efabcde1fdd3e7e9` (the commit the SI names).
- `tool_versions_queried_20261230.txt`: versions queried on the mac on 2026-12-30 20:34 KST,
  plus the Xcode / Command Line Tools entries of `/Library/Receipts/InstallHistory.plist`.

## Findings

| SI value (2026-12-01 build) | Source | Status |
|---|---|---|
| Apple M6, macOS 27.0.1 | `sw_vers` (unchanged since) | holds |
| Xcode 27.2 | InstallHistory: Xcode 27.2 installed 2026-11-25, 27.3 installed 2026-12-15 | holds for 2026-12-01 (the mac now has 27.3, build 27C47) |
| Apple clang 21.0.0 | `csd_mac_cfg.log`: "AppleClang 21.0.0.21000401" | holds |
| CMake 4.4.4 | Homebrew Cellar 4.4.4 (installed 2026-10-16) | holds |
| FFTW 3.3.11 | `csd_mac_cfg.log`: "Found fftw3, version 3.3.11" | holds |
| libomp 23.1.6 | Homebrew Cellar 23.1.6 (installed 2026-11-30) | holds |
| pybind11 3.1.0 | Homebrew Cellar 3.1.0_1 (installed 2026-11-30) | holds |
| Python 3.14.8 | `~/work/venv/bin/python3 --version` | holds |
| no compiler warnings; 17 linker warnings (libomp built for macOS 27.2) | `csd_mac_build.log`: 17 lines "ld: warning: building for macOS-27.0, but linking with dylib '/opt/homebrew/opt/libomp/lib/libomp.dylib' which was built for newer version 27.2"; 0 other lines containing "warning" | holds |

The test-count lines (258 CPU cases / 33,326 assertions, 15 `[layered]`, pytest 28/6) went to the
build script's stdout and are not in these logs; they were not re-checked here.

## Rebuild at 17e9310: not done

`bench_guard.py check --host mac` at 2026-12-30 20:33 KST reported BUSY: five single-thread
`python n1_tdgl.py` processes of another project (Laterall-JJ pyTDGL campaign, ~97% CPU each,
running 0.2–3 h). No iOS/macOS build was running. A rebuild would add a 12-job compile to a
host already at 5 of its 6 computation cores, against the mac usage rule, so the rebuild at
the current master commit was skipped. To do it later, when `check --host mac` is idle:

```sh
ssh mac 'cd ~/repos/Claude-SpinDynamics && git fetch && git checkout 17e9310 && \
  cmake --preset macos-clang && cmake --build build/macos-clang -j6 2>&1 | tee ~/work/csd_mac_build_17e9310.log; \
  grep -c "ld: warning" ~/work/csd_mac_build_17e9310.log'
```
(`~/repos/Claude-SpinDynamics` on the mac is at 7e56a24 with local changes to
`CMakePresets.json` and `micromag_locate.py`; a clean `git archive` export, as on 2026-12-01, is safer.)
- Home-directory paths in the copied logs were replaced by `~` (2026-12-30); nothing else was changed.
