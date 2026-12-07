> **Archived pre-fix record.** This folder was `benchmarks/layered_psw_check/`. Its finite-temperature
> results (P_sw, χ² = 67, probit widths) were produced with the stride-1 Philox build and are invalid; see
> `../README.md`. The current layered 300 K results are in `../../batched_finite_T/layered/`. The T = 0
> check (`jc0_*`) uses no thermal noise and is unaffected, but is not cited by the paper.

# Layered-z P_sw 불일치 조사 (2026-12-01)

대상: worktree `D:\Claude-Code-R\Claude-SD-layered` (branch `feat/layered-z`, c303684), GPU 모듈
`build/windows-msvc-cuda/python`, RTX 5060 Ti (기능 검증 목적, 공유 GPU). 실행: `D:\anaconda3\python.exe`
(프로젝트 `.venv` numpy 손상).

## 결론

버그 아님. layered 격자와 uniform 격자의 차이는 **z 층 수(열적 모드 수)에 따른 유한온도 결과의 격자 의존성**이다.
layered (1,2) nm는 층 수가 같은 uniform 1.5 nm × 2와 통계적으로 일치하고(χ² = 1.7/7, p = 0.97),
uniform 1 nm × 3과 다르다(χ² = 67/7). uniform 격자 자체가 dz → 0.5 nm로 갈수록 P_sw 곡선이 단조롭게
넓어지며 수렴하지 않는다.

## 파일

| 파일 | 내용 |
|---|---|
| `common.py` | 공통 설정(test (v)와 같은 물리) |
| `det_check.py` | 같은 seed: 두께 1 ulp 차이 layered 경로 vs uniform (T = 0, 300 K) → max\|Δm\| 3.6e-13 |
| `jc0_check.py`, `jc0_results.json`, `jc0_log.txt` | T = 0 스위칭 시간 / Jc0: 6개 격자 모두 5 ps 이내 일치, Jc0(2 ns) = 1.36e11 |
| `psw_stats.py`, `psw_extra.py`, `psw_cubic.py`, `psw_results.json` | P_sw(J) 통계 (J당 512–1024 replica) |
| `eq_check.py`, `eq_results.json` | J = 0 평형 요동 (demag 포함) |
| `eq_nodemag.py`, `eq_nodemag_results.json` | 대조군: demag 없음, K1 = 6e4 → 격자 의존성 거의 없음 |
| `analyze.py`, `results_table.md`, `psw_layered_vs_uniform.png` | 표·그림 |

자세한 서술은 worktree의 `docs/design/layered_z_demag.md` §3.3.

`seed_check.py`, `seed_check_log.txt`: test (v) 고정 seed(101/202)의 앞 256 replica가 C++ 테스트 값을 그대로
재현함을 확인하고 1024로 늘린 결과. 모든 독립 seed를 합치면 같은 층 수에서의 잔차는 P_sw ≤ ~0.03 (8e11에서 1.7σ).
