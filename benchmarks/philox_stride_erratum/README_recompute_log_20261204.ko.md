> 2026-12-05 보관 메모: 이 문서는 2026-12-02~04 재계산 작업 기록(원래 `benchmarks/rng_fix_recompute_20261202/README.md`)이다. 그 폴더는 `benchmarks/batched_finite_T/`로 이름이 바뀌었고, 빌드 간 비교·진단 자료는 이 폴더(`philox_stride_erratum/`)로 옮겼다. 아래 경로는 옛 배치 기준이다. §10 NB31은 형상 이방성 없는 거시스핀 기준이며, 현재 결과는 `batched_finite_T/README.md` §7.

# 열잡음 RNG 수정 후 배치 엔진 T>0 결과 재계산 (2026-12-02)

원고(Scientific Reports 재투고본)의 유한온도 결과 가운데 배치 GPU 엔진(`BatchedMacrospinGPU`, `BatchedLLGGPU`)에서 나온 것을 **fdd90d9**(모든 열잡음 커널의 Philox offset stride = 8)로 다시 계산했다.

- 2026-12-04: §4–8을 채우고 §9를 원고(`paper/tex/main.tex`, `supplementary.tex`, `cover_letter.tex`)에 적용했다. 이전 판은 `paper/old/*_pre_rngfix_20261204.tex`. 커밋·푸시·태그는 하지 않았고, `docs/design/`도 건드리지 않았다.
- 대상 목록은 `INVENTORY.md`에 있다.
- 405189c(stride 3)로 먼저 돌린 결과는 `diag_405189c/`에 진단 기록으로만 남겼다. **원고용이 아니다.**

> 상태(2026-12-04): 모든 계산 완료, 모든 절 최종. 수치 검증은 `verify_tables.py`(아래 "검증").

## 0. 출처와 빌드

- **소스**: `git archive fdd90d9`를 두 호스트의 `~/work/rng_fix/csd`에 풀었다.
  - 커밋은 `git get-tar-commit-id`로 확인했고 `SOURCE_COMMIT`에도 적었다.
  - `kPhiloxStepStride = 8ull`도 확인했다.
- **빌드**:
  - ubuntu94: RTX 2060, sm_75, CUDA 13.3. conda `femsd`. f64와 f32.
  - ubuntu98: RTX 3070 Ti, sm_86, driver 580.178. Python은 `femsd`를 쓰고, CUDA 툴킷은 conda `csdb`의 nvcc 12.6을 빌렸다(`femsd`에는 nvcc와 ninja가 없다). f64만 빌드했다.
  - 둘 다 `-Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DCMAKE_POLICY_VERSION_MINIMUM=3.5`를 썼다.
- **`[rng]` 테스트** (`logs/rng_tests_fdd90d9_ubuntu9{4,8}.txt`): 두 호스트 모두 3 cases, 9 assertions가 통과했다.
  - 선형 상관 ≤0.011, 제곱 상관 ≤0.0114, var_x/var_z = 0.998–1.003 (ubuntu98 로그; ubuntu94 로그에는 통과 여부만 있다).
- **출처 강제**: `prov.py`는 `SOURCE_COMMIT`이 fdd90d9로 시작하지 않으면 실행을 거부한다. 또 `mm.__version__`이 소스 선언과 다르면 중단한다.
- **레코드 내용**: 모든 레코드에 commit, `__version__`, host, GPU·driver, nvcc, 실행 시점 GPU 사용률과 다른 프로세스, 날짜, 파라미터, seed, dt, N을 기록했다.
- **실행 성격**: 기능 실행이라 bench lock은 잡지 않았다. 두 호스트의 GPU를 이 작업의 여러 큐가 함께 썼다. 시작 시 다른 사용자의 GPU 작업은 없었고, AMR `run_conv`도 돌고 있지 않았다.

## 1. Fig. 6a: P_sw와 Fokker–Planck 비교 (`run_fp.py`, `compare_fp.py` → `fp_summary.csv`, `fp_compare.csv`)

파라미터, seed(T0=1, sweep=2024, dt_check=777), dt(1e-13; 부분집합 2e-14), N(2000/점, 26점)은 원고와 같다. 실행 호스트는 ubuntu98이다.

| | 원고 (36b9c95, stride 1) | **fdd90d9** | 진단: 405189c (stride 3) |
|---|---|---|---|
| χ² (26점) | 21.0 | **21.7** | 21.3 |
| i(P=0.5) sim [95% bootstrap CI] | 1.037 [1.034, 1.042] | **1.037 [1.034, 1.042]** | 1.041 [1.036, 1.045] |
| i(P=0.5) FP | 1.038 | 1.038 | 1.038 |
| T=0 불안정 (100 ns) | 1.002 | 1.002 | 1.002 |
| dt=2e-14 부분집합 P_sim (i=0.90/0.96/1.00/1.06/1.14) | 0.063/0.192/0.357/0.585/0.846 | 0.063/0.194/0.348/0.593/0.8115 (FP 대비 max\|z\| 1.90) | — |

- 점별 새 값 대 원고: χ² = 25.7/26, max|z| 2.23. **통계적으로 유의한 변화가 없다.**
- 405189c에 stride 8만 덧댄 진단 빌드는 fdd90d9와 **비트 단위로 같다**. 거시스핀은 DM 커널을 쓰지 않으므로 예상과 맞는다.

## 2. F1 WER: Fig. 6b,c, SI S11 (`wer/`, `wer_compare.csv`, `wer_pooled_old_vs_new.csv`)

`benchmarks/wer_splitting/run_wer_splitting.py`의 단계·격자·seed·G=256·Rg=256·τ·dt를 그대로 썼다(`wer/run_wer_splitting.py`). FP 기준표 `fpref.csv`는 난수와 무관하므로 그대로 복사했다. 요약은 `wer/make_figures.py`로, 원고 수치는 `wer/compare_wer.py`로 같은 방식으로 계산했다. 이 방식을 옛 결과에 적용하면 원고 값이 모두 재현된다.

| 원고 수치 | 원고 (stride 1) | **fdd90d9** | 판정 |
|---|---|---|---|
| WE / direct MC (13점) | 0.955–1.033, \|z\|≤2.14 | 0.990–1.042, \|z\|≤2.51 | 범위 안 (13점 중 최대) |
| fixed-threshold (kill −0.5) / MC | 0.938–1.055, \|z\|≤2.08 | 0.946–1.053, \|z\|≤1.79 | 같음 |
| fixed-threshold (kill 0) / MC | 0.780–0.940, z ≥ −17.8, "6–22% 낮음" | 0.818–0.935, z ≥ −21.1, "6–18% 낮음" | 결론 같음 |
| direct MC vs FP | \|z\|≤0.96 | \|z\|≤1.73 | 범위 안 |
| pooled/FP, WE 1.5 J_c0, dt=5e-14 | 0.993–1.021, 1.42 | 0.988–1.014, 0.74 | 같음 |
| pooled/FP, WE 1.5 J_c0, dt=1e-13 | **1.005–1.049, 3.36** | **0.992–1.018, 1.46** | **변함 (§3)** |
| pooled/FP, WE 2 J_c0 | 0.984–1.004, 0.90 | 0.991–1.009, 1.04 | 같음 |
| pooled/FP, WE 3 J_c0 | 0.985–1.004, 0.64 | 0.979–1.009, 0.77 | 같음 |
| pooled/FP, fixed-threshold 2 J_c0 | **0.969–1.150, 1.91** | **0.766–1.000, 3.58** | **변함**. 꼬리에서 낮게 치우친다. 점별 새 값 대 원고 χ² = 23.4/15 (p ≈ 0.08) |
| WE dispersion | 0.45–1.34 | 0.66–1.58 | 변함 |
| χ² (8 runs vs FP, 8 dof, WE) | 0.3–15.3 | 1.5–17.2 | 변함 |
| "within 2.1% down to 7×10⁻¹¹" | 2.1%, 7.3×10⁻¹¹ | **2.1%, 7.3×10⁻¹¹** | 같음 |
| 2·3 J_c0 tail(<1e-6) 최저 비 | 0.984 / 0.985 ("up to 1.6% below", \|z\|≤0.90) | 0.995 / 0.979 (\|z\|≤0.77) | "up to 2.1% below" |
| dt 검사, 2 J_c0 (1e-13 대 5e-14) | 1.25σ 이내 | 1.48σ 이내 | 변함 |
| 효율 표 WE (WER ~0.1–0.5) | 0.57 / 0.28 / 0.68 | 0.41 / 0.28 / 0.56 | |
| 효율 표 WE (~2e-3) | 12 / 13 / 4.7 | 11 / 12 / 3.7 | |
| 효율 표 WE (~3e-6) | 2.7e3 / 2.9e3 | 2.9e3 / 2.9e3 | |
| 효율 표 WE (~1.5e-9) | 4.2e6 / 2.5e6 / 2.0e6 | 4.2e6 / 2.8e6 / 2.5e6 | |
| 효율 표 fixed (~0.1–0.5) | 0.87 / 1.15 / 1.17 | 0.90 / 0.94 / 1.1 | |
| 효율 표 fixed (~2e-3) | 6.3 / 4.2 / 1.9 | 5.7 / 4.8 / 1.9 | |
| 효율 표 fixed (~3e-6) | 360 / 275 | 240 / 380 | |
| 효율 표 fixed (~1.5e-9) | 4.6e4 / 2.1e5 / 6.0e5 | 1.6e5 / 1.3e5 / 3.5e5 | |
| 최소 점유율 fixed | 1.000 / 0.910 / 0.189 ("up to 81% empty") | 1.000 / 0.918 / 0.150 ("up to 85% empty") | |
| group weight 최대 편차 | 7×10⁻¹⁵ | 7×10⁻¹⁵ | 같음 |
| 예시 (2 J_c0, 2.125 ns) | 5.8% rel. SE, 4.7×10⁸ vs 1.2×10¹⁵ | 5.5%, 4.2×10⁸ vs 1.2×10¹⁵ | |
| main "2.0–4.2×10⁶" | 2.0–4.2×10⁶ | **2.5–4.2×10⁶** | |

- 그림: `figures/Fig6_batched_stt_wer.png`, `figures/FigS11_wer_efficiency.png`. 새 CSV로만 만들었다. 기존 그림 스크립트에서 입력 경로만 바꿨다(`make_figures.py`).

## 3. 버그가 한 일: 1.5 J_c0, Δt=1e-13 s의 "시간 간격 오차" (`wer/extra_i15.py`, `wer/excess_by_build.py` → `excess_i15_by_build.csv`, `excess_i15_builds.csv`)

원고는 이 경우의 tail 초과(t≥3 ns에서 2.8–4.9%, |z| 최대 3.36)를 시간 간격 오차로 해석했다. 이를 확인하려고 같은 설정(G=256×256, τ=25 ps)으로 새 seed의 8-run 세트를 세 빌드에서 더 돌렸다(seed 5000–5007, 6000–6007). 통계량은 run마다 t≥3 ns의 (추정/FP − 1)을 평균한 값이다.

| 빌드 (stride) | run 수 | 평균 초과 ± SE | FP 대비 z |
|---|---|---|---|
| 36b9c95 (1, 원고 버그): 원고 calib 8 + 새 seed 16 | 24 | **+2.5 ± 1.1%** | +2.25 |
| 405189c (3): calib 8 + 새 seed 8 | 16 | −0.9 ± 1.1% | −0.77 |
| **fdd90d9 (8)**: calib 8 + 새 seed 16 | 24 | **−0.7 ± 1.1%** | −0.62 |

8-run 세트별 평균 초과:
- stride 1: +3.9% (원고), +2.2%, +1.3%
- stride 8: +0.6%, −2.3%, −0.4%

결과 해석:
- stride 1 대 stride 8: Welch t = 2.04, p = 0.047.
- stride 3 대 stride 8: p = 0.91.

결론:
1. 버그(stride 1)는 이 경우에 약 **+2.5%(±1.1%)** 의 체계적 초과를 만든 것으로 보인다. 증거는 약하다(p ≈ 0.05).
2. 원고의 3.9%(최대 4.9%)는 그 효과에 통계 요동이 더해진 값이다.
3. 수정 후에는 Δt=1e-13 s에서도 FP와 1% 수준에서 맞는다.
4. 따라서 원고의 "Δt=1e-13 s는 4.9% 오차를 주며, 이는 동역학의 시간 간격 오차이므로 긴 펄스에는 작은 Δt가 필요하다"는 주장은 **근거가 없다.** 시간 간격 오차는 검출되지 않았다.

## 4. NB32 메시 연구 (`run_mesh.py`, `analyze_mesh.py` → `mesh_psw.csv`, `mesh_t0.csv`, `mesh_summary.csv/.json`, `mesh_point_compare.csv`, `mtj_mesh_cache_regen.json`)

설정은 `stt_regen_20261201/`과 같다: 80×80×1.5 nm CoFeB, 300 K, 2 ns 창, 스위칭 = ⟨m_z⟩(2 ns) < −0.5, `BatchedLLGGPU` + `enable_demag`, 점마다 독립 seed(`1000·n + 10·j + dt_code`), R = 256(64×64 dt/2만 128).

- **dt 규칙**: dt = 5e-14 s·(dx/2.5 nm)², 상한 2e-13 s → 8·16: 2e-13, 32: 5e-14, 64: 1.25e-14 s.
- **실행**: 8·16·32 및 64 dt/2는 ubuntu94(RTX 2060), 64 규칙 dt는 ubuntu98(RTX 3070 Ti). 모든 sweep 레코드가 fdd90d9이다(`verify_tables.py`가 확인). 로그: `logs/queue94a.log`, `logs/queue94b.log`, `logs/queue98.log`.
- **점 수**: 8·16은 J 0.20–0.34(15점, dt 규칙·dt/2·dt/4 모두), 32는 0.20–0.29(10점; dt/2 0.22–0.26, dt/4 0.23·0.24), 64는 0.21–0.27(7점; dt/2 0.22–0.25, R=128).

### J(P_sw=0.5) [10¹² A m⁻²], probit MLE, 95% parametric bootstrap CI

| 메시 (셀) | 원고 (선형, N) | 수정 전 재계산 36b9c95 (probit) | **fdd90d9 규칙 dt** | dt/2 | dt/4 |
|---|---|---|---|---|---|
| 8×8 (10 nm) | 0.299 (96) | 0.2986 | **0.2976 [0.2968, 0.2984]** | 0.2978 | 0.2986 |
| 16×16 (5 nm) | 0.259 (96) | 0.2617 | **0.2605 [0.2596, 0.2615]** | 0.2633 [0.2623, 0.2643] ⚠ | 0.2605 |
| 32×32 (2.5 nm) | 0.242 (64) | 0.2427 | **0.2435 [0.2425, 0.2445]** | 0.2431 | — |
| 64×64 (1.25 nm) | 0.237 (24) | 0.2408 | **0.2359 [0.2350, 0.2369]** | 0.2359 [0.2345, 0.2372] | — |

- 선형보간 값은 probit과 0.001 이내로 같다(8: 0.2967, 16: 0.2610, 32: 0.2440, 64: 0.2362).
- **감소폭**: 10→5 nm −12.5%, **5→2.5 nm −6.5%**, **2.5→1.25 nm −3.1%**. 둘 다 CI가 겹치지 않는다. 300 K 임계는 1.25 nm에서도 수렴하지 않았다(감소폭이 정밀화마다 약 절반).
- **64×64 dt/2 검사(원고 지시값과 일치)**: J = 0.22/0.23/0.24/0.25에서 dt/2 8/128, 36/128, 85/128, 116/128 대 규칙 dt 19/256, 71/256, 163/256, 235/256. 점별 |z| ≤ 0.53. J50은 0.2359로 같다.
- **수정 전과의 차이**: 수정 전(36b9c95) 64×64 J=0.23은 규칙 dt 68/256(0.27) 대 dt/2 65/128(0.51)로 dt 민감도가 컸다(stt_regen README §3). 수정 후 71/256(0.28) 대 36/128(0.28)이다. 따라서 **64×64의 dt 민감도는 RNG 버그 때문**이었다. 32·64 모두 dt/2에서 0.2% 이내로 변하지 않는다.
- ⚠ **미해결 이상치**: 16×16 dt = 1e-13(dt/2) sweep만 0.2633으로 규칙 dt(2e-13)·dt/4(5e-14)의 0.2605보다 1.1% 높다. 점별 χ²는 대 규칙 dt 28.6(7점), 대 dt/4 30.6(9점)으로 p < 0.001이다. 규칙 dt와 dt/4는 서로 일치한다(χ² 8.6/9). dt에 단조롭지 않아 시간간격 오차로 보이지 않는다. 같은 호스트·커밋·빌드이고 seed도 서로 다르다. 수정 전 데이터에서는 이런 차이가 없었다(0.2617/0.2618/0.2617). 원인을 찾지 못해 원고 SI에는 5 nm 값의 추가 불확도 1.1%로 적었다.
- **독립 seed 반복 (2026-12-04, `_s2`)**: 16×16 규칙 dt(2e-13)와 dt/2(1e-13)를 같은 15개 전류·256 trial로 seed만 바꿔(`RUN_TAG=_s2`, `SEED_OFFSET=500000` → seed = 원래 seed + 500000) ubuntu94(RTX 2060, fdd90d9)에서 다시 돌렸다. 로그 `logs/seed2_n16.log`, 레코드 `out/mesh/sweep_n16_dt*_s2.json`. `analyze_mesh.py`가 `repeat_s2` 행으로 `mesh_summary.csv/.json`에 추가한다(기존 행의 bootstrap 난수 순서는 바뀌지 않게 맨 뒤에서 계산; 기존 행 값 변화 없음 확인).
  | dt | 첫 실행 (seed) | 반복 `_s2` |
  |---|---|---|
  | 2e-13 (규칙) | 0.2605 [0.2596, 0.2615] | **0.2605 [0.2595, 0.2615]** |
  | 1e-13 (dt/2) | 0.2633 [0.2623, 0.2643] | **0.2620 [0.2610, 0.2630]** |
  | 5e-14 (dt/4) | 0.2605 | — |
  - 규칙 dt는 4자리까지 같다. dt/2는 반복에서도 규칙 dt보다 높다(+0.6%, Fisher SE 기준 약 2.1σ). 반복 내 점별 χ²(dt/2 대 규칙 dt)는 7.1(9점)로 점별로는 유의하지 않다. 두 dt/2 실행끼리는 0.0013 차이(약 1.8σ), 점별 χ² 13.5(9점). 두 규칙 dt 실행끼리는 점별 χ² 7.1(8점).
  - 결론: dt/2 오프셋은 새 seed에서도 재현되지만 크기가 작아졌고(1.1% → 0.6%), dt에 단조롭지 않아(dt/4는 규칙 dt와 같음) 시간간격 오차로 해석되지 않는다. 원인은 미확인. SI에는 반복 결과를 추가하고 추가 불확도는 큰 쪽(1.1%)을 유지했다(데이터보다 줄이지 않음). `verify_tables.py` §4b가 확인한다.

### T=0, "3 ns 창 스위칭 전류" (`mesh_t0.csv`)

| | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| 원고 | 0.347 | 0.246 | 0.244 | 0.244 |
| 새 값 (dt 규칙) | 0.340 | 0.246 | 0.240 (0.24025) | 0.242 (36b9c95 재사용) |

- 8·16·32는 fdd90d9로 대조 실행했다. T=0은 잡음과 무관하므로 64×64는 stt_regen 레코드를 재사용했다.
- 해상도: 거친 격자 0.005×10¹² 다음 21점 세밀 격자 → 2.5×10⁸ A m⁻².
- 8×8은 64×64보다 40% 높다(원고 "42%"). 8×8 거친 격자에서 임계 위의 3점이 비단조였다(`nonmonotone_coarse_above` = 3).
- **정의 변경**: 이 값은 불안정 전류가 아니라 "2% tilt에서 3 ns 안에 스위칭하는 최소 전류"다. 30 ns 창에서는 16·32 모두 0.1575로, 해석적 거시스핀 J_c0 = 0.155(30 ns 창 해석값 0.159)와 맞는다(`stt_regen_20261201/jc0_window.csv`, T=0). 원고와 SI를 이 정의로 고쳤다.
- J50/J_3ns: 8×8 0.875(아래), 16×16 1.059(위), 32×32 1.013, 64×64 0.975 → Fig. S10b의 "붕괴하지 않음" 서술은 유지된다.

### 그림

- `paper/figure/FigS10_mesh_convergence.png`: `paper/showcase/figure/make_mtj_mesh.py`(사본 `benchmarks/paper_figs/scirep/showcase/figure/`)가 `mtj_mesh_cache_rngfix.json`(= 이 폴더의 `mtj_mesh_cache_regen.json` 사본)을 읽는다. 패널 b의 정규화 기호를 J_c0에서 J_3ns로 바꿨다.

## 5. batching 정확도 (`psw_acc/psw_crosstalk.py`, `psw_acc/compare_psw.py` → `psw_acc_compare.csv`)

16×16(5 nm 셀) 층, 300 K, 2 ns, dt 1e-13, J = 2.5/2.6/2.7×10¹¹ A m⁻², 점당 256회. 모두 ubuntu94(RTX 2060), fdd90d9.

| 실행 | 원고 P_sw | **fdd90d9 P_sw** | max\|z\| 대 singles | max\|z\| 대 mumax3 단독 |
|---|---|---|---|---|
| f64 batched (R=768) | 0.152/0.445/0.789 (RTX 3070 Ti) | **0.141/0.430/0.758** | 0.31 | 0.85 |
| f64 R=1 singles (768회) | 0.172/0.457/0.770 | **0.141/0.438/0.746** | — | 0.85 |
| f32 batched (R=768) | 0.172/0.500/0.785 | **0.152/0.410/0.746** | 0.63 | 0.81 |
| mumax3 단독 (96/점, 영향 없음) | 0.177/0.458/0.740 | 같음 | | |

- \|z\|는 pooled·unpooled 두 정의 중 큰 값이다. 원고의 옛 값은 두 정의가 섞여 있었다(f64 대 mumax3 "0.96"은 unpooled, f32 "0.97"은 pooled).
- 원고는 float32와 float64를 모두 주장하므로 둘 다 새 값으로 바꿨다: main "|z|≤0.81 in float32, |z|≤0.85 in float64", SI 본문 숫자 전부. f64 batched 호스트는 RTX 3070 Ti → RTX 2060으로 고쳤다.
- 새 값 대 옛 값: f32 J=2.6에서 z = −2.04(0.500 → 0.410)로 가장 크게 변했다.
- mumax3 타일링(0.148/0.406/0.766, |z|≤1.57)과 stray field 수치는 mumax3 결과라 바뀌지 않는다.

## 6. layered S12 (`layered/psw_stats.py`, `psw_extra.py`, `psw_cubic.py`, `det_check.py`, `analyze.py` → `layered/psw_results.json`, `layered/results_table.md`, `layered/psw_layered_vs_uniform.png`, `layered/det_log.txt`)

12×12 nm², 3 nm 수직 자유층, 300 K, 반자장, STT, 1024 replica/J(dt/2·0.75 nm×4는 512), 7 전류, P_sw(0.3 ns). ubuntu94, fdd90d9.

| 비교 (χ², 7 dof) | 원고(수정 전) | **fdd90d9** |
|---|---|---|
| layered (1,2) 대 uniform 1.5 nm×2 | 1.7 (p=0.97) | **3.4 (p=0.85)** |
| layered (1,2) 대 uniform 1 nm×3 | **67 (p=6×10⁻¹²)** | **5.4 (p=0.61)** |
| uniform 1 nm×3 대 0.5 nm×6 | 475 | 9.9 (p=0.19) |
| uniform 3 nm×1 대 1.5 nm×2 | 55 | 7.2 (p=0.41) |
| dt/2 검사 (uniform 1×3 / layered) | p 0.53 / 0.59 | p 0.96 / 0.98 |

- **probit 폭(ln J)**: 원고 "0.29(1층) → 0.72(6층)으로 증가" → 새 값 **0.242–0.255**, 1층 0.254, 6층 0.254. **층 수 의존성이 사라졌다.**
- **결론이 뒤집혔다**: 원고의 "균일 격자는 dz에 수렴하지 않으며, layered와 1 nm×3이 다르다(χ²=67)"는 **RNG 버그의 산물**이었다. 수정 후 모든 격자가 통계적으로 같다. SI S12 "Finite temperature" 문단을 전면 수정하고, 수정 전 결과가 생성기 때문이었다고 밝혔다.
- 같은 seed의 layered = uniform 결정성: 300 K, 0.3 ns 뒤 셀당 최대 차이 **2.36×10⁻¹³**(원고 3.6×10⁻¹³, 다른 빌드), P_sw 0.562 = 0.562.
- 참고(원고 미사용): uniform 1 nm×3 대 정육면체 1 nm 셀(12×12×3, 3점) χ² 8.4(3 dof, p=0.039).
- 열평형 표(`eq_results.json`, ⟨m⊥²⟩)는 이 폴더에서 다시 돌리지 않았다. 원고에 쓰이지 않는다.

## 7. F2 데모 (`f2/run_demo.py`, `f2/make_fig.py` → `f2/psw_macrospin.csv`, `f2/psw_mtj16.csv`; 원고 미사용)

- 거시스핀(`BatchedMacrospinGPU`, 5000 trial/점, 51행)과 mtj16(`BatchedLLGGPU` 16×16, 64 trial/점, 22행)의 P_sw(J), 경우별(열만 / 열+소자 산포 5% / 거시스핀 15%), Wilson 95% CI. ubuntu94, fdd90d9.
- `verify_tables.py`: 모든 행에서 P_sw = n_sw/n.
- **실행 끝의 오류**: CSV를 쓴 다음 메타데이터 JSON을 쓰는 줄에서 `NameError: name 'ROOT' is not defined`로 두 엔진 모두 중단했다(`logs/queue94b.log`). 그래서 `psw_*_meta.json`은 없다. 출처는 같은 큐의 다른 레코드와 같은 빌드(fdd90d9, ubuntu94)다.
- 수정(2026-12-04): `module=str(ROOT)` → `module=str(getattr(mm, "__file__", os.environ["CSD_PY"]))`. 다시 실행하지는 않았다.
- 원고에 쓰이지 않으므로 원고 변경은 없다.

## 8. DepondtMertensGPU 유래 수치 (`logs/dm_tests_fdd90d9_local5060ti.txt`)

ubuntu94/98 로그(`logs/rng_tests_fdd90d9_*.txt`)에는 `[rng]` 테스트만 있어, DM1·DM2를 확인하려고 로컬 Windows GPU 빌드(`build/windows-msvc-cuda`, 2026-12-02 01:32 빌드, `gpu_rng.hpp`의 `kPhiloxStepStride = 8` 수정 01:30 이후, HEAD fdd90d9)로 `[depondt],[layered]` 테스트를 돌렸다(RTX 5060 Ti, GPU 0%, 짧은 기능 실행). 19 test cases, 53 assertions 모두 통과.

| # | 원고 | fdd90d9 | 판정 |
|---|---|---|---|
| DM1 | \|⟨m_z⟩−L(3)\| ≤ 0.06 (CPU Heun + 단일 DM) | DM: ⟨m_z⟩ = 0.6647, L(3) = 0.6716, 차이 0.0069 | 문장 유지 |
| DM2 | 층별 열진폭 비 1.70–1.71 (Heun, DM, batched) | Heun 1.7043, DM 1.7110, batched 1.7133 | 1.70–1.71 유지 |

- SI 표 `tab:layered`의 "Thermal σ per layer 1.7307"은 CPU 테스트라 영향이 없다.
- `[rng]` 테스트 값(ubuntu98 로그): max|corr| 0.0102/0.0091/0.0108, max|corr(sq)| 0.0110/0.0114/0.0101, var_x/var_z 0.998–1.003. §0의 "제곱 상관 ≤0.011"은 엄밀히 0.0114이다. 원고에는 "largest ... 0.011"(두 자리 반올림)로 썼다.

## 10. NB31: 공간 분해 자유층 대 거시스핀 (`paper/showcase/figure/make_mtj_switching.py` → `mtj_switching_cache.json`)

- 2026-12-04 fdd90d9 빌드로 로컬 RTX 5060 Ti에서 다시 계산했다(캐시에 provenance 필드는 없음). 이전 캐시: `paper/showcase/old/mtj_switching_cache_pre_rngfix_20261204.json`. 공개 사본: `benchmarks/paper_figs/scirep/showcase/figure/mtj_switching_cache.json`, `make_mtj_switching.py`(SI가 이 경로를 인용).
- 16×16(5 nm) 층(교환+demag+STT+열잡음) 대 층 전체 단일 셀 거시스핀(같은 K, **demag/형상 이방성 없음**). 각자의 T=0 J_c0(2% tilt, 6 ns, 해상도 0.01e12): 0.20e12 / 0.40e12 A/m². 300 K, 2 ns, dt 1e-13, J/J_c0 0.60–1.35(0.05), 96 trial.
- P_mc: 1.15까지 0, 1.20/1.25/1.30/1.35에서 0.031/0.177/0.427/0.760. P_ma: 1.00까지 0, 1.05…1.35에서 0.125/0.479/0.792/0.896/0.969/1.0/1.0.
- probit(MLE, 2000 bootstrap): J50/J_c0 = 1.31 [1.30, 1.32](분해) 대 1.11 [1.11, 1.12](거시스핀); 폭 σ = 0.058 대 0.059 → **더 넓지 않다**(이전 원고 문장의 "broader"는 근거 없음). 분해 층 절대 J50 0.262e12는 NB32 16×16 값 0.2605와 일치. J_c0 해상도(5%/2.5%)는 CI에 포함 안 됨; 실제 J_c0가 격자값 이하이므로 분해 층의 비는 1.31 이상, 거시스핀은 1.11–1.14.
- 이전 캐시와 비교: P_mc 0.198/0.448/0.792 → 0.177/0.427/0.760 등, 정성적 결론(분해 층이 더 큰 과구동 필요) 동일.
- `verify_tables.py` §10이 확인한다.

## 검증 (`verify_tables.py` → `verify_tables.csv`)

- §1–10(§4b 포함)과 원고에 새로 쓴 수치 207개를 원 기록(JSON, run별 CSV)에서 다시 계산해 문자열로 대조했다. 요약 CSV를 그대로 읽지 않고, WER pooled 비·z·분산·χ²는 run별 `calib.csv`/`calibdt.csv`에서, probit J50은 sweep JSON에서 다시 적합했다.
- 결과: **207/207 일치**(2026-12-04, §4b 16×16 독립 seed 반복·§10 NB31 추가 후; 추가 중 `idx`가 `_s2` 레코드로 덮여 생긴 χ² 불일치를 `idx`·`chi_dt`를 첫 실행만 쓰도록 고쳐 해소, NB31 폭 0.0585는 0.058로 표기). 처음 실행에서 나온 불일치와 처리:
  - §1 dt 부분집합 마지막 값: README의 "0.812"는 0.8115를 올림한 값이다(3자리 반올림은 0.811). 표를 0.8115로 고쳤다.
  - 나머지는 검증 스크립트 쪽 문제(1.5 J_c0 dt=5e-14가 `calibdt.csv`에 있음)이거나 새로 계산한 값의 첫 입력이었다.
- 실행: `D:/anaconda3/python.exe verify_tables.py` (저장소 `.venv`의 numpy는 깨져 있다).

## 9. 원고 문장 교체안 (2026-12-04 적용함)

### 확정된 부분

- **main l.446 Fig. 6 캡션과 l.460**: "$\chi^2=21$ for 26 points" → "$\chi^2=22$ for 26 points". "$J/J_{c0}=1.037$ simulated versus 1.038 exact"는 유지한다.
- **main l.481**: "($|z|\leq2.14$)" → "($|z|\leq2.51$)"
- **main l.483–486**: 다음 문장을 삭제한다.
  > "This requires a small enough time step: at $1.5\,J_{c0}$ the 2.1\% holds with $\Delta t=5\times10^{-14}$\,s, whereas $10^{-13}$\,s (used at 2 and $3\,J_{c0}$) gives deviations up to 4.9\% (Methods)."

  대신 이렇게 쓴다.
  > "The $1.5\,J_{c0}$ runs use $\Delta t=5\times10^{-14}$\,s; with $10^{-13}$\,s they agree with Fokker--Planck as well (ratio 0.992--1.018)."
- **main l.486–487**: "$2.0\times10^{6}$--$4.2\times10^{6}$" → "$2.5\times10^{6}$--$4.2\times10^{6}$"
- **Methods l.818**: "(run-to-run spread 0.45--1.34 times the reported standard error)" → "0.66--1.58"
- **Methods l.825–828**: 다음 부분을 바꾼다.
  > "Pooled, it also agrees with Fokker--Planck at $2\,J_{c0}$ (ratio 0.969--1.150) but scatters more in the tail, and at $3\,J_{c0}$ up to 81\% of its slots stay empty"

  → 다음으로 바꾼다.
  > "Pooled over eight runs at $2\,J_{c0}$ it agrees with Fokker--Planck down to $\sim10^{-6}$ but falls below it in the far tail (ratio 0.77--1.00, $|z|\leq3.6$), consistent with the skewed group estimates of this estimator, and at $3\,J_{c0}$ up to 85\% of its slots stay empty"
- **Methods l.831–838**: 다음 부분을 바꾼다.
  > "With $\Delta t=10^{-13}$\,s the $1.5\,J_{c0}$ estimates exceed this reference by 3.5--4.9\% below $10^{-7}$ … so it is time-step error of the dynamics and long pulses need the smaller step; adaptive time stepping … is an alternative we have not implemented for the batched engine."

  → 다음으로 바꾼다.
  > "At $1.5\,J_{c0}$ the estimates agree with this reference with both $\Delta t=10^{-13}$\,s (ratio 0.992--1.018) and $5\times10^{-14}$\,s (0.988--1.014). An earlier version of the batched engines (v1.1.1 before the erratum in the release notes) overlapped consecutive Philox noise draws, which correlated the $x$ and $z$ thermal-field components four steps apart; with it the $\Delta t=10^{-13}$\,s estimates at $1.5\,J_{c0}$ exceeded the reference by $2.5\pm1.1$\% at pulses $\geq3$\,ns (24 runs), which disappeared after the fix (24 runs: $-0.7\pm1.1$\%). All finite-temperature batched results in this paper were recomputed with the corrected generator."

  같은 내용을 Methods "Replica batching"의 Philox 문장 뒤에도 짧게 넣는 것을 권한다.
- **SI S11 Statistics**: "0.45--1.34" → "0.66--1.58", "$\chi^2$ … 0.3--15.3" → "1.5--17.2"
- **SI S11 Reference**: "At $i=2$ and 3 the pooled tail estimates lie up to 1.6\% below this reference, within … ($|z|\leq0.90$)" → "up to 2.1\% below … ($|z|\leq0.77$)"
- **SI Table `tab:werval`**:
  - (a) 0.955--1.033 / 2.14 → 0.990--1.042 / 2.51; 0.938--1.055 / 2.08 → 0.946--1.053 / 1.79; 0.780--0.940 / 17.8 → 0.818--0.935 / 21.1
  - 캡션의 "$|z|\leq0.96$" → "1.73"
  - (b) 행을 차례로 바꾼다:
    - 0.993--1.021 / 1.42 / 0.78--1.34 → 0.988--1.014 / 0.74 / 0.88--1.43
    - 1.005--1.049 / 3.36 / 0.64--1.11 → 0.992--1.018 / 1.46 / 0.67--1.31
    - 0.984--1.004 / 0.90 / 0.60--1.17 → 0.991--1.009 / 1.04 / 0.66--1.39
    - 0.985--1.004 / 0.64 / 0.45--1.02 → 0.979--1.009 / 0.77 / 0.85--1.58
    - fixed 0.969--1.150 / 1.91 / 0.53--1.27 → 0.766--1.000 / 3.58 / 0.71--1.64
- **SI S11 fixed-threshold 문단**: "6--22\% … $z$ down to $-17.8$" → "6--18\% … $-21.1$"
- **SI S11 "Time step" 문단**: 전체를 다음으로 바꾼다.
  > "With the corrected noise generator the pooled WE estimate at $i=1.5$ agrees with Fokker--Planck at both $\Delta t=10^{-13}$\,s (0.992--1.018, $|z|\leq1.46$) and $5\times10^{-14}$\,s (0.988--1.014); at $i=2$ single runs at the two steps agree within $1.5\sigma$. The 2.8--4.9\% excess reported in the first version came from the overlapping noise draws (erratum), not from the time step."
- **SI Table `tab:wereff`**: §2의 새 값으로 바꾼다. 점유율 "1.000 / 0.910 / 0.189" → "1.000 / 0.918 / 0.150". 본문 "0.189" → "0.150".
- **SI S11 Efficiency**: "5.8\%" → "5.5\%", "$4.7\times10^{8}$" → "$4.2\times10^{8}$"
- **SI Fig. S11 캡션 (c)**: 내용은 유지한다. 두 Δt 값이 모두 1 근처에 있다는 점만 달라진다.
- **Data availability**: Fig. 6과 S11의 데이터 경로를 `benchmarks/rng_fix_recompute_20261202/`(out/, wer/results/)로 바꾼다.
