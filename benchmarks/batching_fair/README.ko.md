# 레플리카 배칭 공정 비교 (best-vs-best) — 2026-12-01

목적: 원고(`paper/tex/main.tex` 초록 63행, 본문 440–470행)는 레플리카 배칭이 "단일 레플리카(R=1) 실행 시간 × R",
즉 **순차 실행 기준**으로 43–155×(RTX 5060 Ti) / 30–74×(RTX 3070 Ti) 빠르다고 쓴다. 심사자가 제기할 수 있는
더 강한 대안과 같은 GPU에서 비교했다.

(A) 단일 레플리카 K개 프로세스 **동시 실행**(MPS 없이 / CUDA MPS 사용),
(B) mumax3 한 격자에 자석 R개를 간격 g로 **타일링**(g = 자석 크기의 1×, 3×),
(C) mumax3 단일 자석 K개 프로세스 동시 실행,
(D) mumax+ 다중 자석 → **설치되어 있지 않아 측정 불가**(ubuntu94/98 모두 미설치. ubuntu98에는 스크립트만 있음).

프로세스 내부의 다중 CUDA 스트림/스레드는 측정하지 못했다. `BatchedLLGGPU.run()`이 기본 스트림을 쓰고
GIL을 놓지 않아서, 라이브러리를 고치지 않고는 프로세스 하나 안에서 동시 실행을 만들 수 없다.

## 반증 조건과 판정

> 반증 조건: 원고의 격자 범위(macrospin, 8×8, 16×16)에서 배칭이 최선의 동시 실행 대안보다 2배 미만으로 빠르면,
> 배칭을 속도 기능이 아니라 편의·정확성 기능(크로스토크 없음, 레플리카별 파라미터, 단일 프로세스)으로 다시 서술한다.

**판정: 다중 셀(8×8, 16×16)에서는 조건이 성립한다. 원고의 속도 주장은 다시 써야 한다.**

- **독립 프로세스 동시 실행**(Claude-SD R=1을 K개, MPS 포함, 최선 K)과 비교하면 원고 범위 전체에서 2배를 넘는다.
  - RTX 2060: macrospin 59×, 8×8 35×, 16×16 8.8×
  - RTX 3070 Ti: 27×, 20×, 5.6×
  - 순차 기준 배율(2060에서 280×/61×/24×)보다 3–5배 작다. MPS 동시 실행이 순차 기준선을 그만큼 따라잡기 때문이다.
- **mumax3 타일링**(gap = 1×)과 비교하면 다중 셀은 2배 미만이다.
  - RTX 2060: 8×8 1.79×, 16×16 1.62×
  - RTX 3070 Ti: 1.52×, 1.46×
  - macrospin(1셀 타일링)만 7.1× / 7.3×로 2배 이상이다.
  - 이 문제(80 nm PMA 자유층)에서는 gap = 1×의 크로스토크가 P_sw로 검출되지 않는다(아래 §4). 그래서 타일링을 정당한 대안으로 인정해야 한다.
- 원고 범위 밖도 정리한다.
  - 32×32: 독립 프로세스 대비 2.2×(2060) / 1.7×(3070 Ti), 타일링 대비 1.3–1.5×.
  - 64×64: 약 1.05×. 이점이 사라진다.
  - 128×128(2060): **0.57×**. float32 mumax3 단일 실행이 배칭보다 빠르다.

## 1. 방법

- **물리 문제**: NB31 MTJ 자유층.
  - 셀 5×5×1.5 nm. n×n 셀 = (5n nm)² 자석.
  - Ms = 1.0 MA/m, A = 15 pJ/m, Ku = 1.0 MJ/m³(+z), α = 0.02.
  - Slonczewski STT: P = 0.5, Λ = 1, p = +z, d = 1.5 nm.
  - T = 300 K, dt = 1e-13 s, demag ON(open BC), H = 0.
  - 정의는 `fair_common.py`.
  - macrospin은 같은 층의 단일 셀 근사(`BatchedMacrospinGPU`)다.
- **적분기**: 양쪽 모두 2차·고정 dt로 맞췄다. 스텝당 유효장 평가 2회, 잡음 1회 생성이다.
  - Claude-SD: Depondt–Mertens.
  - mumax3: Heun(`SetSolver(2)`, `FixDt`).
- **정밀도**:
  - mumax3는 float32만 지원한다.
  - Claude-SD는 f64와 f32 빌드를 모두 쟀다.
  - **배치 demag(`BatchedDemagGPU`)는 f32 빌드에서도 cuFFT와 커널이 double이다.** 그래서 f32 빌드가 배칭을 빠르게 하지 않는다(표 T4). GeForce의 FP64 비율이 1/32(2060), 1/64(3070 Ti)라서 이 점은 mumax3에 유리하다.
- **처리량 단위**: replica·steps/s(자석 하나를 한 스텝 진행 = 1).
- **타이밍**:
  - 워밍업(200–300 스텝, cuFFT 플랜·커널 캐시)은 제외했다.
  - Claude-SD는 `run(n)` 뒤에 D2H 동기화를 둔 구간을 쟀다. 5회 반복, 중앙값과 IQR(표의 ±는 IQR/2).
  - mumax3는 스크립트 안에서 청크마다 `Now().UnixNano()`로 시각을 찍었다. 프로세스 시작·커널 로드는 제외했다(mumax3에 유리).
  - **동시 실행**은 K개 프로세스가 모두 측정 구간에 있는 공통 창에서 집계 처리량을 계산했다.
    - 청크 타임스탬프 기준이다(`bench_csd.window_throughput`).
    - Claude-SD는 배리어로 출발을 맞췄다.
    - 3회 반복했다.
  - **순차 기준**은 원고 정의 그대로 R × t(R=1)이다. 실제로 새 객체를 만들며 16회 순차 실행한 값(6.85e3 rep·step/s, 16×16, 2060)은 외삽값(7.16e3)과 약 4 % 차이로 맞는다.
- **MPS**: 사용자 권한(`nvidia-cuda-mps-control -d`, 개별 pipe 디렉터리)으로 sudo 없이 동작했다. 해당 환경변수를 가진 클라이언트에만 적용되고, 측정 후 항상 종료했다.
- **R 범위**: 16–1024(2060은 1, 16, 64, 256, 1024). K 범위:
  - 2060: 최대 32
  - 3070 Ti: 최대 32. RAM 15 GB 때문에 이 이상은 시도하지 않았다.
- **mumax3 타일링**: 격자는 최대 4096²까지만 시도했다(8192²는 건너뜀).
- **mumax+**: 미설치. **mumax3 단일 1×1×1 격자**는 mumax3가 패닉하므로 macrospin의 mumax3 단일 값은 없다.

## 2. 머신·환경과 유휴 상태

ubuntu98은 처음에 다른 에이전트(AMR P0)가 GPU를 100% 쓰고 있었다. 그래서 조정자 지시에 따라 **전체 측정은 ubuntu94**에서
했고, ubuntu98이 유휴가 된 뒤 **핵심 격자(macro–64×64)를 ubuntu98에서 반복**했다.

| 호스트 | GPU | 드라이버 / CUDA 런타임 | Claude-SD | mumax3 |
|---|---|---|---|---|
| ubuntu94 | RTX 2060 6 GB (sm_75) | 595.99.02 / nvcc 13.3 | HEAD 7e56a24 (v1.1.0, STT 수정 포함), `git archive`로 새로 빌드, sm_75, f64+f32 | 3.11.1 (CUDA 12.9, ubuntu98에서 복사) |
| ubuntu98 | RTX 3070 Ti 8 GB (sm_86) | 580.178.04 / nvcc 12.6 | 같은 HEAD, sm_86, f64+f32 | 3.11.1 |

기존 ubuntu98 소스 트리는 HEAD와 20개 파일이 달라 쓰지 않았다. `~/work/bfair/csd`에 HEAD를 새로 풀어 빌드했다
(`build_ubuntu9x*.sh`). GitHub에는 push하지 않았다.

bench_guard 잠금을 잡을 때의 유휴 보고는 `results/<host>/lock_idle_report*.json`에 있다. 모든 세션이 CPU 0.4–0.6 %, GPU 0 %, busy 프로세스 0이었다.

- ubuntu94: 04:30–07:00 전체 측정, 07:07과 07:08에 macrospin 타일링 추가.
- ubuntu98: 07:11 핵심 격자, 07:51 MPS 포화 확인.

측정 중 클럭은 2060이 1845–1860 MHz(70–78 °C), 3070 Ti가 1920 MHz였다. 각 JSON의 `gpu_before/after`에 기록돼 있다.
잠금은 매번 `release`했다(`bench_guard status`: no active locks).

## 3. 결과

### 3.1 핵심 표 — f64 배칭 대 최선 대안

**RTX 2060 (ubuntu94)** — `results/ubuntu94/tables.md` T0

| 격자 | 배칭 f64 (최적 R) | 최선 독립 프로세스 대안 | 배율 | 최선 대안 (타일링 포함) | 배율 |
|---|---|---|---|---|---|
| macrospin | 2.76e7 (R=1024) | CSD K=8 + MPS 4.69e5 | **58.8×** | mumax3 1셀 타일 gap 1× 3.90e6 | **7.1×** |
| 8×8 (40 nm) | 7.69e5 (1024) | CSD K=2 + MPS 2.22e4 | **34.7×** | mumax3 타일 gap 1× 4.29e5 | **1.79×** |
| 16×16 (80 nm) | 1.74e5 (1024) | CSD K=8 + MPS 1.97e4 | **8.8×** | mumax3 타일 gap 1× 1.07e5 | **1.62×** |
| 32×32 (160 nm) | 4.02e4 (1024) | CSD f32 K=16 + MPS 1.84e4 | 2.19× | mumax3 타일 gap 1× 2.69e4 | 1.49× |
| 64×64 (320 nm) | 8.04e3 (256) | CSD K=32 + MPS 7.62e3 | 1.06× | 같음 | 1.06× |
| 128×128 (640 nm) | 1.92e3 (1024) | mumax3 단일 3.37e3 | **0.57×** | 같음 | **0.57×** |

**RTX 3070 Ti (ubuntu98, 원고의 30–74× 플랫폼)** — `results/ubuntu98/tables.md` T0

| 격자 | 배칭 f64 | 최선 독립 프로세스 대안 | 배율 | 최선 대안 (타일링 포함) | 배율 |
|---|---|---|---|---|---|
| macrospin | 2.73e7 | CSD K=32 + MPS 1.01e6 (K에 대해 아직 증가 중) | **27×** (상한) | mumax3 1셀 타일 3.75e6 | **7.3×** |
| 8×8 | 1.23e6 | CSD K=16 + MPS 6.29e4 | **19.6×** | mumax3 타일 gap 1× 8.11e5 | **1.52×** |
| 16×16 | 2.96e5 | CSD K=16 + MPS 5.31e4 | **5.6×** | mumax3 타일 gap 1× 2.02e5 | **1.46×** |
| 32×32 | 6.58e4 | CSD K=24 + MPS 3.93e4 | 1.68× | mumax3 타일 gap 1× 5.07e4 | 1.30× |
| 64×64 | 1.33e4 | CSD K=32 + MPS 1.28e4 | 1.04× | 같음 | 1.04× |

순차 기준(원고 정의) 배율은 다음과 같다. 원고 수치는 다른(불안정한, §6) 형상이라 그대로 비교할 수는 없다.

- RTX 2060: 280× / 61× / 24× / 6.7× / 1.9× / 1.2×
- RTX 3070 Ti: 293× / 104× / 42× / 11× / 2.8×

### 3.2 동시 실행 관찰

- **MPS 없이 K개 프로세스를 돌리면 이득이 없다.**
  - Claude-SD는 단일 프로세스의 0.85–0.90배, mumax3는 약 0.5배다(시분할).
  - 따라서 "그냥 여러 개 동시에 돌리기"는 MPS가 있어야만 의미가 있다.
- **MPS를 켜면 Claude-SD R=1 집계 처리량이 늘어난다.**
  - RTX 2060: 1.8–4.9배(macro K=8 4.9×, 16×16 K=8 2.8×, 8×8 K=2 1.8×)
  - RTX 3070 Ti: 2.7–11배(16×16 K=16 7.6×, macro K=32 10.8×, 64×64 2.7×)
  - 다중 셀은 K≈16–24에서 포화하고, 그 위에서는 감소한다(`T3`).
- mumax3 + MPS는 2060에서 K=2(1.7–1.8×), 3070 Ti에서 K=8–16(약 3×)이 최대다.

### 3.3 mumax3 타일링 처리량

- R이 클수록 좋아지다가 격자 약 512²–1024²에서 포화한다.
- gap = 3×는 격자 셀 수가 gap = 1×의 4배(자석 점유율 1/16 대 1/4)라서 4배 느리다.
- 상세는 `tables.md` T5에 있다.

## 4. 크로스토크와 정확성 (P_sw, 기능 실행, ubuntu98)

조건: 16×16(80 nm) 자유층, P_sw = P[⟨m_z⟩(2 ns) < −0.5], J = 2.5/2.6/2.7 ×10¹¹ A/m². 결과 파일은 `results/psw_*.json`이다.

| 방법 | J=2.5 | J=2.6 | J=2.7 |
|---|---|---|---|
| Claude-SD 배칭(R=768 한 번) | 0.152±0.022 | 0.445±0.031 | 0.789±0.025 |
| Claude-SD R=1 단일 768회(8 프로세스) | 0.172±0.024 | 0.457±0.031 | 0.770±0.026 |
| mumax3 고립 단일(J당 96회) | 0.177±0.039 | 0.458±0.051 | 0.740±0.045 |
| mumax3 타일 gap 7×(R=64) | 0.141±0.043 | 0.516±0.062 | 0.781±0.052 |
| mumax3 타일 gap 3×(R=256) | 0.137±0.021 | 0.434±0.031 | 0.758±0.027 |
| mumax3 타일 gap 1×(R=256) | 0.148±0.022 | 0.406±0.031 | 0.766±0.026 |

- **정확성**: 배칭과 동시 단일 실행이 이항 오차 안에서 일치한다(z = −0.60, −0.27, +0.53).
  - 독립 코드인 mumax3 고립 실행과도 일치한다(|z| ≤ 0.96).
  - 맞춘 파라미터는 없다. mumax3는 J 부호만 반대 규약(JSIGN = −1)이다.
- **크로스토크**: 타일 gap 1×, 3×는 고립 기준과 모든 J에서 |z| ≤ 1.6이다. N = 256에서 검출되지 않았다.
  - gap 1×의 J=2.6 값이 가장 크게 벗어난다(−0.05, z = −1.57). 다만 방향은 이웃 stray field가 스위칭을 돕는다는 예상(P_sw 증가)과 반대다.
  - 쌍극자 합(`stray_field.py`, 모든 이웃 +z)으로 계산한 stray field는 다음과 같다.
    - 16×16, gap 1×: H_z = −1.75 kA/m(−2.2 mT, H_K,eff의 0.30 %)
    - gap 3×: −0.20 kA/m(0.03 %)
  - 이 PMA 자유층에서는 gap 1× 타일링의 크로스토크가 무시할 만하다. 그래서 타일링을 "부정확한 대안"으로 배제할 수 없다.
- **일반화 한계**: in-plane 자석, 더 얇은 간격, 더 높은 정밀도(N ≫ 256), 더 강한 정자기 결합 계(SAF, 큰 Ms·두께)에서는 크로스토크가 커질 수 있다. 이번에는 검증하지 않았다.

## 5. 배칭의 실제 장점 (속도 외)

- **크로스토크가 구조적으로 0이다.** 간격 선택이나 검증이 필요 없고, 빈 셀 계산 낭비도 없다(gap 3× 타일링은 계산의 94 %가 진공).
- **레플리카별 J·T·잡음 스트림**: per-replica 벡터 하나로 처리한다.
  - mumax3 타일링도 region(최대 255개)으로 레플리카별 J·T를 줄 수는 있다. 하지만 R > 255이면 불가능하고, 레플리카마다 region을 만들어야 한다.
- **단일 프로세스·단일 컨텍스트**: MPS 데몬이 필요 없고, 프로세스당 VRAM 170 MB와 호스트 RAM 오버헤드도 없다.
- retire/refill로 가변 길이 시행을 처리하는데, 타일링이나 다중 프로세스로는 같은 효과를 내기 어렵다.
- R=1과 배칭이 Philox (seed, replica, step) 스트림으로 재현 가능하다.

## 6. 부수 발견 (원고·라이브러리 관련, 수정하지 않음)

1. **원고 Supplementary Table S10의 기존 마이크로벤치(`benchmarks/batching/bench_batching.py`) 파라미터는 수치적으로 불안정하다.**
   - 조건: 셀 2×2×1 nm, A = 15 pJ/m, dt = 1e-13 s.
   - 16×16+demag는 T = 0에서도 400 스텝 안에 |⟨m⟩| → 0이 되고, dt = 2e-14 s에서는 안정하다.
   - 8×8(demag 없음)도 300 K에서 |⟨m⟩| ≈ 0.007(무작위)이다.
   - 고정 스텝이라 연산량은 같으므로 시간 값 자체는 대체로 대표성이 있을 것이다. 하지만 비물리적 상태를 적분한 결과이므로 이 벤치마크(NB31 형상)로 교체하기를 권한다.
2. **`BatchedDemagGPU`는 정밀도 옵션과 무관하게 FP64로 FFT를 수행한다.**
   - GeForce GPU에서는 이것이 배칭 다중 셀의 병목일 가능성이 크다(f32 빌드 처리량 = f64 빌드 처리량).
   - f32 배치 demag를 구현하면 타일링 대비 배율이 바뀔 수 있다. 라이브러리 수정 금지 범위라 측정하지 않았다(추정이며 미검증).
3. ubuntu98의 기존 `~/repos/Claude-SpinDynamics` 트리는 HEAD와 다르다(git 저장소 아님).

## 7. 원고 대체 문구 제안 (영문, 원고는 수정하지 않음)

**초록(63행 부근)**, 기존: "Replica batching advances finite-temperature ensembles in one kernel launch per step, at 43--155 times the throughput of single-replica runs."

> Replica batching advances finite-temperature ensembles in one kernel launch per step, with exactly decoupled
> replicas that carry their own currents, temperatures and noise streams; for free layers of up to 256 cells it is
> 6--59 times faster than single-replica runs sharing the GPU through CUDA MPS, but only 1.5--1.8 times faster than
> tiling the replicas into one mumax3 grid.

**본문(마이크로벤치 단락, 452–466행 부근) 대체안:**

> We benchmarked batching against the strongest alternatives available on the same GPU (Supplementary Table S10,
> \path{benchmarks/batching_fair/}): $K$ concurrent single-replica processes, with and without CUDA MPS, and $R$ copies of
> the free layer tiled with a one-size gap in a single \mx{} grid. The problem was the MTJ free layer of
> Fig.~\ref{fig:batchstt} ($5\times5\times1.5$\,nm cells, demagnetization, STT, 300\,K), with second-order fixed-step
> integrators in both codes and start-up excluded. On an RTX 2060 (RTX 3070 Ti), batching delivers 59 (27), 35 (20) and
> 8.8 (5.6) times the throughput of the best concurrent single-replica configuration for a macrospin and for
> $8\times8$ and $16\times16$ cells; without MPS, concurrent processes give no gain over sequential runs. Against tiling
> in \mx{}, the margin is 7 times for the macrospin but only 1.5--1.8 times for $8\times8$ and $16\times16$ cells.
> The advantage vanishes at about $64\times64$ cells, and at $128\times128$ cells a single float32 \mx{} run is faster,
> probably because the batched demagnetization is computed in double precision on GPUs with low FP64 throughput. For this layer, tiling with a one-size gap changes
> $P_\mathrm{sw}$ by less than the binomial error ($N=256$; neighbour stray field 0.3\% of $H_{K,\mathrm{eff}}$), so the
> main benefits of batching for multi-cell grids are structural: replicas are exactly decoupled without vacuum padding,
> carry individual currents, temperatures and noise streams, and run in one process with variable-length trials
> (retire/refill). Batched and concurrent single-replica runs give the same $P_\mathrm{sw}$ within binomial error.

"43--155$\times$ … rising to 66--616$\times$ at R=1024"와 "30--74$\times$" 문장은 위 단락으로 대체하기를 권한다. 순차 기준
배율을 남기려면 "relative to running the trials one after another"로 기준을 명시한다. 이 경우 MPS 동시 실행 기준이 3–5배 더 작다는
점을 함께 적어야 한다.

## 8. 파일

| 파일 | 내용 |
|---|---|
| `fair_common.py` | 물리 파라미터, Claude-SD 객체 생성, mumax3 스크립트(단일·타일) 생성, OVF 판독 |
| `bench_csd.py` | Claude-SD 배칭 R 스캔 + 순차 확인 / K 프로세스 동시 실행(배리어, 공통 창 처리량) |
| `bench_mx3.py` | mumax3 단일 / K 동시 / 타일링 처리량(스크립트 내부 시각) |
| `psw_crosstalk.py` | P_sw 정확성·크로스토크 기능 실행 |
| `stray_field.py` | 이웃 stray field 쌍극자 합 |
| `run_timing.sh`, `run_timing_key.sh` | 잠금 하에서 실행한 측정 순서(MPS 켜기/끄기 포함) |
| `build_ubuntu94.sh`, `build_ubuntu98_f64.sh`, `build_ubuntu98_f32.sh` | 호스트별 빌드 |
| `make_report.py` | JSON → `results/<host>/tables.md`, `summary.json`, `batching_fair_<host>.png` (`HOST_TAG=ubuntu94|ubuntu98`) |
| `results/psw_*.json`, `results/stray_field.json`, `results/functional.log` | 기능 실행 결과(ubuntu98, 잠금 불필요) |
| `results/ubuntu94/*`, `results/ubuntu98/*` | 원시 타이밍 JSON, 로그, 환경(`env_timing*.txt`), 잠금 유휴 보고 |
| `batching_fair_ubuntu94.png`, `batching_fair_ubuntu98.png` | (a) 방법별 최선 처리량, (b) 배칭 배율, (c) P_sw 비교 |

재생성: `HOST_TAG=ubuntu94 python make_report.py`, `HOST_TAG=ubuntu98 python make_report.py`.
