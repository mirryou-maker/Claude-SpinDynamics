# STT 결과 재생성 (2026-12-01~02): 출처 기록 포함

독립 검토(`paper/review/independent_review_20261201.md`)의 C2·M3 지적에 따라, 원고의 스핀토크(STT) 의존 수치를 병합된 현재 코드로 다시 계산했다. 모든 레코드에 출처를 남겼다. 원고는 고치지 않았고, 커밋도 하지 않았다.

## 0. 출처(provenance)

- **소스**: `git archive` HEAD `36b9c95804ef958c1e0a0f20efabcde1fdd3e7e9` (branch `fix/stt-gilbert-ll`, v1.1.1).
  - 두 호스트에서 `git get-tar-commit-id`로 압축본의 커밋을 확인했고, 압축을 푼 트리의 `SOURCE_COMMIT`에도 기록했다.
- **빌드**: 각 호스트에서 새로 빌드했다(`_micromag` 타깃만).
  - ubuntu98: RTX 3070 Ti (sm_86), driver 580.178.04, conda `csdb`의 nvcc 12.6. 빌드는 f64·f32.
  - ubuntu94: RTX 2060 (sm_75), driver 595.99.02, nvcc 13.3. 빌드는 cuFFT f64·f32와 VkFFT f64·f32.
  - VkFFT를 리눅스에서 빌드하려면 include 경로 2개가 더 필요했다(`logs/ubuntu94_build.log`).
- **레코드 필드**: 모든 JSON 레코드에 `provenance`가 있다(`prov.py`). 담긴 항목은 다음과 같다.
  - `source_commit`, `micromag_version`(= 1.1.1), `micromag_version_in_source`, `micromag_file`, `build_cache`(FLOAT32/VKFFT/ARCH)
  - `host`, `gpu`(이름·드라이버·메모리), `nvcc`, `cuda_driver_version`, `date_utc`
  - 실행 시점 GPU 사용률과 다른 프로세스. 두 GPU 모두 다른 세션의 AMR 작업과 함께 썼다. 기능 실행이라 bench lock은 잡지 않았고, 시작 시 `bench_guard status`는 잠금 없음이었다.
  - 파라미터, seed, dt, N.
- **버전 검사**: `prov.py`는 `mm.__version__`이 소스의 `__version__`과 다르면 실행을 중단한다(stale 빌드 방지).

### 버전 문자열 "0.1.0"의 원인

- `python/micromag/__init__.py`의 `__version__`은 7651f29 이전 모든 커밋에서 `"0.1.0"`이었다. 7651f29에서 1.1.0, 3361fb6에서 1.1.1로 바뀌었다.
- CMake는 패키지 디렉터리를 `_micromag`의 **POST_BUILD** 단계에서만 복사한다(`CMakeLists.txt` l.465). 그래서 `.pyd`가 다시 링크되지 않으면 빌드 디렉터리의 `__init__.py`는 옛 버전으로 남는다.
- 로컬의 `build/linux-gcc`와 `build/relarch`는 지금도 0.1.0이다.
- `stt_fp_compare.json`(11-28 00:37)의 0.1.0은 이 낡은 복사본 때문이다. 같은 seed로 다시 돌린 결과가 **비트 단위로 같으므로** 물리는 수정 후 코드였다(§1).
- 권고: 복사를 항상 실행되는 custom target(또는 configure 단계)으로 옮긴다. 코드는 고치지 않았다.

## 1. Fig. 6a: P_sw와 Fokker–Planck 비교 (`run_fp.py`, `out/stt_fp_compare.json`)

파라미터·seed·dt·N(2000/점, 26점)은 원본과 같다. 실행 환경: ubuntu94, RTX 2060, 2026-12-01 03:48 UTC.

| 항목 | 원고 / 기존 레코드 | 재생성 |
|---|---|---|
| χ² (26점) | 21.0 (21.018365550) | 21.0 (21.018365550) |
| i(P=0.5) sim / FP | 1.037 / 1.038 | 1.0370 / 1.0383 |
| T=0 임계 (2% tilt, 100 ns) | 1.002 J_c0 | 1.002 J_c0 |
| J_c0 (해석) | 1.215×10¹² | 1.21541×10¹² |
| dt=2e-14 부분집합 P_sim | 0.063/0.192/0.357/0.585/0.846 | 동일 |
| micromag_version | **0.1.0 (오기)** | 1.1.1 |

- P_sim 26점은 Windows 기존 결과와 **max |ΔP| = 0**이다. Philox 결정성 덕분에 다른 OS·GPU에서도 비트 단위로 재현됐다.
- **원고 문장 변경 불필요**(수치 동일). 레코드만 교체하면 된다.
- 그림: `figures/Fig6_batched_stt_wer.png`. 패널 a만 새 레코드를 썼고, b·c는 기존 `wer_splitting` 데이터다.
- 단, §5의 RNG 문제는 이 결과에도 해당될 수 있다.

## 2. SP#5와 Walker breakdown

모두 7651f29 커밋 시각 **이전**(11-27 10:21, 11:16)에 만든 레코드여서 다시 계산했다.

### SP#5 (`run_sp5.py`, `out/sp5/`)

| | 원고 | 재생성 (ubuntu94) |
|---|---|---|
| f64 8 ns 코어 위치 | (−1.13, −14.51) nm | (−1.1295, −14.5059) |
| f32 8 ns 코어 위치 | (−1.13, −14.51) nm | (−1.1297, −14.5062) |

- 궤적 401점 전체가 기존 `benchmarks/sp5/core_*.txt`와 최대 1×10⁻⁴ nm 안에서 같다.
- 그림: `figures/sp5_core.png`.

### Walker breakdown (`run_walker.py`, `out/walker/cs_velocities_multifft.json`)

- 4개 빌드(cuFFT/VkFFT × f64/f32) × 24점을 돌렸다.
- 기존 값과의 최대 상대차: f64 3.7×10⁻⁷, f32 5×10⁻⁵.
- J_W = 3.00×10¹² A m⁻²로 같다.
- 그림: `figures/walker_cs_vs_mx3.png`.

→ 두 기록 모두 수정 후 물리로 계산됐던 것이 맞다. 원고 수치 변경은 없다. 레코드는 이 디렉터리의 출처 포함본으로 교체할 것을 권한다.

## 3. NB32 메시 연구 재계산 (`run_mesh.py`, `analyze_mesh.py`)

### 설정

- **dt 규칙**: `dt = 5e-14 s · (dx/2.5 nm)²`, 상한 2e-13 s.
  - 10 nm → 2e-13 (상한; dx²라면 8e-13)
  - 5 nm → 2e-13, 2.5 nm → 5e-14, 1.25 nm → 1.25e-14
  - 따라서 5→2.5→1.25 nm 구간은 정확히 dx²에 비례한다.
- **표본**: 모든 메시에서 R = **256** trial/점. seed는 점마다 독립이다(`1000·n + 10·j + dt_code`).
- **J 격자**: 공통 절대 격자 0.200…0.340×10¹² 위에서 돌렸다(0.010 간격).
  - 8, 16: 15점 전체
  - 32: 0.20–0.29
  - 64: 0.22–0.26 (5점; 아래 사정으로 0.21과 0.27은 실행하지 않음)
- **추정량**: probit MLE에 parametric bootstrap 95% CI(2000회)와 profile CI를 붙였다. 원고와 같은 선형보간 추정치와 bootstrap CI도 함께 계산했다.

### J(P_sw=0.5) [10¹² A m⁻²], 300 K, 2 ns

| 메시 (셀) | 원고 SI (선형, N) | NB32d (참고) | **새 probit [95% CI]** | 새 선형 [95% CI] |
|---|---|---|---|---|
| 8×8 (10 nm) | 0.299 [0.297, 0.301] (96) | 0.298 | **0.2986 [0.2977, 0.2994]** | 0.2980 [0.2970, 0.2993] |
| 16×16 (5 nm) | 0.259 [0.256, 0.262] (96) | 0.260 | **0.2617 [0.2607, 0.2626]** | 0.2620 [0.2603, 0.2634] |
| 32×32 (2.5 nm) | 0.242 [0.240, 0.245] (64) | 0.238 | **0.2427 [0.2417, 0.2438]** | 0.2426 [0.2405, 0.2441] |
| 64×64 (1.25 nm) | 0.237 [0.233, 0.240] (24) | 0.239 | **0.2408 [0.2394, 0.2424]**¹ | 0.2392 [0.2374, 0.2419] |

¹ J 0.22–0.26의 5점(P 0.15–0.81)으로 적합했으므로 꼬리는 외삽이다.

- 기존 캐시를 같은 probit으로 다시 분석하면 0.2588 / 0.2413 / 0.2404이다(`mesh_summary.csv`). 선형보간 CI는 SI 값을 그대로 재현한다.
- **5→2.5 nm**: −7.3% (probit), CI가 겹치지 않는다(원고 6.7%).
- **2.5→1.25 nm**: −0.8% (probit) 또는 −1.4% (선형), CI가 겹친다(원고 2.2%).

### dt 수렴 검사

| 메시 | dt 규칙 | dt/2 | dt/4 |
|---|---|---|---|
| 8 (전 구간) | 0.2986 | 0.2980 | 0.2978 |
| 16 (전 구간) | 0.2617 | 0.2618 | 0.2617 |
| 32 (J50) | 0.2427 | 0.2428 | — |
| 32, P(0.23) | 42/256 | 39/256 | 55/256 |
| 32, P(0.24) | 110/256 | 102/256 | 102/256 |
| **64, P(0.23)** | **68/256 = 0.266** | **65/128 = 0.508** (z ≈ 4.6) | — |

- **호스트 간 결정성**: 64×64, J=0.23, 규칙 dt에서 98과 같은 seed로 ubuntu94에서 R=128을 다시 돌렸다(`*_host94.json`). 첫 128개 레플리카의 최종 ⟨m_z⟩가 최대 1.4×10⁻⁵ 차이로 일치했다(31/128 대 31/128). 따라서 dt/2와의 차이는 호스트나 빌드 때문이 아니다.
- **T=0 결정론 동역학**: 64×64에서 dt=1.25e-14와 6.25e-15의 t_sw(J)가 0.01 ns 샘플링 안에서 **같다**(`out/jc0_dt/`). 따라서 64×64의 dt 민감도는 **열잡음 적분 부분**에서 나온다.
- 같은 폭을 가정하면 64×64의 dt/2 J50 ≈ 0.230. 규칙 dt보다 **약 −4.6%** 낮아, 2.5→1.25 nm 차이(−0.8%)보다 크다.

### T=0, "3 ns 창" 임계

| | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| 원고 | 0.347 | 0.246 | 0.244 | 0.244 |
| 새 값 (dt 규칙) | 0.340 | 0.246 | 0.2403 | 0.242 |

- 32×32는 dt가 원고와 같은데도 값이 다르다. 3 ns 부근의 t_sw(J)가 평탄하고 비단조이기 때문이다(16×16: 0.205→4.45 ns, 0.21→5.0 ns). 그래서 "처음 스위칭한 J"가 격자 배치에 좌우된다. 이 양은 수렴 지표로 적합하지 않다.

### 결론: "300 K 수렴은 해결되지 않았다"는 여전히 맞다

- 이유가 바뀌었다. 2.5→1.25 nm 차이(−0.8%)보다 **1.25 nm 자체의 시간간격 오차**(dt/2에서 약 −4.6%)가 더 크다.
- §5의 RNG 문제도 있다.
- 따라서 1.25 nm 값은 dt 수렴조차 보이지 못했다. 5→2.5 nm의 −7.3% 감소는 dt 오차와 분리됐다(5·2.5 nm 모두 dt/2에서 불변).

### 실행 시간과 중단 사유

- 64×64, R=256, 규칙 dt: 점당 5,400–7,700 s (3070 Ti, 다른 세션과 GPU 공유).
- 64×64 dt/2, R=128: 15,400 s (RTX 2060).
- 32×32: 점당 약 320 s. 16×16: 약 15 s.
- §5의 문제를 발견한 뒤 남은 64×64 점(0.27, 0.21 규칙 dt; 0.22·0.24·0.25 dt/2)은 **중단했다**. 수정하면 다시 계산해야 하기 때문이다(`queue98b.sh`, `queue94d.sh`는 취소됨).

### 그림

- `figures/FigS10_mesh_convergence.png`: 기존 `make_mtj_mesh.py`를 입력 경로만 바꿔 실행했다.

## 4. T=0 임계 0.244 대 해석적 0.155 (1.6배)의 원인 (`analytic_jc0.py`, `run_jc0.py`, `make_jc0_fig.py`)

### 해석값

- 조건: Ms=1e6, Ku=1e6, α=0.02, P=0.5, Λ=1(구현식에서 ε = PΛ²/((Λ²+1)+(Λ²−1)m·p) = 0.25), d=1.5 nm.
- 80×80×1.5 nm 프리즘의 Aharoni 반자장 계수: N_zz=0.9438, N_xx=N_yy=0.0281.
- μ0H_k,eff = 2Ku/Ms − μ0(N_zz−N_xx)Ms = 0.849 T.
- J_c0 = αμ0H_k,eff·e·Ms·d/(ħε) = **0.1548×10¹²**.
  - 무한 박막(ΔN=1)이면 0.1355, 형상이방성이 없으면 0.3646.

### 1-셀 시뮬레이션 (BatchedLLGGPU, 80×80×1.5 nm 한 셀 + Newell 반자장)

- 임계: 0.155과 0.1575 사이. 200 ns까지 0.155는 스위칭하지 않았고 0.1575는 43.9 ns에 스위칭했다.
- t_sw(J)가 해석식과 일치한다. 해석식: dx/dt = αγ′μ0H_k(1−x²)(x−i), 2% tilt에서 m_z=−0.5까지.
  - 예: J=0.20일 때 4.35 대 4.31 ns, 0.30일 때 1.60 대 1.55 ns(0.05 ns 샘플링).
- → BatchedLLGGPU의 STT 전인자(a_J, ε, LL 변환)와 반자장은 정확하다. **코드 문제는 아니다.**

### 1.6배의 원인: 대부분 "3 ns 창"

- NB32의 "T=0 임계"는 불안정 전류가 아니다. **2% tilt에서 3 ns 안에 스위칭하는 최소 전류**다.
- 거시스핀의 성장률은 αγ′μ0H_k(i−1) ≈ 3.0×10⁹(i−1) s⁻¹이다. 그래서 3 ns 안에 스위칭하려면 **i = 1.444**가 필요하다(해석). 이는 J = 0.2236이며, 1-셀 시뮬레이션은 0.225다.
- 창 길이에 따른 해석값(시뮬레이션 1-셀 / 16×16 / 32×32):

| 창 | 해석 | 1-셀 | 16×16 | 32×32 |
|---|---|---|---|---|
| 2 ns | 0.264 | — | — | — |
| 3 ns | 0.224 | 0.225 | 0.250 | 0.245 |
| 10 ns | 0.172 | 0.1725 | 0.170 | 0.170 |
| 30 ns | 0.159 | 0.160 | 0.1575 | 0.1575 |
| 100 ns | 0.156 | — | — | — |

### 정리

- 다중 셀의 **장시간 불안정 전류는 해석적 J_c0와 맞는다**(30 ns 창 0.1575, 격자 0.0025 해상도).
- 0.244/0.155 = 1.58배는 두 요인의 곱이다.
  1. 유한 창(3 ns) 효과 ×1.44
  2. 큰 진폭에서 비균일 반전이 거시스핀보다 약 10–25% 느린 효과 ×1.09 (`figures/jc0_tsw.png`)
- 10 nm(8×8)의 0.340은 과소해상도 때문에 반전이 더 느린 결과다.

## 5. ⚠ 코드 문제 의심 (수정하지 않고 보고): 열잡음 RNG 스트림 겹침

- **위치**:
  - `BatchedLLGGPU`(`src/batched_llg_gpu.cu` `thermal_kernel`)와 `BatchedMacrospinGPU`(`src/batched_macrospin_gpu.cu` l.124–147)는 `philox_normal3(seed, subsequence, offset=step 번호)`를 쓴다.
  - 즉 Philox `curand_init`의 **offset을 스텝마다 1씩** 늘린다.
  - offset은 32-bit 값 단위다. 반면 `curand_normal_double` 3개는 32-bit 값 8개를 쓴다(Box–Muller 쌍 2개).
- **결과**: 연속 스텝의 난수 구간이 겹친다. 그 결과 **스텝 k+4의 H_x 잡음이 스텝 k의 H_z 잡음과 정확히 같다**(모든 셀·레플리카).
- **검증**: `rngtest.cu`와 `logs/rngtest_output_ubuntu98.txt`. offset 4의 e0가 offset 0의 e2와 같다(0.372268871439).
- **영향**:
  - 열장의 x·z 성분이 4 스텝 지연으로 완전 상관되어, 백색·등방 잡음(FDT)이 아니다.
  - 해당 결과: Fig. 6a와 6b,c(WER), S11, batching 비교의 P_sw, Fig. S10.
  - 축대칭 거시스핀(m≈z)에서는 H_z가 토크를 거의 만들지 않으므로 영향이 작을 수 있다. FP와 χ²=21/26으로 맞은 것과 모순되지 않는다.
  - 64×64의 비정상적인 dt 민감도(§3)가 이 문제와 관련됐을 가능성이 있으나 **증명되지 않았다**.
- **참고**: 단일 궤적 `DepondtMertensGPU`는 stride가 3이라(`step*3`) 정확한 중복은 없다. 다만 스트림은 부분적으로 겹친다.
- **권고**:
  - offset stride를 ≥8(예: `step*8`)로 하거나, offset을 0으로 두고 step을 subsequence에 넣는다.
  - 수정 후 Fig. 6(a–c), S10, batching P_sw를 다시 계산한다.
  - 회귀 테스트를 추가한다: 연속 스텝 잡음의 성분 간 시차 상관 = 0.

## 6. 원고에서 바뀌어야 할 문장·수치

### main.tex, Results "Batched ensembles also support a mesh-convergence study ..." 문단

- "the $T=0$ instability current converges once the cell size drops below the exchange length ... (0.246, 0.244 and $0.244\times10^{12}$ ... ), whereas 10 nm cells ... give a value 42% high"
  - → 이 값들은 불안정 전류가 아니다. "**switching current within a 3 ns window from a 2% tilt** (0.246, 0.240 and 0.242; 10 nm: 0.340, 40% high)"로 고친다.
  - "The long-window instability current agrees with the analytic macrospin $J_{c0}=0.155\times10^{12}$ (0.1575 at 16×16 and 32×32 within 30 ns)"를 덧붙인다(리뷰 M3-3 해소).
  - 또는 이 부분을 SI로 옮긴다.
- "is 0.259, 0.242 and $0.237\times10^{12}$ ... falls by 6.7% ... and by a further 2.2% ... within overlapping intervals"
  - → 새 값: **0.262, 0.243, 0.241** (probit, 256 trials/point, dt ∝ dx²). 감소폭은 **7.3%**(CI 비겹침)와 **0.8%**(CI 겹침).
  - 선형보간을 유지하면 0.262 / 0.243 / 0.239, 7.4% / 1.4%.
  - 다음 내용을 추가해야 한다: "halving dt at 1.25 nm raises P_sw at J=0.23 from 0.27 to 0.51 (≈4.6% lower threshold), so the 1.25 nm value is not time-step converged although the T=0 dynamics are".
- "so convergence of the finite-temperature threshold is not resolved at this sample size"
  - → 결론은 유지한다. 근거를 "at this sample size"에서 "**time-step error at 1.25 nm larger than the 2.5→1.25 nm difference**"로 바꾼다.
- Data availability: "the mesh-convergence data of Supplementary Fig. S10" → 이 디렉터리(출처 포함 레코드)를 가리키게 한다.
- "Every spin-torque result ... was recomputed" → 이제 커밋 해시가 있는 레코드로 뒷받침된다. 다만 §5가 해결되면 Fig. 6·S10은 다시 계산해야 한다.

### supplementary.tex, "Mesh convergence of the STT switching threshold (NB32)" 문단과 Fig. S10 캡션

- 위 수치를 반영한다. 바꿀 항목:
  - "(resolved to 1%)"
  - "0.246, 0.244 and 0.244"
  - "0.347 ... 42% high"
  - "0.259 [0.256, 0.262], 0.242 [0.240, 0.245] and 0.237 [0.233, 0.240]"
  - "0.299 [0.297, 0.301]"
  - "(96, 64 and 24 trials per point ...)"
  - "6.7%", "2.2%"
- 새 값은 각각 다음과 같다.
  - 3-ns 임계: 0.246 / 0.240 / 0.242, 10 nm: 0.340
  - 300 K J50: 0.2617 [0.2607, 0.2626], 0.2427 [0.2417, 0.2438], 0.2408 [0.2394, 0.2424], 8×8: 0.2986 [0.2977, 0.2994]
  - 256 trials, dt ∝ dx² (5e-14·(dx/2.5 nm)², cap 2e-13)
  - 감소폭: 7.3%, 0.8%
- 캡션의 "0.259, 0.242 and 0.237"과 "the last step, 2.2%"도 바꾼다.
- 경로 `paper/showcase/figure/mtj_mesh_cache.json`은 `benchmarks/stt_regen_20261201/mtj_mesh_cache_regen.json`으로 바꾼다.
- Fig. 6a 관련 문장, SP#5, Walker: **변경 없음**.

## 파일

- **스크립트**:
  - 실행: `prov.py`, `run_fp.py`, `run_sp5.py`, `walker_worker.py`, `run_walker.py`, `run_mesh.py`, `run_jc0.py`
  - 분석·그림: `analytic_jc0.py`, `analyze_mesh.py`, `make_jc0_fig.py`, `make_figures.py`
  - 큐: `queue*.sh` (`queue98b.sh`·`queue94d.sh`는 취소됨)
- **레코드**: `out/`. 모든 sweep JSON에 per-replica 최종 ⟨m_z⟩가 있다.
- **CSV**: `mesh_psw.csv`, `mesh_t0.csv`, `mesh_summary.csv`/`.json`, `jc0_window.csv`
- **그림**: `figures/` (`paper/figure/*`는 건드리지 않았다)
- **로그**: `logs/`
