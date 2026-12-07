# f32 배치 demag 수정 후 재측정 (2026-12-01)

`../README.md` §6-2의 미검증 가설("`BatchedDemagGPU`가 f32 빌드에서도 FP64로 FFT를 한다. f32로 바꾸면 타일링 대비 배율이 바뀔 수 있다")을 구현해 확인했다.

## 수정

- 위치: 워크트리 `D:\Claude-Code-R\Claude-SD-f32bd`(브랜치 `feat/f32-batched-demag`, `c303684` 기반, 미커밋)
- 전체 diff: `f32_batched_demag.patch`(c303684 대비)
- **수정 전 FP64였던 것**(균일 격자 엔진, `src/batched_demag_gpu.cu`):
  - cuFFT D2Z/Z2D 배치 플랜(`gpu::GpuFftManyRC`)
  - 패딩 M 버퍼 `d_M_`(double), 스펙트럼 `d_MF_`(cufftDoubleComplex)
  - 커널 텐서 6성분(double), MAC 커널의 double 연산
  - scatter 커널의 double 저장
  - layered 엔진(`LayeredDemagGPUEngine`)은 원래 GReal이라 해당하지 않는다.
- **수정**: 단일 레플리카 `DemagFieldGPU`와 같은 방식이다.
  - 버퍼, 커널 텐서, MAC는 GReal이고 FFT는 GReal 정밀도다(f32 빌드는 R2C/C2R).
  - Newell 커널은 double로 만들고 double로 FFT한 뒤 GReal로 한 번 반올림한다.
  - H 누적은 double로 하고 한 번 반올림한다.
  - 정밀도 선택은 `gpu_fft.hpp`의 `GpuFftManyRCT<Real>`/`FftPrec<Real>` 템플릿으로 한다. 기존 `GpuFftManyRC`는 `<double>` 별칭이다.
- 빌드 수리 1줄: `python/bind_dynamics.cpp` `mean_magnetization` 람다에 `-> py::tuple`을 붙였다.
  - c303684(layered-z)의 회귀다. ubuntu94/98의 pybind11에서 컴파일 오류가 난다.
  - 수치에는 영향이 없다.

## 검증

- **double 빌드 비트 동일**: c303684(+위 1줄) 대 수정본을 ubuntu94에서 비교했다.
  - 대상: 16×16 R=8, 8×8 R=16, 32×32 R=4. 각각 300 K 500/500/200 스텝과 T=0 50 스텝이다.
  - 6개 상태 모두 `bitwise_equal=True`다(`ubuntu94/bit_*.npz`, `scripts/bitcheck.py`).
  - f32 대 f64 차이는 max|Δm| 3e-7–1.4e-6이다.
- **GPU 테스트**(로컬 RTX 5060 Ti, `local_tests/`):
  - windows-msvc-cuda: 146 cases / 4529 assertions 통과
  - windows-msvc-cuda-f32: 146 / 4522 통과
  - 새 테스트 `tests/test_batched_demag_gpu.cpp`의 max|ΔH|/max|H|:
    - f32 대 DemagFieldGPU f32: 2.0e-7
    - f32 대 CPU double: ≤3.7e-7
    - f64 대 DemagFieldGPU: 1.7e-13
    - f64 대 CPU: 3e-15
    - 레플리카 독립성(배치 대 R=1): 0
- **P_sw**(16×16, R=768 한 배치, ubuntu94, `psw_csd_batched_f32.json`, `psw_ztest_f32_vs_f64.json`)

  | J (A/m²) | f32 배치 | f64 배치 (같은 시드) | f64 R=1 단일 (독립) | mumax3 고립 |
  |---|---|---|---|---|
  | 2.5e11 | 0.172±0.024 | 0.152 (z=+0.60) | 0.172 (z=0.00) | 0.177 (z=−0.11) |
  | 2.6e11 | 0.500±0.031 | 0.445 (z=+1.24) | 0.457 (z=+0.97) | 0.458 (z=+0.70) |
  | 2.7e11 | 0.785±0.026 | 0.789 (z=−0.11) | 0.770 (z=+0.42) | 0.740 (z=+0.91) |

  - 모두 이항 오차 안에서 일치한다.
  - f64 배치와는 시드가 같아 표본이 독립이 아니다. 그래서 독립 비교는 R=1 단일과 mumax3 열로 한다.

## 측정 (같은 스크립트·설정, `scripts/run_timing_f32.sh`)

- 측정 항목: f32/f64 배칭 R 스캔, R=1 K 프로세스 + MPS(f32·f64, K ≤ 16), mumax3 타일 gap 1×를 **같은 세션에서** 다시 쟀다.
- 잠금과 유휴 상태:
  - ubuntu94: 08:15–08:57, CPU 0.4 %, GPU 0 %
  - ubuntu98: 08:58–09:30, CPU 0.3 %, GPU 0 %. AMR P0가 끝나 유휴가 된 뒤에 잡았다.
  - 각 `<host>/lock_idle_report.json`에 있고, 잠금 해제와 MPS 종료를 확인했다.
- 재현성:
  - mumax3 타일링: 이전 실행과 1 % 안에서 같다(2060 8×8 4.29e5 / 16×16 1.07e5).
  - f64 배칭: 이전과 1–2 % 안에서 같다.

| 격자 | RTX 2060: f32 배칭 / 타일 g1× | / MPS | RTX 3070 Ti: / 타일 g1× | / MPS |
|---|---|---|---|---|
| macrospin | 7.07× | 58× | 7.08× | 43×* |
| 8×8 | **2.74×** (전 1.71×) | 41× | **2.51×** (전 f64 1.52×) | 32× |
| 16×16 | **2.77×** (전 1.57×) | 15× | **2.55×** (전 1.46×) | 8.8×* |
| 32×32 | 2.96× (전 1.47×) | 4.1× | 2.69× | 2.9×* |
| 64×64 | 2.87× | **1.16×** | 2.66× | **1.11×*** |

`*` 3070 Ti의 MPS 처리량은 K = 16에서도 증가 중이었다. 이전 실행에서 macrospin K=32는 1.01e6이었고, 이 경우 배율은 27×다. 따라서 이 배율들은 상한이다.

- 상세: `<host>/tables_f32.md`(`make_f32_report.py`로 생성), 원시 JSON은 `<host>/*.json`, 로그는 `<host>/timing.log`

## 판정

원고 범위(8×8, 16×16)에서 f32 배칭은 mumax3 타일링(float32) 대비 **2.5–2.8×**다. 따라서 "< 2× → 속도 주장 철회" 반증 조건은 **f32 배칭에 대해서는 성립하지 않는다**.

- f64 배칭은 여전히 1.5–1.8×다. 그래서 문장은 정밀도를 명시해야 한다.
- 64×64에서는 R=1 f32 + MPS 대비 1.1–1.2×라서 이점이 사라진다(이전과 같다).
- macrospin은 demag가 없어 바뀌지 않았다.
- 남은 FP64: `BatchedLLGGPU`/`BatchedMacrospinGPU`의 장·토크·회전 커널은 저장만 GReal이고 연산은 double이다(`sin`/`cos`/`sqrt` 포함). 이번에는 바꾸지 않았다.
