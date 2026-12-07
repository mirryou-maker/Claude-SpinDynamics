# 재계산 대상 목록: 배치 엔진(T>0) 유래 원고 수치 (2026-12-02)

**재계산 기준 빌드: fdd90d9** (모든 열잡음 커널의 Philox offset stride = 8).
405189c(stride 3)로 먼저 돌린 결과는 진단 기록으로만 `diag_405189c/`에 남겼고 원고용이 아니다.

기준: `BatchedMacrospinGPU` 또는 `BatchedLLGGPU`로 **T>0** 에서 계산한 결과.
- 버그 1 (36b9c95까지, offset = step): 배치 두 엔진. H_x(k+4) = H_z(k).
- 버그 2 (stride 3): `DepondtMertensGPU`(처음부터)와 405189c의 배치 엔진. 스텝 k와 k+2가 32-bit 워드를 공유해 제곱 상관이 −0.059다. fdd90d9에서 stride 8로 고쳤다.
- `HeunIntegratorGPU`, CPU 경로, 그리고 T=0 결과는 영향이 없다.

### DepondtMertensGPU(단일 궤적) T>0 유래 원고 수치

원고에서 단일 궤적 `DepondtMertensGPU`를 T>0으로 쓴 곳은 단위 테스트 두 개뿐이다. 그림·표 데이터는 없다(SI S6의 300 K 비교는 Heun 대 Heun의 시간 측정이다).

| # | 위치 | 원고 값 | 처리 |
|---|---|---|---|
| DM1 | main Methods l.780–785: Langevin 평형 \|⟨m_z⟩−L(3)\| ≤ 0.06 (CPU Heun과 단일 궤적 DM 단위 테스트) | 경계값 0.06 | fdd90d9 GPU 테스트 전체 실행으로 확인 |
| DM2 | SI S12 l.1437–1439: 층별 열진폭 비 1.70–1.71 (Heun, DM, batched) | 1.70–1.71 | 같은 테스트 출력에서 새 값을 읽음 |
속도·처리량(throughput) 수치는 잡음 통계와 무관하므로 제외한다.

출처 grep: `paper/tex/main.tex`, `paper/tex/supplementary.tex`,
`benchmarks/{wer_splitting,philox_stride_erratum/layered_psw_check_prefix,replica_params,stt_regen_20261201,batching_fair,stt_fp}`,
`benchmarks/paper_figs/scirep/`.

## A. 원고에 나오는 수치·그림 (재계산함)

| # | 위치 | 엔진 | 원고 수치 | 원 기록 | 우선순위 |
|---|---|---|---|---|---|
| A1 | main Results (l.455–463), Fig. 6a 및 캡션, 초록 | BatchedMacrospinGPU | χ²=21 (26점), P=0.5 at J/J_c0 = 1.037 (sim) vs 1.038 (FP), "dt 5배 축소에도 유지", T=0 불안정 1.002 J_c0 | `benchmarks/stt_fp/stt_fp_compare.json`, `stt_regen_20261201/out/stt_fp_compare.json` (36b9c95, 비트 동일) | 1 |
| A2 | main Results (l.475–495), 초록 (l.64), Fig. 6b,c, Methods "Rare-event write-error rate" (l.798–838) | BatchedMacrospinGPU + `rare_event` | WE vs direct \|z\|≤2.14; pooled vs FP within 2.1% down to 7×10⁻¹¹; 1.5 J_c0: dt=1e-13에서 최대 4.9% (Methods: 3.5–4.9% below 1e-7), dt=5e-14에서 0.993–1.021; variance 2.0–4.2×10⁶ 배 (WER 1.4–1.8×10⁻⁹), >0.1에서 더 큼; run-to-run spread 0.45–1.34; group weight 7×10⁻¹⁵; fixed-threshold pooled 0.969–1.150, 최대 81% 빈 슬롯 | `benchmarks/wer_splitting/results/*.csv` (1.1.0, Windows F1 worktree) | 2 |
| A3 | SI S11 전체 (Table S11a/b `tab:werval`, Table `tab:wereff`, Fig. S11, 본문 수치) | 위와 같음 | estimate/MC 0.955–1.033 (WE), 0.938–1.055 / 0.780–0.940 (fixed-threshold, kill −0.5 / 0), max \|z\| 2.14 / 2.08 / 17.8; direct vs FP \|z\|≤0.96; pooled/FP 표 5행; χ² 0.3–15.3; dispersion; "2.8–4.9% for t≥3 ns, \|z\| up to 3.36"; "i=2 dt 두 값 1.25σ 이내"; gain 표 (0.57/0.28/0.68 … 4.2×10⁶/2.5×10⁶/2.0×10⁶; fixed 0.87 … 6.0×10⁵); occupancy 1.000/0.910/0.189; 5.4×10⁶ replica-steps, 5.8% rel. SE, 4.7×10⁸ vs 1.2×10¹⁵; "6–22% 낮음, z down to −17.8"; "pooled tail up to 1.6% below FP, \|z\|≤0.90" | 위와 같음 | 2 |
| A4 | main Results (l.497–509), SI S10 "Mesh convergence (NB32)" 문단, Fig. S10 및 캡션 | BatchedLLGGPU + BatchedDemagGPU | 300 K J50: 0.259 [0.256,0.262], 0.242 [0.240,0.245], 0.237 [0.233,0.240], 8×8 0.299 [0.297,0.301]; 감소 6.7% / 2.2% | `paper/showcase/figure/mtj_mesh_cache.json` (구), `stt_regen_20261201/out/mesh/` (36b9c95, 256 trials, dt∝dx²: 0.2986/0.2617/0.2427/0.2408) | 3 |
| A4' | 같은 문단의 T=0 "3 ns 창" 임계 (0.246/0.244/0.244, 0.347) | BatchedLLGGPU, **T=0** | 영향 없음(대조 실행으로 확인) | stt_regen `t0_*.json` | 대조 |
| A5 | main Results (l.437–442), SI S10 (l.1052–1064) batching 정확도·crosstalk | BatchedLLGGPU (f64 batched R=768, f64 R=1 singles 768회, f32 batched R=768) | batched f64 0.152/0.445/0.789; singles 0.172/0.457/0.770 (\|z\|≤0.60); f32 0.172/0.500/0.785 (\|z\|≤0.97); main "\|z\|≤0.97 in float32, \|z\|≤0.96 in float64" | `benchmarks/batching_fair/results/psw_csd_*.json`, `results_f32/psw_*` | 4 |
| A5' | 같은 곳의 mumax3 단일·타일 결과 (0.177/0.458/0.740; 0.148/0.406/0.766; \|z\|≤1.57; stray field) | mumax3 | **영향 없음** (기준값으로만 재사용) | 같은 폴더 | — |
| A6 | SI S12 "Finite temperature" (l.1479–1496) | BatchedLLGGPU (layered / uniform z) | χ²=1.7 (7 dof, p=0.97), χ²=67 (p=6×10⁻¹²), probit width 0.29→0.72, 같은 seed layered=uniform 3.6×10⁻¹³ | `benchmarks/philox_stride_erratum/layered_psw_check_prefix/psw_results.json` (Windows layered worktree c303684) | 4 |
| A7 | SI S12 "per-layer thermal amplitude ratio 1.70–1.71 (… batched integrators)" | 단위 테스트 (1 스텝 분산) | 1 스텝 분산은 offset 겹침과 무관 | `tests/test_layered_batched_gpu.cpp` | 테스트 재실행만 |
| A8 | SI S10 "Spatially resolving the free layer on the converged 16×16 mesh … broader, higher-overdrive transition" (NB31, 정성적) | BatchedLLGGPU + BatchedMacrospinGPU | 수치 없음(정성) | `notebooks/31_*` | 5 (시간 남으면) |

## B. 원고에 없는 배치 T>0 결과 (참고)

| # | 위치 | 비고 |
|---|---|---|
| B1 | `benchmarks/replica_params/` (F2 소자 변동 데모, macrospin 85,000 replica, mtj16 704 replica) | 원고 미사용. 재계산하지 않음(필요 시 같은 스크립트로 가능) |
| B2 | `stt_regen_20261201/out/jc0*/` (T=0 t_sw, J_c0 분석) | T=0 → 영향 없음 |
| B3 | notebooks NB30/NB30-batched/NB31/NB32b–d | 원고 표 (SI 노트북 목록)에만 이름이 나옴. NB32 수치는 A4로 대체 |

## C. 제외(속도·처리량)

main l.423–447, SI Table S10 (`tab:batching`)의 throughput·배율(2.73/2.50, 58/41/15 등), WER의 wall-clock 언급. 잡음 통계와 무관하다.

## D. 재계산 중 발견한 코드 문제 (`diag/`) → fdd90d9에서 수정됨

stride 3도 Philox 출력 구간이 겹쳤다. 한 스텝이 32-bit 출력 8개를 쓰는데 offset은 3개씩 전진하기 때문이다.
선형 상관은 0이지만 **스텝 k의 z 성분과 스텝 k+2의 x 성분의 제곱 상관이 −0.059**였다(4.2M 표본, 잡음 5×10⁻⁴).
stride 8은 깨끗하다. `DepondtMertensGPU`에도 해당했다. 코디네이터가 fdd90d9에서 stride 8로 고쳤다.
