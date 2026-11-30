# NOUS-JEPA R008-04 — ASTRA·OMEGA 상속

연구 ID NOUS-JEPA-FOUNDATION-008 · 2026-11-30 · 출처 `EXTERNAL_RESEARCH_AGENT` · 독립 DEV. 공식 ASTRA/OMEGA 판정·모형·등록부는 바꾸지 않았다. 둘 다 읽기 전용 import다.

## 1. R007 K2/EBOF 불일치의 해소 (정정)

**R007 최종 문서의 다음 진술은 틀렸다.** 06 문서와 04 문서에 있다. R006-04의 진술을 반복한 것이다.

> "K2/EBOF 실행 코드가 없다"

**사실.**

- ASTRA R41 QR 동결 소스에 `unified.py`의 `LC` (K1/K2, EBOF 포함)가 있다.
  - 경로: `G:/내 드라이브/ProtoMind Astra 독립 연구 002/Research_005_W2_Latent_Concept_and_FKC/R41_QR_Independent_Qualification/PM_ASTRA_NEXT_REV4_R41_QR_FROZEN_SOURCE.zip`
  - sha256 `248f1bff7833bf3d8aef86d7968c07c360f9ce1d94e108dd9f146ff5d237e0da`
- R007 동안 이 zip을 `C:\Users\Home1\NOUS_R007\ref\astra_r41`에 읽기 전용으로 풀었다. 28/28 manifest 해시가 일치한다.
- R007은 이것을 **실행하지 않았을 뿐**이다.
- R008은 실행했다.
  - E4M: 공식 optimizer로 메타학습.
  - E4b: K2_init / K2_meta를 독립 EM과 비교.

**최신 ASTRA 상태.** `origin/research/protomind-next` head 82a351a를 2026-11-30에 fetch했다.

- Research 006 Q2: Rev4 LC-EBOF 위의 부모 지식 개입.
  - P (실제 부모) < R (부모 제거): 8/8 셀.
  - P vs 직접 학습 D: W1에서 유리, W2에서 혼재.
  - C (회전된 부모): 해롭다.
  - NSKE 진단이 있다.
- 이 결과는 ASTRA의 것이다. R008은 재판정하지 않았다.

## 2. R008에서 K2를 어떻게 썼나 (R8-E4M, E4b)

| 항목 | 내용 |
|---|---|
| 모형 | `unified.LC` (K2Only arm). 2-상태 HMM, (o, a) MLP 전이, 모드별 link 방출, Gauss-Newton 적합, Laplace 증거로 kind 선택 |
| K2_init | 공식 초기 메타 파라미터 |
| K2_meta | 별도 DEV W2 법칙 (root 960880–894, 검증 960895)에서 공식 optimizer로 메타학습. 검증 0.584 → 최선 −1.71, 90단계 조기 종료, 155 CPU-s |
| 시험 법칙 | 960811–818 × 12 법칙. 행동 선택 가능 W2: z가 sigmoid(1.8a + 0.6q) 확률로 뒤집힘 |
| 대조 | EM2 (독립 2-모드 전환 회귀), POLY (잠재 상태 없음) |

결과 (query MSE, 02 문서 E4b):

- K2_meta / EM2 = **0.24** [0.21, 0.28] 8/8 SUPPORT.
- K2_init / EM2 = 0.36 SUPPORT.
- K2_meta / K2_init = 0.67 SUPPORT.

**지시서 요구 "공식 K2 vs R006 EM 모드 모형 경쟁"의 답: 공식 K2가 이긴다 (3–4배).**

주의:

- K2_meta의 메타학습 법칙과 시험 법칙은 같은 법칙족이다. 분포 내 메타학습이다.
- 이 비교는 ASTRA 공식 판정이 아니다.

## 3. EBOF는 실제로 쓰였나 — 정직한 답: 이 설계에서는 아니다

- 576회의 K2 적합에서 Laplace 증거가 고른 kind는 다음과 같다.
  - base 557
  - null 13
  - transition 6
  - **operator / joint 0**
- E4b는 법칙마다 지원 창이 하나다. 그래서 "앞 창의 수출 연산자"가 없고, EBOF 기저가 선택될 이유가 없다.
- 따라서 R008은 K2를 실행했지만 **EBOF 효과는 시험하지 않았다.**
- EBOF 효과에 대한 현재 최선의 증거는 ASTRA Q2 (P < R 8/8)다.
- R009는 여러 창을 이어 부모 연산자를 넘기는 설계로 EBOF를 직접 시험해야 한다 (06 문서).

**NSKE.**

- ASTRA 쪽 진단으로 존재를 확인했다.
- R008 코드에는 NSKE 실행 경로가 없다. 통합하지 않았다.
- 지시서의 "K2·EBOF·NSKE 실제 통합" 중 **NSKE와 EBOF 통합은 미완**이다.

**K2 탐구 (k2_inquiry).**

- 모드 판별 행동은 모드 식별을 높였다 (z_corr 0.18 → 0.40).
- 그러나 query MSE는 나빠졌다 (1.10 INFERIOR).
- 식별 ↔ 예측의 교환이며, NOUS 쪽 E4a의 modek 결과와 같은 방향이다.

## 4. OMEGA 시간 표현 (R8-E5)

- OMEGA v4.2 (`C:\Users\Home1\NOUS_R005\ref\omega_v42`)의 `state.run`을 기준선으로 그대로 썼다.
  - learned = Compact, RPI, history_gru 등.
- R008 시간 나무 (01 문서 §4)를 비교했다.

| 가족 | 시간 나무 / Compact | 표현 이득 (temporal / r7 연산) | 생성기 이득 |
|---|---|---|---|
| delay | **0.066 SUPPORT** | 0.031 SUPPORT | 없음 (1.06) |
| variable | **0.12 SUPPORT** | 0.11 SUPPORT | 없음 (0.81 UNRES) |
| short | 0.69 UNRES | — | — |
| integrator | 1.57 INFERIOR | 0.58 UNRES | 없음 |
| markov | 1.40 UNRES | — | — |
| impossible | 1.23 INFERIOR | — | — |

**결론.**

- 이득은 **표현** (lag/win/sum 같은 일반 시간 범함수)에서 왔고, 생성기에서 오지 않았다 (지시서의 분리 요구).
- 직접 커널 은행 (TK_direct)보다 2.5–5배 낫다.
- GRU는 긴 가족에서 10–36배 나쁘다.
- 적분기 가족은 OMEGA Compact가 여전히 우세하다. 행동 조건 연산자 (행동별 적분 이득)를 나무 연산으로 표현하는 것이 R009 과제다.
- 패킷 세계의 능동 탐구 주장은 하지 않는다.

## 5. 선행 번들 (복원 순서)

R008 브랜치 번들은 범위 번들 (e941718..HEAD)이라 단독으로 복원되지 않는다. 복원 순서는 다음과 같다.

1. R004 번들 (Drive `FOUNDATION_004_KOOPMAN_JEPA_LOOM`)
2. R005 `R005_branch_e039eb5.bundle` (`FOUNDATION_005_KC_LOOM_INTEGRATION`)
3. R006 범위 번들 e039eb5..46afebd (`FOUNDATION_006_RECURSIVE_DISCOVERY`)
4. R007 범위 번들 46afebd..e941718 (`FOUNDATION_007_KNOWLEDGE_FORMATION/R007_FINAL_20261130T0958Z`)
5. 이 R008 번들

GitHub 원격의 같은 브랜치도 전체 이력을 갖는다.

외부 참조 (읽기 전용, 번들에 포함하지 않음):

- ASTRA R41 QR 동결 zip (위 sha256)
- OMEGA v4.2 소스 (R005 패키지)
