# ProtoMind-Growth — PM-ASTRA 독립 기초 이론 재연구 및 차세대 지능 아키텍처 설계 (002)

- **문서 ID**: `PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_KO.md`
- **연구 계보 명칭**: `PM-ASTRA` (계보 연속성 유지를 위해 명칭 보존)
- **연구 책임자 및 신규 이론 설계 출처**: **Codex Neon** (`EXTERNAL_RESEARCH_AGENT`)
- **선행 연구 인계 배경**: 기존 연구 책임자 Codex Astra의 사용량 한도 도달에 따라 본 독립 기초 이론 연구 002의 책임과 권한을 Codex Neon이 계승함. 최초 `PROTOMIND_OMEGA_ASTRA_FOUNDATIONAL_RESEARCH_001_KO.md` 및 후보 A·B·C는 **Astra의 저작**으로 명확히 구분하며, 본 보고서에서 새롭게 정식화한 이론(4단계 지식-학습 위계, NIG 4-모델 BMA, `DC-OPL`, `SR-PGM`, `H-NSPCE`, 방향성 혁신-게이트 가소성 복원)의 설계 출처는 **Codex Neon**으로 기록한다.
- **작성일**: **2026-11-27 KST**
- **기준 Git HEAD**: `9terry-student/ProtoMind-Growth` 브랜치 `research/protomind-next` @ `eef2c55a8c11110cfa8f55550d908e91d746896c`
- **연구 상태 등급 요약**:
  - 신규 기초 이론 및 차세대 후보(N1, N2, N3): `THEORY_PROPOSED`
  - 독립 CPU 수학 검증(`exp01`~`exp06`, Astra `check_math.py` 재현) 및 N1 PyTorch FP64 게이트: `MECHANISM_PASS` (CPU 수학·최소 기제 검증 한정)
  - 대규모 신경망 메타훈련 / GPU DEV / 독립 확증: `NOT_EXECUTED`
  - 기존 PM-ASTRA B-008 결정: **`HOLD / EXCLUDED FROM MAIN RESEARCH PATH`** (제3절)
- **연계 산출물**:
  - 수학 검증 코드·원시 결과 묶음: `PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_CPU_VALIDATION.zip` (SHA-256 `9b8e0452201803ea9955c99a1848ece7da317bccbfd9eab08dcc1ef0350ac2b8`, 17개 파일)
  - 차세대 아키텍처 기술 명세: `PM_ASTRA_NEXT_ARCHITECTURE_SPEC.md`
  - 최소 개발 실험 계약: `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT.md`
  - ChatGPT 후속 구현 인계 프롬프트: `PM_ASTRA_NEXT_CHATGPT_IMPLEMENTATION_HANDOFF.md`

---

## 요약 (Executive Synthesis)

1. **핵심 진단**: PM-ASTRA B-001~B-007(총 수백만 전이 실측)이 재귀적 지식 성장($K_1 \to L_2 \to K_2 \to L_3$)을 확립하지 못한 원인은 단순한 하이퍼파라미터 부족이나 훈련량 부족이 아니다. 본 연구는 기존 Astra 후보 B와 B-001~B-008 구현에 내재한 **다섯 가지 수학적·구조적 결함**을 해석적으로 규명하고 독립 CPU 반례로 검증했다:
   - **(결함 1) 상태 섭동과 학습 연산자의 타입 혼동**: 읽기 공간($r$)에서 학습된 부모 행렬 $P$를 전혀 다른 쓰기 오차 공간($e$)에 $T_P(e)$로 주입하면서, $P$는 새로운 학습 연산자가 아니라 쓰기 MLP에 덧셈 편향(Level-0 additive bias)을 주입하는 데 그쳤다.
   - **(결함 2) 1차 휴리스틱 쓰기 대 2차 정밀도(RLS/FWL)의 조건수 병목**: B-005의 행동 기저 $[1, a, a^2, a^3]$는 $[-0.65, 0.65]$에서 조건수 $\kappa = 630.25$, $\mathrm{Corr}(a, a^3) = 0.9165$를 갖는다. 읽기 야코비안과 단절된 1-pass 휴리스틱 Delta 쓰기는 2차 공분산 역행렬($\Sigma_t$) 부재로 단순 Ridge 대비 19배~75배의 오차 격차를 구조적으로 피할 수 없다. 반대로, **단일 사실 궤적의 $a=0$ 중심화 + 온라인 2차 정밀도(Frisch-Waugh-Lovell 직교화)**는 인간 지정 `Pair` 손실 **없이도** 배치 Ridge와 $2.4 \times 10^{-16}$ 정밀도로 일치하는 인과 행동 효과를 복원한다(`exp01 check_1a`).
   - **(결함 3) 프로베니우스 노름 절단($\|D\|_F \le 2$)에 의한 직교 보존 붕괴**: B-002~B-008의 노름 투영은 B-003에서 최대 79.4% 발동했으며, 직교 키 $k_1 \perp k_2$ 1회 쓰기만으로도 기존 기억 진폭을 $29.29\%$ 훼손하고 4회 쓰기 후 $2.0 \to 0.707$로 감쇠시킨다(`exp01 check_1b`).
   - **(결함 4) 덧셈 편향(Level-0) 대 부호-불변 연산자/부분공간 계량(Level-1)**: B-006의 반대 부호(Opposite) 세계 실패는 부모가 **부호가 고정된 점 추정치(편향)**로 작동했기 때문이다. 부모 지식을 **영평균 대칭 사전분포를 갖는 실행 가능 연산자 기저 또는 양의 정부호(PSD) 계량 텐서**로 전환하면, 정렬($+b$)과 반대($-b$) **양쪽 모두에서 동일한 긍정적 전이**가 수학적으로 성립한다(`exp01 check_1c`: 균형 Aligned+Opposite에서 Level-0 순손실 $-0.616$ 대 Level-1 순이득 $+0.567$).
   - **(결함 5) 환경 계약의 SNR 붕괴 및 정적 느린 가중치 천장**: 원본 Astra 001의 F1 방정식(0.10 행동 이득 + 차분 $g_2(a)-g_2(a/2)$)은 3세대 행동 효과 분산 자체가 `0.000771`로 붕괴하여 관측·잠재 잡음에 매몰됨을 실측으로 확인했다(`exp06`). 또한 고정된 느린 가중치와 16×16 행렬 하나로는 학습 연산자 자체가 구조적으로 성장할 수 없다.
2. **B-008 결정**: 아직 전체 DEV가 실행되지 않은 B-008은 **실행 보류 및 주 연구 경로 제외**를 권고한다. 2-step `tanh` 읽기에서 행렬 보간 $gC^{(P)}+(1-g)C^{(0)}$는 비볼록 장벽을 만들며(`exp01 check_1d`: 양 끝점 손실 `0.0`, 중점 `0.1217`), 드리프트 지배 NLL 게이트는 반대 세계에서도 16스텝 시점 $40.4\%$ 확률로 유해 부모를 선호한다. 무엇보다 완벽한 오라클 게이트조차 반대 부호에서 기껏해야 `Blocked` 수준 방어에 그쳐 근본 병목을 해결하지 못한다.
3. **신규 기초 이론 및 차세대 선정**: 지능 발전의 근본 단위를 **실행 가능 인식적 연산자(Executable Epistemic Operator, EEO)**로 재정의하고, 지식-학습 결합의 **4단계 위계(Level 0~3)**와 **이중 폐포 학습 원리(Dual-Closure Learning)**를 정식화했다. 서로 다른 계산 원리에 기반한 세 후보 **N1 (`DC-OPL`: 연산자 승격 + NIG 4-모델 BMA + Parent-OFF 컴파일)**, **N2 (`SR-PGM`: 부호-불변 PSD 계량 경사 흐름)**, **N3 (`H-NSPCE`: 연속-기호 동형 프로그램/학습기 공동 진화 + 형식 커널)**를 설계했다.
4. **CPU 검증 핵심 실증 (`exp02`~`exp05`)**:
   - **N1 (`DC-OPL` + NIG 4-모델 BMA, `exp02` 24개 독립 root)**: 2세대에서 Aligned(12/12승) **및 Opposite(12/12승, `Copy`는 0/12승 붕괴!) 모두에서 `Blocked`를 100% 상회**(`0.02737` vs `0.05126`), 부모 완전 삭제($g_{\text{read}}=0$) 컴파일 자녀도 24/24승(`0.01760` vs `0.03956`), **조부모 완전 삭제 후 3세대 매개 성장**에서도 `Blocked`(24/24승), `Blocked-K2`(23/24승), `Child-Swap`(23/24승)을 압도했다(`0.03772` vs `0.08160`/`0.06136`/`0.08951`). 또한 미지 분산 IID Null 자동 억제, 좌표 변환 학습 동치($2.22\times 10^{-15}$ vs SGD $0.8337$), 비세대 연속 생애 방향성 가소성 복원(직교 영역 망각 0), D-최적 능동 탐구(12.6× MSE 절감)를 검증했다.
   - **N1 vs N2 이론적 분리 (`exp03`)**: 깊은 비선형 합성(Regime A)에서는 **N1이 N2를 4.1배 압도**하고, 직교 파라미터 회전 대칭(Regime B)에서는 **N2가 N1을 65배 압도**하는 정확한 적용 경계를 입증했다.
   - **N1 PyTorch FP64 게이트 (`exp05`)**: 1,121개 느린 파라미터의 `DCOPLCoreNIG`가 3세대 방향 AD vs FD 오차 `8.994e-12`(상대 `3.658e-9`), `Blocked`==`Zero` 패리티 `0.0`, 질의 불변, 부모 삭제 독립 실행 `0.0`, 미래 정보 누출 `0.0`으로 `MECHANISM_PASS`를 통과했다.
   - **최종 선정**: **N1 (`DC-OPL-Core`)을 Phase 1 주 구현 후보**로, **N2 (`SR-PGM`)를 병렬 원리 분리 비교군**으로 선정하고, **N3 (`H-NSPCE`)를 Phase 3 형식 지식(P18-F)·FKC 장기 경로**로 배치한다.

---

## 1. 연구 권한, 원자료 감사 및 미확보 자료 명세

### 1.1 인계 점검 및 확보 원자료 원장
본 연구는 2026-11-27 KST 기준으로 GitHub `9terry-student/ProtoMind-Growth`(`research/protomind-next` 브랜치), Google Drive, 로컬 `G:\내 드라이브\ProtoMind-Archive` 및 `ProtoMind Astra 독립 연구 001`을 직접 점검했다.

- **중단된 Astra 002 잔여 자료 점검 결과**: 로컬 작업공간, `ProtoMind-Research`, `ProtoMind Astra*`, Google Drive 최근 수정 파일(`2026-11-26T15:00:00Z` 이후) 및 Git 원격 브랜치 전체를 검색한 결과, Astra가 사용량 한도 도달 전에 저장한 002 초안·학술 메모·중간 분석 파일은 존재하지 않음을 확인했다. 따라서 접근 불가능한 미완성 내부 분석을 일절 추정하지 않는다.
- **수식 원본 확보 확인**: 기존 ChatGPT 보고서들(`B-001`, `B-003 Handover`)은 Google Docs 텍스트 추출 과정에서 Astra 001 보고서의 일부 수식이 손실됐다고 기록했다. 본 연구는 Drive 원본 `1qAl07P2aJvLYeI_Hvpl3jtmHZWBNr37T`의 실제 MIME 타입이 `text/markdown`임을 확인하고 원본 바이트(98,698 bytes)를 그대로 내려받아 **단 하나의 수식 손실도 없이 Astra 001의 원 방정식(후보 A·B·C, F1·F2, 명제 1·2, DCI 식 전부)**을 직접 확인했다.

| 구분 | 원자료 출처 | 확인 판본 / SHA-256 (앞 16자) | 확보 범위 |
|---|---|---|---|
| 연구헌장 P01–P18 | Drive `1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk` (`RESEARCH_CONSTITUTION.md`) | `4e9029e3130c88f6` (39,574 B) | 전문 직접 열독 |
| 장기 마스터플랜 | Git `research/protomind-next` `docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md` | HEAD `eef2c55a8c11110c` | 전문 직접 열독 (P01–P17) |
| Astra 최초 기초연구 001 | Drive `1qAl07P2aJvLYeI_Hvpl3jtmHZWBNr37T` (`...RESEARCH_001_KO.md`) | `3451ba825ca03cae` (98,698 B) | 전문 직접 열독 (수식 손실 0) |
| Astra CPU 수학검증 | Drive `1Lj0d9ZNZJPbBeXSFLxMOIkYDEt7tKeC0` (`check_math.py`) | `66381a8ba62bf484` (2,923 B) | 열독 및 로컬 CPU 재실행 완전 일치 |
| PM-ASTRA 실험 기록 | Git `docs/protomind-next/PM_ASTRA_B_001~008*.md` (8개 문서) 및 `PM_NEXT_000_RESEARCH_DIRECTION_KO.md` | 최신 HEAD `eef2c55a8c11110cfa8f55550d908e91d746896c` (이후 추가 커밋 없음 확인) | 전 문서 직접 열독 |

### 1.2 미확보 원자료 목록 및 감사 한계 (P13 실험적 정직성)
아래 자료들은 Git 기록에 명시된 대로 **ChatGPT 대화 내 로컬 다운로드 산출물로만 제공**되었으며, Git 저장소·Google Drive·로컬 아카이브 어디에서도 검색되지 않았다(Drive에서 검색된 `B_003`~`B_008` 파일은 전부 별개 트랙인 `Track B Inquiry 003~008` 및 `ContraMamba stage196` 파일로 PM-ASTRA와 무관함).

| 미확보 파일명 | Git 보고 SHA-256 (참고) | 본 연구에서 필요한 이유 및 미확보로 인한 해석 한계 |
|---|---|---|
| `PM_ASTRA_B_003_RESULTS.zip`, `ProtoMind_PM_ASTRA_B_003.zip` | `06a60bcd...` / `26a945cc...` | B-003 24개 체크포인트의 실제 특이값 스펙트럼, 프로젝션 발동 분포, root별 분산 직접 재계산 불가 |
| `PM_ASTRA_B_004_RESULTS.zip` 및 **B-004 결과 요약 문서 부재** | Git 미기재 (`11cde51a` 계약 후 `cdfb8141` B-005로 직행) | **중요 감사 발견**: B-004는 원시 ZIP뿐 아니라 Git 내 결과 보고 문서도 누락되어 `Copy vs Hybrid` 정량 수치를 독립 감사할 수 없음 (프롬프트와 B-006 서술 요약에만 의존) |
| `PM_ASTRA_B_005_RESULTS.zip`, B-005 감사·동결 진단 JSON/체크포인트 | `182bb85a...` / `d34b0f86...` / `0d1b42ab...` | Pair 손실 하에서 형성된 $C$의 유효 랭크, 읽기/쓰기 야코비안 정렬 및 Ridge 대비 19× 잔차 원인 직접 프로빙 불가 |
| `PM_ASTRA_B_006_RESULTS.zip`, `PM_ASTRA_B006_FROZEN_PROBE.json` 및 소스 | `32d930f2...` / `31322be8...` / `a2230291...` | Drive Shared에서 `Exact(0.000897)`가 `Blocked(0.000714)`보다 악화된 root별 분산 및 $T_P(e)$ 노름 직접 측정 불가 |
| `PM_ASTRA_B007_EVIDENCE_PROBE.json` 및 소스 | `2bbc6aae...` / `fa359684...` | B-007 prequential NLL 게이트의 시점별 $g_t$ 궤적과 실제 분산 직접 확인 불가 |
| `ProtoMind_PM_ASTRA_B_008.zip`, `PM_ASTRA_B_008_CPU_SMOKE_RESULTS.zip`, `PM_ASTRA_B_008_Kaggle.ipynb` | `d913c642...` / `9e1eabfe...` / `ab89a39a...` | B-008의 정확한 경사 차단 경계 및 shadow forward 구현 코드 직접 감사 불가 |

> **원칙 준수**: 위 미확보 자료의 내부 수치를 추정하지 않는다. 본 연구의 기존 실험 분석은 **Git에 SHA-256 및 요약 수치가 확정 기록된 증거**와 **직접 실행 가능한 수학적 분석·독립 CPU 재현 실험**만을 구분하여 사용한다.

---

## 2. PM-ASTRA B-001~B-008의 독립 재검토 및 5대 수학적 결함 (Q1·Q2)

### 2.1 Q1: 현재 PM-ASTRA에서 실제로 학습되는 것은 무엇인가?

B-001~B-007의 누적 증거를 시간순으로 교차 대조하면, Fast-weight 행렬 $C \in \mathbb{R}^{16\times 16}$이 실제로 저장한 내용은 **환경의 일반 법칙이나 새로운 학습 방법이 아니라, 목적함수와 쓰기 제약에 따라 다음 세 단계로 제한된 저차원 상태량**이었다:

1. **B-001 (Global Write + NLL)**: 평균 $\rho \approx 0.61\text{–}0.67$, 32스텝 직접 잔존 계수 $\prod \rho_t \approx 0.00001\text{–}0.00049$, 부모 행렬 특이값 참여비율(유효 랭크)이 **Drive `1.0123`, Switch `1.2801`**이었다. 즉 $16\times 16$ 행렬은 사실상 **최근 2~3스텝의 자기회귀 관측 편차를 담는 랭크-1 단기 적응 상태**로 붕괴했다.
2. **B-002~B-004 (Delta Write + NLL)**: 기억 보존과 관측 NLL은 개선되었으나(B-003 Drive `related -1.142` vs `wrong +1.359`), **행동 효과 MSE는 Drive와 Switch 모두 0-대비 기준선보다 나빴다**(B-003 Drive `0.001058` vs zero `0.000759`; Switch `0.006029` vs `0.005281`). 이는 $C$가 **행동 개입 인과 법칙**이 아니라 **에피소드별 드리프트·평균 수준에 유리한 관측 통계량**을 주로 저장했음을 뜻한다.
3. **B-005~B-006 (Delta Write + 인간 지정 Pair 손실)**: Pair 손실($\lambda=25$)을 강제한 뒤에야 $C$가 **제한적 내용 특이적 행동 효과 표현**을 형성했다(관련 vs 오답 행렬 교체 시 8/8 우위, 부호 일치율 `69.0%/88.5%` $\to$ `28.1%/15.4%`). 그러나 (i) 동일 경험의 단순 선형 **Ridge 대비 여전히 Drive 19배(`0.000929` vs `0.000049`), Switch 2배(`0.003432` vs `0.001677`) 열세**였고, (ii) B-006 동결 개입에서 부모 $P$는 정렬 세계에서만 유리하고 반대 부호 세계에서는 `zero`보다 해로웠다(Drive 반대 `related 0.001095` vs `zero 0.000880`; Switch `0.004887` vs `0.004529`). 이는 $P$가 **새로운 학습 방법**이 아니라 **부호가 고정된 1비트 수준 편향 신호**로만 쓰기 네트워크에 전달되었음을 실증한다.

**수학적·기능적·인과적 5분류 판별 기준 (Q1 해법)**: 내부 상태 $K$가 무엇을 형성했는지는 표현 노름이나 랭크가 아니라 다음 다섯 인과 시험으로 구분한다:
- *일시적 적응 상태*: 동일 법칙의 독립 에피소드(prefix/suffix 분리)로 이식 시 이득 소멸.
- *관측 예측 통계량*: 관측 NLL은 개선되나 동일 숨은 상태 행동 대비 $\Delta(h; a, a')$ 오차가 0-대비 이하로 내려가지 않음.
- *내용 특이적 환경 관계(법칙)*: 독립 에피소드·미관측 행동 대비에서 관련 $K$ > 오답/무관/Sham $K$가 성립하고 복원 시 재현.
- *기능적 계산 구조(재사용 연산자)*: $K$를 다른 입력 도메인이나 합성 함수의 내부 호출자로 결합할 때 미경험 조합 오차 감소.
- *새로운 학습 연산자(학습 능력 발전)*: $K$가 **읽기($g_{\text{read}}=0$)에서 제거**된 상태에서 후속 학습자의 **표본 효율(학습곡선 AUC)과 부호-불변 획득 속도**를 높이고, 그 산출물 $K_2$가 다시 $K_3$의 학습을 가속하며, 규칙만 독립 가족에 이식해도 적응 곡선이 개선됨.

### 2.2 Q2: 최초 후보 B 핵심 가정의 비판 및 5대 수학적 결함 증명

후보 B의 핵심 가정은 *"추론에 쓰이는 선형 연산자 $T_P(x) = x + Px$를 쓰기 네트워크 입력 $[e, T_C(e), T_P(e)]$에 함께 넣으면 부모 지식이 새로운 경험의 해석 방식과 학습 능력을 발전시킨다"*는 것이다. **실제 실험 증거와 수학적 분석 결과, 이 가정은 필요조건은 일부 겨냥했으나 충분조건으로서는 근본적으로 불충분하며, 다음 5대 구조 결함을 안고 있다.**

#### 결함 1: 상태 섭동($T_P(e)$)과 학습 연산자 변환($\mathcal{L}_P$)의 타입 혼동 및 좌표계 충돌
후보 B에서 행렬 $P$는 추론 시 상태-행동 표현 $r_j \in \mathcal{X}_{\text{read}}$(입력 $[h_t, a_t]$의 변환)에 작용하도록 학습되지만, 쓰기 시에는 5성분 경험·오차 표현 $e_t = \tanh W_e[h_t, a_t, o_{t+1}, \mu_t, \log\sigma_t] \in \mathcal{X}_{\text{write}}$에 **동일 행렬 $P$를 그대로 곱한다**.
- **좌표-의미 단절**: $\mathcal{X}_{\text{read}}$와 $\mathcal{X}_{\text{write}}$는 수학적으로 다른 공간이다. 느린 가중치 $(W_x, W_e, W_r, W_u)$가 이 두 공간을 동일한 $16\times 16$ 행렬의 공유 부분공간에 강제로 정렬시키려 하면, 읽기 표현력과 쓰기 조건화가 서로 간섭한다.
- **결과**: B-006 Shared Drive에서 `Exact(0.000897)`가 부모를 아예 차단한 `Blocked(0.000714)`보다 **25.6% 더 나빠진 현상**은, $T_P(e)$ 채널이 매 쓰기 스텝마다 고분산 섭동을 주입해 $u_t, k_t, v_t$의 안정적 추정을 교란했기 때문이다.

#### 결함 2: 1차 휴리스틱 쓰기 대 2차 정밀도(RLS/FWL)의 조건수 병목 (B-005 19×~75× 격차 해명)
B-002~B-008의 Delta Write $D = C + (1-\rho)(2v - Ck)k^\top$는 실제 예측 손실의 정확한 기울기 $\nabla_C \ell_t$가 아니라, 2층 `tanh` MLP가 생성한 임의 벡터 $v, k$를 사용한다. 더 근본적으로, **공분산 역행렬(2차 곡률/정밀도 $\Sigma_t$)이 부재**하다.
- **정리 1A (조건수 병목 및 단일 궤적 FWL 복원 — `exp01 check_1a` 실증)**:
  B-001/B-005의 Drive 지원 행동 분포 $a \sim \mathrm{Uniform}[-0.65, 0.65]$에서 기저 $[1, a, a^2, a^3]$의 모집단 공분산 고유값은 $[0.001619, 0.01555, 0.1500, 1.0201]$이며, **조건수는 $\kappa = 630.25$**, $\mathrm{Corr}(a, a^3) = 0.9165$에 달한다.
  B-005와 동일한 Drive 동역학 64개 법칙 × 32 사실 전이(**인간 지정 `Pair` 손실 0**)에서 비교한 결과:
  - `Zero-Contrast` 행동 효과 MSE: `0.023534`
  - 최적화된 1-pass key-normalized Delta Rule(정확한 잔차 사용에도 불구): `0.005544`
  - **단일 사실 궤적 온라인 2차 RLS (Sherman-Morrison, $O(d^2)$)**: **`0.002704`** (Batch Ridge와 최대차 **`2.43e-16`**, 1-pass Delta 대비 **2.05× 우월**; 쓰기 MLP 근사 오차까지 합산된 B-005의 19×~75× 열세 원인을 정량 규명).
- **함의**: B-005에서 `Pair` 손실이 필요했던 이유는 환경이 분기 포크를 요구해서가 아니라, **1차 휴리스틱 쓰기가 드리프트 $f_0(h_t)$와 소진폭 행동 효과 $\Delta f(h_t, a_t)$를 직교 분리하지 못했기 때문**이다. 정확한 $a=0$ 중심화와 2차 공분산 역행렬(Frisch-Waugh-Lovell 직교화)을 사용하면 **단일 사실 궤적만으로** 인과 행동 효과를 복원할 수 있다.

#### 결함 3: 프로베니우스 노름 절단($\|D\|_F \le 2$)에 의한 직교 기억 보존 파괴
B-002에서 도입된 $C^+ = D / \max(1, \|D\|_F / 2)$는 B-003에서 최대 **79.4%**의 쓰기 스텝에서 발동했다.
- **반례 1B (`exp01 check_1b`)**: 서로 직교하는 단위 키 $k_1 \perp k_2$($\langle k_1, k_2\rangle = 0$)에 대해 $\|C_1\|_F = 2.0$ 상태에서 $k_2$를 쓰면 $\|D\|_F = 2\sqrt{2} = 2.8284$가 되어 전체 행렬이 $1/\sqrt{2}$로 축소된다. 그 결과 무관한 직교 기억 $\|C k_1\|$이 단 1회 쓰기에서 **$2.0 \to 1.4142$ ($29.29\%$ 손실)**, 4회 직교 쓰기 후 **$0.7071$ ($64.6\%$ 손실)**로 붕괴한다. 즉 B-002~B-008은 키-선택적 직교 보존 가정 자체를 스스로 파괴하고 있었다.

#### 결함 4: 덧셈 편향(Level-0) 대 부호-불변 연산자/부분공간 계량(Level-1) (B-006 반대 부호 실패 정리)
- **정리 1C (`exp01 check_1c`)**: $d=8$ 공간에서 부모 방향 $e_1$에 대해 신규 법칙이 정렬($+e_1$), 반대($-e_1$), 직교($+e_2$)일 때 $N=3$ 소표본 추정을 비교하면:

| 신규 법칙 관계 | `Blocked` (등방 Ridge) | Level-0 덧셈 편향 ($w_0=e_1$, Copy/B-006형) | Level-1 영평균 부분공간 계량 ($M_P = e_1 e_1^\top + \epsilon I$) |
|---|---:|---:|---:|
| 정렬 ($+e_1$) | `0.6654` | `0.0372` (`+0.628`) | **`0.0986` (`+0.567`)** |
| **반대 ($-e_1$)** | `0.6584` | **`2.5192` (`-1.861` 붕괴!)** | **`0.0922` (`+0.566` 동일 가속!)** |
| 직교 ($+e_2$) | `0.6694` | `1.2969` (`-0.628`) | `0.9826` (`-0.313`, NIG BMA 적용 시 `≈0` 회수) |
| **균형 정렬+반대 평균** | `0.6619` | **`1.2782` (순손실 `-0.616`)** | **`0.0954` (순이득 `+0.567`, 6.9배 개선)** |

B-006의 독립 훈련 모델에서도 정렬/반대 민감도가 나타난 것은 놀라운 현상이 아니다. 고정된 쓰기 MLP에 $T_P(e)$를 넣으면 $P$의 부호 편향이 그대로 쓰기 방향에 전사되므로, **부호가 뒤집힐 때 구조적으로 음의 전이가 발생**할 수밖에 없다.

#### 결함 5: 평가 환경 계약의 SNR 붕괴 및 정적 메타학습기의 표현 천장
- **환경 계약 결함 실측 (`exp06`)**: Astra 001의 원본 F1 식($v' = 0.55v - 0.18\tanh q + 0.25g_i(a)$, $q' = \tanh(q+0.4v')$)을 24개 root에서 직접 실행한 결과, 3세대 $g_3(a)=c[g_2(a)-g_2(a/2)]$의 **0-대비 전체 분산 자체가 `0.000771`**(RMS `0.0278`)로 관측·잠재 잡음(`0.02` + 미관측 $v_t$) 수준까지 붕괴하여, 정확한 2차 베이즈 학습기조차 3세대에서 0-예측을 이기지 못했다(`Blocked 0.000917` > `Zero 0.000771`). 더욱이 1세대 $g_1(a)=sa$는 단순 선형이라 기본 기저에 이미 중복되어 있어, 1세대 지식이 비선형 계산 복잡도를 낮추는 진짜 재귀 시험장이 되지 못했다.
- **경쟁 가설 종합 판정 (Q2 목록 전체 대조)**:
  - *주원인 (직접 입증)*: **지식과 학습 규칙의 타입/표현 분리 부족**, **1차 휴리스틱 쓰기 및 2차 정밀도 부재**, **부호-불변 연산자/계량 및 노이즈-무가정 적용범위(NIG) 추론 부재**, **노름 절단 간섭**, **환경 SNR·비자명성 계약 결함**, **최초 후보 B 이론의 정적 쓰기 인터페이스 한계**.
  - *부분 요인*: **학습 목적함수(NLL의 드리프트 희석)** — 단, 인간 `Pair` 손실이 아니라 구조적 직교화(FWL)로 해결 가능; **세대 경계·고정 창 제약** — 연속 생애(Q6)로의 확장을 가로막는 제약.
  - *주원인이 아님*: 단순 파라미터 수 부족(1,121~1,783개 파라미터의 N1이 3,507개 B-005보다 훨씬 정밀) 또는 단순 훈련 스텝 부족.

---

## 3. B-008에 대한 독립 연구 결정 (Section 13)

- **최종 결정**: **B-008 전체 DEV 실행(40 jobs, 1,766,400 전이)을 수행하지 않고 보류·주 연구 경로에서 제외(`HOLD / EXCLUDED`)한다.** (이미 구현된 CPU Smoke 및 문서는 역사적 기록으로 보존한다.)
- **판별 가능한 경쟁 가설 분석**: B-008은 오직 *"B-006의 유해한 덧셈 편향 쓰기를 단일 스칼라 prequential NLL 게이트 $g=\sigma(\sum(\text{NLL}_0 - \text{NLL}_P))$로 혼합할 때 반대 부호 피해를 완화할 수 있는가"*라는 국소 패치 가설만 판별할 수 있다.
- **제외를 뒷받침하는 4대 수학적·실험적 근거**:
  1. **비볼록 행렬 보간 장벽 (`exp01 check_1d`)**: B-008의 핵심 식 $C_{\text{next}} = g U(C, e, P) + (1-g) U(C, e, 0)$는 2-step `tanh` 읽기에서 볼록성을 만족하지 않는다. `exp01`에서 구성한 정확한 2×2 반례($C_A = \begin{pmatrix}0&2\\2&0\end{pmatrix}$, $C_B = -C_A$)는 양 끝점 모두 손실 `0.000000`이지만, $g=0.5$ 중점 $C_{\text{mid}} = 0$은 손실 **`0.121665`**로 붕괴한다.
  2. **드리프트 지배 NLL 게이트의 심각한 신호 지연 (`exp01 check_1d`)**: B-005에서 이미 관측 NLL이 드리프트와 잡음($\sigma \approx 0.22$)에 압도됨이 드러났다. 반대 세계에서 행동 오차 차이 RMS `0.03` 조건을 2,000회 모의한 결과, B-008의 스칼라 NLL 게이트는 **4스텝에서 46.7%($\bar g=0.491$), 8스텝에서 44.3%($\bar g=0.484$), 16스텝에서 40.4%($\bar g=0.467$), 32스텝에서도 33.7%($\bar g=0.434$)** 확률로 오히려 유해한 부모를 선호($g>0.5$)한다.
  3. **상한선의 한계**: B-008에 신탁(oracle) 수준의 완벽한 이진 게이트 $g \in \{0, 1\}$를 주더라도, 반대 부호 세계에서의 이론적 최선은 단지 $g=0$(`Blocked` 수준 방어)뿐이다. 반면 본 연구의 **N1(`DC-OPL`)과 N2(`SR-PGM`)는 반대 부호 세계에서도 `Blocked`를 압도하는 긍정적 전이**를 달성한다(`exp02` 12/12승, `exp06` 75%승).
  4. **근본 병목 미해결**: B-008은 19× 추정 격차, 노름 절단, 인간 지정 `Pair` 손실 의존, 그리고 3세대 재귀 학습 연산자 부재($K_1 \to L_2 \to K_2 \to L_3$) 중 어느 것도 해결하지 못한다.

---

## 4. 최초 Astra 후보 A·B·C의 독립 재평가 (Section 5)

| 최초 후보 (Astra 001) | 실증·이론적 강점 (계승 대상) | 근본 한계 및 반증 근거 (폐기 대상) | Neon 재평가 판정 |
|---|---|---|---|
| **후보 A** (OMEGA 슬롯 + 장기 구조 신용) | 모듈 단위 출처·의존 DAG·개입 감사(P17 유리), 장기 지연 신용의 필요성 정식화 | kNN $R^2$/잔차 SVD 발생기는 저에너지 인과 신호를 놓침(Astra 자체 반례); OMEGA v2.2 S4a에서 LIVE KO가 NLL을 오히려 개선(`-0.046~-0.050`); 이산 REINFORCE 분산 폭증 | **원리 부분 계승** (명시적 실행 연산자 객체와 P17 원장만 계승; SVD/REINFORCE 발생기 폐기) |
| **후보 B** (Fast-Weight $C$ + 쓰기 조건화 $T_P(e)$) | 다세대 연속 미분 경로, 부모 읽기($g_r$) vs 쓰기($g_w$)의 명확한 인과 분리 계약 | 5대 수학적 결함(§2.2) — B-001~B-007에서 반복 `FALSIFIED_DEV`/`INCONCLUSIVE`; 덧셈 편향, 1차 휴리스틱 쓰기, 정적 느린 가중치 천장 | **근본적 재설계 (N1/N2로 대체)** — 인과 분리 검증 계약만 계승 |
| **후보 C** (예측 프로그램 $p$·갱신 프로그램 $u$ 공동 합성) | 추론과 학습의 명시적 분리, 재사용 라이브러리 $\Lambda$, P17 투명성 및 P18-F 형식 검증 직결 | 32개 무작위 DAG 샘플링 + 3-step SGD는 연속 비선형 동역학에서 조합 탐색 붕괴; 구문적 압축 $\ne$ 미래 학습 촉진(`exp04` 반례) | **장기 핵심 원리 채택 및 재설계 (N3)** — 연속 발견 $\to$ 기호 증류 + 인식적 추상화 효용으로 혁신 |

---

## 5. 외부 학술 문헌 심층 조사 및 신규성 경계 (Section 6)

단순 인용을 배제하고 핵심 수식·알고리즘·검증 범위를 확인한 뒤, 본 연구와 기존 문헌의 경계를 **5개 범주**로 엄격히 분리한다.

### 5.1 핵심 문헌별 수식·알고리즘·한계 대조표

| 문헌 계열 | 핵심 수식 / 알고리즘 | 기존 연구에서 실증된 능력 | ProtoMind(FKC/재귀 성장) 관점의 미해결 한계 |
|---|---|---|---|
| **SRWM / Fast Weights** (Schlag 2021; Irie et al., ICML 2022) | $[y_t, q_t, k_t, \beta_t] = \mathrm{SRWM}(x_t, W_{t-1})$, $W_t = W_{t-1} + \beta_t (v_t - W_{t-1}k_t)k_t^\top$ | 자기생성 학습률·키·값으로 few-shot 및 ProcGen 적응 | 고정 느린 투영 및 1차 rank-1 델타; 부모 제거 독립 재귀 전이 및 P17 인과 검증 미수행 |
| **Gated DeltaNet / DeltaProduct** (Sarrof 2024; Yang et al. 2024/2025) | $T_t = \prod_{j=1}^{n_h}(I - \beta_{t,j} u_j v_j^\top)$, 음의 고유값 허용으로 패리티·군(group) 상태 추적 | 선형 RNN의 양의 고유값 한계 돌파, 형식 상태 추적 개선 | 시퀀스 언어/상태 추적 아키텍처; 지식 $\to$ 신규 학습 연산자 생성 및 반례 가설 수정 미다룸 |
| **TTT-Linear/MLP & Titans / MIRAS / Nested Learning** (Sun 2024; Behrouz et al. 2024–2025) | $\ell_t(W) = \frac{1}{2}\|f(k_t; W)-v_t\|^2$, $W_t = W_{t-1} - \eta \nabla \ell_t$; Titans 놀라움 모멘텀 $S_t = \eta_t \odot S_{t-1} - \theta_t \nabla \ell_t$; MIRAS 4기둥(구조·편향·보존·학습기) 및 다중 시계 Continuum Memory(Hope) | 16k+ 장문맥 테스트타임 학습, 옵티마이저의 연상 기억 통합 해석 | 대부분 언어/시퀀스 예측에 초점; 미지 노이즈/Null 기각, 부호-불변 부모 제거 재귀 매개($K_1 \to L_2 \to K_2 \to L_3$) 미검증 |
| **Mesa-Optimization & RLS Mesa-Layer** (von Oswald et al., 2023–2024) | 선형 어텐션의 내재적 경사하강($W_1 = \eta \sum y_i x_i^\top$) 및 Sherman-Morrison $O(d^2)$ 재귀 최소제곱(RLS) 메사층 | 순전파 내부 2차 능형/RLS 최적화의 암시적·명시적 구현 | 단일 태스크 인컨텍스트 회귀 중심; 발견된 법칙의 독립 연산자 컴파일 및 차세대 RKHS 승격 없음 |
| **Preconditioned Meta-Learning** (MT-Net 2018; Meta-Curvature 2019; WarpGrad 2020) | $\theta' = \theta - \alpha M_\psi \nabla_\theta \mathcal{L}(\theta)$ (텐서곱 곡률 $M$ 또는 좌표 왜곡층) | 빠른 경사 적응을 위한 고정 메타 곡률 학습 | 곡률 $M_\psi$가 메타훈련 후 **고정(static)**; 생애 중 획득한 개별 지식 $P$에 동적 종속하는 $M(P)$ 및 재귀 성장 미탐구 |
| **DiscoRL & VSML / Self-Referential FME** (Kirsch & Schmidhuber 2021–2022; Oh et al., *Nature* 2025) | DiscoRL: 메타망 $\eta$가 비사전정의 보조 예측 타깃을 생성해 내루프 갱신; VSML: 변수 공유 순환 메시지 전달; FME: 적합도 단조 자원 배분 $F(\phi_i)\ge F(\phi_j)\Rightarrow C(\phi_i)\ge C(\phi_j)$ | 인간 설계 RL 규칙(PPO/MuZero류)을 능가하는 학습 규칙 자동 발견(Disco103) | 대규모 외부 환경군 보상 메타최적화에 의존; 비언어 과학 이론 창조·경쟁 가설 판별·단일 생애 지식 재귀와는 별도 문제 |
| **Loss of Plasticity & RIMs** (Goyal ICLR 2021; Dohare et al., *Nature* 2024) | Continual Backprop(저활용 뉴런 확률적 재초기화); RIMs(희소 경쟁 어텐션 독립 모듈) | 장기 비정상 연속 학습에서 가소성 상실 진단·완화, 모듈 OOD 강건성 | 확률적 재초기화는 반증된 방향의 정밀 식별이 아님; 모듈이 다음 학습 연산자를 합성하지 않음 |
| **Online Natural Gradient / Kalman Continual Learning** | $\Lambda_t = \Lambda_{t-1} + J_t^\top R_t^{-1} J_t$, $\mu_t = \mu_{t-1} + \Lambda_t^{-1} g_t$ | 정밀도 행렬 기반 파국적 망각 억제 및 베이지안 온라인 적응 | 고정 파라미터 공간 내 사후 갱신에 국한; 새로운 연산자 차원 승격 부재 |
| **DreamCoder & Stitch** (Ellis 2021; Bowers 2023) | Wake(신경 탐색)-Sleep(구문적 MDL 압축 $\Delta L_{\text{syntax}}$로 라이브러리 $\Lambda$ 추상화) | 기호 프로그램 합성 및 라이브러리 누적 압축(Stitch 3~4자릿수 가속) | 구문적 빈도 압축은 미래 학습 효율($V_{\text{form}}$)과 불일치(`exp04` 반례); 연속 잡음 동역학에서 취약 |
| **Causal Rep. Learning & Active Inquiry** (Foster DAD 2021; Buchholz/Lachapelle 2023–2024; Geiger DAS 2024; Schmidhuber 2010; Friston EFE) | DAD 상각 기대정보이득 $\mathcal{I}_T(\pi_\phi)$; 압축 진전 $\Delta C$; EFE = 인식적 가치(KL) + 실용적 가치; 개입 기반 인과 식별성 | 능동 실험 설계, 분산 정렬 인과 검증, 잡음 기피 호기심 | 사전 생성모형(DAD) 또는 인간 지정 후보공간 가정; 자율적 개념·가설 공간 확장 자체는 미해결 |
| **Gödel Machine & Darwin Gödel Machine** (Schmidhuber 2003; Sakana 2025) | 형식 증명 통과 시 자기코드 전면 재작성 / 진화적 경험 검증 기반 코드 변이 | 전역 점근 최적성 정리(이론) / 코딩 에이전트 경험적 자기개선(DGM) | 정지문제·괴델 불완전성·공리 상한으로 순수 형식 자기증명 불가; DGM은 사전학습 LLM·인간 코드 생태계 의존(Cold Start 비언어 Core 아님) |

### 5.2 지식 출처의 5단계 엄격 구분
1. **이미 알려진 수학·알고리즘 원리**: Sherman-Morrison RLS(von Oswald 메사층 포함), Conjugate Normal-Inverse-Gamma(NIG) 베이즈 선형모형 및 BMA, Frisch-Waugh-Lovell 직교화, PSD 전처리 경사하강(Meta-Curvature/자연기울기), D-최적 실험 설계, Wake-Sleep 기호 추상화.
2. **기존 연구에서 실제 검증된 능력**: 2차 RLS의 1-pass 회귀 수렴, NIG의 노이즈 척도 불변 모형 선택, DiscoRL의 보상 기반 RL 규칙 메타발견, Continual Backprop의 가소성 유지, DreamCoder/Stitch의 기호 라이브러리 압축.
3. **ProtoMind에 적용하는 새로운 연구 가설**: (i) 단일 궤적 NIG 4-모델 BMA가 인간 `Pair` 손실 없이 행동 인과 효과를 복원하고 IID Null을 자동 기각하는지, (ii) 부모 연산자를 영평균 대칭 기저로 승격한 뒤 불확실성 가중 내부 컴파일로 부모를 삭제해도 3세대 재귀 매개($K_1 \to L_2 \to K_2^{\text{inline}} \to L_3 \to K_3^{\text{inline}}$)가 성립하는지, (iii) N1(연산자 승격)과 N2(지식-조건부 PSD 계량)의 적용 영역이 실제로 분리되는지.
4. **기존 연구에서도 미해결인 근본 문제**: 고정된 원시 대수 폐포 $\mathcal{B}$나 문법 $\Lambda_0$ 바깥의 완전히 새로운 수학적 개념·좌표계 발명, 단일 연속 생애 내 메타-최적화기 없는 안정적 자기참조(Gödel/Halting 한계 하에서의 경험적 자기확장), 비언어 환경에서의 자율적 문제 설정과 인류 미지 과학 이론 창조(FKC).
5. **Neon이 이번에 새롭게 정식화한 계산 원리 (기존 원리의 무근거 결합이 아닌 수학적 통합)**:
   - **지식-유도 학습 연산자의 4단계 위계** 및 Level-0(덧셈 편향) 대 Level-1(부호-불변 RKHS/계량 승격)의 정밀 분리.
   - **이중 폐포 학습 원리(`DC-OPL`)**: *(a)* 노이즈-무가정 NIG 4-모델 BMA($\mathcal{M}_0, \mathcal{M}_{\text{base}}, \mathcal{M}_{\text{op}}, \mathcal{M}_{\text{joint}}$) + *(b)* 고유 RMS 표준화 연산자 폐포 승격 + *(c)* 불확실성 가중 내부 기능 컴파일(환경 0회 추가 호출로 $g_{\text{read}}=0$ 독립 재귀 구현)의 단일 미분 가능 결합.
   - **지식-조건부 부호-불변 PSD 계량 (`SR-PGM`)** 및 N1/N2의 **정확한 수학적 분리 정리**(`exp03`).
   - **방향성 혁신-게이트 가소성 복원**(반증된 방향 $\hat{\Phi}_t \hat{\Phi}_t^\top$만 선택적 공분산 복원, 직교 지식 정확 보존, `exp02 check_2e`)과 **인식적 학습-진전 추상화 효용 $\mathcal{U}_{\text{abs}}$**(`exp04`).

---

## 6. 새로운 기초 수학 이론: 실행 가능 인식적 연산자와 이중 폐포 학습 (Section 7 & Q3–Q6)

### 6.1 지능 발전의 근본 단위 (Q5)
수동적 가중치 행렬 $C$나 이름 붙은 슬롯은 "예측에 쓰이는 데이터"일 뿐 "다음 학습을 바꾸는 계산 단위"가 아니다. 본 이론은 지능의 최소 계산 단위를 **실행 가능 인식적 연산자(Executable Epistemic Operator, EEO)**로 정의한다:

$$\mathcal{O}_i = \Big(f_i,\;\; s_i,\;\; \mathcal{D}_i,\;\; \Pi_i\Big)$$

- $f_i: \mathcal{H} \times \mathcal{A} \to \mathbb{R}^{m_i}$: 호출 가능한 순수 함수(독립 실행 컴파일형 또는 명시적 DAG 합성형).
- $s_i = \sqrt{\mathbb{E}_{\text{virt}}[\|f_i\|^2] + \epsilon} > 0$: 고유 진폭 정규화 척도(하위 세대 비선형 폐포의 척도 불변성 보장).
- $\mathcal{D}_i: \mathcal{H} \times \mathcal{A} \to [0, 1]$: 인식적 분산 $\sigma^2_{\text{epi}}(h, a)$ 기반의 적용 가능 영역 및 신뢰도.
- $\Pi_i$: P17 출처 원장(형성 경험 구간 해시, NIG 사후확률 $\pi_m$, 반례 사건, 의존 그래프).

### 6.2 상태 공간, 지식, 추론 연산, 학습 연산의 수학적 정의
- **상태 공간**: 외부 감각-행동 이력 $h_t \in \mathcal{H}$(순환 인코더 $G_\theta$로 압축), 현재 빠른 인식 상태 $\mathcal{S}_t = (G_{xx,t}, g_{xy,t}, y_{\text{sq},t}, n_t)$ 또는 $(w_t, \Sigma_t)$, 결정화된 연산자 라이브러리 $\mathcal{K}_n = \{\mathcal{O}_1, \dots, \mathcal{O}_n\}$($\mathcal{K}_0 = \varnothing$).
- **지식의 수학적 정의**: 사전 고정 개입·환경 분포 $Q$와 계산 예산 $b$ 하에서, $\mathcal{O}$가 **지식**임은 다음 두 기능적 가치 중 적어도 하나가 엄격한 대조군(차단·무관·오답·Sham)을 상회함으로 정의한다(Astra 001의 $V_{\text{use}}, V_{\text{form}}$ 계승·확장):
  $$V_{\text{use}}(\mathcal{O}) = R_Q(\varnothing) - R_Q(\mathcal{O}), \qquad V_{\text{form}}(\mathcal{O}) = \mathbb{E}_{S, Q}\!\Big[R_Q\big(\mathcal{L}(S; \varnothing)\big) - R_Q\big(\mathcal{C}(\mathcal{L}(S; \mathcal{O}))\big)\Big]$$
  여기서 $\mathcal{C}(\cdot)$는 **부모 포인터를 완전히 삭제한 독립 컴파일 연산**($g_{\text{read}}=0$)이다.
- **추론 연산 $\mathcal{I}_n$**: 현재 사후분포 $(w_{\text{BMA}}, \Sigma_{\text{BMA}}, \hat{\sigma}^2_{\text{BMA}})$와 독립 연산자 $\mathcal{O}_n$으로 다음 관측 분포 $p(o_{t+1} \mid h_t, a_t) = \mathcal{N}(\mu_t, \sigma_t^2)$ 및 행동 개입 효과 $\hat{\Delta}(h_t; a, a')$를 산출하는 연산.
- **학습 연산 $\mathcal{L}_n = \mathcal{L}(\mathcal{K}_{n-1})$**: 라이브러리 $\mathcal{K}_{n-1}$이 유도하는 **승격된 재생핵 힐베르트 공간(Induced RKHS)** $\mathcal{H}_n$ 위에서의 NIG 4-모델 베이즈 사후 갱신 연산자:
  $$k_n(x, x') = \phi_0(x)^\top \Lambda_{\text{base}}^{-1} \phi_0(x') + \sum_{\mathcal{O}_i \in \mathcal{K}_{n-1}} \tau_i^2\, \big\langle \mathcal{B}(\tilde{\mathcal{O}}_i(x)),\; \mathcal{B}(\tilde{\mathcal{O}}_i(x')) \big\rangle$$
  $$\mathcal{L}_n: (\mathcal{S}_{t-1}, (h_t, a_t, o_{t+1})) \longmapsto \mathcal{S}_t \longmapsto \big(w_{\text{BMA}}, \Sigma_{\text{BMA}}, \pi_{\text{BMA}}\big)$$

### 6.3 지식과 학습 능력의 4단계 수학적 위계 (Q3·Q4)

| 단계 | 수학적 메커니즘 | 대표 구조 | 부호 반전($-b$) 성능 | 학습 연산자 변화 여부 |
|---|---|---|---|---|
| **Level 0** (기억/편향 재사용) | $\arg\min_w \mathcal{L}(w;S) + \frac{\lambda}{2}\|w - K_1\|^2$ | `Copy`, B-006 $T_P(e)$ | **파국적 음의 전이** | 변화 없음 (점 초기값 이동) |
| **Level 1** (표현·RKHS·계량 승격) | $K_1 \mapsto \mathcal{H}_2$ (연산자 기저 $\mathcal{B}(\tilde{\mathcal{O}}_1)$ 또는 PSD 계량 $M(K_1)$) + NIG BMA | **N1 (`DC-OPL`)**, **N2 (`SR-PGM`)** | **정렬과 동일한 긍정적 가속** | **커널/가설 기하·표본복잡도가 세대마다 진화** ($L_1 \to L_2 \to L_3$) |
| **Level 2** (구조·알고리즘·탐구 변형) | $K_n$이 혁신-게이트 가소성($\Sigma^+$), D-최적 능동 행동($a_t^*$), 내부 가설 판별 rollout을 직접 생성 | **N1 Phase 2** (연속 생애 + 능동 탐구) | 긍정적 가속 + 능동 반례 해소 | 학습기 + 데이터 수집기 + 기억 수정기가 공동 진화 |
| **Level 3** (동형 프로그램·목적 공동 진화) | 예측 $p$, 갱신 $u$, 탐구 $q$, 목적 $J$가 동일 실행 대수 $\Lambda$에서 공진화 + 독립 형식 커널 | **N3 (`H-NSPCE`)** | 프로그램/알고리즘 수준 일반화 | 학습 알고리즘 클래스 자체가 확장 (단, 괴델/정지/탐색 한계 존재) |

### 6.4 핵심 정리, 충분조건 및 구체적 실패 조건·반례

#### 정리 1 (부호-불변성 및 안전 비전이 정리)
NIG 4-모델 BMA에서 $\mathcal{M}_{\text{op}}$와 $\mathcal{M}_{\text{joint}}$의 가중치 사전분포는 영평균 대칭($w \sim \mathcal{N}(0, \sigma^2 \Lambda_{0,m}^{-1})$)이다. 따라서 임의의 연산자 $\mathcal{O}_1$과 임의의 계수 $b \in \mathbb{R}$에 대해, 참 법칙이 $+b\,\psi(\tilde{\mathcal{O}}_1)$일 때와 $-b\,\psi(\tilde{\mathcal{O}}_1)$일 때의 기대 로그 주변우도 및 사후 추정 MSE는 **정확히 동일**하다. 또한 참 법칙이 $\tilde{\mathcal{O}}_1$과 직교하거나 IID Null일 때, 표본 수 $n \to \infty$에 따라 Occam 인자 $\frac{1}{2}(\log\det \Lambda_{0,m} - \log\det A_m) = -\frac{d_m}{2}\log n + O(1)$에 의해 $\pi(\mathcal{M}_{\text{op}}) \to 0$ (Null에서는 $\pi(\mathcal{M}_0) \to 1$)으로 베이즈 일관 수렴한다.
- **실패 조건 / 반례 (노이즈 고정 시 붕괴)**: 본 연구가 `exp02 v1`에서 실제 발견한 반례처럼, $\sigma^2$를 작은 상수($0.03^2$)로 고정하고 주변화하지 않으면 IID Null($\operatorname{Var}=1/3$)에서 $y^2/\sigma^2$ 항이 Occam 페널티를 압도하여 거짓 연산자 채택($\alpha_{\text{op}}=0.05$, Null MSE `3.60`)이 발생한다. **NIG 해석적 주변화가 이 반례를 구조적으로 제거한다**(`exp02 v2` Null MSE `0.079`, $\pi_0$ 상승).

#### 정리 2 (연산자 승격에 의한 재귀적 표본복잡도 붕괴 충분조건)
세대 $n$의 참 행동 법칙이 $f_n(x) = \langle \beta_n, \mathcal{B}(\tilde{f}_{n-1}(x)) \rangle + \delta_n(x)$이고 $\|\delta_n\|_{L^2} \ll \|f_n\|_{L^2}$이며, 원시 기저 $\phi_0$에서 $f_n$의 근사 차원이 $D_n^{\text{raw}} \gg d_{\text{op}}$라 하자. 세대 $n-1$의 컴파일 오차가 $\|\tilde{\mathcal{O}}_{n-1} - \tilde{f}_{n-1}\|_{L^2} \le \varepsilon_{n-1}$이고 대수 폐포 $\mathcal{B}$가 $L_{\mathcal{B}}$-Lipschitz이면, 세대 $n$의 승격 학습기 $\mathcal{L}_n$의 초과 위험은
$$\mathcal{R}(\mathcal{L}_n) = O\!\left(\frac{d_{\text{op}}\,\sigma^2}{T} + L_{\mathcal{B}}^2 \|\beta_n\|^2 \varepsilon_{n-1}^2 + \|\delta_n\|_{L^2}^2\right)$$
로 상계되며, 원시 학습기(`Blocked`)의 $\Omega(D_n^{\text{raw}}\sigma^2 / T)$ 대비 $T \in [d_{\text{op}}, D_n^{\text{raw}}]$ 소표본 구간에서 **엄격한 표본복잡도 붕괴**가 성립한다. 나아가 불확실성 가중 내부 컴파일의 근사 오차 $\varepsilon_{\text{comp}, n}$이 $\varepsilon_{\text{comp}, n}^2 \ll (D_n^{\text{raw}} - d_{\text{op}})\sigma^2 / T$를 만족하면, **부모 $\mathcal{O}_{n-1}$을 삭제한 독립 컴파일 자녀 $\mathcal{O}_n^{\text{inline}}$도 여전히 `Blocked`를 상회하며 3세대($n+1$) 학습을 매개 가속한다**(`exp02 v2`: 24/24승 및 23/24승 실증).
- **구체적 실패 조건 3가지**:
  1. *오차 증폭 발산*: $L_{\mathcal{B}}\|\beta_n\| > 1$이고 컴파일 오차 $\varepsilon_{n-1}$이 크면 세대가 깊어질수록 $\prod_k (L_{\mathcal{B}}\|\beta_k\|)\varepsilon_1$로 오차가 누적 발산한다. (NIG BMA의 $\mathcal{M}_{\text{base}}/\mathcal{M}_{\text{joint}}$ 혼합이 $\varepsilon_{n-1}$이 임계치를 넘을 때 원시 기저로 자동 퇴각시켜 발산을 차단한다.)
  2. *폐포 바깥의 직교 파라미터 대칭 (`exp03 Regime B` 반례)*: 참 법칙이 $y_1 = w_1^\top x$, $y_2 = (R w_1)^\top x$ ($w_1^\top R w_1 = 0$)처럼 스칼라 출력 $y_1$과 무상관인 **가중치 공간 대칭**이면, 스칼라 출력 폐포 $\mathcal{B}(\tilde{\mathcal{O}}_1)$의 상관성이 0이 되어 N1은 이득이 0(`0.676` vs `0.655`)이고 **N2의 PSD 계량 $M(w_1)$만 성공(`0.0104`, 65배 개선)**한다.
  3. *관측 동치 / SNR 붕괴 (`exp06` Astra F1 반례)*: 행동 효과 분산이 잡음 분산 이하이면($\text{SNR} \lesssim 1$) 정보이론적 상한 $I(Y; P \mid X, S)$ 자체가 소멸하여 어떤 학습기도 0-대비를 이길 수 없다.

#### 정리 3 (표현 변환 하에서의 추론 동치 vs 미래 학습 동치 — Astra 001 명제 2 해결)
임의의 가역 선형 좌표 변환 $\Phi' = A \Phi$ (비직교 포함)에 대해, 일반 1차 SGD는 현재 예측을 보존하더라도 미래 학습 궤적을 파괴한다(Astra 001 반례 및 `exp02 check_2d`: 20스텝 후 예측차 `0.8337`). 반면 N1의 2차 자연기울기/RLS는 공분산이 $\Sigma' = A^{-\top} \Sigma A^{-1}$로 공변 수송될 때 **모든 유한 학습 이력 $t=1, \dots, T$에 걸쳐 정확한 미래 학습 동치**를 만족한다(`exp02 check_2d`: 20스텝 최대 예측차 **`2.22e-15`**).

#### 정리 4 (단일 지속 생애에서의 가소성 보존과 선택적 반례 수정 — Q6)
세대 경계와 외부 Adam 리셋이 없는 지속 생애에서, 정적 RLS($\gamma=1$)는 $\Sigma_t \to 0$으로 **가소성 상실(Loss of Plasticity)**을 겪고(`exp02 check_2e`: 전환 영역 MSE `1.6266`), 전역 지수망각($\gamma=0.88$)은 비전환 직교 영역을 25.8배 훼손한다(`2.61e-4` vs `1.01e-5`). 반면 **방향성 혁신-게이트 가소성 복원**($z_t = r_t^2/s_t > 9 \implies \Sigma \leftarrow \Sigma + \beta \hat{\Phi}_t \hat{\Phi}_t^\top$)은 반증된 부분공간에만 정확히 가소성을 복구하여 전환 영역을 `2.97e-6`까지 수정하면서도 직교 영역의 기존 지식을 **`1.01e-5` (0% 망각)**으로 완전 보존한다.
- **한계**: 비직교 상관 특징 간에는 반증 방향의 투영 성분만큼 부분 수정이 전파되므로, 장기 생애에서는 연산자 분화(새 EEO 생성)와 결합해야 한다.

#### 복잡도 분석 (DC-OPL 기본형 $D=22, d_c=20$)
- 스텝당 온라인 갱신: 시간 $O(D^2) \approx 484$ MAC, 메모리 $O(D^2)$ (원시 버퍼 0).
- NIG 4-모델 BMA 추론: 4회 소형 Cholesky $O(4 \cdot \frac{1}{3} D^3) \approx 1.4 \times 10^4$ FLOPs (매우 경량; B-001의 2-step 16×16 반복+MLP 쓰기와 동급 이하).
- 세대 종료 내부 컴파일: $O(M_{\text{virt}} d_c^2 + d_c^3) \approx 3.4 \times 10^4$ FLOPs, **환경 상호작용 0회**.
- 경험 복잡도: 합성 깊이 $L$의 법칙을 원시 학습기가 $O(D_{\text{raw}}^L)$ 표본으로 풀 때, 승격 성공 시 세대당 $O(d_{\text{op}})$ 선형 표본으로 축소.

---

## 7. 차세대 이론 및 아키텍처 후보 제안 (N1·N2·N3) 및 최종 선정 (Section 11)

세 후보는 이름이나 게이트 유무가 아니라 **지식이 후속 학습 연산자를 변환하는 핵심 수학적 원리**에서 본질적으로 다르다:
- **N1 (`DC-OPL`)**: **실행 가능 연산자 기저 승격 + NIG 4-모델 BMA + 내부 기능 컴파일** (RKHS 공간 확장 원리)
- **N2 (`SR-PGM`)**: **지식-조건부 부호-불변 PSD 계량 경사 흐름** (파라미터 접공간 리만 계량 원리)
- **N3 (`H-NSPCE`)**: **연속 발견 $\to$ 기호 증류 + 동형 예측/갱신/탐구 프로그램 공진화 + 독립 형식 커널** (알고리즘/증명 공간 확장 원리)

### 7.1 세 후보 13개 항목 상세 비교

| 평가 항목 | Candidate N1: `DC-OPL` (주 선정) | Candidate N2: `SR-PGM` (병렬 비교) | Candidate N3: `H-NSPCE` (Phase 3 장기) |
|---|---|---|---|
| **1. 해결할 근본 문제** | 19× 추정 격차, 인간 `Pair` 의존, 반대 부호 붕괴, 노이즈 미지 Null 오적합, 부모 삭제 3세대 재귀 매개 | 스칼라 출력 폐포 바깥의 **파라미터 공간 대칭·회전 전이** 및 이산 라이브러리 경계 없는 연속 메타가소성 | 고정 학습 알고리즘(RLS/GD)과 고정 폐포 $\mathcal{B}$를 넘어 **신규 학습 규칙·탐구 프로그램·형식 정리** 창조 |
| **2. 핵심 수학 원리** | $a=0$ 중심 FWL + $O(D^2)$ NIG 4-모델 BMA + RMS 표준화 폐포 $\mathcal{B}(\tilde{\mathcal{O}}_P)$ + 불확실성 가중 내부 컴파일 $\mathcal{O}_{\text{inline}}$ | 부호-불변 PSD 계량 $M(P) = \epsilon I + \frac{1}{r}L(P)L(P)^\top \succ 0$ 하의 정확한 손실 기울기 흐름 $w_t = (1-\eta\lambda)w_{t-1} - \eta M(P)\nabla_w \ell_t$ | 연속 발견 $\hat{f} \to$ 타입 DAG 증류 $(p, u, q) \in \mathcal{P}(\Lambda)$ + 인식적 추상화 효용 $\mathcal{U}_{\text{abs}} = \Delta L_{\text{MDL}} + \lambda \Delta V_{\text{form}}$ + 독립 SymPy/형식 커널 |
| **3. 기존 PM-ASTRA와의 차이** | 휴리스틱 MLP 쓰기·F-cap·`Pair` 손실 전면 폐기; 2차 NIG 정밀도·부호-불변 연산자·부모 삭제 컴파일 도입 | 덧셈 편향 $T_P(e)$ 대신 정확한 $\nabla_w\ell$ + PSD 계량 $M(P)$로 하강 보장 및 부호 불변성 확립 | Astra 후보 C의 무작위 32-DAG 탐색·구문 압축을 연속-기호 증류 및 인식적 효용으로 전면 대체 |
| **4. 기존 학술 연구와의 차이** | RLS/NIG/BMA는 기지 원리이나, **RMS 연산자 승격 + 4-모델 NIG + 부모 제거 내부 컴파일의 3세대 미분 통합**이 신규 가설 | Meta-Curvature/WarpGrad는 고정 메타곡률이나, N2는 **생애 획득 지식 $P$에 동적 종속하는 부호-불변 $M(P)$** | DreamCoder/Stitch의 구문 MDL 압축 대신 **미래 획득 비용 절감($V_{\text{form}}$) 기준 추상화** + 예측/학습/탐구 동형 대수 |
| **5. 내부 상태 및 계산 과정** | 느린 $\theta$(~1,783), 빠른 $(G_{xx}, g_{xy}, y_{\text{sq}}, n)$, 컴파일 $\mathcal{O}_k=(w_{\text{inline}}, s_{\text{rms}})$ | 느린 $(\theta, W_{\text{met}})$, 빠른 가중치 $w_t \in \mathbb{R}^{d_f}$, PSD 계량 $M(P) \in \mathbb{R}^{d_f\times d_f}$ | 연속 작업기억 + 불변 버전 라이브러리 $\Lambda$ + 타입 실행 DAG 쌍 $(p, u, q)$ |
| **6. 학습·추론 발전 방법** | 세대마다 새 $\mathcal{O}_k$가 차세대 RKHS $\mathcal{H}_{k+1}$ 확장; Phase 2에서 방향성 가소성 복원 + D-최적 탐구 | 세대마다 $P$가 새 리만 계량 $M(P)$ 생성; 온라인 Fisher 누적과 결합 시 연속 생애 가소성 유도 | 라이브러리 $\Lambda$ 확장이 예측 $p$와 갱신 규칙 $u$, 탐구 정책 $q$의 탐색 깊이·표현력을 동시 발전 |
| **7. 재귀적 지식 성장 경로** | $K_1 \to \mathcal{O}_1^{\text{inline}} \to \mathcal{H}_2(L_2) \to K_2 \to \mathcal{O}_2^{\text{inline}} \to \mathcal{H}_3(L_3) \to K_3$ (조부모 삭제 유지) | $P_1 \to M(P_1) \to P_2 \to M(P_2) \to P_3$ (접공간 회전·부분공간 축적) | $p_1 \to \Lambda_1 \to (p_2, u_2, q_2) \to \Lambda_2 \to$ 형식 불변량 정리 |
| **8. 선험 구조 vs 자체 형성** | **선험**: GRU/MLP 구조, $a=0$ 중심화, $\mathcal{B}_4$, NIG 4-모형, 컴파일 식 / **자체 형성**: 법칙 함수 $\mathcal{O}_k$, 사후 모형 선택 $\pi_m$, 인코더 표현 | **선험**: 인코더, 내루프 GD 식, $M(P)$ PSD 형식 / **자체 형성**: 대칭 사상 $W_{\text{met}}$, 과업별 가중치 $w_t$ | **선험**: 원시 연산 집합 $\Lambda_0$, 타입 검사기, 증류/커널 / **자체 형성**: 복합 프로그램 $p, u, q$, 추상화 라이브러리 $\Lambda$, 증명 객체 |
| **9. 예상 실패 형태** | $\mathcal{B}_4$ 밖의 직교 파라미터 대칭(`exp03` Regime B); 깊은 세대에서의 컴파일 오차 누적; 비선형 부분관측 $h_t$ 분포 이동 | 깊은 비선형 합성 붕괴 실패(`exp03` Regime A); 다중 내루프 고차 메타기울기 폭주·메모리 증가 | 원시 문법 편향(misspecification), 연속-기호 증류 손실, 이산 탐색 거절 비용 폭증 |
| **10. 반증 가능 실험** | `PM_ASTRA_NEXT_EXPERIMENT_CONTRACT.md` C1·C3·C4·C5 (Aligned/Opposite/Ind/Null, Parent-OFF, Child-Swap) | W1/W2/W3 교차 시험: W3에서 N1을 이기지 못하거나 Opposite에서 `Blocked` 열세 시 기각 | 합성+알고리즘 전환 환경에서 구문 Stitch 및 고정 $u$ 대비 미래 획득 효율 미개선 시 기각 |
| **11. 계산·경험 효율** | **매우 높음**: ~1,783 params, 1-pass $O(D^2)$ 갱신, 0회 추가 환경 컴파일, 소표본(8~16전이) 최적 | **중간**: 내루프 $K$회 경사 + 2차 메타미분 비용; $d_f$ 증가 시 $O(d_f^2 r)$ | **낮음(초기)**: 빔/증류 및 다수 후보 평가 비용 큼; Phase 1/2 성공 후 도입 타당 |
| **12. P17 / P18 관계** | **P17 최상**: $\pi_m$, $\Sigma_{\text{BMA}}$, $\mathcal{O}_{\text{inline}}$ 직접 개입·치환·복원; **P18 A~E 직결** (F는 N3 연계) | **P17 양호**: $M(P)$ 고유벡터·부분공간 개입 가능; **P18 E**(계량 전이) 특화 | **P17·P18 A~F 전면 직결**: 명시적 AST + 독립 형식 검증 커널(P18-F) 유일 직행 경로 |
| **13. 장기 FKC 경로** | 연속 감각-인과 발견 엔진(Wake/Fast World-Model Core)으로 기능하며 N3 기호 결정화의 토대 제공 | N1의 내부 인코더 $\phi_\theta$ 자체를 생애 중 비선형 적응시키는 연속 가소성 서브모듈로 통합 가능 | N1(연속 발견) + N2(계량 적응) 위에서 새로운 수학 개념·학습법·형식 이론을 자율 창조 |

### 7.2 최종 후보 선정 및 근거
- **주 구현 후보 (Phase 1 Primary)**: **Candidate N1 (`DC-OPL-Core`)**. 이유: (1) B-001~B-008의 5대 병목을 단 하나의 간결하고 미분 가능한 원리(~1,783 파라미터)로 동시 해결하며, (2) CPU 검증(`exp02`, `exp05`, `exp06`)에서 **부호-불변 100% 승리, 부모 삭제 컴파일 100% 승리, 3세대 조부모 삭제 재귀 매개 95.8%~100% 승리, 단일 궤적 `Pair`-free 학습, Null 안전성, FP64 AD/FD `8.99e-12`**를 모두 입증했고, (3) 가장 투명한 P17 개입 구조를 제공한다.
- **병렬 원리 비교 후보 (Phase 1 Parallel Comparator)**: **Candidate N2 (`SR-PGM`)**. 이유: `exp03`에서 수학적으로 증명했듯 N1과 N2는 서로 다른 구조적 세계(합성 비선형 vs 직교 파라미터 대칭)를 지배한다. 두 후보를 W1/W2/W3에 병렬 배치하면 *"재귀적 지식 성장이 연산자 공간 승격에서 오는가, 가중치 계량에서 오는가"*라는 핵심 기초 이론 질문을 실험적으로 직접 판별할 수 있다.
- **Phase 3 확장 후보**: **Candidate N3 (`H-NSPCE`)**. N1의 연속 발견 엔진이 실제 신경망 DEV에서 검증된 뒤, 그 컴파일된 연산자 $\mathcal{O}_{\text{inline}}$을 기호 DAG로 증류하고 인식적 효용 $\mathcal{U}_{\text{abs}}$로 라이브러리와 학습 프로그램을 공진화시키는 단계로 진입한다.

---

## 8. Cold Start, P17 내부 관찰 및 P18 자율 과학 창조 경로 (Sections 8–10)

### 8.1 Cold Start 및 발견 출처 경계표
| 구성 요소 | 출처 분류 | 경계 설명 |
|---|---|---|
| 감각/행동 스칼라 인터페이스, GRU/MLP 구조, $a=0$ 중심화, NIG 4-모형 공식, 대수 폐포 $\mathcal{B}_4$, 컴파일 공식, D-최적 탐구식 | `HUMAN_SPECIFIED_PRIOR` / `EXTERNAL_RESEARCH_AGENT (Neon)` | 초기 계산·학습 능력으로 명시적 공개. Core가 발견한 것으로 절대 주장하지 않음 |
| 경험으로부터 형성된 $\mathcal{O}_k=(w_{\text{inline}}^{(k)}, s_{\text{rms}}^{(k)})$, 시점별 사후 모형 신념 $\pi_{\text{BMA}}$, 학습된 인코더 표현 $\phi_\theta$, 반증 탐지 사건 $z_t > \tau$, 자체 선택 능동 실험 행동 $a_t^*$ | `PROTOMIND_CORE_GENERATED` | 실제 감각-행동 궤적에서만 산출(정답 식·계수·언어 이름 0 주입) |
| W1~W4 / W_NULL 전이 방정식, 숨은 상태 포크($\Delta(h)$ 참값), SymPy 독립 형식 검증 커널 | `EVALUATOR_ONLY` | 훈련·추론 경로와 완전 격리 (`G6_INFO_BOUNDARY` 0.0 누출 검증) |

- **상태 구분**: 초기 실행은 전 가중치 무작위·$\mathcal{K}_0 = \varnothing$인 **Cold Start**다. 이전 세대 경험을 거쳐 $\mathcal{O}_k$를 보유한 상태는 **Accumulated Knowledge**로 명시하며, 외부 사전학습 가중치(**Externally Initialized**)는 일절 사용하지 않는다.

### 8.2 P17 — 내부 지능 형성의 인과적 추적 경로
N1(`DC-OPL-Core`)은 단순 주의 가중치나 행렬 변화량이 아니라 다음 전체 인과 사슬을 **실제 개입**으로 검증할 수 있다:

$$\text{경험 }(o_t, a_t, o_{t+1}) \xrightarrow{\text{FWL/NIG}} (G_{xx}, g_{xy}, \pi_{\text{BMA}}) \xrightarrow{\text{내부 컴파일}} \mathcal{O}_1^{\text{inline}} \xrightarrow{\text{차세대 폐포 }\mathcal{B}} \mathcal{H}_2(L_2) \xrightarrow{\text{소표본 획득}} \mathcal{O}_2^{\text{inline}} \xrightarrow{\text{조부모 삭제}} L_3 \to \mathcal{O}_3^{\text{inline}}$$

- **10종 P17 개입 매핑**: (1) 반사실 개입(Aligned/Opposite 동일 부모 교체), (2) 경로별 차단($g_{\text{write}}=0$ vs $g_{\text{read}}=0$ 2×2), (3) 내용 치환(Wrong/Unrelated/Sham/Child-Swap), (4) 복원(차단 복제본에 $\mathcal{O}_1$ 복원 시 FP32 $10^{-5}$ 이내 일치), (5) 기능 동치(컴파일 전 교사 vs 컴파일 후 $\mathcal{O}_{\text{inline}}$), (6) 갱신 동치(좌표 변환 하 자연기울기 불변성 `exp02 check_2d`), (7) 야코비안/부분공간($\Sigma_{\text{BMA}}$ 및 $M(P)$ 고유 스펙트럼), (8) 실행 그래프(NIG 모형 가중치 $\pi_m$ 궤적 및 EEO 의존 DAG), (9) 학습 규칙 독립 이식($\theta$만 타 가족으로 전이), (10) 새 계산 구조 형성 추적(세대별 컴파일 잔차 및 유효 차원 감소).

### 8.3 P18 — 자율 과학 지식 창조(6대 축 A~F)로의 계산 경로
최소 Phase 1 모델이 여섯 축을 동시에 완성하는 것은 아니나, N1 $\to$ N1(Phase 2) $\to$ N3 경로는 각 축에 대한 구체적·비고정 계산 메커니즘을 제공한다:
- **A (자율 개념·가설 생성)**: 빈 $\mathcal{K}_0$에서 시작해 경험으로부터 독립 실행 연산자 $\mathcal{O}_1, \mathcal{O}_2, \dots$를 자율 결정화(고정 후보군 선택이 아님).
- **B (설명 체계와 예측 생성)**: $\mathcal{O}_k$와 사후 불확실성 $\Sigma_{\text{BMA}}$가 미경험 OOD 행동($|a| \in [0.70, 0.95]$)에 대한 보정된 확률 예측과 인과 개입 예측 $\hat{\Delta}(h; a, a')$를 생성.
- **C (경쟁 가설 판별)**: NIG 4-모델($\mathcal{M}_0, \mathcal{M}_{\text{base}}, \mathcal{M}_{\text{op}}, \mathcal{M}_{\text{joint}}$) 및 복수 후보 연산자 간 예측 불일치 $\sum_m \pi_m (\mu_m(a) - \bar\mu(a))^2$와 인식적 분산 $\Phi^\top \Sigma_{\text{BMA}}\Phi$를 최대화하는 실험 행동 $a_t^*$를 자율 선택(`exp02 check_2f`).
- **D (증거·반례 기반 수정)**: 표준화 혁신 $z_t = r_t^2/s_t > \tau_{\text{alarm}}$으로 반례를 검출하고, 반증된 방향에만 선택적 가소성을 복원하여 유효한 직교 지식을 보존하면서 틀린 법칙을 수정(`exp02 check_2e`).
- **E (재사용과 전이)**: 컴파일된 $\mathcal{O}_k^{\text{inline}}$이 부모 없이 차세대 RKHS를 확장하고, 동결 규칙 $\theta$가 신규 가족으로 전이.
- **F (형식 지식 발견 — 엄격 분리)**: N3에서 대수적 부분언어로 증류된 항등식/보존법칙 후보는 **독립 형식 검증 커널(SymPy 정확 유리수 정규형)**에 제출된다. `exp04 check_4b`가 실증했듯, 유한 지원 구간에서 경험적 MSE가 **`4.14e-9`**인 근사 거짓 명제(`(a^2+b^2) + a^4/1000`)조차 독립 커널은 정확한 반례 증인(`a=1/2, b=1/3, residual=-1/16000`)으로 즉각 기각한다. **유한 경험적 정확도와 수학적 증명을 절대 혼동하지 않는다.**

---

## 9. 독립 CPU 수학 검증 및 메커니즘 게이트 실측 결과 요약

로컬 CPU(`Python 3.13.2`, `NumPy 2.5.3`, `SciPy 1.18.1`, `SymPy 1.14.0`, `PyTorch 2.12.1+cpu`, Windows 11)에서 총 7개 검증 스크립트(Astra 001 `check_math.py` 재현 1종 + Neon 신규 6종 `exp01`~`exp06`)를 실행하여 **7/7 PASS**(총 49.90초)를 확인하고, 전체 소스·원시 JSON·매니페스트를 `PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_CPU_VALIDATION.zip` (`42,749 bytes`, SHA-256 `9b8e0452201803ea9955c99a1848ece7da317bccbfd9eab08dcc1ef0350ac2b8`)으로 봉인했다.

| 스크립트 | 소요(s) | 핵심 실측 수치 | 검증 판정 및 의미 |
|---|---:|---|---|
| `ref_astra001_check_math.py` | 0.18 | lineage `[0,0]/[16,144]/[4,36]`, gauge `[0.2, 0.425, 0.2]`, full/cut/FD `[-1, 0.6, -1.00000000000655]` | **PASS** — Astra 001 수학 예제 100% 재현 |
| `exp01_b001_b008_pathology_proofs.py` | 0.62 | (1A) $\kappa=630.25$, $\text{Corr}(a,a^3)=0.9165$, 단일궤적 RLS `0.002704` == Ridge(차 `2.43e-16`), 1-pass Delta 대비 2.05× 우월; (1B) F-cap 1회 직교손실 `29.29%`; (1C) 반대부호 Level-0 `2.519` vs Level-1 `0.092`; (1D) B-008 중점 손실 `0.1217`(끝점 `0.0`), 16스텝 NLL 게이트 오판율 `40.4%` | **PASS** — B-001~B-008 5대 결함 및 B-008 제외 근거 수치 입증 |
| `exp02_dc_opl_mathematical_theorems.py` | 16.77 | **(2B, 24 roots)** Gen2 AUC: Blocked `0.05126`, Copy `0.05323`, **N1 `0.02737` (24/24승)**; **Aligned 12/12승(`0.02608`) & Opposite 12/12승(`0.02866`, Copy 0/12승 `0.08127`)**; **Parent-OFF 컴파일 24/24승(`0.01760` vs `0.03956`)**; **Gen3 조부모 삭제 매개**: Blocked `0.08160`, Child-Swap `0.08951`, From-Blocked-K2 `0.06136`, **From-N1-K2 `0.03772` (24/24, 23/24, 23/24승)**, Parent-OFF K3 `0.02058` vs `0.06647` (24/24승); Related $P(\text{op+joint})=0.995$ vs Unrelated `0.217`, Null $\pi_0=0.442$(MSE `0.0794`); **(2D)** 자연기울기 학습동치 `2.22e-15` vs SGD `0.8337`; **(2E)** 방향성 복원 A수정 `2.97e-6` / B보존 `1.01e-5`(0% 망각) vs 정적 `1.627` / 전역망각 B `2.61e-4`; **(2F)** 능동탐구 `0.00152` vs 무작위 `0.01911` (12.6× 절감) | **PASS** — N1 이중 폐포 + NIG 4-모델 BMA 이론의 전 핵심 정리·수치 충분조건 검증 *(단, 고정 랜덤 특징 기저 위의 수학 검증이며, 신경망 인코더 전체 메타훈련 DEV가 아님!)* |
| `exp03_n2_srpgm_and_n1_vs_n2_separation.py` | 2.08 | (3A) N2 FP64 AD/FD 오차 `1.584e-11`, PSD 부호 불변차 `0.0`, $\lambda_{\min}=0.1$; (3C) Regime A 합성: **N1 `0.0365`** vs N2 `0.1497` vs Blk `0.2124` (4.1×); Regime B 직교 회전: **N2 `0.0104`** vs N1 `0.6758` vs Blk `0.6548` (65×) | **PASS** — N2 메커니즘 통과 및 N1 vs N2 적용 영역의 정확한 수학적 분리 입증 |
| `exp04_n3_epistemic_abstraction_and_formal_kernel.py` | 0.74 | (4A) 구문 MDL은 nuisance 선택(`11 > 1`, $V_{\text{form}}=-0.226$), 인식적 효용 $\mathcal{U}_{\text{abs}}$는 인과 매크로 선택(`3.202 > 0.324`, 미래 MSE 40.8× 절감); (4B) SymPy 커널: 심플렉틱 불변량 `diff=0` 증명, 경험 MSE `4.14e-9` 거짓 주장에 반례 `(1/2, 1/3)` 기각 | **PASS** — N3 추상화 원리 및 P18-F 형식 검증 경계 입증 |
| `exp05_dc_opl_pytorch_gate.py` | 2.27 | `DCOPLCoreNIG` (1,121 params) 3세대 방향 AD `-2.458728200925e-3` vs FD `-2.458728209920e-3`, **abs `8.994e-12`, rel `3.658e-9`**; Blocked==Zero `0.0`; 질의 불변 PASS; 부모 삭제 독립 실행 `0.0`; $\lambda_{\min}>0$, BMA합 `1.0`; 미래 누출 `[0.0, 0.0]` | **MECHANISM_PASS** — PyTorch 미분·격리·안정성 6대 게이트 전원 통과 |
| `exp06_astra_f1_f2_and_b006_benchmark.py` | 24.76 | (B-006 Drive, **Pair 손실 0**): Aligned N1 `0.00554` vs Blk `0.00630` (83.3%승, 부호 `96.6%`), Opposite N1 `0.00615` vs Blk `0.00664` (75.0%승, 부호 `98.5%`, Copy 25% 붕괴 `0.00905`), Independent N1 `0.03777` $\approx$ Blk `0.03757` (Copy 12.5% 붕괴 `0.04695`); **(Astra 원 F1 감사 — 부정적 발견)**: Gen3 `Zero MSE = 0.000771`로 SNR 붕괴, Blocked `0.000917`·N1 `0.001375` 모두 0-기준선 열세 | **PASS (진단 완료)** — Pair-free 단일 궤적 B-006 개선 확인 + Astra 원 F1의 SNR 결함 실증 |

> **중요한 정직성 기록 (v1 실패 보존, P13)**: `exp02` 초기 v1 구현에서는 관측 잡음 $\sigma=0.03$을 고정하고 `alpha_op`만 탐색했더니 (i) IID Null에서 잡음 과적합(MSE `3.60`), (ii) 고정 `alpha_base=2.0`의 16차원 과매개변수화가 4차원 연산자를 가리는 현상이 드러났다. 이 반증을 통해 **노이즈 분산과 가중치를 동시 주변화하는 NIG 4-모델 BMA**와 **고유 RMS 표준화**의 수학적 필연성을 발견·수정했다. 또한 본 절의 모든 실행은 CPU 수학 검증 및 PyTorch 게이트이며, **대규모 신경망 메타훈련, GPU T4×2 DEV, 독립 확증 시드는 전혀 실행하지 않았음**을 명시한다.

---

## 10. 장기 연구 로드맵: 최소 검증에서 Future Knowledge Construction까지 (Deliverable F)

아래 로드맵에서 **달성된 단계는 오직 Phase 0뿐**이며, Phase 1~4는 모두 `NOT_EXECUTED`인 향후 반증 가능 연구 경로다.

| 단계 | 연구 목표 및 핵심 기제 | 진입 조건 / Go-No-Go 반증 기준 | 현재 상태 |
|---|---|---|---|
| **Phase 0** (기초 이론 & 수학 검증) | B-001~008 감사, 4단계 위계 정식화, N1/N2/N3 수학 검증 및 PyTorch FP64 게이트 | 6대 게이트(AD/FD $<10^{-9}$, 패리티·격리·누출 `0.0`), 24-root 수학 충분조건 및 반례 통과 | **완료 (`MECHANISM_PASS` / `THEORY_PROPOSED`)** |
| **Phase 1** (신경망 3세대 재귀 성장 DEV & 확증) | ChatGPT 인계 구현: `DC-OPL-Core`(N1) + `SR-PGM`(N2) + 8대 대조군, W1~W4 + W_OPP/W_IND/W_TABLE/W_NULL (8 DEV roots $\to$ 동결 후 $\ge 24$ 독립 확증 roots) | **계약 C1·C3·C4·C5·C6 동시 통과**: Pair 손실 0, Aligned & Opposite 동시 승리, Parent-OFF 3세대 조부모 삭제 매개 승리, Null/Ind 안전 비전이, P17 100% 재현. 미달 시 원인 진단 후 이론 수정 | **`NOT_IMPLEMENTED` / `NOT_EXECUTED`** |
| **Phase 2** (비세대 연속 생애 & 자율 탐구) | 고정 세대 시계 제거; **방향성 혁신-게이트 가소성 복원**(C2) + **자율 결정화 트리거**(압축 진전/NIG 증거 안정화 시 자동 EEO 생성) + **D-최적/가설판별 능동 탐구**(C7, P08/P18-C) | 단일 지속 생애에서 반례 수정과 직교 지식 보존 동시 달성(열화 $\le 10\%$); 능동 탐구가 동일 환경 상호작용 예산의 무작위/고정 엔트로피 탐색을 독립 시드에서 상회 | **`THEORY_PROPOSED` / `NOT_EXECUTED`** |
| **Phase 3** (동형 프로그램·학습기 공진화 & 형식 커널) | **N3 (`H-NSPCE`)** 도입: N1 컴파일 연산자 $\mathcal{O}_{\text{inline}} \to$ 타입 DAG 증류, 예측 $p$·갱신 $u$·탐구 $q$의 인식적 효용 $\mathcal{U}_{\text{abs}}$ 기반 라이브러리 $\Lambda$ 성장, **독립 형식 검증 커널**(P18-F) 결합 | 구문 압축(Stitch) 및 고정 학습규칙($u$ 고정) 대비 신규 법칙군 획득 비용의 유의한 절감; 독립 커널이 검증한 비자명 대수적 불변량·정리 도출 및 거짓 근사 100% 기각 | **`THEORY_PROPOSED` / `NOT_EXECUTED`** |
| **Phase 4** (개방형 과학 이론 창조 — FKC) | 다중 스케일/다중 감각 개방 환경에서 자율적 질문 설정, 이론 통합·폐기·재구성, 형식 증명과 실제 환경 개입 실험의 폐루프 결합, 선택적 외부 언어 어댑터(P03/P14) 연결 | `INDEPENDENT_REDISCOVERY` $\to$ `ENVIRONMENT_NOVEL_RULE` $\to$ (장기 지향) `HUMAN_UNKNOWN_DISCOVERY`의 엄격한 등급별 독립 검증. 무한 자기개선이나 일반지능의 필연성을 선험 가정하지 않음 | **장기 지향 목표 (`OPEN / NOT_EXECUTED`)** |

---

## 11. 연구 기록 보존 및 해시 원장

본 연구는 기존 OMEGA, P18 Core, Track B v0.10, AI-Edison, ContraMamba 및 PM-ASTRA B-001~B-008의 어떤 파일·체크포인트·시드도 변경하지 않았다. 신규 산출물 4개 문서는 `research/protomind-next` 브랜치의 `docs/protomind-next/`에 등록하고, 수학 검증 코드와 원시 JSON 결과 ZIP(`PROTOMIND_ASTRA_FOUNDATIONAL_RESEARCH_002_CPU_VALIDATION.zip`) 및 전체 문서 사본을 Google Drive 독립 폴더에 보존하여 커밋 및 업로드 직후 SHA-256을 직접 재확인한다.
