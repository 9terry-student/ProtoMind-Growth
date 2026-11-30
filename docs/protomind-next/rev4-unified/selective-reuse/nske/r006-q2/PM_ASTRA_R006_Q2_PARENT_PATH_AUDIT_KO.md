# PM-ASTRA Research 006 Q2 부모 경로 감사

2026-11-30 KST · Q1 동결 배포의 코드와 Q2 DEV readback

## Q1에서 실제로 사용한 경로

Q1 V3 `srpd_v3_execution.py`는 family별 8개 w80 체크포인트 각각에 `srpd_store.live_node_levels`를 호출한다. 이 함수는 `unified.make('Rev4_LCEBOF').eval()`과 `load_state_dict(w80_theta.pt)` 후 `r4_live.support(f, r_env)`를 전달한다. 지원 배열은 FP64 `[3,16,24,3]`으로 마지막 축은 (관측, 행동, 다음 관측)이다. 지원 RNG 키는 (환경 root, family ID, 900000 + law 슬롯, g, 1)이고 query 계열은 마지막 구분자가 2다. 지원은 lane별 한 에피소드이며 각 G에서 초기 상태를 다시 뽑는다. G0–G2 인덱스와 보고서의 G1–G3 관계는 아래와 같다.

| Q1 배열 인덱스 | 문서 표기 | 현재 T 지원의 정상 부모 | 다음 세대로 전달되는 산출물 |
|---:|---|---|---|
| 0 | G1 | `None` | 해당 lane의 G1 T=24 `Bundle.parent` |
| 1 | G2 | 정상 G1 T=24 | 해당 lane의 G2 T=24 `Bundle.parent` |
| 2 | G3 | 정상 G2 T=24, 그 과정에 G1 T=24 사용 | 현재 적응의 export, Q1 scope에서 후속 소비 없음 |

`T=(4,8,12,16,24)`의 다섯 적응은 G에 들어올 때 받은 동일 부모를 쓴다. 루프가 끝날 때만 `par=b.parent`가 실행된다. G1 T4/T8/T12/T16의 결과나 G1의 query는 G2에 들어가지 않는다. G2의 같은 짧은 T 결과도 G3에 들어가지 않는다. 구현에는 후속 G에서 앞선 G의 원시 지원을 다시 로드하는 경로가 없다. 같은 배치의 lane별 적합 상태는 bridge 없이 분리된다. K2의 `available.any()`는 배치 차원의 후보 계산 여부를 결정하되, 각 lane의 가용성 mask가 없는 후보의 점수를 `−inf`로 설정한다. 따라서 lane 0에 K2 부모가 있다는 사실이 다른 lane에 양의 혼합 질량을 전달하지 않는다.

## 저장·소비와 실제 계산

`unified.Parents`는 메모리에 존재하는 동결 dataclass다. K1 dict의 7개 FP64 tensor와 K2 계수·RMS를 담고, 안에 이전 `Parents` 객체를 보관하지 않는다. (G_{k-1})의 데이터 효과는 그 export를 통해 (G_k)에 전해진다. 정상 Q1 store에는 query digest, 적분 수준, Mix 중심화 node 벡터와 `wbar`가 남는다. 그 파일만으로 부모의 원래 계수나 lineage 내부의 중간 상태는 복원되지 않는다. Q2 forecast에는 부모 입력·출력과 자식 계산 결과를 key별 배열로 함께 보존한다.

| 분기 | 부모 저장 및 실제 읽기 | 후속 상태와 예측 |
|---|---|---|
| K1 StableK1 / Rev3 | `w_inline[16,20]`, `s_rms[16]`, `dw_c/db_c[16,20]`가 실제 소비된다. `w_state_sealed[16,6]`, `Sigma_sealed[16,26,26]`, `sigma2_sealed[16]`도 같은 객체에 들어가지만 다음 G의 부모 feature가 직접 읽는 필드는 앞의 네 개다. | 직전 모델의 20항 `psi3` 점수에 `w_inline/s_rms`를 적용하고 포화시킨 (u)에서 ([u,\tanh(2u),u^2,u a])를 생성한다. 부모 dict가 있으면 `StableK1.posterior`가 3개에서 5개 모형으로 늘고 사전확률도 바뀐다. 그 열과 현재 지원의 GRU 표현을 사용해 경험 베이즈 조정, QR 추정, 가상 점에서의 재컴파일로 자식 K1을 만든다. query는 이 자식의 sealed 평균·공분산을 사용한다. |
| K2 LC | `k2_w[16,17]`, `k2_rms[16]`가 소비된다. 입력 (w)를 RMS로 정규화하고 프로젝트 부호를 고른 뒤 (2^{-32}) 격자로 반올림한다. 행의 `k2_w` 하나라도 0이 아니면 그 lane에서 operator/joint가 활성화된다. | 고정 행동 기저에서 부모 함수 (u(a))를 만들어 operator/joint 적응의 열에 포함한다. 각 kind의 현재 지원에 대해 HMM smoothing·가중 QR을 수행하고 함수 근사 계수를 다시 컴파일한다. 근접 동률 규칙으로 고른 kind의 17항 계수와 RMS를 export한다. query는 각 자식 kind의 재컴파일 계수·잠재상태 평균과 분산을 사용한다. |
| Mix | 현재 적응의 K1 evidence와 K2 log score에서 `Bundle.log_weights`를 새로 계산한다. | `levels_parts`는 공개 prefix 네 전이의 우도를 자식 log weight에 반영한다. 최종 행동을 32개 지정 node로 치환해 각 K1/K2 평균 및 Mix 수준을 계산한다. query prefix는 예측 시점의 가중치에만 쓰인다. |

직접 소비 필드와 활동도는 P/R에서 달라지는 열 수와 분기 사전확률을 포함한다. 따라서 P–R은 **상속 경로 전체**, X와 C는 활성 가능성을 그대로 두고 내용에 개입하는 진단이다. X의 경우 실제 donor K2의 영 계수는 해당 lane의 가용성도 바꿀 수 있어 readback에 셌다. K1·K2의 동시 오염이 개별 분기의 원인 몫을 식별하지는 않는다. 실제 부호·스케일 게이지 확인은 DEV 수치기록을 따른다. 기존 R41과 TAU의 실패 이력에서 W1 K2 격자 한 칸의 변동이 예측 차이로 증폭된 사례 때문에 exact 복원, 게이지, Windows–WSL 비교를 각각 측정했다.

## 출처와 권한 경계

| 출처 분류 | 이 실험에서 해당하는 것 |
|---|---|
| `HUMAN_SPECIFIED_PRIOR` | W1/W2 세계·세대 법칙, K1/K2 아키텍처·후보 목록, 17항 행동 기저, 사전확률, 지원·query 설계, 적합 및 seal 규칙 |
| `EXTERNAL_RESEARCH_AGENT` | H-ASTRA-RKF-001, P/R/X/C/D 실험, donor 배정·회전·실용 효과 기준, 연구 보고와 해석 |
| `PROTOMIND_CORE_GENERATED` | 고정 prior에서 지원 관측으로 산출한 K1·K2 내부 tensor, 활성 후보 점수와 선택, 후속 seed별 운영 상태. w80 파일은 기존 훈련을 거친 공통 초기화다. |
| `EVALUATOR_ONLY` | (m(h)), 실제 숨은 상태·타깃, oracle의 law 함수와 계수, factual TEST A/Y, 채점·추론. world의 세 부호는 X 배정과 사후 층화 기록에만 사용한다. |

모형 함수에 전달한 것은 지원, Q의 공개 prefix와 마지막 행 `(o₄,0,0)`, 고정 theta, 지정 부모뿐이다. 전처리 프로세스는 보관 컨테이너를 읽어 허용 배열만 새로 썼다. 예측은 마스킹 fixture만 읽고 원본 R41 아카이브·평가 oracle 없이 실행되었다. 채점 프로세스가 예측 파일을 읽어 원시 입력과 결합했다. NSKE가 조회한 factual 데이터는 UPDATE의 마지막 action/outcome이다. support의 다음 관측은 현재·과거 지원 내에서 사용할 수 있는 결과다. G1/G2/G3 사이의 경험 경계는 부모 계량 진단과 D의 단일 시퀀스 구성을 통해 드러난다.

OMEGA v4.2 RPI의 같은 모델 내 제거·교환·정확 복원과 동일 경험 직접 학습 비교가 통제 설계의 참고다. 그 연구의 전체 이력 대조 열세 및 생애 비용 회수 실패는 별개 결과이며 ASTRA 결합 성과는 미측정이다. 이 Q2가 관찰한 적응과 컴파일은 P17의 운영 경로 증거다. P18의 자율 개념·이론 발명, 능동 실험 선택, 환경 인과 발견은 이 절차의 평가 범위 밖이다. [RPI 결과](../../../../../../research/omega_v42_rpi_neon/RESULTS_KO.md) · [Q1 V3 실행 코드](../srpd-v3/overlay/srpd_v3_execution.py) · [Q1 분석](../srpd-v3-mixed-analysis/SRPD_V3_MIXED_FINAL_REPORT_KO.md)
