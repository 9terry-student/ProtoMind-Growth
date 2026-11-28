# OMEGA v3.6 ACI 제한적 독립 감사

기준 자료는 [연구 헌법 P01–P18](https://docs.google.com/document/d/1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk/edit), [전체 아카이브](https://drive.google.com/drive/folders/1STMxhjN5kA_KtY5My-jxRX1cJBo1nA2v), [ACI 연구 커밋](https://github.com/9terry-student/ProtoMind-Growth/commit/0e0c3dfa1e90d8bef62e371637d28742cb8e554e), [통합 스냅샷](https://github.com/9terry-student/ProtoMind-Growth/commit/f312a8f1cbb2f237edf29e9e873274b085edc11d)이다. 현재 연구의 선행 HEAD는 903387c0bc950fcaf488c793e8d9c8e93c73ddaf다. v3.5 복원 1efd6ec와 통합 61e628e는 선조로 확인했다.

## 동결 소스와 출처

Drive SHA-256 매니페스트의 배포 ZIP은 573,799바이트, 서로 다른 121개 이름, SHA-256 `7895fc70c04ccf1d7484d2a63d570534cdb8c7e20b2879845545a672cf9c5188`이다. 로컬 역사 디렉터리의 `delivery/archive002/ACI_SOURCE_INPUTS.zip`을 같은 해시로 확인했다. 필수 소스 9개, 다른 ACI Python 소스 6개 및 4개 계약의 ZIP 내용이 통합 Git blob과 모두 바이트 일치했다. 계약의 초기 출처 메타데이터에 적힌 `78090f247f94554ce7a0a6dfa3079a7cdbda61f22b3e8408594d772b37b19079b`은 바깥 `delivery`에 남은 첫 패키지의 해시다. 그 패키지에는 8개 이름 중복이 있고 `package_aci.py`도 최종본과 다르다. 필수 실행 소스는 두 묶음 모두 같은 Git blob이다. 실험은 통합 Git에서 가져온 소스로 실행했다. [Drive 소스](https://drive.google.com/file/d/1Tyj8nCe3KOue-3lzDygKYGSv2HAeSQzA/view) · [Drive 매니페스트](https://drive.google.com/file/d/1UCvDYInGze_2H-ZgNs0FSMYOK5AES5P6/view)

`OMEGA_V36_ACI_DEV_CONTRACT`, `CONDITIONAL_FOLLOWUP_CONTRACT`, `ADEQUACY_FOLLOWUP_CONTRACT`, `REPRESENTATION_FOLLOWUP_CONTRACT`와 해당 요약을 대조했다. v3.6 원장의 집계 `None` 오류와 첫 패키지 이름 중복 기록을 보존한다. v3.5 복구 패치의 재적용은 불필요하다. [ACI 연구 원장](../omega_v36_aci_neon/RESEARCH_LEDGER_KO.md) · [v3.5 독립 감사](../omega_v36_aci_neon/V35_AUDIT_KO.md)

Track A v1.5–1.7의 Snapshot과 Witness, Track B v0.5의 Live revision 후 재검증, P18의 정보 출처 규칙, ASTRA 기초 연구 001의 조상 제거/후손 학습 대조를 참조했다. 최신 SR-DEV-1 독립 검토에서는 과거 낙관 추정과 실제 사전순차 비용을 구분했다. 각 트랙의 판단과 코드는 원래 위치에 남아 있다. [Track A](../../docs/TRACK_A_EVIDENCE_LEDGER.md) · [Track B](../../docs/TRACK_B_V0_5_VERIFIED_REPORT.md) · [SR-DEV-1](../../docs/protomind-next/rev4-unified/selective-reuse/SR_DEV_1_CHATGPT_INDEPENDENT_RAW_RECOMPUTATION_KO.md)

## 감지와 분포

`ContextCore.detector`는 매 8행 갱신에서 이전 prefix를 ridge로 적합하고 16행의 규모 검증으로 행동별 분모를 수축 추정한다. 이후 마지막 16행의 지원 행동을 모아서 표준화 제곱 잔차 평균을 3.8과 비교한다. 최근 8행에 지원 행동이 4개 이상 있어야 하며 경보 사이에 간격을 둔다. x까지의 공통 지원이나 행동×x 조건부 평균은 검증하지 않는다. 참 평균 m, 동결 예측값 f, 조건부 분산 v에서 기대 제곱 잔차는 v+(m−f)²다. 오차가 큰 입력에 입력분포 질량이 옮겨도 이 값의 평균이 오른다. `conditional_followup.Directional`의 새 적합/검증 분리는 자료 재사용을 줄이지만 기존 모형의 구조 오차가 재가중되는 문제까지 제거하지 않는다. [감지 소스](../omega_v36_aci_neon/src/core_aci.py) · [방향 검증](../omega_v36_aci_neon/src/conditional_followup.py)

`SwitchingWorld.mean`은 내부 함수값을 먼저 제한한다. `outcome`은 여기에 Gaussian 잡음을 더해 다시 제한한다. `noise`에서 생성 평균 함수는 유지되며 관측 조건부 평균과 분산은 둘 다 달라질 수 있다. `panel`이 반환하는 값은 제한된 생성 평균으로, 잡음을 추가한 후의 관측 기대값과 일반적으로 다르다. 과거 `noise` 조건의 실험 판정은 원래 생성 개입 기준으로 읽는다. [세계 소스](../omega_v36_aci_neon/src/world_aci.py) · [수학 명세](MATH_KO.md)

## 기억과 후보 점수

기억의 계수와 출생 때 적합한 행동별 분산이 함께 저장된다. 같은 최근 관측에서도 불확실성을 과소 추정한 기억은 잔차/분산 항에서 과도한 벌점을 받을 수 있고, 넓은 분산의 다른 기억은 큰 오차 일부를 흡수한다. `refresh`는 해당 기억의 훈련행이 검증창에 겹치는 경우를 제외한다. Direct의 참조 점수는 `−.5 × min(10,n) × (1+log pooled_variance)`이며 같은 창에서 발행한 Direct 예측을 대조하지 않는다. SoftMemory의 신규 후보는 고정 log-weight −.9를 갖는다. 혼합 출력 NLL은 기억마다 행동별 분산을 평균으로 줄여 사용한다. 따라서 기억 검색의 점수, 운영 혼합의 분포, 독립 교정은 서로 다른 객체다. [감지 및 혼합 소스](../omega_v36_aci_neon/src/core_aci.py) · [실행](../omega_v36_aci_neon/src/run_context.py) · [집계](../omega_v36_aci_neon/src/analyze_aci.py)

## 반례와 개정

`run_inquiry.life`는 80행에서 첫 설명을 만든다. 적합성 위험 검정이 철회하면 계수를 `backup`에 넣고 실제로 계속 갱신되는 최근 24행 예측기로 넘긴다. 그 다음 24행 이상이 쌓인 첫 8행 갱신에서 독립 검증 없이 새 ridge를 동결한다. 따라서 실제 출생 경험은 24–31행이다. 고정 경계와 질문 우세 판정도 설명 교체를 유발한다. 결과 −0.08504의 부호는 과거 연구의 개선 방향 표기에 해당하며, 개정 팔의 신규 패널 MSE는 +0.08504 악화됐다. 이전 패널 악화는 +0.03529였다. Witness 계수 보존과 운영 복귀를 분리한다. [탐구 소스](../omega_v36_aci_neon/src/run_inquiry.py) · [탐구 집계](../omega_v36_aci_neon/src/analyze_inquiry_aci.py)

v3.7은 별도 신규 root에서 ACI NoRevision 실제 철회 시점을 재사용해 동일 관측을 hold, 동결, 계속 적응, 중심 사전, 지속 Direct에 제공했다. 사후 경계 진단은 가용 관측을 과거 구간별로 바꾸며 평가 전용이다. 이 런은 `NoRevision`의 고정 행동 전사에 조건화된다. 기존 `Early` 전체 정책을 재현하거나 질문·철회 및 배정의 총효과를 추정하는 설계는 아니다. 문맥이 다시 바뀐 결과와 생애 종료로 평가 불가인 경우도 분모에 남겼다.

## 계승할 과학적 판정

참 경계 +0.13029, 참 검색 +0.01798, 상호작용 −0.03059는 같은 모델 계열의 생애 개입 효과다. 경계가 바뀌면 미래 기억 품질까지 변한다. SoftMemory의 hard 대비 MSE 이득 +0.04526과 기능적 복귀 +6.86%p를 기록하되 복귀의 +15%p 문턱은 미충족이다. 조건부 탐지 상대 개선 +30.35%p와 음성 세계의 높은 거짓 경계율이 공존한다. 적합성 32행 갱신은 sustained의 0/16→16/16에 해당하고 bothWrong은 0/16이었다. Early/Late 유효 판정은 10/9, 격리 재생은 양쪽 유효 판정 0이다. 표현은 combo에서만 독립 이득이 확인됐고 latent는 실질 기준 미달이다. 운영 SoftMemory는 기존 Reinvest 대비 이익을 보였으며 강한 Direct 대비 MSE와 CPU 절충이 존재했다. [ACI 결과](../omega_v36_aci_neon/RESULTS_KO.md) · [적합성 코드](../omega_v36_aci_neon/src/adequacy_followup.py) · [표현 코드](../omega_v36_aci_neon/src/representation_followup.py)
