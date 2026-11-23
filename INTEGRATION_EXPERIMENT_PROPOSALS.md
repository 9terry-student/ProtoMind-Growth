# 통합 실험 제안

스냅샷 c334dd4f949197d1804baf97c1ad6199e7e2c6bdb5138b5baa9006fdd1bb6502 · 2026-11-23T00:49:25.885652+00:00

## 승인 전 연구 설계

독립 개발 환경에서 평가 정의만 공유합니다. 학습된 기억, 평가 정답, 숨은 규칙 및 시드는 격리합니다.

### 1. 가역적 비활성화와 구조 수정

같은 관측·행동 예산으로 즉시 수정, 가역적 비활성화, 전향적 증거 통과 후 수정을 비교합니다. 변화 감지 지연, 무관 관계 보존, 계획 성공, 오승인을 계측합니다. 오승인을 줄이며 무관 관계를 보존한다는 공동 기준에 미달하면 제안을 기각합니다. [P18 동결 매니페스트](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/p18_v8/artifacts/CONFIRMATION_FREEZE_V8.json) · [P18 원시 집계](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/p18_v8/artifacts/CONFIRMATION_RESULT_V8.json) · [Track B 동결 매니페스트](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/docs/v106_confirmation_freeze.json) · [Track B 실험 원장](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/docs/v106_experiment_ledger.json)

### 2. 능동 질문을 사용한 계획 경로 재검증

계획의 막힌 관계를 질문 기반 선택, 무작위 선택, 도달성 폴백에 같은 개입 예산으로 제공합니다. 첫 시도 계획 성공률과 휴면 관계 오활성화를 독립 환경 단위로 비교합니다. 같은 예산의 폴백 대비 계획 개선이 재현되지 않으면 이점을 보류합니다. [Track B 동결 매니페스트](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/docs/v106_confirmation_freeze.json) · [Track B 실험 원장](https://github.com/9terry-student/ProtoMind-Growth/blob/239c1fd2ffca0e44f566f326b0294e0fc4abcdbc/docs/v106_experiment_ledger.json)

### 3. 내부 표현 후보의 반례와 전이

고정 후보군과 내부 표현 생성 조건에 같은 신규 관측을 제공합니다. 후보 생성 시점, 경쟁 가설의 구별 개입, 반례 뒤 부분 수정, 별도 환경에서의 기능 전이를 비교합니다. 비공개 평가와 누출 감사 뒤에 시험합니다. [P18 E2 표현 생성 계약](https://github.com/9terry-student/ProtoMind-Growth/blob/60dac056c1ee5c43681c0433990f4f3f85262969/docs/P18_E2_REPRESENTATION_CONTRACT_KO.md) · [Git CPU 전체 해시 원장 및 최근 원시 기록](https://github.com/9terry-student/ProtoMind-Growth/blob/be6e13d2a8014f850845721747db8b7a744d0c69/continuous-cpu-r000190-b54878f173c2e032.zip)

이 자료는 연구 관리용입니다. 새 실험과 확증 실행에는 기존 승인 절차가 적용됩니다.
