# ProtoMind Next — Stage 0 연구 재정렬
2026-11-26 KST | 설계 및 문헌 검토 완료, 실행 미실시

## 범위와 보존
- 근거: RESEARCH_CONSTITUTION.md (Drive 문서 1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk, revision AHj4eMSi2DKh3_QKZPAus_3uoEs4ZZZ_l1W3wufwtGY75vRLk9T8P51bGqy5gwYgeFz2vpRSqPmQo2Wo2SmETKICTwnEg-uUGo4) 전문과 공통 연구 관리 지침.
- 기존 P01–P18, P18/Track B/AI-Edison의 독립 연구, ALG 비교 자료, PM-DISCO-010/011을 변경하지 않는다. PM-DISCO-011은 보존하고 신규 Next 연구의 필수 실행 조건에서 제외한다. 실제 Git 브랜치 생성 또는 Drive/Git 변경은 이번 작업에서 하지 않았다.
- Next는 독립 실험 경로이며 JEPA·DiscoRL·동적 공간 모두 검증 가능한 후보이지 최종 아키텍처가 아니다. 세포·Router는 필수가 아니다. 인간 지식 무주입과 초기 학습 알고리즘 제공의 경계를 P05/P06에 따라 명시한다. 공개 가중치 사용군은 EXTERNALLY_INITIALIZED, 무작위 초기화 경험 학습군은 사전 제공 구조를 명시한 Cold Start로 분리한다.
- 최상위 평가는 학습 능력과 추론 능력, 궁극적 목표는 P18의 자율 개념·가설, 설명·예측, 경쟁 가설 구별, 이론 수정, 재사용·전이, 형식적 지식이다. 경험적·형식적 검증 및 내부·환경 개입은 구분한다.

## 선행 연구 및 신규성 경계
- LeJEPA: https://arxiv.org/abs/2511.08544 — SIGReg 기반 표현 붕괴 방지.
- LeWorldModel: https://arxiv.org/abs/2603.19312 및 https://le-wm.github.io/ — 행동 조건부 잠재 예측과 SIGReg, 잠재 계획.
- ALeWM: https://arxiv.org/abs/2609.32921 (2026-09-26) — 고정 최대 폭에서 입력 prefix 용량 선택 및 MixSIGReg. 적응적 잠재 용량 자체는 신규 기여가 아님.
- DiscoRL: https://www.nature.com/articles/s41586-025-09761-x — 정책과 예측 표현 갱신 규칙의 메타학습. 공개 Disco103은 독립적 규칙 발견 증거가 아님.
- Metz et al.: https://arxiv.org/abs/1804.00222 — 비지도 표현 학습 갱신 규칙의 메타학습 선례.
- DreamCoder: https://pubmed.ncbi.nlm.nih.gov/37271169/ 및 PowerPlay: https://arxiv.org/abs/1112.5309 — 재사용 가능한 지식과 자기 생성 과제의 선례.
- RC-aux: https://arxiv.org/abs/2605.07278 — 잠재 예측 정확도와 계획 유용성을 분리할 근거.
- 따라서 Next의 연구 질문은 경험에서 형성된 내부 지식이 후속 지식의 형성에 내용 특이적인 인과적 기여를 하며 그 효과가 반복 누적되는지이다. 이것도 최초 연구라고 주장하지 않는다.

## Stage 1 (PM-NEXT-001) 개발 실험 계약 초안
가설 H-NEXT-REP-001: 무작위 초기화한 행동 조건부 잠재 예측 학습이 관측 잡음과 표현 붕괴를 구분하고, 동일 경험의 관측 직접 예측 및 비학습 표현 대조보다 후속 행동 선택에 유용한 표현을 형성할 수 있다.
- 원본 LeWM의 핵심 예측 및 SIGReg 구현을 고정 출처에서 확인하고 수치 관측 인터페이스로 적응한다. 전체 원본 픽셀 실험 재현으로 부르지 않는다.
- 고정 폭부터 시작. 조건: LeWM 방식, 관측 직접 예측, 랜덤 고정 encoder+학습 predictor, 정규화 제거 음성 대조. 학습 경험과 행동·평가 예산을 맞추고 실제 파라미터 및 계산 비용 보고. 잠재 오차만으로 직접 비교하지 않는다.
- 구조가 다른 두 계열(예: 비선형 제어 동역학, 지연 효과가 있는 이력 의존 전이), 관측 nuisance 및 식별 불가능한 음성 조건. 이력 조건에는 동일 이력 정보 제공. 참조 함수·숨은 상태·세계 식별자는 평가기에만 제공. 새 개발 시드와 미공개 확인 시드를 분리한다.
- 학습: 우선 동일한 외생 행동으로 수집한 전이 경험, 정답 개념/교사 없이 next observation을 자기지도 신호로 사용. 이것은 표현 형성 기초시험이지 P08의 자율 탐구 실증이 아니다.
- 평가: 표현 붕괴/유효 rank, 공통 외부 지표(행동별 실제 결과 및 목표 달성·regret), 미경험 초기상태/행동 조합, 같은 예산에서 경험 대비 개선. 모든 모델에 동일한 계획 후보 및 horizon; 평가 중 gradient 차단. 관측 목표만 제공하고 oracle은 정책에 노출하지 않는다. 내부 개입·sham·복원과 환경 개입은 별도 기록.
- 초기 실패 해석: 붕괴 방지 자체의 효과, 예측 가능한 nuisance에 대한 shortcut, 식별성, 계획 지표 및 계산 예산을 분리. 성능이 나쁘면 JEPA가 필수라는 가정을 폐기 가능. 같은 가정의 독립 반복 반증 후 미세 조정 제한.
- Stage 2에서만 능동 경험 생성과 Disco103/Actor-Critic 비교를 추가. 연속 잠재 표현의 메타갱신은 별도 Meta-JEPA 가설, 공개 Disco103을 그대로 JEPA 손실에 대입하지 않는다. Stage 3 적응 폭 비교에는 ALeWM와 동등 폭 및 계산 예산 대조를 고려.
- Stage 1 아직 미구현·미실행. GPU 실험은 T4 두 장 독립 worker, 설치 및 학습 시간 분리, 결과/실패/체크포인트 보존. 숫자 예산은 실제 실행 전 동결한다.
