# P1ST-001 연구 계획 (Phase 1 — Fundamental Single-Tool Learning Architecture)

## 최상위 질문
단 하나의 기초도구(스칼라 연속 연산 도구)를 인간 지식·수식·라벨 주입 없이 감각-행동 경험만으로 진정하게 "이해"하는 Modified JEPA 학습 원리는 무엇인가? 기존 JEPA의 구조적 불충분성을 극복하고, 정규 좌표 복원·방해변수 순화·다중 스텝 합성·대수 법칙 자율 발견·관계 전이·자기 반증(`ABSTAIN`)을 단일 원리로 달성할 수 있는가?

## 연구 단계

| 단계 | 내용 | 시드 | 권한·상태 |
|---|---|---|---|
| Stage 1 | 기초도구 1종 선정(`docs/01`) + 독립 수학 정립(`docs/02`) + 적대적 수학 검토 | 리뷰어 프로브 `1109001-1109099` | 진행 중(비경사) |
| Stage 2 | CO-JEPA, 강력 기준선, 절제(ablation), SOW-1..4 구현 + 계약 테스트 + 스모크 | 비보고 `1100001-1100199` | 대기(비경사) |
| Stage 3 | 사전등록 동결 커밋 후 Phase 1A DEV 1회 실행(P1ST-1..5, 24 roots) + 사후 독립 감사 | DEV `1101001-1101424` | 대기(비경사) |
| Stage 4 | Phase 1B 신경 CO-JEPA(`G-MIXDOG-05`) 등록안 작성 및 보존 패키지 검증 | 제안 `1102001-1102025` | **경사 잠금(0 step, 사용자 승인 대기)** |

## 비범위 (재정립 지침 §3, §4)
- 연합학습, 다수 학습기 공동 최적화, 개념세포 라이브러리, 재귀 계층 합성, 기존 ProtoMind/RKC/HFC/LCN/ASTRA/OMEGA/ContraMamba 모듈 계승은 모두 범위 밖이다.

## 권한 및 보존
- 비경사 연구는 승인 범위 안. 신규 gradient step = 0 (`G-MIXDOG-05` 잠금, `G-MIXDOG-01..04` 영구 잠금/미실행).
- 유료 API 미사용. 기존 UFR-001..003 및 공식 브랜치 불변 보존.
- GitHub(`research/nous-jepa-phase1-single-tool-001`)와 Google Drive(`PHASE1_SINGLE_TOOL_001/`) 양쪽 보존 및 무결성 검증.
