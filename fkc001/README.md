# PROTOMIND FKC-001: 실행 가능한 유한 대수에서의 자율 지식 생성

상태: **DEV 연구 프로토타입** (공식 ProtoMind Core 아님, 공식 브랜치에 병합하지 않음)

출처 원칙: HUMAN_SPECIFIED_PRIOR / EXTERNAL_RESEARCH_AGENT / CORE_GENERATED / EVALUATOR_ONLY

| 문서 | 내용 |
|---|---|
| [docs/01](docs/01_도메인선택_및_참고논문_비판.md) | 참고 논문(arXiv 2606.28747) 비판, 도메인 선택과 근거 |
| [docs/02](docs/02_아키텍처_및_수학.md) | 아키텍처, 수준 인증 정리, MDL, 커리큘럼, 자기 평가 |
| [docs/03](docs/03_가정_및_출처.md) | 필수 초기 가정과 자율 구성 지식의 구분, 숨은 감독 점검 |
| [docs/04](docs/04_실험결과.md) | E1–E4 결과 (원값 + 통계) |
| [docs/05](docs/05_실패_및_비용_로그.md) | 실패, 원인, 수정, 비용 |
| [docs/06](docs/06_판정_및_연구질문.md) | 가설 판정, 11개 연구 질문에 대한 답, 다음 단계 |
| [registry](registry/FKC001_PREREGISTRATION.json) | 사전 등록 (커밋 94d7f44, 실행 전) |
| [results/TABLES.md](results/TABLES.md) | 자동 생성 표 |

## 실행 방법

```
PYTHONUTF8=1 python -m fkc001.experiments.runner {p0|e1|e2|e3|e4} --workers 12
python -m fkc001.analysis.analyze
python -m fkc001.analysis.tables
```

E3는 E1 스냅숏을 읽으므로 E1 다음에 실행해야 함.
