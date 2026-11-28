# RSL 연구 원장

2026-11-28 KST · Neon

## 계보

- 기준 v3.0 SFK `1b8ed67b8cab08fdcd45de53e932391695a7b916`에서 연구를 분기했다. 연구 헌장 P01–P18과 동결 연구 계약을 함께 읽었다. [연구 헌장](https://docs.google.com/document/d/1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk/edit)
- v3.1 본계약 `ab9b72c`, 독립 교정 목표와 Core 동결 `f77ebe8`, 앵커 진단 `da9f206`, 선택 전 진단 `25e3945`, 예산이 같은 순위 시점 실험 `3aa904f`, 깊은 edge 재생 `db16dac`, 같은 root의 기준군 비교 `30b3ed1`을 출력 판독 이전에 각각 고정했다.
- DEV001의 신규 재현은 기제 후속 실험과 통합하지 않았다. 원래 v3.0 100304 및 v2.9 PyTorch–NumPy 대응은 별도 보존했다. 기존 타 연구의 기준과 봉인 확증은 보호했다.

## 실행 목록

| 실행 ID | root·환경 묶음 | 목적 |
| --- | ---: | --- |
| rslCal001 | 12 | 독립 WarmGRU 목표 교정 |
| rslExplore001 | 12 | Core와 기존 SFK 초기 생애 비교 |
| rslRep001 | 36 | Cold-Start 합성, 전향 분기 및 누적 비용 |
| rslNull001 | 32 | IID Null 및 mixed의 인증 위험 |
| rslBottleneck002 | 24 | 고정/이동 앵커, 갱신 밀도, 실제 관측 Replay |
| rslSelection003 | 36 | 동일 root의 최초 부모 가능 상태에 대한 선택 전 조작 |
| rslRank004 | 16 | 같은 예산에서 부모 순위만 바꾼 신규 DEV |
| rslDeep005 | 16 | 동일 순위 root에서 깊은 출생의 전향적으로 정한 replay |
| rslRankCost006 | 16 | 순위 root의 동일 원천과 경험에 강한 기준군 비교 |

총 200개 CPU DEV 묶음이다. 선택 전·깊은 edge·비용 진단은 같은 root를 다시 사용했으므로 본실험과 더해 표본 수로 쓰지 않았다. 연구 내용 커밋과 장기 마스터플랜을 포함하는 통합 스냅샷을 구분했다.

## 보존 자료

- [계약](OMEGA_V31_RSL_DEV_CONTRACT.json) · [동결 목표](TARGETS_FROZEN.json) · [인증 병목](BOTTLENECK_CONTRACT.json) · [선택 전 개입](SELECTION_CONTRACT.json) · [순위 실험](RANK_CONTRACT.json) · [깊은 edge](DEEP_EDGE_CONTRACT.json) · [기준군 비용](RANK_COST_CONTRACT.json)
- [대응 root 및 비용 집계](reports/summary_rsl.json) · [체크포인트와 기계 검증](reports/verification.json) · [고정 정책 누적 곡선](reports/RSL_LIFETIME_CURVES.png)
- [SHA-256](SHA256_MANIFEST.json) · [원시 자료](RSL_CPU_DEV.zip) · [동결 입력](RSL_SOURCE_INPUTS.zip) · [장기 마스터플랜](../../docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md)
- [Drive 보존 폴더](https://drive.google.com/drive/folders/138ZtpD-9g6AuP3gKeWQeUBHNj5bkL6mJ)
