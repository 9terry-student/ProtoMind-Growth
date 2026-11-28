# SFK 연구 원장

2026-11-28 KST · Neon

## 계보와 사전 등록

- 연구 시작 기준은 `59f47d78be0a82442be8e13d67b164f087ad3605`다. v2.9 보존 패치는 `c2da9f77d801eb721b6bcd5ff5691ba42ca2625d`에서 복구했다. 원래 패치 `a7680dc7d34def0147165582b8027b547750cc11`의 마스터플랜 문맥이 맞지 않아 v2.9 원장 항목만 이어 붙였다. v2.9 원본 아카이브와 판정은 그대로 보존했다.
- 표현 계약 `5065bd8`, 교정 목표 동결 `7ae8cfc`, 생애 계약 `e8a23e6`, 합성·인증 후속 계약 `f767f9f`, 자연 상태의 후속 사용·K1X 보완 계약 `5d93d8d`가 결과를 읽기 전에 각 단계를 고정했다.
- 생애 내 같은 root의 여러 환경 또는 여러 arm은 독립 표본으로 합치지 않았다. 부모 학습과 평가용 호출을 분리했다. 우측 검열 사례와 출생 부재를 포함했다. 주요 대비의 family 내 Holm 보정, 처리별 대응 효과, 절대 nats 및 구간은 집계 JSON을 따른다.

## 실행 목록

| 실행 ID | 작업 | 비교의 목적 |
| --- | ---: | --- |
| sfkCal001 | 8 | 두 family의 별도 교정 root에서 독립 검증 목표 설정 |
| sfkExplore001 | 12 | 별도 탐색 root에서 표현·부모 조건 실행 |
| sfkRep001 | 24 | family당 12개 신규 DEV에서 동일 이력의 부모 기능 대조 |
| sfkLife001 | 40 | 신규 환경과 기존 회귀, 후보의 상태 계승과 독립 검증 |
| sfkChain002 | 24 | 통제된 두 번째 과제에서 직접 부모와 조부모 호출의 인과 효과 |
| sfkLatency002 | 12 | 자연 시험 후보의 출생 상태를 복제해 기간과 갱신 밀도 분리 |
| sfkNatural003 | 12 | 실제 자연 인증 상태 재현, 새 자식에게 이전하고 호출 대조 |
| sfkK1X003 | 12 | 발생 시점을 넘겨 K1X 관련·잡음 혼합 개방 회귀 재실행 |

총 144개 CPU DEV 묶음에 실패한 실행은 없었다. 생애 무인증과 후속 재사용의 미적격은 결과 안에 보존했다. 최초 K1X 회귀는 42블록에 끝나 개방 전 비교에만 해당한다. 원시 실행에 덮어쓰지 않고 후속 실행에서 바로잡았다. 합성·인증 지연·자연 상태의 후속 사용은 개발 후속 실험이며 해당 root는 독립 확인으로 합산하지 않는다. 전체 봉인 집합과 v3.0 확증 예약 집합은 미실행이다.

## 저장 자료

- [DEV 계약](OMEGA_V30_SFK_DEV_CONTRACT.json), [동결 목표](TARGETS_FROZEN.json), [생애 계약](LIFECYCLE_CONTRACT.json), [합성·인증 지연 계약](FOLLOWUP_CONTRACT.json), [자연 상태 이전·회귀 계약](HANDOFF_CONTRACT.json)
- [대응 효과와 자원 집계](reports/summary_sfk.json), [기계 검증](reports/mechanical.json), [체크포인트 역검증](reports/checkpoint_readback.json), [CPU 이식 대응 검사](reports/v29_platform_parity.json), [v2.9 기록 무결성](reports/v29_archive_audit.json)
- [전체 SHA-256 매니페스트](SHA256_MANIFEST.json), [원시 실행 ZIP](SFK_CPU_DEV.zip), [실행 입력 ZIP](SFK_SOURCE_INPUTS.zip), [체크포인트 ZIP](SFK_CHECKPOINTS.zip)
- [장기 마스터플랜](../../docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md), [Google Drive 보존 폴더](https://drive.google.com/drive/folders/1_2P2t6FjGBWUNsxhWMKEZF_AHnV-d7tQ)
