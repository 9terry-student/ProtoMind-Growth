# BKU 연구 원장

2026-11-28 KST · Neon

- v3.2 연구 원본은 `97e048f`, 마스터플랜 원본 문단은 `a1e095d`, 원본 패치 줄바꿈 보존은 `dcc10ce`에서 복원했다.
- `5f6df01`은 본 가설과 판정 기준, `264e651`은 목표와 본 실행 소스, `14ba4ab`는 국소 탐구, `02c9e67`은 원본 위해 및 선택 순위 진단을 고정했다.
- [헌장 P01–P18](https://docs.google.com/document/d/1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk/edit) 및 기존 트랙의 연구 파일을 보존했다. 연구 결과 커밋과 장기 계획 통합 스냅샷을 별도로 게시한다.

| 실행 | 원시 단위 | 위치 |
| --- | ---: | --- |
| bkuCal001 | 6 환경·root | 독립 목표 교정 |
| bkuExplore001 | 6 환경·root | 탐색 생애 |
| bkuRep001 | 24 환경·root × 11 arm | GRU·Window factorial, 학습 권한, 부모 선택 및 비용 |
| bkuNull001 | 8 환경·root × 3 arm | IID 및 혼합 음성 대조 |
| utility001 | 24 환경·root | 3문맥, 2종 자식 및 상태 개입 |
| diagnostic003 | 24 oracle 적격 판단, 역사적 위해 10개 root·문맥 | 동일 root 진단 |
| inquiry001 | 384 정책·root·문맥, 5×1,024 합성 Null | 고정 행동 목표 검정 |
| inquiryRegional002 | 240 정책·root·문맥 | 새 지역 검정과 절대 적합성 |
| principle001 | 32 root·공유 조건 | 저차원 부분공간의 독립 전이 |

생애 내 후보, 반복 정책 및 동일 root의 재실험을 독립 표본으로 합산하지 않았다. v3.2 무효 optimizer alias 자료를 유지하고 BKU 결과에는 포함하지 않았다. 봉인 확증 집합은 실행하지 않았다.

- [계약](OMEGA_V33_BKU_DEV_CONTRACT.json) · [동결 목표](TARGETS_FROZEN.json) · [국소 후속 계약](REGIONAL_INQUIRY_CONTRACT.json) · [진단 계약](DIAGNOSTIC_CONTRACT.json)
- [결과](RESULTS_KO.md) · [수학](MATH_KO.md) · [독립 감사](V32_AUDIT_KO.md) · [연구 폴더](https://drive.google.com/drive/folders/18dWObCKksGh77MPO8JQGY2sYnDmmU-Iv)
- [요약과 대응 root](reports/summary_bku.json) · [검증](reports/verification.json) · [SHA-256](SHA256_MANIFEST.json)
