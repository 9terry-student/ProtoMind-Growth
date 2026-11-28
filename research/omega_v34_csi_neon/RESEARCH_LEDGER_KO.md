# CSI 연구 원장

Neon · 2026-11-28 KST

## 계보와 동결

- BKU 연구 `8220d02`, 통합 `54ab4b4`, 작업 브랜치 시작 `bf28274`를 사용했다. 기존 복구 커밋과 다른 트랙은 보존했다. [P01–P18 헌장](https://docs.google.com/document/d/1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk/edit)
- `b3a6d49` 전체 계약, `b689c0a` 운영 소스·목표 동결, `79f6800` inquiry, `5dc8f11` 방향 대조, `5408b15` CPU 재측정, `73c4e5a` 자원 재투자를 각 후속 결과 전에 고정했다.
- 첫 inquiry 실패 `csiInquiry002`는 BothWrong의 평가 축 문제였다. 원본 해시와 실패 영수증을 보존했고 고정한 본 정책과 같은 `csiInquiry002R`로 평가만 수정했다.
- 교정, 탐색, 재현 및 Guard를 합산하지 않았다. Inquiry와 대응 자원·첫 구조 재생은 각각 별도 목적을 갖는다. 모든 봉인 확증은 미실행이다.

| 실행 | 수 | 목적 |
| --- | ---: | --- |
| csiLinearCal001 | 8 환경·root | 원천 대응 선형 실험 기계 교정 |
| csiLinearRep001 | 24 환경·root | 공유·독립 48과제 운영 정지 |
| csiCal001 | 28 환경·root | 익명 목표 동결 |
| csiExplore001 | 42 환경·root | 탐색 생애 |
| csiRep001 | 84 환경·root | 계보·분화·전이 메커니즘 |
| csiInquiry002 | 1 실행 실패 | 평가 배열 오류, 유효 집계 없음 |
| csiInquiry002R | 240 정책·환경·root | 실제 정지·적합성·복귀 |
| csiGuard003 | 56 신규 + 84 첫 구조 재생 | 자유도 대응과 거짓 통합 |
| csiTiming004 | 24 이전 환경·root | 같은 정지 CPU 반복 측정 |
| csiResource005 | 84 이전 환경·root | 새 경험 없이 직접 CPU 재투자 |

## 보존

- [계약](OMEGA_V34_CSI_DEV_CONTRACT.json) · [동결 목표](TARGETS_FROZEN.json) · [방향 대조](GUARD_CONTRACT.json) · [탐구](INQUIRY_CONTRACT.json) · [CPU 재측정](TIMING_CONTRACT.json) · [자원 재투자](RESOURCE_CONTRACT.json)
- [결과](RESULTS_KO.md) · [요약](reports/summary_csi.json) · [검증](reports/verification.json) · [누적 비용](reports/CSI_RESOURCES.png)
- [원시 패키지](CSI_CPU_DEV.zip) · [동결 실행 소스](CSI_SOURCE_INPUTS.zip) · [매니페스트](SHA256_MANIFEST.json)
- [Drive 연구 폴더](https://drive.google.com/drive/folders/1zSow53k9JilXFA_CRGgDdvdGlnMApBtb) · [장기 마스터플랜](../../docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md)
