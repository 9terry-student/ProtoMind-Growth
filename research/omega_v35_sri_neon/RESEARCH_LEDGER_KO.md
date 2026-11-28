# SRI 연구 원장

Neon · H-OMEGA-SRI-001 · 2026-11-28 KST

## 계보와 입력

- **기준.** v3.4 CSI 연구 `8e7c734`, 통합 `7591a24`.
- **동결 소스.** `CSI_SOURCE_INPUTS.zip`과 `BKU_SOURCE_INPUTS.zip`(내용 주소 저장)에서 바이트 그대로 복원했습니다. 사용자 컴퓨터의 `ProtoMind-Archive/omega_v34_csi_neon`, `omega_v33_bku_neon`에서 가져왔습니다.
- **GitHub.** 이 세션에 GitHub 계정이 연결돼 있지 않아 push하지 못했습니다. 연구 변경과 통합 스냅샷은 git 패치(커밋 2개)로 보존했습니다.
- **플랫폼.** v3.4 win32 → v3.5 linux입니다. sriParity001에서 840/840 팔·생애의 사건 순서가 같았고 최대 차이는 2e-14였습니다. 수치는 합산하지 않았습니다.
- **다른 트랙.** 다른 트랙의 소스와 판정은 수정하지 않았습니다. 봉인 확증 집합과 v3.5 예약 110901–110916은 실행하지 않았습니다.

## 동결 순서 (runs/FREEZE_*.sha256)

| 시각(KST) | 동결 | 내용 |
| --- | --- | --- |
| 20:16 | 상위 계약 | `OMEGA_V35_SRI_DEV_CONTRACT.json` 작성(가설 7개, root 범위) |
| 20:36:40 | B | `SCOPED_CONTRACT.json`, scoped/bank/world 소스 |
| 20:39:50 | C | `REPRESENTATION_CONTRACT.json`, repr 소스 |
| 20:40:58 | D | `RECURSIVE_CONTRACT.json`, recursive 소스 |
| 21:00:56 | E/F | `INQUIRY_CONTRACT.json`, active 소스 |
| 21:01:33 | B 수정 A | 빈 은행 재구성 예외. 탐색·재현 전체 재실행 |
| 21:01:33 | E/F 재시작 | 수정 A 반영 후 재시작 |
| 21:06:25 | G | `RESOURCE_CONTRACT.json`, resource 소스 |
| 21:06:37 | B 수정 A 표기 정정 | 시각 오기만 고침 |
| ~21:12 | E/F 수정 B | 탐색 root를 110401–110406으로 축소(출력 0개일 때) |

## 실행

| 실행 | 단위 | 목적 | 상태 |
| --- | ---: | --- | --- |
| sriParity001 | 84+56 생애 | v3.4 linux 재실행 | 유효 |
| sriAuditScope001 | — | A1 범위, A4 탐구 개시 | 유효 |
| sriAuditGuard001 | 192 생애 | A2 확장 Guard 오인증, 재사용 | 유효 |
| sriAuditRecursive001 | 48 생애 | A3 참 부분공간 감사 | 유효 |
| sriScopedCal002–005 | 32씩 | B 기계 보정 | 보정 전용, 합산 안 함 |
| sriScopedExp001, Rep001 | 73, 62 | B, 예외로 중단 | `*_INVALID_empty_bank_crash`, 분석 안 함 |
| sriScopedExp002 | 96 | B 탐색 | 유효 |
| sriScopedRep002 | 128 | B 재현 | 유효 |
| sriScopedAudit001 | 128 | B 독립·Null 오인증(감사 root) | 유효(수정 A 경로 미도달) |
| sriReprCal001 | 20 | C 보정 | 보정 전용 |
| sriReprExp001, Rep001 | 60, 80 | C | 유효 |
| sriRecExp001, Rep001 | 36, 48 | D | 유효 |
| sriActiveExp001, Rep001 | 24, 64 | E/F | 유효 |
| sriResource001 | 128 | G CPU 재투자 | 유효 |

## 오류와 수정 기록

- **sriScopedCal001 삭제.** 첫 실행은 MTL rank 상한 오류로 중단됐습니다. 수정 후 같은 이름으로 다시 실행했는데, 다음 보정(Cal002) 전에 `rm -rf`로 디렉터리를 지웠습니다. 원시 출력은 사라졌고, 삭제 전에 만든 요약 보고서 `reports/scoped_sriScopedCal001.json`만 남아 있습니다. 보정 전용이었고 판정에 쓰지 않았습니다.
- **B 보정의 연속 수정(Cal002–005).**
  - 직접 학습 선택지를 사전 3개에 대한 증거로 바꿨습니다.
  - 방향 검사에서 직접 학습 선택지를 뺐습니다.
  - 기저를 비정규화 행 SVD로 바꿨습니다.
  - 생애 내 패킷 전향 시험을 부호검정 오류 배분 시험으로 바꿨다가 판별력이 없어 기각했습니다. 최종적으로 신규 구간 확인으로 바꿨습니다.
- **B 수정 A.** 이긴 LOSO 구성을 전체 구간으로 다시 만들 때 빈 은행이 나오면 예외가 났습니다. 이제 이를 비채택 제안으로 기록합니다. 중단된 001 실행은 보존했습니다. 중단 전에 탐색 일부(73생애) 요약을 화면에서 봤지만 규칙은 바꾸지 않았습니다.
- **E/F 보정(교정 root 110001 한 개).**
  1. 탐침 행동을 변화 점수와 구간 추정에서 제외
  2. 과거 문맥을 중심 사전분포로 표현
  3. 질문 시점 동결
  4. 상한을 둔 손실 차 점수
  5. 법칙을 사전 안에 둠, 척도 0.85
  6. 문맥 = 최근 40관측
  
  모두 계약의 `calibration_history`에 기록했습니다.
- **E/F 첫 탐색 실행.** 수정 A를 반영하려고 중단했습니다. 완료 단위 0개 상태에서 디렉터리를 지웠습니다.
- **비교군 CPU 불일치.** G의 재투자 직접 학습기는 후보 탐색 집합이 소진돼 SRIK 예산보다 적은 CPU(평균 0.5초 대 3초)를 썼습니다. 이 비교는 CPU 동일 비교가 아니라 "더 적은 CPU의 직접 학습기" 비교로 보고합니다.

## 보존

- [계약](OMEGA_V35_SRI_DEV_CONTRACT.json) · [하위 계약](contracts/) · [결과](RESULTS_KO.md) · [수학](MATH_KO.md) · [v3.4 감사](V34_AUDIT_KO.md)
- [보고서 JSON](reports/) · [검증](reports/verification.json) · [매니페스트](SHA256_MANIFEST.json)
- 원시 패키지(`SRI_CPU_DEV.zip`), 체크포인트(`SRI_CHECKPOINTS.zip`), 패치(`omega_v35_sri_neon.patch`)는 Drive 폴더에 있습니다.
