# v3.3 BKU 독립 감사

2026-11-28 KST · Neon

## 동결 자료와 재실행

통합 커밋 `54ab4b40131dd4087e5366f43393fb1040005483`과 연구 커밋 `8220d02b7006b2d3b6ad9ac90b76097aa6a44af7`을 확인했다. 전체 계약 `5f6df010127cebe695ca104c310d9abb4451db2e`와 목표·소스 `264e651e81cb13affd58910c8059edc8b44921eb`, 지역 탐구 `14ba4ab`, 진단 `02c9e67`의 계보를 보존했다. 게시 파일 31개 중 8개는 원본 바이트로 일치했고, 23개는 Git 줄바꿈 정규화로 일치했다. 원본 CPU 88멤버, 체크포인트 38멤버, 동결 소스 25멤버를 해시로 확인했다. 헌장 P01–P18과 최신 마스터플랜의 범위를 적용했다. [BKU 보고서](https://github.com/9terry-student/ProtoMind-Growth/blob/54ab4b40131dd4087e5366f43393fb1040005483/research/omega_v33_bku_neon/RESULTS_KO.md)

`principle_bku.py`는 evaluator가 알려 준 10개 과제에서 각각 훈련 24개와 독립 검증 24개를 썼다. 선형 Ridge, SVD와 1·2·4·8차원 후보를 제공했다. 검증 손실과 차원당 0.005 벌점으로 선택한 뒤 새 과제의 4·8·16개 적응 및 별도 입력 개입을 비교했다. 이 원래 관측을 바꾸지 않고 공개 NumPy 소스로 32개 root·조건을 다시 실행했다. 차원 32/32와 모든 평가 MSE가 정확히 재현됐다. Raw Ridge는 새 과제 자료만 받았고 원천 정보량은 공유 방법과 달랐다. 새 실험은 같은 480개 원천 자료를 쓰는 전체 공분산 사전과 공동 다중과제 학습을 추가했다. [감사 원시 요약](reports/v33_audit.json) · [원본 소스·자료](https://drive.google.com/drive/folders/18dWObCKksGh77MPO8JQGY2sYnDmmU-Iv)

## 비용과 판정의 분리

`regional_bku.py`의 Local Inquiry는 평균 92.1875에서 판정 기준에 도달했으나 전체 512 query를 모두 기록했다. 자동 종료로 절감됐던 경험은 없었다. 총 판단용 관측은 96개 pilot, 512개 query, 1,024개 절대 검증을 합친 1,632개였고 원천 및 평가자용 관측은 별도였다. 새 CSI는 판정 즉시 한 개씩 수신하는 query를 중단한다.

`core_bku.py`, `life_bku.py`, `utility_bku.py`와 진단 계약에서 강한 직접 학습, 공통 실제 평가, 학습 전용 인증과 독립 데이터를 확인했다. `evidence_bku.py`, `inquiry_bku.py`, `regional_bku.py`의 유계·행동 확률·절대 적합성 조건은 CSI에서 계승했다. G002의 일반 평균 clipping 반증과 v3.2 복구 `97e048f`·`a1e095d`·`dcc10ce`는 원본 판정으로 유지한다.

Track A의 같은 자원 Replay는 강한 대조군의 필요성을 보였다. Track B와 P18은 관측 기능 검증을 구조 개수와 구분했다. 최신 ASTRA 검토의 동결 및 접근 경계와 같은 원칙을 적용했다. 다른 트랙 코드와 판정은 변경하지 않았다. [장기 마스터플랜](../../docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md)
