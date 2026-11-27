# ChatGPT 인계 — Unified Rev 4

당신은 Research 005의 독립 구현·감사 담당자다. 목적은 Future Knowledge Construction이다. 이 인계와 보완 명세는 공식 36-job R4-0에 앞선 계산 계약이다. R4-1 및 R4-2는 HOLD다. 이번 참조의 통과를 W1 비열등성, W2 개선, 재귀 지식 성장, 독립 확증의 성립으로 해석할 수 없다.

## 입력 및 재현

1. 이 폴더의 보완 명세, 단일 DEV 계약, unified.py, verify_unified.py, unified_gates.json, SHA256_MANIFEST.json과 실패 시도를 읽어라. SHA-256을 먼저 대조한다.
2. 기존 Rev31 Stage B ZIP과 관측 완료 W2 결과 ZIP을 확보한다. 소스 ZIP은 감사 ZIP의 inputs 안에 있다. W2 결과의 14개 조각은 번호순으로 결합한다. 무결성 기준은 verify_unified.py의 STAGE_B_SHA와 OLD_W2_SHA다. [감사 ZIP](https://drive.google.com/file/d/1yyTrmBJcAKYyf7XImQLvcXektCvHgBCd/view) · [관측 완료 W2 결과 조각](https://drive.google.com/drive/folders/1yfmehHfQGrd4ZRyDqmXFZW6mBJ0zwSMb) · [W2 조각 매니페스트](https://drive.google.com/file/d/12A_bTWvCxJkpebIDbgJCPKO2DeR5RG7T/view)
3. NumPy, SciPy, CPU PyTorch가 있는 환경에서 아래를 실행한다. 출력 경로에는 새 파일을 지정한다.

    python verify_unified.py --stage-b /path/to/ProtoMind_PM_ASTRA_NEXT_REV31_STAGE_B_IMPL.zip --observed-w2 /path/to/PM_ASTRA_NEXT_REV31_W2_DEV_RESULTS.zip --output gates_replay.json --checkpoint synthetic_replay.pt

기제 검증은 합성 3윈도우와 관측 완료 W2의 저장 입력·Rev31 체크포인트 일부를 사용한다. 기존 63-param 04b 학습 재현, 신규 DEV 및 확인 시드 평가는 범위 밖이다. 코드에는 세계/평가자 import가 없으며 검증기에서만 구적 타깃을 읽는다.

## 구현 및 감사 순서

1. Native Rev31 K1Only의 make, RNG, loss, forward, 모든 gradient 및 AdamW state, 봉인 7개 항목의 비트 일치를 유지한다. Unified의 K1에는 원본 support log-density와 moment-matched 봉인을 사용한다. K2는 typed bundle, 자기 분지 계승, 분지 내부 MAP export를 사용한다. K2 분지의 현재 학습은 미분하고 세대 간 빠른 연산자는 stop-gradient한다.
2. 계승 순서쌍과 per-model 예측 로그밀도 경로를 먼저 기록한다. strict-null/transition-only를 혼동하지 않는다. 예측 단계에는 현재 y 및 미래 사실을 노출하지 않는다. 지원 직후 log weight와 실제 접두어 갱신 후 log weight를 따로 기록한다.
3. 유지해야 할 수치 계약은 raw 효과/로그밀도/AUC <1e-12, Restore=0, Parent-OFF 직렬화=0이다. QR, 표준화와 근접 동률을 구현 그대로 따라가고 학습된 체크포인트에서 K1 단독, K2 단독, 공동 조작을 검증한다. 불변성 실패는 입력과 후보 순위, 경계 값, 수치 및 로그를 원본대로 보존한다.
4. 단일 계약에 있는 36-job R4-0의 launcher, 분지별 교사/봉인 충실도, 모델·평가자 분리, 정밀도, 완전한 raw와 36/36 clone-resume 장부를 준비한다. 대조군, 동결한 AUC, C1 요건, C3 CI, C4b 전 대조 및 C5 승수·평균 요건을 별도 점검한다. 미완료 조건이 있으면 DEV를 발행하기 전에 검토용으로 반환한다.
5. 신규 DEV 276001..276008과 확인용 root는 이번 인계로 접근 권한을 얻지 않는다. 271001..271008은 관측 완료 Rev3 DEV다. 기존 W1 및 W2 판정과 B-008, N2, W3/W4, B2/B3 HOLD는 각각 보존한다. 독립 파일과 실패를 본 작업과 분리된 기록에 남기고 SHA-256 readback 후 반환한다.

## 구현 결과 반환 형식

- 요약 판정, 코드/명세 차이 및 미완료 보고.
- ZIP 또는 재조립 가능한 조각 매니페스트와 실제 읽어본 SHA-256.
- raw gates, 고정 입력 및 수치가 가장 나빴던 root/시간/분지, 비용 및 모델/평가자 정보 경계.
- 별도 R4-0 보고서. 미진입 R4-1/2나 확증의 판정을 추정하지 않는다.
