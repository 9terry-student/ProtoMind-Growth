# SRPD V3 독립 감사 002 — 2026-11-30 KST

판정: PASS (정확히 아래 후보의 공학적 자격 계승 및 실행 게이트 감사에 한정). 공식 실행은 NOT_EXECUTED. 원본 QUALIFY 승인 파일 및 실제 nonce의 commitment 일치, 실제 실행 승인 및 대상 Kaggle runtime 검증은 별도 필수 게이트다.

- 후보 커밋: fd4ea2ed921a424bfc16ff5e0ceb1ff68c7d1212
- ZIP SHA-256: 12949f26247f4da736e8acd2b702b9fa560f1a7a97b4be34820927c8b1c06690
- 등록 파일 digest: 8d99af53f1a173cc0eda8444b6cdc3bed2f4d24858af53daa49ee590d7e7a948
- inheritance SHA-256: b9536cdd55fb68e47f69685d23111a39db937725276286e28b75ddd2dff30f16
- 원본 자격 ZIP SHA-256: b9e350fef0d74e6b8ab2cc5d7106de3cd47ab52a39bee5622aa64bdd4a3b124b
- qualification file/body: 424fa02a708bb83865b153c2cb63951c240eb6ee52e92ed7ace206757ccb5299 / f2b7c9d38be67c561ca4440ecf56f05481e5eed46fd5170ebfadc89b4a965ebe

## 직접 수행
Drive ZIP과 노트북 및 승인 도구를 직접 내려받아 해시 재계산. ZIP CRC, 등록 파일 109/109, 미등록 0, V2 등록 파일 99/99 바이트 보존, 파일 digest 재계산, 노트북 내장 ZIP 동일, 모든 코드 셀 compile 통과. GitHub 비교 결과 V2 이후 두 커밋의 신규 V3 경로만 추가됨. 실제 V3 검증 함수로 inheritance 및 원본 QUALIFY ZIP 228개 member의 고정 해시와 11개 PASS를 확인. 기존 원시 TAU NPZ 48개를 재해싱하고 재구성 ZIP을 검증(2302689f7ed90621bb6b70aee6fa6188d5b62f273d4253875209a01524e97f83; 378553750 bytes). 원본 컨테이너 검증과 추출 동등성은 별개. 원래 자격 상태 QUALIFIED_EXTRACTED_TAU_PENDING_AUDIT 보존.

배포 패키지와 Codex 제공 시험 코드로 64개 회귀 시험을 독립 실행(36+28 PASS). 해당 시험은 실제 신규 root 도출 및 모델 실행을 금지하는 fixture를 사용하며, 원시 Q5 checkpoint 대조를 포함한다. 별도 CLI OFFICIAL 미승인 실행 NOT_APPROVED, root 0, 시작 환경 0. AMD1 binding 및 GR04 병행, 양쪽 family 각각 4개 미만 기여 환경은 PASS/반증 모두 NOT_EVALUABLE. V2 동결 과학 코드 보존. 신규 공식 root/probe/훈련/optimizer/공식 환경 실행 0.

## 남은 게이트와 제한
원본 SRPD_QUALIFY_APPROVAL.json을 이 감사에서 직접 읽거나 해싱하지 못했다. 발급기 및 공식 실행기가 정확한 SHA 39699f9bcec0db4520776c9fefb564683612c391aa0c72a93dfe59b3b95a45aa 및 기존 commitment를 확인해야 한다. 비밀 nonce는 제출하지 않는다. 감사 PASS는 기술적 실행 승인 자체가 아니다. 동일 runtime identity b42baab84d910c408a13c42e799191922c3002dd8b504fb739b81cc49c2ee0c5 및 실제 자원 게이트 필수. 4 worker 기준 18.7168 CPU-h / 4.6792 wall-h는 예측이며 3 worker로는 기존 예산 내 시작할 수 없다. 2,039,808은 고유 물리 경험 전이의 상한으로 적용하며, 결정론적 재계산 및 동일 사건의 여러 모델 뷰는 신규 독립 경험으로 세지 않는다. 재계산 CPU 비용은 예산에 포함. 범용 CROSS_RUNTIME_HOLD 보존. 원본 R41 전체 ZIP은 이번 감사에서 직접 재다운로드하지 않았고, 전체 공식 end-to-end 실제 실행은 검증하지 않았다. V3 runner가 입력 원본 해시를 다시 검증해야 한다. 세션 강제 소실 및 누적 예산 한계는 남는다. 신규 공식 root를 미리 생성하거나 결과를 관찰하지 않았다.

본 문서는 V3 후보에 대한 독립 감사 기록이며, 연구 질문 1에 대한 과학적 성과 판정이 아니다.
