# SRPD V3 자격 계승 증거 재검증

2026-11-30 KST · 원시 자료 오프라인 검증

## 기존 ChatGPT 감사

사용자 제공 감사 기록은 Kaggle 대상 런타임, 동결 TAU 입력 동등성, 원시 증거에 PASS를 기록한다. 범용 런타임은 CROSS_RUNTIME_HOLD, 전향 DEV 64환경은 NOT_EXECUTED다. 당시 ChatGPT의 감사 범위에는 R41 ZIP 전체 재다운로드·재해싱 및 Kaggle 모델 재실행이 포함되지 않았다. 별도 원문 게시본은 제공되지 않았다.

## 이번 Codex 검증

- 제출 결과 ZIP 228개 member 및 CRC를 검사하고 파일·body·RUN_RECORD·adapter SHA를 다시 계산했다. 원본 상태는 QUALIFIED_EXTRACTED_TAU_PENDING_AUDIT다. 정확한 Q0–Q6 검사 11개가 모두 PASS다.
- Golden source 28/28, 합성된 실행 트리의 파일 SHA, 6개 작업의 두 반복 및 18/18 NPZ 바이트 동일성을 검증했다. 양쪽 비교 배열은 한 쌍당 한 번 세어 총 1,662개다. 실제 job worker fingerprint 12/12가 자격 지문과 일치한다. Golden 조정 프로세스의 지문은 job worker의 지문과 별도 필드에 결합된다.
- W1·W2 Q5의 원장 6,154개와 Ed25519 경험 서명 3,072개를 읽어 검증했다. 두 환경의 전체 `verify_env`, world journal, oracle 접근 기록, 예측 store와 sidecar의 결합을 확인했다.
- R41 전체 1,051,736,820바이트를 로컬 원본에서 해싱했다. R41 manifest와 V2에 실린 source 일치도 확인했다. V2 ZIP, 99개 파일 digest, 패키지 manifest, V2 원본 노트북과 첨부 Auto Input 및 단일 셀 도구를 각각 재해싱했다.
- 별도로 확보한 TAU 원본 ZIP의 SHA와 원본 ZIP 안 48개 NPZ를 검증했다. Drive 추출본 48개도 재해싱했고 Kaggle Auto Input의 ZIP 작성 규칙으로 재구성 SHA를 재현했다. 별도 원본 검증은 기존 실행 기록의 `original_tau_zip_verified=false`를 바꾸지 않는다.
- 이전 QUALIFY 승인 SHA와 nonce commitment를 원본 자격 기록 body에 결합해 검증했다. 별도 승인 JSON 원본을 갖고 있는 사용자가 이후 발급 도구와 OFFICIAL 게이트에서 실제 SHA를 확인한다. 비밀 nonce에 접근하지 않았다.

## 원시 자료와 재현 방법

`QUALIFICATION_EVIDENCE_RECHECK.json`은 측정값과 SHA를 담는다. `qualify_members.json`은 추출된 결과 검증에 사용하는 원본 ZIP member SHA 전부를 담는다. `srpd_v3_recheck.py`를 V2 package의 `srpd`를 `PYTHONPATH`로 두고 실행하면 보관 증거를 재검증할 수 있다. `--help`에서 원본 ZIP, 별도 TAU 추출본, 노트북 및 단일 셀 파일 경로를 확인할 수 있다. 의존성은 NumPy와 cryptography 및 V2 동결 의존 코드다.

기존 결과와 원본 실행 도구는 그대로 게시했다. 원래 GitHub 독립 감사는 V2 이전 계승점이며, 별도 V3 독립 감사는 발급 전 단계다. [V2 이전 ChatGPT 감사](https://github.com/9terry-student/ProtoMind-Growth/blob/e667ef98b9bea22137ae89e7912389030057e120/docs/protomind-next/rev4-unified/selective-reuse/nske/golden-release-r4/SRPD_CHATGPT_CONTINUATION_AUDIT_001_KO.md), [제출 원본과 실제 실행 도구](https://drive.google.com/drive/folders/1e-KPlo7tc0K83aDMp14FkHTq84M_fFI_).
