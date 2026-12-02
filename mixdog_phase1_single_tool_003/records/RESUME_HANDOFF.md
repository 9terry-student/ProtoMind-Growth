# P1ST-003 재개 인계 (`RESUME_HANDOFF`)

## 재개 시 먼저 확인할 것
1. `git -C C:/Users/Home1/NOUS_MIXDOG_UNIFIED_001/repo status --short --branch`로 브랜치가 `research/nous-jepa-phase1-single-tool-003`인지 확인한다.
2. `records/EXECUTION_STATE.md`의 단계 표를 본다. 오래된 상태일 수 있으므로 실제 파일과 커밋으로 다시 확인한다.
3. 동결 자산이 바뀌지 않았는지 확인한다:
   - `git diff --quiet 234d1f5 -- mixdog_phase1_single_tool`
   - `git diff --quiet 0e8b54b -- mixdog_phase1_single_tool_002`
4. `git fsck --connectivity-only`로 저장소 연결성을 확인한다. Git 객체 복구는 E-030에서 적용했다.

## 완료된 것 (재실행 금지)
- **LC2 동결 DEV**: `2300301–2300324`를 1회 실행했다(동결 `05f8287`, 결과 `996a79d`). 보고 근을 다시 쓰지 않는다. 판정은 `records/HYPOTHESES_AND_VERDICTS.md`, 원본은 `results/lc2_dev_report.json`의 `verdicts`에 있다.
- **K1 축소 프로브**: `2303152–2303199`로 1회 실행했다. kill이 발동했다. 같은 질문을 다시 하려면 새 가설과 새 시드가 필요하다(작업 규칙 26절).
- **G07 DC-JEPA**: 설계, 수학 검토, 코드 감사를 마쳤고 보류했다. 승인 요청은 내지 않았다.

## 사용자 확인이 필요한 것
- **CPU 상한 개정 E-022(3.0 → 4.0 CPU-h)**: 테리에게 알렸으나 아직 응답이 없다. 최종 누적은 `≤3.077`이다.
- **신규 gradient 실행**: 기존과 같이 잠금 상태다. G07을 다시 열려면 E-026 조건을 충족하고 별도 승인을 받아야 한다.

## 다음 연구 후보 (비경사, 수단 미지정; 보고서 `docs/04` 9절)
1. **능동적 경험 수집으로 구조 반증 해상도 높이기**: H4 실패에 대응하고, Q8의 전제가 된다.
2. **학습한 F를 비선형 측정 학습의 제약으로 쓰는 지식 전이**: K1에서 병목은 측정 학습이었다. 초기 상태 삭제 대조군과 경험량을 맞춘 처음부터 학습 대조군은 필수다.
3. **단순화의 예측 비용 귀속**(H5).
4. **측정 불확실성 전파**(Q9).
5. **분포 가정을 명시한 구조 인증.**
- 새 연구는 새 시드 범위와 새 사전등록으로만 평가한다. Q7·Q8 확증 예약 범위 `2303001–2303099`는 아직 활성화하지 않았다.

## 에이전트 기록
모든 에이전트는 완료되었고, 실행 중인 작업은 없다. 감사 요지는 `records/AUDIT_RECORDS.md` 1–12절에 있다.
- `p1st003-g06-analysis`, `p1st003-neural-opportunity`, `p1st003-opportunity-review`
- `p1st003-git-repair`
- `p1st003-lc2-redesign`, `p1st003-math-review`, `p1st003-lc2`, `p1st003-lc2-freeze-review`, `p1st003-lc2-post-audit`
- `p1st003-neural-principle`, `p1st003-dcjepa-math`, `p1st003-neural-impl`, `p1st003-g07-code-review`
- `p1st003-knowledge-use-analysis`(쿼터 한도로 중단, Lead가 대신 수행), `p1st003-knowledge-principle`, `p1st003-ftisl-math`, `p1st003-k1-probe`, `p1st003-k1-review`

## 보존 위치
- **GitHub**: `https://github.com/9terry-student/ProtoMind-Growth`, 브랜치 `research/nous-jepa-phase1-single-tool-003`
- **Drive 로컬 미러**: `G:\내 드라이브\Claude outputs\MIXDOG\NOUS_JEPA_PHASE1_SINGLE_TOOL_003\`
- **Drive 원격**: 계정 `qazwdx2929@gmail.com`, 상위 폴더 `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`
- **GitHub 검증**: `747309ddf34f03a1b9847e831d48b5fbc5584dc2`를 push했고, `ls-remote` 결과가 로컬 HEAD와 일치했다.
  - 이전 스냅샷 `e029bdc`도 push와 `ls-remote` 확인을 마쳤다. 다만 최종 보고서의 H5 문구가 틀려(식별 세계 7곳, 20–39%) `747309d`에서 정정했다.
  - 이 보존 결과를 담은 후속 기록 커밋은 커밋 로그로 확인한다.
- **Drive 로컬 미러(동기화 폴더) 검증**:
  - `FINAL/P1ST003_LC2_FINAL_747309d/`: 4,613파일, SHA256SUMS 불일치 0.
  - `FINAL/P1ST003_LC2_FINAL_747309d.zip`: 8,096,086 B, SHA-256 `a0ed3bb4406558b4e135ce6fd0fa354f03eaed080c28e56d46cdc1c53bf49aa5`, 4,613항목 SHA 일치.
  - 대체된 스냅샷 `FINAL/P1ST003_LC2_FINAL_e029bdc(.zip)`: SHA-256 `efabbe12e1b9710c97cb2dc3724f12e5c27116607451e314b5b8d3998d621c51`, 8,096,043 B. 정정 전 보고서가 들어 있으며 보존만 한다.
- **Drive 원격(API) 업로드와 재읽기**: 계정 `qazwdx2929@gmail.com`, 폴더 `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`.
  - `P1ST-003_FINAL_747309d_MANIFEST.json`: fileId `1ksEdzGA6reOyVxBTlUbsP0vtOFkuVMQU`.
  - `P1ST-003_FINAL_747309d_04_FINAL_REPORT_KO.md`: fileId `1Utp3DkkjRbwkmFjfxzQFz-N7NBfBhFqp`. 로컬 원본 SHA-256은 `55b2f1e8f12e0afa8cbac2cd0ee514b1a9f895c26dfc6496cb696053052a43c5`다.
  - 두 파일 모두 재읽기 내용이 전송본과 일치했다. 원격 사본의 바이트 해시는 계산하지 않았다.
  - ZIP 같은 바이너리는 API 도구로 올릴 수 없어 동기화 폴더로만 보존했다. 원격 존재는 이 도구로 확인하지 못했다.
- **SHA256SUMS 기준**: `records/SHA256SUMS.txt`는 Windows 작업 트리 바이트 기준이다. 저장소는 `core.autocrlf=true`이므로 Git 체크아웃에서는 줄바꿈 설정에 따라 일부 파일의 SHA가 다를 수 있다. GitHub 사본의 무결성은 커밋 해시로 확인한다.
