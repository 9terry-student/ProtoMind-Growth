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
- **SHA256SUMS 기준**: `records/SHA256SUMS.txt`는 Windows 작업 트리 바이트 기준이다. 저장소는 `core.autocrlf=true`이므로 Git 체크아웃에서는 줄바꿈 설정에 따라 일부 파일의 SHA가 다를 수 있다. GitHub 사본의 무결성은 커밋 해시로 확인한다.
