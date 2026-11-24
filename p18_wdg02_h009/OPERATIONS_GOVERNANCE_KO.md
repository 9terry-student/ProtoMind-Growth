# P18 H009 운영 거버넌스 및 리드백 (`OPERATIONS_GOVERNANCE_KO.md`)

- **연구 ID:** `H-P18-H009-COMPOSITIONAL-CONCEPT-DISCOVERY`
- **상위 프로그램:** `WDG-02 / World Discovery` (개발 단계 제안 명칭; 공식 거버넌스 결정과 구분)
- **실행 브랜치:** `research/ag-p18-h009-compositional-discovery`
- **기준 H008 HEAD:** `9cc08291b98f639517d3bccc79e781389b389146`
- **보호 기준 HEAD:**
  - H007: `a069df9a56cafb90bb9384846bf35af66040b21d`
  - H006: `2662389eafcde5c5d650474c12d366875dfa49a9`
  - H005: `ad380f25d538ad70d794422c704ad75c1a99b83d`
- **과학적 상태:** `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD`
- **독립 검증 상태:** `NOT_INDEPENDENTLY_VERIFIED`

---

## 1. Governance Readback (`governance_readback`)

본 연구 실행 전 저장소 내 실제 파일을 직접 확인·대조한 거버넌스 해시 및 준수 항목은 다음과 같다.

- `docs/RESEARCH_CONSTITUTION.md` (P01–P18 전문) git blob SHA-1: `a7bdb81f1e0545e06e9e5dce5d4c30ec0beb28bd`
- `docs/governance` git tree SHA-1: `b7f4ad5d9062a63ac9529602483dc1b18cb7738e`
- `AGENTS.md`, 장기 마스터플랜, P18 MANDATE, H008 보고서·설계·프로토콜·코드·증거 전체 확인 완료.

### 필수 보호 조건
1. **공식 E0 (`ag-1acbffce20092ea8`, `SCIENTIFIC_HOLD`), Continuous CPU (`WAIT_RESOURCE`), 미확정 Director INTENT, 동결 확인 시드·원장·체크포인트**는 일절 변경하지 않는다.
2. **기존 H001–H008 코드·증거·보고서**(`p18_wdg01_h005/`, `p18_wdg01_h006/`, `p18_wdg02_h007/`, `p18_wdg02_h008/`)는 일절 수정하지 않는다. H008의 수치 정정이나 한계 분석은 `p18_wdg02_h009/H008_ADDITIONAL_AUDIT_KO.md`에만 기록한다.
3. **H007의 180세계 확증 사전등록 초안**은 실행하지 않되 역사적 문서로 보존한다.
4. **H009 전용 격리 경로**(`p18_wdg02_h009/`)에서만 모든 신규 코드·문서·실행 결과·증거를 생성한다.
5. **시드 비겹침 원칙:** H009의 모든 개별 시드(90개, `921101..924208`)는 저장소 전체 기존 시드(3,707개 + 격리 시드 `771105`)와 0개 중복임을 실행 전 감사한다.
6. **정직한 상태 보고:**
   - 모든 결론은 `DEVELOPMENT_ONLY / SCIENTIFIC_HOLD` 및 `NOT_INDEPENDENTLY_VERIFIED`로 표기한다.
   - `H9-A`, `H9-B`, `H9-C`는 각각 독립 판정하며 한 가설의 성공으로 다른 가설의 실패를 가리지 않는다.
   - 비유의(`p >= 0.05`)를 자동 `FALSIFIED`로 혼동하지 않고 `SUPPORTED_IN_DEVELOPMENT`, `COUNTEREXAMPLE_OBSERVED`, `EQUIVALENCE_SUPPORTED`, `INCONCLUSIVE`로 보정 표기한다.
   - Google Drive 백업 시 본 실행 환경의 로컬 Google Drive 데스크톱 마운트(`G:\내 드라이브\ProtoMind-Archive\`) 바이트 재읽기 검증과 미설치 클라우드 API(File ID / 공유 링크 / 원격 재다운로드 불가)를 명확히 구분해 보고한다.

## 2026-11-24 KST Codex 인계 거버넌스 리드백

실제 H009 작업트리의 루트에서 `AGENTS.md`, `docs/RESEARCH_CONSTITUTION.md` P01–P18, `docs/PROTOMIND_LONG_TERM_MASTER_PLAN.md`, `docs/governance/` 전체와 `tracks/P18_CORE_MANDATE.md`, H008 개발 보고서와 후속 초안, H009 설계·프로토콜을 읽었다. 헌법과 거버넌스 트리는 위에 인용한 blob 및 tree와 일치한다. 적용 버전은 `WDG-GOV-2026-11-23-v1`이다. 이 판독은 실제 작업트리를 기준으로 했으며 GitHub 문서를 병합하지 않았다.

| 읽기 전용 확인 | 인계 시 확인 결과 |
|---|---|
| 작업 디렉터리·HEAD | `C:/pm-ag-p18-h009`, `research/ag-p18-h009-compositional-discovery`, `9cc08291b98f639517d3bccc79e781389b389146`. 같은 H008 원격 SHA, H009 원격 ref 미생성. 수정된 추적 파일과 미푸시 커밋 0개. H009 경로에 미추적 Antigravity 파일·JUnit이 있었다. |
| 실행·자원 | H009 Python/워커 0개, WSL 정지, Antigravity UI는 실행 중이었다. 논리 스레드 16개, 메모리 약 17.7 GB 가용, 디스크 약 254 GB 가용. Python 3.13.2, CPU PyTorch 2.12.1. |
| E0·CPU | 운영 상태 파일과 읽기 전용 SQLite에서 E0 `ag-1acbffce20092ea8` `SCIENTIFIC_HOLD`, ResearchMemory 23. 별도 CPU `cc-4d8c5e2aeb3f` `WAIT_RESOURCE`, ResearchMemory 194. 운영 체크아웃 `1d9465c28b70e0e84b224202130521eb5edaf9fd`였다. |
| 리스·슬롯 | 활성 리스 0, 종료 `RELEASED` 315, 슬롯 `RESULT` 79 · `FAILURE` 10 · 미해결 `INTENT` 1, 별도 원격 `INTENT_REGISTERED` 3. 결과 미확정이며 재제출하지 않았다. |
| 동결 자산 | H005–H008 및 공식 원장은 H009 변경 집합 밖에 있다. 노출된 771105는 계속 격리했다. H009 주·보조 세계 검사에는 저장소 파일 6,599개, 실제 권한 레지스트리 2개, H006–H008 Drive 원시 ZIP 3개를 포함했다. |
| 보존 | H008 로컬 Drive ZIP을 기존 영수증과 SHA-256으로 대조했다. 인계 시 H009 원격 및 Drive 백업은 확인되지 않았다. 작업 전 원본 ZIP과 협조적 작업권 표시는 별도로 생성했다. |

Codex는 P18 H009의 임시 실행자다. AI-Edison과 Track B 경로, 공식 슬롯과 리스, 동결 확증 경로를 사용하지 않았다. 독립 검증 상태는 `NOT_INDEPENDENTLY_VERIFIED`다.
