# P18-v5 동결 코드 SHA-256 감사 및 정정 부록 (Read-Only Audit Appendix)

- **감사 일자**: 2026-11-21 (KST)
- **감사 대상 기준 커밋**: `c52de639a3efa8fb47e8be2b75c87e7b118797a0` (`research/ag-p18-core-self-inquiry`)
- **원시 감사 증거**: `p18_v6/artifacts/phase_a_v5_hash_audit.json`
- **보존 원칙 준수**: 원본 보고서 `docs/P18_CORE_SELF_INQUIRY_REPORT_KO.md`, `CONFIRMATION_FREEZE.json`, `CONFIRMATION_RESULT.json`, `core_v5.py` 등 기존 v5 자료는 일체 소급 수정하지 않았습니다.

## 1. 감사 결론

1. **Git 원본 소스 ↔ 동결 매니페스트(`CONFIRMATION_FREEZE.json`) ↔ 확인 결과(`CONFIRMATION_RESULT.json`)는 100% 비트 단위로 일치합니다.**
   - `CONFIRMATION_FREEZE.json["freeze_manifest_sha256"]` = `de33d0951ca32a518370f0dadb19f6129cae35fdf51f5a7b85dab2d1ef9f5439`
   - 독립 재계산한 동결 매니페스트 SHA-256 = `de33d0951ca32a518370f0dadb19f6129cae35fdf51f5a7b85dab2d1ef9f5439` (일치)
   - `CONFIRMATION_RESULT.json["freeze_manifest_sha256"]` = `de33d0951ca32a518370f0dadb19f6129cae35fdf51f5a7b85dab2d1ef9f5439` (일치)
   - 4개 동결 파이썬 파일 모두 Git 커밋 `c52de639`의 원시 블롭(LF 정규 바이트) SHA-256과 `CONFIRMATION_FREEZE.json["frozen_code_sha256"]`이 **4/4 완전 일치**합니다.
2. **불일치 원인**:
   - 기존 보고서 `docs/P18_CORE_SELF_INQUIRY_REPORT_KO.md` §4.1에 4개 파일의 SHA-256을 `CONFIRMATION_FREEZE.json`에서 프로그램으로 읽지 않고 수동/기억 기재하면서 잘못된 문자열 4개가 기록되었습니다.
   - 실험 실행 코드와 동결 산출물의 무결성 자체에는 훼손이나 사후 변조가 없었음을 확인했습니다.

## 2. 파일별 SHA-256 대조표

| 파일 경로 | Git `c52de639` / `CONFIRMATION_FREEZE.json` 실제 SHA-256 (정본) | `P18_CORE_SELF_INQUIRY_REPORT_KO.md` §4.1 오기 해시 | Git == FREEZE | 보고서 == FREEZE |
| --- | --- | --- | :---: | :---: |
| `p18_self_inquiry/core_v5.py` | `0f5a1b660b1103bb31ef5bee579bdbe8afc86921d5e912cc4e95fba78cb8a50c` | `f8572be6eb6eb177a9603037fc98587203be6662c5e61e262903284d45f12a87` | **TRUE** | FALSE |
| `p18_self_inquiry/worlds.py` | `bb880ca919a9994d3427734b8eb57c2a54885f4ff876970f426b8697ba575edb` | `345f48303786425305a5c79e2d2d29a4f8b5f52b97e4804bf5114fb1c0a372cf` | **TRUE** | FALSE |
| `p18_self_inquiry/runner.py` | `9b26f0702aa87f1f710135f007e0582158570c12bcc32a1cd9b600871f218666` | `9d5bd4dc15c45299502612b1745f7545a16a6c709e1f6f199ab8702e635f7852` | **TRUE** | FALSE |
| `p18_self_inquiry/analysis.py` | `f7f72227594cecfad01e4e06bc3ce55e24cf51fabcff699f96f5bf8e01e9bf2f` | `e44a3c3bd1132e3dc6b128030037a87dc5668c746eb8f478e533e79b21c60829` | **TRUE** | FALSE |

## 3. 재발 방지 조치 (v6 적용)

- P18-v6부터는 보고서에 기재되는 모든 코드·매니페스트·결과 해시를 JSON 원본에서 직접 읽어 자동 검증(assert)한 뒤 기재합니다.
