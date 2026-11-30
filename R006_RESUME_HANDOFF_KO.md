# NOUS-JEPA R006 — 이어받기 안내 (RESUME_HANDOFF)

연구 ID NOUS-JEPA-FOUNDATION-006 · 작성자 Claude Code Opus (`EXTERNAL_RESEARCH_AGENT`) · 작업이 진행될 때마다 갱신한다.
**다음 계정은 이 문서와 `R006_EXECUTION_STATE.json`만 보고 이어서 작업할 수 있어야 한다.**

## 1. 위치

| 항목 | 값 |
|---|---|
| 로컬 작업 공간 | `C:\Users\Home1\NOUS_R006\repo` (브랜치 `research/nous-jepa-f006-recursive-discovery`) |
| 기준 커밋 | R005 `e039eb5f00d858fd0da824319312cbd93c1fb56e` (R005 작업 공간 `C:\Users\Home1\NOUS_R005\repo`는 건드리지 않음) |
| 원시 결과 | `runs_r006/<EXP>/<job_id>.json` (덮어쓰지 않음, 실패는 `.FAILED.json`) |
| 실행 상태 | `runs_r006/EXECUTION_STATE.json` (실행기), `R006_EXECUTION_STATE.json` (연구 단계) |
| Drive | `G:\내 드라이브\Claude outputs\FOUNDATION_006_RECURSIVE_DISCOVERY\` |
| GitHub | `9terry-student/ProtoMind-Growth` 같은 이름의 브랜치 (공식 브랜치 병합 금지) |

## 2. 환경과 실행

Windows 11, Python 3.13.2, numpy 2.5.3, scipy 1.18.1, torch 2.12.1+cpu, 16 논리 코어. Git Bash:

```bash
cd /c/Users/Home1/NOUS_R006/repo/code
export PYTHONUTF8=1 R006_RUNS="$(cygpath -m ../runs_r006)"
python scripts_r006/p0_r006.py ../runs_r006/P0/P0_R006_checks.json     # 기계 검사 (통과)
python scripts_r006/run_jobs.py e1 --workers 8                         # 실험 실행 (완료 job은 건너뜀)
python scripts_r006/analyze_r006.py                                    # -> analysis_r006/R006_ANALYSIS.json
```

job은 수 분–30분 단위이며, 중단되면 같은 시드로 처음부터 다시 실행된다.

## 3. 무엇을 했고 무엇이 남았나

**R006은 2026-11-30 DEV 단계로 종료됐다.** 등록 실험 403 job (E1 56, E2 75, E3 96, E4 32, E5 96, E6 48)이 모두 완료됐다 (최종 실패 0; 결함 수정 후 재실행 4건의 원본은 `failed_preserved/`). 결과는 `NOUS_JEPA_R006_00_EXECUTIVE_SUMMARY_KO.md`부터 읽는다. 각 실험의 등록 root와 설계 결정은 `registry_r006/SEED_ALLOCATION_R006.json`, `registry_r006/R006_DESIGN_LOG.json` (시각은 커밋 기준).

다음 연구(R007, 제안만, 미착수): `NOUS_JEPA_R006_06_ARCHITECTURE_VERDICT_AND_R007_KO.md` §4. 착수에는 사용자 승인, 새 시드 범위(956999 이후, 충돌 검사), 새 gradient 경로 등록이 필요하다. 분석 재생성: `python scripts_r006/analyze_r006.py && python scripts_r006/build_verdicts_r006.py && python scripts_r006/tables_r006.py`.

## 4. 규칙 (변경 금지)

- 시드: 954001–956999 (`registry_r006/SEED_ALLOCATION_R006.json`; 원시 정수 검사에서 걸린 5건은 실수 소수부·해시·시각이었음 → `SEED_COLLISION_ADJUDICATION_R006.json`).
- gradient 경로·예산: `registry_r006/GRADIENT_PATH_REGISTRATION_R006.json` (순환당 1,500단계, 생애당 최대 4순환). 공식 등록부는 수정하지 않는다.
- 평가자 정보(잡음 없는 미래, 숨은 상태, 세계 매개변수, 국면 표시)는 학습·선택·원장·탐구 가치·문맥 결정에 쓰지 않는다. `hcd` Core 모듈은 `hcd.worlds`, `kcloom.worlds`, `loom0.evaluate/envs`를 import하지 않는다 (P0 정적 검사).
- P1 root(954101–954499)는 설계에만 쓰고 판정에 쓰지 않는다. 설계 변경은 등록 root 실행 전에 `R006_DESIGN_LOG.json`에 적는다.
- 확증 실험은 승인 범위 밖이다.

## 5. 코드 지도 (R006 신규 `code/hcd`, 실험 `code/scripts_r006`)

| 파일 | 역할 |
|---|---|
| `hcd/experts.py` | 단계 함수 전문가 인터페이스(start / incr / advance / pred_var / update): 지식 전용(K), RPI 기억 은행, 학습 좌표(KC v2) 판독, GRU; 궤적·행동별 합성 전개 |
| `hcd/pool.py` | **KC-LOOM-P**: 생애 전체 전향 신용, 규칙 ftl / hedge / recent / fixed-share / **mixing past posteriors (기본)**, 행동별 신용과 행동별 합성(pa) |
| `hcd/contexts.py` | 문맥 보존·선택적 재활성화 (pool1 / restart / library / library_fs / window10), 항목별 문맥 추론('inf') |
| `hcd/modes.py` | Core가 경험으로 형성하는 잠재 모드 가설 (전환 선형 모델, EM, 모드 수 선택) |
| `hcd/inquiry.py` | **HCD**: 가설 군(STATE / MODEL / GRAMMAR)의 상호정보 하한 + 연산자 정보(nats), 실현 정보로 가치 보정, 충돌 경보 → 가설 형성 |
| `hcd/reuse.py` | 기능적 재사용: 좌표 함수 재제안, 옛 연산자 함수의 의사자료 사전 + 경험적 베이즈 λ, 행동 대응 |
| `hcd/compose.py` | 입장한 지식의 재귀 합성 (곱·기억·게이트를 LIVE 좌표와 중첩 인자에 적용) |
| `hcd/worlds.py` | 평가자 쪽: 표류·ABA·ABC 시나리오, modek, cubic, memsq, 결정 과제 |
| `scripts_r006/exp_e1..e6.py` | 실험 |
| `scripts_r006/analyze_r006.py` | 분석 |
