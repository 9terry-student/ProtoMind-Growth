# NOUS-JEPA R005 — 이어받기 안내 (RESUME_HANDOFF)

연구 ID NOUS-JEPA-FOUNDATION-005 · 작성자 Claude Code Opus (EXTERNAL_RESEARCH_AGENT) · 이 문서는 작업이 진행될 때마다 갱신한다.
**다음 계정은 이 문서와 `R005_EXECUTION_STATE.json`만 보고 이어서 작업할 수 있어야 한다.**

## 1. 위치

| 항목 | 값 |
|---|---|
| 로컬 작업 공간 | `C:\Users\Home1\NOUS_R005\repo` (git 저장소, 브랜치 `research/nous-jepa-f005-kc-loom-integration`) |
| 기준 커밋 | R004 `4cc114ad3be59360a920745d2a675912e0647467` |
| OMEGA 참조 코드 (읽기 전용 사본) | `C:\Users\Home1\NOUS_R005\ref\omega_v42` (`origin/research/protomind-next`의 `research/omega_v42_rpi_neon/*.py, *.json`) |
| 원시 결과 | `C:\Users\Home1\NOUS_R005\repo\runs_r005\<EXP>\<job_id>.json` (덮어쓰지 않음) |
| 실행 상태 | `runs_r005/EXECUTION_STATE.json` (실행기가 갱신), `R005_EXECUTION_STATE.json` (연구 단계) |
| Drive | `G:\내 드라이브\Claude outputs\FOUNDATION_005_KC_LOOM_INTEGRATION\` |
| GitHub | `9terry-student/ProtoMind-Growth` 같은 이름의 브랜치 (공식 브랜치 병합 금지) |

## 2. 환경

Windows 11, Python 3.13.2, numpy 2.5.3, scipy 1.18.1, torch 2.12.1+cpu, 16 논리 코어. Git Bash에서:

```bash
cd /c/Users/Home1/NOUS_R005/repo/code
export PYTHONUTF8=1
python scripts_r005/p0_r005.py ../runs_r005/P0/P0_R005_checks.json   # 기계 검사 (이미 통과)
python scripts_r005/run_jobs.py e1 --workers 15                      # 실험 실행 (완료 job은 건너뜀)
bash ../queue_r005.sh                                                  # E1 이후 e4 gc e3 e5 e6 순서 실행
```

- 각 job은 몇 분 단위이며, 중단되면 같은 시드로 처음부터 다시 실행된다 (부분 결과를 섞지 않는다).
- `run_jobs.py`는 결과 파일이 있는 job을 건너뛴다. 실패 job은 `<id>.FAILED.json`에 traceback이 남는다.

## 3. 무엇이 끝났고 무엇이 남았나

**R005는 2026-11-30 DEV 단계로 종료됐다.** 등록된 실험 1,360 job이 모두 완료됐다 (`R005_EXECUTION_STATE.json`의 `phases`, job 단위는 `runs_r005/EXECUTION_STATE.json`). 결과는 `NOUS_JEPA_R005_00_EXECUTIVE_SUMMARY_KO.md`부터 읽는다.

다음 연구(R006, 제안만, 미착수): `NOUS_JEPA_R005_05_ARCHITECTURE_VERDICT_AND_R006_KO.md` §3 KC-LOOM-P — 생애 전향 전문가 선택, 능동 범위 학습, 추론 가능성 질문, 원장 기반 문맥 재시작. 착수에는 사용자 승인, 새 시드 범위(953999 이후, 충돌 검사), 새 gradient 경로 등록이 필요하다. 재현에는 `code/kcloom`과 `code/scripts_r005`를 그대로 쓴다 (`core.KC_MAIN`/`KC_MODE`가 KC v2 설정).

## 4. 규칙 (변경 금지)

- 시드: `registry_r005/SEED_ALLOCATION_R005.json` (951001–953999, 충돌 0). 다른 범위를 쓰지 않는다.
- gradient 경로·예산·중단 규칙: `registry_r005/GRADIENT_PATH_REGISTRATION_R005.json`. 공식 `GRADIENT_OWNERSHIP_REGISTRY.json`은 수정하지 않는다.
- 실행 계약: `registry_r005/EXECUTION_CONTRACT_R005.json`.
- 평가자 정보(잡음 없는 미래, 숨은 상태, 세계 매개변수)는 학습·선택·게이트·원장 결정에 쓰지 않는다. `kcloom.worlds`는 평가자 쪽 모듈이며 Core 모듈(`model, grammar, ledger, knowledge, opstats, inquiry, core, laws`)은 이를 import하지 않는다 (P0 C3 정적 검사).
- 확증 실험은 승인 범위 밖이다.

## 5. 코드 지도

| 파일 | 역할 |
|---|---|
| `code/kcloom/opstats.py` | OperatorStats: 행동별 충분통계, 온라인 RLS(ASTRA A-2), NIG 사후, Info, 좌표 버전·변환 |
| `code/kcloom/grammar.py` | 문법 지식 좌표 L (LOOM prod/tanh/gate + OMEGA RPI mem/amem + lagprod) |
| `code/kcloom/ledger.py` | 지식 원장: SHADOW/DEFER/LIVE/CERTIFIED/RETIRED, 상대 신용 |
| `code/kcloom/knowledge.py` | KnowledgeCore: 문법 라운드, 전향(prequential) 신용, 통계 재구성 |
| `code/kcloom/model.py` | KCModel: Ψ=[1,x,L,z,h], 행동 분해 재귀, 닫힌형 판독, 적용 범위 게이트 |
| `code/kcloom/inquiry.py` | 자율 경험 획득: info / 질문(ID·DISC·SCOPE) 계획, 결손 감시 |
| `code/kcloom/laws.py` | LawCore: 조건부 법칙, 정확/근사 구분(lag 검정), 반례 탐색, 법칙 사영 |
| `code/kcloom/core.py` | KC-LOOM 생애 (지식 코어 + 조건부 학습) |
| `code/kcloom/baselines.py` | GRU 세계 모델 (ESN-400, LOOM_full은 R003 코드 import) |
| `code/kcloom/worlds.py` | 평가자 쪽: 세계, 평가 집합, Interface |
| `code/scripts_r005/exp_*.py` | 실험 E1, E3, E4, E5, E6, GC |
