# ProtoMind-OMEGA v2.9 KRO

지식 생성 기회, 기능적 학습 효용, 설명 구조 재조직 연구 (H-OMEGA-KRO-001, CPU DEV)

- [결과와 최종 판정](RESULTS_KO.md)
- [v2.8 추가 원인 분석, 경쟁 가설, 구조 선정 근거](HYPOTHESES_KO.md)
- [수학 명세](MATH_KO.md)
- [개발 계약](OMEGA_V29_KRO_DEV_CONTRACT.json), [후속 계약](OMEGA_V29_KRO_FOLLOWUP_CONTRACT.json), [동결 목표](TARGETS_FROZEN.json)
- [연구 원장](RESEARCH_LEDGER_KO.md), [SHA-256](SHA256_MANIFEST.json)

## 구성

| 경로 | 내용 |
| --- | --- |
| `src/ag.py` | NumPy 역전파(Linear, GRU, Adam, clip) |
| `src/core_kro.py` | v2.6 모델 + v2.7 생애주기 + v2.8 CRG 이식, v2.9 계측과 개입 |
| `src/world_kro.py` | K1 이식과 K1X 개방 조건 4종, 봉인 가드 |
| `src/run_kro.py` | 교정과 주 실행(생애, 분기, 감사, 기준 비교) |
| `src/followup_kro.py` | FU1 백본 고정, FU2 효용 게이트, FU3 학습량 |
| `src/analyze_kro.py`, `analyze_followup_kro.py` | 통계(부트스트랩, sign-flip, Holm) |
| `src/structure_supp_kro.py`, `lineage_kro.py`, `v28_retro_kro.py` | 구조, 계보, v2.8 재분석 |
| `src/verify_kro.py` | 기계 검증 |
| `reports/` | 요약 JSON |
| `KRO_CPU_DEV.zip` | 모든 실행의 root별 원시 결과(json.gz)와 provenance, 로그 |
| `KRO_CHECKPOINTS_part1..6.zip` | 69개 출생 상태(root 4개씩 분할)(pickle.gz, 파라미터, Adam, Replay, 난수, 생애주기 포함) |

## 재현

Python 3.11+, NumPy 2.x가 필요하다. PyTorch는 필요 없다.

~~~bash
cd src
python verify_kro.py > ../reports/mechanical.json
python run_kro.py calibration kroCalib001 --workers 2
python analyze_kro.py calibrate kroCalib001        # TARGETS_FROZEN.json
python run_kro.py main kroMain001 --workers 2
python analyze_kro.py main kroMain001
python followup_kro.py fu1 kroFU1001; python followup_kro.py fu2 kroFU2001; python followup_kro.py fu3 kroFU3001
python analyze_followup_kro.py > ../reports/followup_v29.json
python structure_supp_kro.py > ../reports/structure_supp.json
~~~

실행 결정론은 상태 해시로 확인한다. 같은 소스로 다시 실행하면 같은 `state` 해시가 나온다.
