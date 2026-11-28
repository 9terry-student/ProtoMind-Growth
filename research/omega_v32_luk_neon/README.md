# ProtoMind-OMEGA v3.2 · Learning-Utility Knowledge

Neon · H-OMEGA-LUK-001 · 2026-11-28 KST · CPU DEV 전용

[최종 판정](RESULTS_KO.md) · [수학 명세](MATH_KO.md) · [v3.1 감사](V31_AUDIT_KO.md) · [비용 병목](COST_BOTTLENECK_KO.md) · [원장](RESEARCH_LEDGER_KO.md) · [계약](OMEGA_V32_LUK_DEV_CONTRACT.json) · [Pareto 그림](reports/LUK_PARETO_REPLICATION.png)

실행 환경은 Python 3.13, NumPy 2.5.3, SciPy 1.18.1(float32)이다. PyTorch를 설치할 수 없어 v3.0/v3.1 Core를 NumPy로 이식했다(대응 검사는 `reports/verification.json`). v3.1 원본 자료는 `../omega_v31_rsl_neon`에서 받아 `/home/claude/v31data/runs`에 풀어 둔 것으로 가정한다(`src/ptload.py`가 torch 없이 `.pt`를 읽음). `LUK_CPU_DEV.zip`을 이 디렉터리에서 풀면 `runs/`가 생긴다.

```bash
cd src
python3 parity_all.py ../runs/parity/parity.json                  # v3.1 생애 재생 대응
python3 dual_luk.py ../runs/dualA001/dual.json 3                    # A1
python3 analyze_dual.py ../runs/dualA001/dual.json ../reports/dual_A001.json
python3 lineage_luk.py ../runs/lineageA002/lineage.json             # A2/A3
python3 analyze_lineage.py ../runs/lineageA002/lineage.json ../reports/lineage_A002.json
python3 cost_luk.py ../runs/costE001/cost.json                      # E1
python3 oracle_luk.py ../runs/oracleC001/oracle.json                # C 교정
python3 oracle_luk.py ../runs/oracleC002_validation/oracle.json 105101,105102,105103,105104,105105,105106,105107,105108 SFK_delay_dev,SFK_integrator_dev
python3 analyze_oracle.py <oracle.json> <report.json>
python3 run_life_luk.py ../runs/calib/calib.json 105101-105108 SFK_delay_dev,SFK_integrator_dev,RSL_hybrid_dev WarmGRU
python3 run_life_luk.py ../runs/lifeE001/life.json 105201-105212 SFK_delay_dev,SFK_integrator_dev,RSL_hybrid_dev LateRank,ProbeChoose,LearnUse,NoComposition,WarmGRU,Window32,Window32Exp,MonoReplay,WideTrace
python3 run_life_luk.py ../runs/nullE001/null.json 105401-105408 SFK_strict_null_dev,SFK_mixed_dev LateRank,ProbeChoose,LearnUse
python3 run_life_luk.py ../runs/repE002/rep.json 105301-105316 SFK_delay_dev,SFK_integrator_dev,RSL_hybrid_dev LateRank,ProbeChoose,LearnUse,NoComposition,WarmGRU,Window32,Window32Exp,MonoReplay
python3 analyze_life.py <life.json> ../TARGETS_FROZEN.json <report.json> [null.json]
python3 inquiry_luk.py ../runs/inquiryG001/inquiry.json; python3 inquiry2_luk.py ../runs/inquiryG002/inquiry.json
python3 analyze_inquiry.py <inquiry.json> <report.json>
cd .. && python3 src/checkpoint_luk.py runs/checkpoints && python3 src/verify_luk.py && python3 src/plot_luk.py
```

모든 실행은 2개 프로세스 CPU 병렬이며 결정적이다. 체크포인트 재실행 252/252가 사건 열과 NLL에서 기록과 일치했다.

주요 소스는 다음과 같다.
- `nn_np.py`: 학습기, torch 동일 초기화, Adam
- `world_luk.py`: 세계 생성기
- `core_luk.py`: v3.1 Core와 LateRank
- `policies_luk.py`: ProbeGate, ProbeChoose, SH, LearnUse
- `dual_luk.py`: 학습 가치 개입
- `lineage_luk.py`: 계보 재획득
- `oracle_luk.py`: 저비용 예측기와 oracle
- `inquiry*_luk.py`: 질문 실험
