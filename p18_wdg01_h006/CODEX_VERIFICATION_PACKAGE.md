# H006 Codex 독립 검증 재현 패키지

**독립 검증 상태:** `NOT_INDEPENDENTLY_VERIFIED`  
*(주 연구 실행자 Antigravity가 작성·자체 점검했으며, 아직 Codex의 독립 재현 검증을 거치지 않았다.)*

## 1. 독립 검증 항목 (H006 Section 11)

Codex는 다음 6가지를 독립 환경에서 재검증할 수 있다.

1. **매핑 정답의 학습 경로 누출 여부:** `core.py`, `neural.py`, `study.py`가 `world.py`·`evaluator.py`를 import하지 않으며, `evaluator.py`의 `oracle_diagnose`가 C24 봉인 전 호출 시 `ValueError`로 차단되는지 확인.
2. **동일 C 이력의 반사실적 지식 차단:** `CAUSAL_INTERVENTIONS.json` 및 원시 `PREDICTION_LOCKS/C_024.json`에서 `block_channel_0`, `block_channel_1`, `block_both`, `restore_channel_0`, `map_perturb`, `content_swap_unrelated`, `item_remove_ch0`, `item_restore_ch0`, `unrelated_item_remove`의 수치와 목표 실행 결과를 재계산.
3. **기존 H005 후보군 바깥의 변환 여부:** `W1b`, `W1c_rec`, `W1d_joint`, `W2`에서 $\min_{P \in B_3}\|M^* - P\|_F \ge 0.65$ 및 `W1d_act`/`W1d_joint`에서 $\alpha^* \notin S_3$ 확인.
4. **오라클 진단과 실제 Core 실행 경로의 분리:** `evaluator.py:Session.oracle_diagnose`가 Core 봉인 스냅샷만 받아 평가자 내부에서 실행되는지, Core의 `queries/` 파일에 오라클 정보가 없는지 점검.
5. **강한 범용 학습기와의 비용·공정성 비교:** `PRETRAINED_NEURAL_ADAPT` 및 `PRETRAINED_NEURAL_TOTAL`이 Core와 **정확히 동일한 A/B 경험**으로 사전학습하고, `PRETRAINED_NEURAL_TOTAL`이 Core 이상의 총 CPU 예산(평균 `3.211s` vs `2.440s`)을 사용했는지 확인.
6. **예측 잠금과 평가자 정보 경계:** `PREDICTION_LOCKS/INDEX.json`(456건)의 SHA-256 해시와 원시 ZIP(`raw/dev_v1/...`) 내 파일 해시 일치 및 `SEED_AUDIT.json` 중복 0건 확인.

## 2. 재현 실행 명령

```bash
# 1. H006 계약·누출·그래디언트 테스트 + H005 비회귀 테스트
python -m pytest p18_wdg01_h006/test_h006.py p18_wdg01_h005/test_h005.py -v

# 2. 6개 핵심 감사 항목 자동 점검
python -m p18_wdg01_h006.verify_codex_package

# 3. 16개 파일럿 또는 64개 본 개발 패널 독립 재실행 (결정론적 재현)
python -m p18_wdg01_h006.study /tmp/codex_h006_pilot --mode pilot --workers 4
python -m p18_wdg01_h006.analyze /tmp/codex_h006_pilot /tmp/codex_h006_pilot_analysis
```
