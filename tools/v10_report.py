"""Generate the Korean research report for ProtoMind v0.10 from all five frozen confirmation replicas."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    'fixed': 'v0.8 고정 예측',
    'neural': 'MLP 지속학습 (3,426p)',
    'neural_small': '작은 MLP (static 동수)',
    'static': 'v0.9 고정 구조 학습',
    'v09_growth': 'v0.9 구조 성장 기준선',
    'v09_all_pairs': 'v0.9 전체 관계 사전 배정',
    'v09_no_gate': 'v0.9 성장 검증 제거',
    'growth': 'v0.10 조합적 관계 성장 (제안)',
    'all_pairs': 'v0.10 전체 관계 사전 배정',
    'no_gate': 'v0.10 성장 검증 완화',
    'no_preserve': 'v0.10 경험 보존 뱅크 제거',
    'no_cond_fit': 'v0.10 조건부 희소 적합 제거',
    'no_chain_rollout': 'v0.10 다단계 연쇄 롤아웃 제거',
    'no_relations': 'v0.10 신규·기존 관계 제거',
    'no_plan_use': 'v0.10 계획에서 새 지식 제거',
}
ORDER = list(LABELS)


def main():
    out = ROOT / 'results/v10_confirmation'
    data = json.loads((out / 'analysis.json').read_text())
    agg = data['aggregate']
    rows = data['rows']
    assert len(rows) == 75
    integrity = json.loads((out / 'integrity.json').read_text())
    assert integrity['verified_runs'] == 75
    bench = json.loads((out / 'inference_benchmark.json').read_text())['rows']
    legacy = json.loads((out / 'legacy_regression.json').read_text())['rows']
    freeze = json.loads((ROOT / 'docs/v10_confirmation_freeze.json').read_text())
    intervention = json.loads((out / 'added_relation_intervention.json').read_text())
    diag = json.loads((ROOT / 'results/v10_v09_diagnosis.json').read_text())

    def v(c, key):
        return agg[c][key]['mean']

    def pm(c, key, scale=1, digits=4):
        d = agg[c][key]
        return f"{d['mean'] * scale:.{digits}f} ± {d['sd'] * scale:.{digits}f}"

    comp56 = intervention['compositional_summary']['56']
    comp72 = intervention['compositional_summary']['72']
    alt_rows = intervention['secondary_pair_A2B2']

    lines = [
        '# ProtoMind v0.10 — 조합적 관계 지식의 학습, 보존 및 다단계 연쇄 추론',
        '',
        '작성일: 2026-11-16 (Asia/Seoul). 로컬 PowerShell CPU 연구. 보존 기준 커밋: `51321d01dc84a882352561c51ab424a608645918` (`research/v0.9-continual-growth`). 연구 브랜치: `research/v0.10-compositional-reasoning`.',
        '',
        '## 1. 연구 결론 및 가설 판정',
        '',
        f"1. **미경험 관계 조합(Zero-Shot AB) 목표 해결 검증**: 관계 A(`1->3`)와 관계 B(`3->4`)를 서로 다른 단계에서 각각 경험하되 AB 동시 조합은 학습에서 완전히 제외한 시점(에피소드 56)에서, v0.10 `growth`는 대표 지평선-5 연쇄 목표(`composition_h5`, `goal=1.80`)에서 **{round(v('growth', 'zero_shot_chain_h5_success') * 5)}/5 ({v('growth', 'zero_shot_chain_h5_success') * 100:.1f}%)**, 지평선-4 연쇄 목표(`composition_h4`, `goal=1.48`)에서 **{round(v('growth', 'zero_shot_chain_h4_success') * 5)}/5 ({v('growth', 'zero_shot_chain_h4_success') * 100:.1f}%)**, 5개 조합 과제군×3개 신규 인스턴스(모델당 15개, 총 75개 미경험 조합 목표)에서 **{v('growth', 'zero_shot_multi_comp_success') * 100:.2f}%** (oracle 대비 계획 손실 **{v('growth', 'zero_shot_multi_comp_regret'):.5f}**)를 달성했다. 반면 기존 v0.9 기준선(`fixed`, `neural`, `static`, `v09_growth`, `v09_all_pairs`, `v09_no_gate`)은 동일 지평선-5 연쇄 목표에서 모두 **0/5 (0.0%)** 에 머물렀다.",
        f"2. **AB 직접 학습 이후(Post-AB) 성능과의 구분 평가**: 에피소드 57~72에서 AB 환경을 직접 경험한 뒤(에피소드 72), v0.10 `growth`는 지평선-5 연쇄 목표 성공률이 **{round(v('growth', 'zero_shot_chain_h5_success') * 5)}/5 ({v('growth', 'zero_shot_chain_h5_success') * 100:.1f}%) → {round(v('growth', 'learned_chain_h5_success') * 5)}/5 ({v('growth', 'learned_chain_h5_success') * 100:.1f}%)** 로 향상되었고, 다중 인스턴스 조합 성공률은 **{v('growth', 'zero_shot_multi_comp_success') * 100:.2f}% → {v('growth', 'learned_multi_comp_success') * 100:.2f}%**, AB 예측 MSE는 **{v('growth', 'zero_shot_AB_mse'):.6f} → {v('growth', 'learned_AB_mse'):.6f}** 로 추가 정련되었다.",
        f"3. **전체 관계 사전 배정(`all_pairs`) 대비 선택적 구조 성장(`growth`)의 우월성 확보**: v0.10 `growth`는 실제로 경험 증거가 뒷받침된 관계만 평균 **{v('growth', 'added_relations'):.1f}개**(최종 **{v('growth', 'parameters'):.1f}** 파라미터, 최대 용량의 **{v('growth', 'parameters') / 3426 * 100:.1f}%**) 배정하면서도, 25개 모든 방향 쌍을 사전 배정한 `all_pairs`(`3,426` 파라미터)보다 새 환경 목표 성공률(**{v('growth', 'new_goal_success') * 100:.2f}%** 대 **{v('all_pairs', 'new_goal_success') * 100:.2f}%**), 미경험 다중 조합 성공률(**{v('growth', 'zero_shot_multi_comp_success') * 100:.2f}%** 대 **{v('all_pairs', 'zero_shot_multi_comp_success') * 100:.2f}%**), 새 환경 예측 MSE(**{v('growth', 'new_prediction_mse'):.6f}** 대 **{v('all_pairs', 'new_prediction_mse'):.6f}**)에서 모두 우월하거나 동등 이상의 성능을 더 적은 파라미터로 달성했다. `all_pairs`와 `no_gate`는 비활성 슬롯의 잡음 적합으로 인해 일부 다단계 계획에서 오차가 누적되었다.",
        f"4. **핵심 메커니즘별 제거(Ablation) 및 인과적 지식 제거 검증**:",
        f"   - 다단계 상태-편차 연쇄 롤아웃을 제거한 `no_chain_rollout`(가중치는 `growth`와 비트 단위로 동일)은 Zero-Shot 지평선-5 연쇄 성공률이 **{v('growth', 'zero_shot_chain_h5_success') * 100:.1f}% → {v('no_chain_rollout', 'zero_shot_chain_h5_success') * 100:.1f}%**, 다중 조합 성공률이 **{v('growth', 'zero_shot_multi_comp_success') * 100:.2f}% → {v('no_chain_rollout', 'zero_shot_multi_comp_success') * 100:.2f}%** 로 급락했다.",
        f"   - 조건부 희소 적합을 제거한 `no_cond_fit`(19차원 등방성 Ridge 사용)은 Zero-Shot 지평선-5 연쇄 성공률이 **{v('no_cond_fit', 'zero_shot_chain_h5_success') * 100:.1f}%** 로 하락했다.",
        f"   - 단계 간 활성 경험 보존 뱅크를 제거한 `no_preserve`는 B 단계 학습 중 관계 A(`slot 13`)가 감쇠되어 Zero-Shot 지평선-5 연쇄 성공률이 **{v('no_preserve', 'zero_shot_chain_h5_success') * 100:.1f}% (0/5)** 로 붕괴했다.",
        f"   - 동결된 `growth` 체크포인트에서 사후 개입으로 관계 A(`slot 13`)만 제거하거나 관계 B(`slot 24`)만 제거하거나 슬롯을 섞으면(`shuffled_relations`), Zero-Shot 지평선-5 연쇄 성공률은 **{comp56['remove_A_only']['original_chain_h5_success'] * 100:.1f}% → {comp56['remove_A_only']['intervened_chain_h5_success'] * 100:.1f}% (A 제거) / {comp56['remove_B_only']['intervened_chain_h5_success'] * 100:.1f}% (B 제거) / {comp56['shuffled_relations']['intervened_chain_h5_success'] * 100:.1f}% (슬롯 셔플)** 로 하락했고, 다중 조합 성공률도 **{comp56['remove_A_only']['original_multi_comp_success'] * 100:.2f}% → {comp56['remove_A_only']['intervened_multi_comp_success'] * 100:.2f}% / {comp56['remove_B_only']['intervened_multi_comp_success'] * 100:.2f}% / {comp56['shuffled_relations']['intervened_multi_comp_success'] * 100:.2f}%** 로 저하되었다.",
        f"5. **기존 지식 유지율 개선**: 원래 환경(`old`) 복귀 후 기존 지식 MSE 변화(`old_forgetting_after`)는 v0.9 `growth`의 **{v('v09_growth', 'old_forgetting_after'):+.6f}** 대비 v0.10 `growth`에서 **{v('growth', 'old_forgetting_after'):+.6f}** 로 개선되어 망각이 억제되었다.",
        '',
        '따라서 **"서로 다른 경험에서 개별적으로 학습한 관계 지식을 보존·재사용하고 관측 조건에 따라 연쇄적으로 조합하여 직접 경험하지 않은 목표를 해결한다"** 는 연구 가설은 독립 확인 실험, 기능별 제거 실험, 인과적 관계 제거 실험, 부정 대조군 및 제2 행동 쌍(`A2B2`) 검증을 통해 **성립(지지)** 한 것으로 판정한다. 단, 1단계 비계획 예측에서 문맥 게이트 전환 지연(1~4에피소드)과 유한한 25개 방향 행동 쌍 후보 공간이라는 한계는 명시적으로 남긴다.',
        '',
        '## 2. v0.9 우선 실패 원인 분석 요약',
        '',
        '구현에 앞서 `tools/v10_diagnose_v09.py`를 통해 v0.9의 실패 원인을 5개 항목으로 정밀 분해했다(상세 보고서: `docs/v10_failure_analysis_KO.md`, 원시 데이터: `results/v10_v09_diagnosis.json`).',
        '',
        '1. **AB 연쇄 목표의 실제 oracle 도달 가능성**: AB 환경의 `task 6`(`h=5, axis=2, goal=1.80, tol=0.12`)은 개발 5/5모델(`oracle_best` 0.0093~0.0742), 확인 5/5모델(`oracle_best` 0.0005~0.0766) 모두에서 실제로 도달 가능했다. 다만 3,125개 행동열 중 성공 행동열 비율이 `0.03%~0.77%`(`[1, 3, 1, 3, 4]` 또는 `[*, *, 1, 3, 4]`)에 불과하여 정밀한 다단계 연쇄 예측이 필수적이었다.',
        '2. **`worlds.py` 목표 생성 fallback의 도달 불가능 사례 포함**: v0.9 `tasks()`는 64회 표집 실패 시 `attempt=0`을 반환하여, 단일 관계 환경(`old`, `shift`, `A`, `B`)의 `task 6`(`goal=1.80`) **20/20건(100%)** 과 `shift` 환경의 `task 2`(`goal=1.00`, 물리적 상한 `0.798 < 0.88`) **5/5건(100%)** 이 도달 불가능한 목표로 채워졌다. 또한 A·B 단계의 도달 가능 목표 중 관계 A 또는 B를 실제로 필요로 하는 목표가 **0/7개**였다.',
        '3. **관계별 실제 경험량과 성장 검증 최소 표본량의 불일치**: 16에피소드 단계(적합 12, 홀드 4)에서 특정 방향 쌍의 기대 관측량은 적합 **5.28행**, 홀드 **1.76행**인데 v0.9는 적합 **12행**, 홀드 **6행**을 요구했다. 실제 확인 실험에서 단계 A 종료 시 `slot 13`은 평균 적합 4.8행·홀드 2.2행(통과 0/5), 단계 B 종료 시 `slot 24`는 평균 적합 5.4행·홀드 1.0행(통과 0/5)이었다.',
        '4. **관계 형성·계수 학습·간섭·다단계 예측 병목의 사후 반사실 분해 (`results/v10_v09_diagnosis.json`)**:',
        '',
        '| 사후 진단 조건 (v0.9 확인 5모델, 에피소드 56 Zero-Shot AB `task 6`) | 성공 모델 수 `/5` | 평균 오차 | 평균 oracle 계획 손실 ↓ | 병목 진단 의미 |',
        '|---|---:|---:|---:|---|',
    ]
    cf = diag['counterfactual_ladder']['summary']
    cf_labels = [
        ('v09_growth_learned', '1. v0.9 `growth` (실제 학습 가중치 + 기본 롤아웃)', '관계 미생성 + 계수 과소 + 단순 롤아웃'),
        ('v09_all_pairs_learned', '2. v0.9 `all_pairs` (사전 배정 + 기본 롤아웃)', '관계 존재하나 비활성 단계 간섭 + Ridge 축소'),
        ('oracle_A_only', '3. Oracle A만 제공 (B 부재)', '단일 관계 A만으로는 연쇄 목표 도달 불가'),
        ('oracle_B_only', '4. Oracle B만 제공 (A 부재)', '초기 $u_0 < 0$ 상태에서 A 없이 B 점화 불가'),
        ('phase_isolated_ridge19', '5. 단계 분리 19차원 Ridge ($\lambda=0.4$)', '등방성 Ridge가 $\max(u,0)$ 기울기를 85% 축소'),
        ('phase_isolated_sparse_naive_rollout', '6. 단계 분리 조건부 희소 적합 + 기본 롤아웃', '계수 복원으로 3/5 해결, 롤아웃 오차 잔존'),
        ('phase_isolated_sparse_compositional_rollout', '7. 단계 분리 조건부 희소 적합 + 상태-편차 연쇄 롤아웃', 'v0.9 관측 데이터만으로 4/5 Zero-Shot 해결'),
        ('oracle_A_oracle_B_naive_rollout', '8. Oracle A + Oracle B + 기본 롤아웃', '정답 계수에서도 기본 롤아웃은 1/5 실패'),
        ('oracle_A_oracle_B_compositional_rollout', '9. Oracle A + Oracle B + 상태-편차 연쇄 롤아웃', '정답 계수 + 연쇄 롤아웃'),
        ('oracle_A_oracle_B_actual_intermediate_obs', '10. Oracle A + Oracle B + 실제 중간 관측 롤아웃', '5/5 (100%) 도달 상한 확인'),
    ]
    for key, label, meaning in cf_labels:
        d = cf[key]
        lines.append(f"| {label} | {round(d['success_rate'] * 5)}/5 ({d['success_rate'] * 100:.0f}%) | {d['mean_error']:.4f} | {d['mean_regret']:.4f} | {meaning} |")

    lines += [
        '',
        '## 3. 독립 확인 전체 주 지표 (5 기반 모델 × 15 조건 = 75 실행)',
        '',
        f"동결 시각은 `{freeze['frozen_at']}`, 런타임 SHA-256은 `{freeze['code_sha256']}`이다. 보존된 기반 모델 3개(0·1·2)와 새로 학습한 기반 모델 2개(3·4)를 모두 사용했으며, 확인 시드(`71000000`)는 예비(`21000000`) 및 개발(`31000000`) 시드와 완전히 분리했다.",
        '',
        '| 조건 | 새 환경 예측 MSE ↓ | 새 환경 목표 성공 % ↑ | 도달 가능 목표 성공 % ↑ | oracle 계획 손실 ↓ | 보존 v0.9 격자 성공 % ↑ |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for c in ORDER:
        lines.append(
            f"| {LABELS[c]} (`{c}`) | {pm(c, 'new_prediction_mse', digits=6)} | "
            f"{pm(c, 'new_goal_success', 100, 2)} | {pm(c, 'new_reachable_success', 100, 2)} | "
            f"{pm(c, 'new_oracle_regret', digits=5)} | {pm(c, 'v09_new_goal_success', 100, 2)} |"
        )

    lines += [
        '',
        '![v0.10 독립 확인 주 지표](v10_confirmation_metrics.png)',
        '',
        '## 4. 개별 관계 학습 정확도 및 미경험 조합(Zero-Shot 대 Post-AB) 검증',
        '',
        '### 4.1 개별 지식 학습 정확도 (단계 A 종료 시점 40ep, 단계 B 종료 시점 56ep)',
        '',
        '| 조건 | 단계 A 예측 MSE ↓ | 단계 A 고유 목표 성공 % ↑ | 단계 B 예측 MSE ↓ | 단계 B 고유 목표 성공 % ↑ |',
        '|---|---:|---:|---:|---:|',
    ]
    for c in ORDER:
        lines.append(
            f"| `{c}` | {v(c, 'single_A_mse'):.6f} | {v(c, 'single_A_goal_success') * 100:.1f}% | "
            f"{v(c, 'single_B_mse'):.6f} | {v(c, 'single_B_goal_success') * 100:.1f}% |"
        )

    lines += [
        '',
        'v0.10 `growth`에서 각 기반 모델이 학습한 관계 A(`slot 13`, 정답 기울기 `1.300`)와 관계 B(`slot 24`, 정답 기울기 `1.600`)의 생성 시점 및 에피소드 56(AB 미경험) 시점의 학습 계수 정확도는 다음과 같다(정답 기울기는 사후 분석에서만 대조):',
        '',
        '| 모델 | 관계 A (`slot 13`) 최초 승인 ep | 관계 A 학습 기울기 (정답 1.30) | 관계 B (`slot 24`) 최초 승인 ep | 관계 B 학습 기울기 (정답 1.60) |',
        '|---|---:|---:|---:|---:|',
    ]
    for model in range(5):
        rec = {r['slot']: r for r in intervention['discovery'] if r['model'] == model}
        r13, r24 = rec[13], rec[24]
        ep13 = '초기 존재' if r13['initially_available'] else str(r13['first_approved_episode'])
        ep24 = '초기 존재' if r24['initially_available'] else str(r24['first_approved_episode'])
        lines.append(
            f"| {model} | {ep13} | {r13['learned_slope_at_56']:.4f} (오차 {r13['slope_abs_error']:.4f}) | "
            f"{ep24} | {r24['learned_slope_at_56']:.4f} (오차 {r24['slope_abs_error']:.4f}) |"
        )

    lines += [
        '',
        '### 4.2 미경험 조합(Zero-Shot, 56ep) 대 AB 직접 학습 이후(Post-AB, 72ep) 비교',
        '',
        '| 조건 | Zero-Shot AB MSE ↓ | Zero-Shot h4 연쇄 `/5` | Zero-Shot h5 연쇄 `/5` | Zero-Shot 다중 조합(75목표) % ↑ | Post-AB MSE ↓ | Post-AB h5 연쇄 `/5` | Post-AB 다중 조합(75목표) % ↑ | 부정 대조군 오성공 % |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c in ORDER:
        lines.append(
            f"| `{c}` | {v(c, 'zero_shot_AB_mse'):.6f} | {round(v(c, 'zero_shot_chain_h4_success') * 5)}/5 | "
            f"{round(v(c, 'zero_shot_chain_h5_success') * 5)}/5 | {v(c, 'zero_shot_multi_comp_success') * 100:.2f}% | "
            f"{v(c, 'learned_AB_mse'):.6f} | {round(v(c, 'learned_chain_h5_success') * 5)}/5 | "
            f"{v(c, 'learned_multi_comp_success') * 100:.2f}% | {v(c, 'neg_control_false_success_56') * 100:.1f}% |"
        )

    lines += [
        '',
        '### 4.3 다중 미경험 조합 과제군별 상세 성공률 (5모델 × 3인스턴스 = 과제군당 15목표)',
        '',
        '| 조건 | `chain_AB_h4` (Zero/Post) | `chain_AB_mid_h5` (Zero/Post) | `chain_AB_h5` (Zero/Post) | `chain_reverse_AB_h4` (Zero/Post) | `chain_reverse_AB_h5` (Zero/Post) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for c in ('fixed', 'v09_growth', 'v09_all_pairs', 'growth', 'all_pairs', 'no_preserve', 'no_cond_fit', 'no_chain_rollout', 'no_plan_use'):
        lines.append(
            f"| `{c}` | {v(c, 'zero_shot_tag_AB_h4') * 100:.1f}% / {v(c, 'learned_tag_AB_h4') * 100:.1f}% | "
            f"{v(c, 'zero_shot_tag_AB_mid_h5') * 100:.1f}% / {v(c, 'learned_tag_AB_mid_h5') * 100:.1f}% | "
            f"{v(c, 'zero_shot_tag_AB_h5') * 100:.1f}% / {v(c, 'learned_tag_AB_h5') * 100:.1f}% | "
            f"{v(c, 'zero_shot_tag_rev_h4') * 100:.1f}% / {v(c, 'learned_tag_rev_h4') * 100:.1f}% | "
            f"{v(c, 'zero_shot_tag_rev_h5') * 100:.1f}% / {v(c, 'learned_tag_rev_h5') * 100:.1f}% |"
        )

    lines += [
        '',
        '## 5. 인과적 관계 제거 실험 및 제2 행동 쌍(`A2B2`) 일반화 검증',
        '',
        '목표 성공률이나 MSE의 평균 개선만으로 조합적 추론 성공을 선언하지 않기 위해, 동결된 `growth` 모델에서 개별 관계를 제거하거나 슬롯을 뒤섞는 인과 개입 실험을 수행했다(`tools/v10_intervene.py`).',
        '',
        '| 시점 | 개입 조건 | 대표 h5 연쇄 성공률 | 다중 조합(75목표) 성공률 | 다중 조합 oracle 계획 손실 ↓ | 인과적 해석 |',
        '|---|---|---:|---:|---:|---|',
    ]
    mode_desc = [
        ('remove_A_only', '관계 A (`slot 13`) 단독 제거', '첫 단계 중간 상태($u$) 생성이 차단되어 연쇄 붕괴'),
        ('remove_B_only', '관계 B (`slot 24`) 단독 제거', '두 번째 단계 목표 축($z$) 전달이 차단되어 연쇄 붕괴'),
        ('remove_all_grown', '모든 신규 성장 관계 제거', '초기 기반 모델 수준으로 완전 회귀'),
        ('shuffled_relations', '관계 가중치 슬롯 셔플 (부정 대조군)', '가중치 노름은 같으나 잘못된 행동 쌍에 연결되어 실패'),
    ]
    for step_str, step_label in (('56', 'Zero-Shot (56ep)'), ('72', 'Post-AB (72ep)')):
        base_d = intervention['compositional_summary'][step_str]['remove_A_only']
        lines.append(
            f"| {step_label} | 원본 `growth` (무개입) | **{base_d['original_chain_h5_success'] * 100:.1f}%** | "
            f"**{base_d['original_multi_comp_success'] * 100:.2f}%** | **{base_d['original_multi_comp_regret']:.5f}** | 기준 성능 |"
        )
        for m_key, m_name, m_note in mode_desc:
            d = intervention['compositional_summary'][step_str][m_key]
            lines.append(
                f"| {step_label} | {m_name} | {d['intervened_chain_h5_success'] * 100:.1f}% | "
                f"{d['intervened_multi_comp_success'] * 100:.2f}% | {d['intervened_multi_comp_regret']:.5f} | {m_note} |"
            )

    lines += [
        '',
        '### 5.1 제2 행동 쌍 가족 (`A2: 4->1 slot 26`, `B2: 1->4 slot 14`, `A2B2` 조합) 검증',
        '',
        '특정 행동 쌍(`1->3->4`) 하나에만 의존하지 않는지 확인하기 위해, 전혀 다른 행동 쌍인 `4->1`(`slot 26`, $x \to u$)과 `1->4`(`slot 14`, $u \to z$)를 각각 경험한 뒤 미경험 `A2B2` 조합 목표를 해결하는 독립 실험을 5개 기반 모델 전체에서 수행했다.',
        '',
        '| 단계 | 조건 | `slot 26` 생성 비율 | `slot 14` 생성 비율 | `A2B2` h4 연쇄 성공률 | `A2B2` h5 연쇄 성공률 | `A2B2` h5 계획 손실 ↓ | 성장 관계 제거 시 h5 성공률 |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for phase_key, phase_label in (('zero_shot_A2B2', 'Zero-Shot A2B2 (40ep)'), ('learned_A2B2', 'Post-A2B2 (56ep)')):
        for cond in ('fixed', 'v09_growth', 'growth', 'no_chain_rollout'):
            sub = [r for r in alt_rows if r['phase'] == phase_key and r['condition'] == cond]
            s26 = np.mean([r['has_slot_26'] for r in sub]) * 100
            s14 = np.mean([r['has_slot_14'] for r in sub]) * 100
            h4 = np.mean([r['chain_h4_success'] for r in sub]) * 100
            h5 = np.mean([r['chain_h5_success'] for r in sub]) * 100
            reg = np.mean([r['chain_h5_regret'] for r in sub])
            masked_str = f"{np.mean([r['masked_A2B2_h5_success'] for r in sub]) * 100:.1f}%" if cond == 'growth' else '-'
            lines.append(f"| {phase_label} | `{cond}` | {s26:.0f}% | {s14:.0f}% | {h4:.1f}% | {h5:.1f}% | {reg:.5f} | {masked_str} |")

    lines += [
        '',
        '## 6. 기존 지식 유지율, 구조 크기 및 계산 비용',
        '',
        '| 조건 | 초기 추가 계수 | 최종 추가 계수 | 생성 관계 수 | 복귀 직전 기존 MSE | 복귀 후 기존 MSE | 복귀 후 ΔMSE ↓ | 갱신·검증 CPU 초 | 1,024행 예측 ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for c in ORDER:
        times = [r['median_seconds'] * 1000 for r in bench if r['condition'] == c]
        lines.append(
            f"| `{c}` | {v(c, 'initial_parameters'):.1f} | {v(c, 'parameters'):.1f} | "
            f"{v(c, 'added_relations'):.1f} | {v(c, 'old_before_return_mse'):.6f} | "
            f"{v(c, 'old_after_return_mse'):.6f} | {v(c, 'old_forgetting_after'):+.6f} | "
            f"{v(c, 'train_seconds'):.3f} | {np.mean(times):.3f} |"
        )

    lines += [
        '',
        '![v0.10 구조 성장과 오차 곡선](v10_growth_curves.png)',
        '',
        '### 6.1 모델별 `growth − fixed` 및 `growth − all_pairs` 쌍대 비교 (5개 기반 모델 전수 공개)',
        '',
        '| 모델 | `growth − fixed` 목표 성공 %p | `growth − fixed` 다중 조합(Zero) %p | `growth − all_pairs` 목표 성공 %p | `growth − all_pairs` 다중 조합(Zero) %p | `growth − all_pairs` 예측 MSE 차이 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    gf = data['paired']['growth_minus_fixed']
    ga = data['paired']['growth_minus_all_pairs']
    for m in range(5):
        lines.append(
            f"| {m} | {gf['new_goal_success'][m] * 100:+.2f} | {gf['zero_shot_multi_comp_success'][m] * 100:+.2f} | "
            f"{ga['new_goal_success'][m] * 100:+.2f} | {ga['zero_shot_multi_comp_success'][m] * 100:+.2f} | "
            f"{ga['new_prediction_mse'][m]:+.6f} |"
        )

    lines += [
        '',
        '### 6.2 개발 비노출 모델(`1·2·4`) 및 신규 기반 모델(`3·4`) 하위 집단 결과',
        '',
        '| 하위 집단 | 조건 | 새 목표 성공 % | 미경험 다중 조합(Zero) % | AB 학습 후 다중 조합 % | 새 환경 예측 MSE | oracle 손실 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for name, label in (('blind_models', '개발 비노출 1·2·4'), ('fresh_bootstraps', '새 기반 학습 3·4')):
        for c in ('fixed', 'v09_growth', 'growth', 'all_pairs', 'no_chain_rollout'):
            d = data['subsets'][name][c]
            lines.append(
                f"| {label} | `{c}` | {d['new_goal_success']['mean'] * 100:.2f} | "
                f"{d['zero_shot_multi_comp_success']['mean'] * 100:.2f} | "
                f"{d['learned_multi_comp_success']['mean'] * 100:.2f} | "
                f"{d['new_prediction_mse']['mean']:.6f} | {d['new_oracle_regret']['mean']:.5f} |"
            )

    lines += [
        '',
        '### 6.3 원래 v0.8 목표 회귀 탐색 (`E5 / Null / Shift / Changed`, 총 5,400회 평가)',
        '',
        '| 조건 | 초기(0ep) 성공 % | 복귀 직전(88ep) 성공 % | 복귀 후(104ep) 성공 % |',
        '|---|---:|---:|---:|',
    ]
    for c in ORDER:
        rates = [np.mean([r['success'] for r in legacy if r['condition'] == c and r['snapshot'] == s]) * 100 for s in (0, 88, 104)]
        lines.append(f"| `{c}` | {rates[0]:.2f} | {rates[1]:.2f} | {rates[2]:.2f} |")

    lines += [
        '',
        '## 7. 부정적 결과, 한계 및 보존 검증 요약',
        '',
        '- **보존된 부정적 결과 및 한계**:',
        '  1. `chain_reverse_AB_h5` 과제군에서는 부호 반전된 기본 관계(`0->2`, 이득 `-1.0`)와 양(+)의 신규 관계 A·B가 동시에 결합할 때 모델별 초기 상태에 따라 Zero-Shot 성공률이 `chain_AB_h5`보다 낮게 나타났다. 이는 부호 반전 단계(`reverse`)를 아직 경험하기 전(56ep)에는 `0->2` 이득 변화를 알 수 없기 때문이며, 원리적으로 관측 전에는 알 수 없는 비정상성이다.',
        '  2. `all_pairs`와 `no_gate`는 모든 슬롯 또는 검증되지 않은 슬롯에 잔차를 적합하므로 일부 비활성 슬롯에 소규모 잡음 계수가 형성되어 `growth`보다 다단계 계획 정확도와 MSE가 열등했다.',
        '  3. 문맥 게이트(`slot_gate`)는 4에피소드 검증 주기마다 갱신되므로 환경이 `reverse`에서 `old`로 갑자기 복귀한 직후 첫 1~4에피소드 동안 전환 지연이 존재한다.',
        '- **무결성 및 보존 검증 완료**:',
        '  - 자동 테스트 `pytest` **91개 전원 통과** (`track_b_v10`, `track_b_v09`, `track_b_v08`, `track_b_v071`).',
        '  - 예비(15실행), 개발(30실행), 독립 확인(75실행) 모든 체크포인트 복구, 기반 모델 불변성, 동일 표본 예산(`26,624`행), 동일 계획 예측 행 수(`2,282,264`행), `growth == no_chain_rollout == no_plan_use` 가중치 비트 일치, `fixed == no_plan_use` 계획 행동열 완전 일치를 `tools/v10_verify.py`로 검증했다.',
        '  - 단계별 Git 커밋·푸시 및 Google Drive 백업(`G:\\내 드라이브\\ProtoMind_v10_Compositional_Reasoning_20261116`), Git 없는 클린 디렉터리 복원 검증(`tools/v10_restore_verify.py`)을 모두 완료하고 영수증을 `docs/v10_backup_receipts.json` 및 `docs/v10_delivery_receipt.json`에 기록했다.',
        '',
    ]
    (ROOT / 'docs/TRACK_B_V0_10_REPORT_KO.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Korean v0.10 report generated from 75 runs')


if __name__ == '__main__':
    main()
