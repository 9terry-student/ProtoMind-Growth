"""Generate the Korean research report from all five frozen confirmation replicas."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LABELS={'fixed':'v0.8 고정 예측','neural':'MLP 지속학습','neural_small':'작은 MLP','static':'고정 구조 학습','growth':'구조 성장+학습',
        'all_pairs':'전체 관계 사전 배정','no_replay':'SGD 과거 재사용 제거','no_gate':'성장 검증 제거','no_relations':'신규 관계 보정 제거','no_plan_use':'계획에서 새 지식 제거'}
ORDER=list(LABELS)

def main():
    out=ROOT/'results/v09_confirmation';data=json.loads((out/'analysis.json').read_text());agg=data['aggregate'];rows=data['rows']
    assert len(rows)==50
    integrity=json.loads((out/'integrity.json').read_text());assert integrity['verified_runs']==50
    bench=json.loads((out/'inference_benchmark.json').read_text())['rows']
    legacy=json.loads((out/'legacy_regression.json').read_text())['rows']
    freeze=json.loads((ROOT/'docs/v09_confirmation_freeze.json').read_text())
    intervention=json.loads((out/'added_relation_intervention.json').read_text())
    sample=json.loads((out/'sample_efficiency_fixed_hold.json').read_text())
    def v(c,key):return agg[c][key]['mean']
    def pm(c,key,scale=1,digits=4):
        d=agg[c][key];return f"{d['mean']*scale:.{digits}f} ± {d['sd']*scale:.{digits}f}"
    lines=['# ProtoMind v0.9 — 지속적 세계모델 정련과 제한된 관계 성장',
        '', '작성일: 2026-11-16 (Asia/Seoul). 로컬 PowerShell CPU 연구. 기준 커밋: `7d0195de039eae75d9b97f754b19897beeddde7c`.',
        '', '## 결론', '',
        f"구조 성장 조건은 새 환경 목표 성공률 **{v('growth','new_goal_success')*100:.2f}%**를 기록했다. 고정 모델은 **{v('fixed','new_goal_success')*100:.2f}%**, 고정 구조 학습은 **{v('static','new_goal_success')*100:.2f}%**, 전체 관계 사전 배정은 **{v('all_pairs','new_goal_success')*100:.2f}%**였다. 성장 조건과 고정 모델의 차이는 **{(v('growth','new_goal_success')-v('fixed','new_goal_success'))*100:+.2f}%p**다.",
        '',f"전체 예측 MSE는 고정 {v('fixed','new_prediction_mse'):.6f}, 성장 {v('growth','new_prediction_mse'):.6f}로 평균 {(1-v('growth','new_prediction_mse')/v('fixed','new_prediction_mse'))*100:.2f}% 낮아졌다. 그러나 목표 성공 개선은 5모델 중 2개에만 나타났고 3개는 낮아졌다. **어려운 관계 연쇄 목표는 모든 조건이 AB 학습 전·후 모두 0/5로 실패했다.** 목표 행동에 도움이 되는 예측 잔차의 형성과 사용은 관측했지만, 안정적인 조합 추론 능력까지 검증한 결과는 아니다.",
        '',f"성장 검증을 제거한 no_gate의 성공률은 {v('no_gate','new_goal_success')*100:.2f}%로 성장 조건보다 높았다. 사전 배정은 성장보다 평균 MSE와 oracle 손실이 낮았다. 성장 절차와 현재 검증 게이트의 독립적 우월성은 확인하지 못했다. 복귀 직전에는 성장 조건의 기존 환경 MSE가 초기보다 {v('growth','old_forgetting_before'):+.6f} 늘었고, 복귀 후에는 {v('growth','old_forgetting_after'):+.6f}로 회복됐다. 영구적 무망각을 주장하지 않는다.",
        '', '## 검증 설계와 범위', '',
        '보존된 기반 모델 3개와 독립적으로 새로 초기화·학습한 기반 모델 2개(523/13201, 647/15701)를 사용했다. 개발은 모델 0·3에서 20실행, 확인은 다른 수집·평가 시드의 5모델×10조건=50실행이다. 모델 1·2·4는 개발 성능을 보지 않은 별도 하위 집단이다. 반복 단위는 기반 모델이며 에피소드를 독립 학습 반복으로 세지 않았다. 표의 ±는 모델 사이 표본 표준편차다. n=5의 기술 통계이며 유의성 검정이나 보편적 우월성 주장이 아니다.',
        '',f"동결 시각은 `{freeze['frozen_at']}`, 런타임 SHA-256은 `{freeze['code_sha256']}`이다. 확인 전 정책·세계·목표·학습률·예산을 고정했다. 확인 결과로 알고리즘을 수정하지 않았다. 초기 실패 코드와 18/6 검증 창의 무성장 예비 실험까지 Git, 별도 과거 소스 스냅샷, 단계별 ZIP에 보존했다.",
        '', '처음의 정책 독립 oracle 조사에서 도달률이 34~45%인 격자를 발견해 보존하고, 정책 성능을 얻기 전에 같은 수치 목표의 초기 상태를 도달성·해 비율만으로 층화했다. 수정 사전 조사 840목표의 환경별 도달률은 57~86%였고 쉬운 목표는 환경별 20/140개였다. 확인 목표의 신규 환경 도달 상한은 '+f"{v('fixed','new_reachable_count')/35*100:.2f}%"+'다. 불가능한 목표도 남겨 성공률과 도달 가능한 목표의 성공률을 함께 측정했다. 이는 조건부 목표 분포의 소형 결정론적 벤치마크다.',
        '', '세계는 기존 E5, 수치 변화, 새 효과 A/B, 두 효과의 연쇄 AB, 부호 변경, 원래 세계 복귀를 포함한다. 7단계 104에피소드, 에피소드당 12행동으로 모든 조건에 같은 1,248개 관측을 준다. 목표·평가 관측은 학습 풀에 넣지 않는다. 학습기는 세계명·단계 경계·물리식·정답 관계·oracle를 받지 않는다. 계획기는 수치 관측·목표·남은 지평선만 받는다. oracle는 평가기에서만 전체 행동열을 열거한다. 목표 지평선은 2/3/4/5, 관측 축은 2/3이다.',
        '', '전체 예측 MSE는 각 새 단계가 끝날 때 해당 환경의 별도 96개 관측을 평가한 5단계 평균이다. 새 환경 목표 지표는 같은 시점 5×7목표=모델당 35목표 평균이다. 총 확인 목표 평가는 초기·회귀·조합 탐색을 포함해 7,000회이며, 원래 v0.8 목표·허용 오차·지평선의 추가 회귀 탐색은 3,600회다. 기존 v0.8의 6스케줄 소스와 과거 결과는 기준 브랜치에서 변경하지 않았다.',
        '', '## 학습 방법과 통제', '',
        '기존 본체·세포 기하·관계 체크포인트를 동결하고 노드/관계별 추가 잔차 계수를 실제 관측으로 갱신했다. 이는 기존 지식을 바이트로 보존하면서도 합성된 예측의 기능적 망각이 생길 수 있는 설계다. 일반 신경망 기준선도 같은 고정 본체 위의 표준 MLP 잔차 모델을 온라인 Adam+경험 재사용으로 학습한다. 전 본체 미세 조정·EWC 전체 구현과의 비교는 아니다.',
        '', '매 네 번째 에피소드는 계수 갱신에서 제외하고 성장 검증에만 쓴다. 성장 후보는 최근 36개 적합 에피소드와 별도 12개 홀드 에피소드에서 각각 12/6행 이상, 양쪽 최소 세 에피소드의 증거가 필요하다. 홀드 MSE 개선이 max(0.0002, 기존 MSE의 8%)보다 클 때만 새 방향 쌍을 배정한다. 후보 선형 적합 계수는 배포하지 않고 새 계수는 0에서 시작한다. 반복되는 홀드 사용과 다중 후보 검사에 따른 선택 편향은 남으며 최종 별도 관측 평가로 실제 일반화를 확인했다.',
        '', '성장은 실제 ParameterDict와 optimizer 그룹 추가다. 다섯 고정 행동 세포에 연결된 최대 25방향 쌍, 총 3,426개 추가 파라미터라는 유한 후보 공간을 사용한다. 새로운 세포 종류·라우팅 기하·무제한 개념 발명은 구현하지 않았다. 노드·관계 보정 계수의 수정과 새 관계 추가를 조사했으며, 원래 네이티브 세포 객체를 덮어쓰는 구현은 아니다. 여덟 시점의 계수 스냅샷, 생성/거절 후보와 증거 ID를 보존했다.',
        '', '학습 조건은 모두 832회 갱신, 반복 샘플 26,624행이다. MLP와 all_pairs는 정확히 3,426파라미터, 작은 MLP와 static은 모델마다 정확히 같은 파라미터 수다. 성장 조건은 같은 최대 용량 아래에서 시작 크기와 최종 크기가 달라진다. 구조 조건의 전방 affine 수축은 패딩된 30슬롯에 3,420 MAC/행, 큰 MLP는 약 3,335 MAC/행으로 둘 다 3,500 이하이다. 파라미터·표본·계획 행 예산을 통제했지만 실제 전체 연산과 벽시계가 완전히 같지는 않다. 후보 선형해·검증은 별도 추가 비용이다. growth 대 static 차이를 용량 증가와 완전히 분리한 단일 인과 효과로 해석하지 않는다. all_pairs 대 MLP 및 작은 MLP 대 static이 정확한 파라미터 비교다.',
        '', '`no_replay`는 SGD의 오래된 샘플 재사용을 제거하고 구조 후보 검증 메모리는 유지한다. `no_relations`는 신규 관계 잔차를 제거하며 보존된 기존 관계는 유지한다. `no_plan_use`는 성장 학습을 그대로 두고 계획에서만 새 지식을 제거한다.',
        '', '## 독립 확인 주 지표', '',
        '| 조건 | 새 환경 예측 MSE ↓ | 목표 성공 % ↑ | 도달 가능 목표 성공 % ↑ | oracle 계획 손실 ↓ |',
        '|---|---:|---:|---:|---:|']
    for c in ORDER:lines.append(f"| {LABELS[c]} (`{c}`) | {pm(c,'new_prediction_mse',digits=6)} | {pm(c,'new_goal_success',100,2)} | {pm(c,'new_reachable_success',100,2)} | {pm(c,'new_oracle_regret',digits=5)} |")
    lines += ['', '![독립 확인 주 지표](v09_confirmation_metrics.png)', '', '## 구조 지식이 계획에 쓰였는가', '',
        f"growth와 no_plan_use의 학습 곡선·생성 이력·모든 계수는 각 모델에서 비트 단위로 동일했다. no_plan_use의 계획 행동열은 고정 기준선과 모든 확인 목표에서 정확히 같았다. 그런데 growth의 목표 성공률은 {v('growth','new_goal_success')*100:.2f}%, no_plan_use는 {v('no_plan_use','new_goal_success')*100:.2f}%였다. 학습된 추가 지식을 계획에 연결한 효과를 이 반사실 개입으로 검증했다. 성공률 변화가 있다고 해서 모든 생성 관계가 올바른 개념이거나 모든 장기 추론을 해결했다고 뜻하지는 않는다.",
        '',f"별도의 **탐색적 사후 분석**에서는 다른 계수를 고정하고 새로 추가된 관계 블록만 0으로 만들었다. 같은 전체 주 목표에서 성공률은 {intervention['original_success']*100:.2f}% → {intervention['masked_success']*100:.2f}%, oracle 손실은 {intervention['original_regret']:.5f} → {intervention['masked_regret']:.5f}였다. 재학습·목표 선별 없이 추가 블록의 사용을 직접 검사했다. 이 분석은 확인 시작 뒤에 명시했으므로 사전 동결한 확인 지표와 구분한다.",
        '',f"성장과 고정 구조의 성공률 차이는 {(v('growth','new_goal_success')-v('static','new_goal_success'))*100:+.2f}%p, 성장과 사전 배정 구조의 차이는 {(v('growth','new_goal_success')-v('all_pairs','new_goal_success'))*100:+.2f}%p다. 사전 배정 조건은 정확히 최대 크기를 갖고 후보 생성 없이 배운다. 따라서 국소 관계 표현의 효과와 새 관계를 언제 배정하는 절차의 효과를 구분해야 한다.",
        '', '모델별 성장−고정 차이(평균만으로 일관성을 과장하지 않기 위한 전부 공개):', '', '| 모델 | 목표 성공률 차이 %p | 예측 MSE 차이 | oracle 손실 차이 |', '|---|---:|---:|---:|']
    for model in range(5):
        d=data['paired']['growth_minus_fixed'];lines.append(f"| {model} | {d['new_goal_success'][model]*100:+.2f} | {d['new_prediction_mse'][model]:+.6f} | {d['new_oracle_regret'][model]:+.6f} |")
    lines += [
        '', '## 미경험 조합과 지식 유지', '',
        '| 조건 | AB 사전 경험 전 예측 MSE | 사전 경험 전 연쇄 목표 성공 /5 | AB 학습 후 연쇄 목표 성공 /5 | 복귀 직전 기존 MSE | 복귀 후 기존 MSE | 초기 대비 복귀 후 ΔMSE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c in ORDER:lines.append(f"| {c} | {v(c,'zero_shot_AB_mse'):.6f} | {round(v(c,'zero_shot_chain_success')*5)}/5 | {round(v(c,'learned_chain_success')*5)}/5 | {v(c,'old_before_return_mse'):.6f} | {v(c,'old_after_return_mse'):.6f} | {v(c,'old_forgetting_after'):+.6f} |")
    lines += ['', 'AB 사전 경험 전은 B 단계 종료 시점(56에피소드)으로, A와 B를 별도로 배웠지만 AB 환경의 관측은 학습하지 않았다. 연쇄 목표는 축 2의 1.8, 지평선 5이며 원래 효과만으로 도달할 수 없다. 모든 조건의 0/5 실패는 이 예산에서 조합 목표를 달성하지 못했다는 증거다. 모델당 한 목표이므로 모든 종류의 조합 추론이 불가능하다고 일반화하지 않는다. 전체 AB 목표 성적과 원시 결과도 함께 제공한다.',
        '', '기존 가중치·셀·관계가 보존되어도 새 잔차가 합성 예측을 바꾸므로 ΔMSE가 양수이면 기능적 망각이다. 기존 세계에서의 정확도와 회귀 목표 성공률은 다른 지표다. 망각이 없다고 결론 내리지 않는다.',
        '', '정답 효과가 작동하는 행동 쌍에 대응하는 블록의 최초 배정 시점도 사후 대조했다. A는 25번째 에피소드부터, B는 41번째부터 실제로 나타난다. 다음 숫자는 완료 에피소드 수이며, 없음은 끝까지 미생성이다. 이 정답 대응 정보는 분석에서만 사용했다.',
        '', '| 모델 | A 대응 블록 최초 배정 | B 대응 블록 최초 배정 |','|---|---:|---:|']
    for model in range(5):
        rec={r['slot']:r for r in intervention['discovery'] if r['model']==model}
        values=['초기 존재' if rec[s].get('initially_available',False) else str(rec[s]['first_approved_episode']) if rec[s]['first_approved_episode'] is not None else '없음' for s in (13,24)]
        lines.append(f'| {model} | {values[0]} | {values[1]} |')
    lines += ['', '필요한 대응 블록이 늦게 생기거나 끝내 생기지 않았고, B 효과를 보기 전에 배정된 경우도 있다. 잔차 전문가가 관측을 더 잘 설명한다는 검증을 물리적 인과 관계의 발견과 동일시할 수 없다. 따라서 이번 성장 자체를 충분한 의미 구조·조합 지식의 형성으로 부르지 않는다.',
        '', '## 구조 크기, 경험 효율과 계산', '',
        '| 조건 | 초기 추가 계수 | 최종 추가 계수 | 생성 관계 수 | 갱신·검증 CPU 초 | 1,024행 예측 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for c in ORDER:
        times=[r['median_seconds']*1000 for r in bench if r['condition']==c]
        lines.append(f"| {c} | {v(c,'initial_parameters'):.1f} | {v(c,'parameters'):.1f} | {v(c,'added_relations'):.1f} | {v(c,'train_seconds'):.3f} | {np.mean(times):.3f} |")
    lines += ['', 'fixed 행의 추가 모듈 계수는 미사용 저장 슬롯이며 학습 가능 계수는 0이다. 위 표에서 제외한 공통 본체는 3,836파라미터, 보존된 세포 계수는 390개, 보존된 관계 계수는 모델별 1,026~1,140개다. 기하·증거 ID 등 부가 상태와 파일 바이트 수는 체크포인트와 모델 크기 JSON/manifest를 제공한다. 추론 시간은 oracle·캐시 생성을 제외하고 1,024행 배치, 워밍업 3회, 측정 7회 중앙값을 모델 평균한 값이다. 전체 실험의 평가 시간에는 oracle 준비·관측 생성·파일 I/O가 섞이므로 이를 순수 추론 속도로 해석하지 않는다.',
        '', '모든 조건의 평가 predict 행 수는 실행당 1,251,224행이다. 학습 표본은 실제 1,248관측을 재사용한 수치이고 독립 경험 26,624개가 아니다. 재사용 풀은 936행, 성장 검증 전용 풀은 312행이다. 후보 검증 행 수·시간, 라우팅 및 보존 구조는 체크포인트와 예산 JSON에 별도로 기록했다. GPU가 필요한 규모가 아니어서 무료 Colab 작업은 생성하지 않았다.',
        '', '경험 효율은 각 새 단계 처음 4에피소드 평균 오차의 절반 아래로 내려가는 첫 4에피소드 이동 평균 시점(비중첩 초기 비교 이후)을 실제 행동 수로 측정했다. 미달은 검열값으로 남겼으며 쉬운 경험만 평균해서 효율을 부풀리지 않았다.',
        '', '| 조건 | 25개의 새 단계×모델 중 기준 도달 수 | 도달 사례 중앙 행동 수 |', '|---|---:|---:|']
    for c in ORDER:
        hits=[val for r in rows if r['condition']==c for name,val in r['metrics']['acquisition_actions'].items() if name in ('shift','A','B','AB','reverse') and val is not None]
        lines.append(f"| {c} | {len(hits)}/25 | {np.median(hits):.0f} |" if hits else f"| {c} | 0/25 | 검열 |")
    lines += ['', '고정 모델도 위 기준을 5/25 통과했다. 따라서 이 사전 정의 지표에는 초기 상태 난이도 변화가 섞여 있고, 지식 습득의 충분조건으로 해석할 수 없다. 이를 숨기거나 지표를 대체하지 않고 별도의 탐색적 사후 진단을 추가했다.',
        '', '추가 진단은 고정된 같은 홀드 관측에서 단계 시작 대비 MSE 20% 감소가 4에피소드 간격의 두 연속 탐색에서 유지되는지 검사했다. 측정 해상도는 실제 행동 48회, 검열 한계는 새 단계당 192회다. 확인의 원시 경험과 초기 시드로 학습을 재현했으며, 50실행 모두 최종 계수·생성 이력·학습 곡선·샘플 RNG가 원래 확인과 비트 단위로 일치했다. 추가 독립 모델 학습 반복이 아니며 이 새 역치 역시 확인 후 진단으로만 제시한다.',
        '', '| 조건 | 고정 홀드 개선 기준 도달 /25 | 도달 사례 중앙 행동 수 |', '|---|---:|---:|']
    for c in ORDER:
        hits=[r['acquisition_actions'] for r in sample['rows'] if r['condition']==c and r['acquisition_actions'] is not None]
        lines.append(f"| {c} | {len(hits)}/25 | {np.median(hits):.0f} |" if hits else f"| {c} | 0/25 | 검열 |")
    lines += ['', '![구조와 갱신 전 오차](v09_growth_curves.png)', '', '## 개발에서 보지 않은 모델과 새 기반 학습', '',
        '| 집단 | 조건 | 새 목표 성공 % | 예측 MSE | oracle 손실 |','|---|---|---:|---:|---:|']
    for name,label in (('blind_models','개발 비노출 1·2·4'),('fresh_bootstraps','새 기반 학습 3·4')):
        for c in ('fixed','neural','static','growth','all_pairs'):
            d=data['subsets'][name][c];lines.append(f"| {label} | {c} | {d['new_goal_success']['mean']*100:.2f} | {d['new_prediction_mse']['mean']:.6f} | {d['new_oracle_regret']['mean']:.5f} |")
    lines += ['', '이 하위 집단 역시 작다. 새 평가 시드만 늘린 것을 새 기반 모델 학습으로 표시하지 않았다. 기반 모델 3·4에는 초기 가중치부터 학습한 원시 경험 NPZ, 세포·관계 후보 기록, 체크포인트와 SHA-256을 제공한다.',
        '', '## 원래 목표 회귀 탐색', '', '| 조건 | 초기 성공 % | 복귀 직전 성공 % | 복귀 후 성공 % |','|---|---:|---:|---:|']
    for c in ORDER:
        rates=[np.mean([r['success'] for r in legacy if r['condition']==c and r['snapshot']==s])*100 for s in (0,88,104)]
        lines.append(f"| {c} | {rates[0]:.2f} | {rates[1]:.2f} | {rates[2]:.2f} |")
    lines += ['', '이 부가 평가에는 원래 E5/Null/Shift/Changed의 수치 목표 0.65/-0.25, 허용 오차 0.24, 지평선 2/3/4를 그대로 썼다. 정책에 이 결과를 다시 주지 않았다. 전체 v0.8 실험을 새 결과로 대체하지 않는다.',
        '', '## 시험·무결성·재현', '',
        '최종 자동 테스트 58개를 실행했다. 관측 갱신, 독립 홀드 분리, 기존 수치 환경 동등성, 벡터 oracle 대 스칼라 열거 동등성, 실제 파라미터 배정, 용량 일치, oracle 접근 경계, 재계획의 관측 선행 셀 보존, 동적 optimizer 그룹 추가 후 정확 재개와 손상 검출을 포함한다. 개발 20실행과 확인 50실행의 체크포인트·기반 가중치/셀/관계 보존·공유 경험·동일 계획 행 수·학습 예산·반사실 개입을 확인했다. 최종 테스트 XML 및 별도 Git 없는 복원 검증 결과를 제공한다.',
        '', '재현 절차는 `track_b_v09/README.md`에 있다. 같은 디렉터리를 덮어쓰지 말고 새 결과 디렉터리를 쓰며 실제 중단 후에는 동일 명령에 `--resume`를 붙인다. 소스, 각 단계 원시 경험, 홀드 관측, 계수 스냅샷·최적화 상태를 포함한 체크포인트, 기준 모델 5개, 분석 CSV/JSON과 그림을 최종 ZIP에 포함했다. 확인 전 동결, 각 단계 Git 푸시, Drive 백업 및 다시 내려받은 바이트 SHA-256 확인은 `docs/v09_backup_receipts.json`과 최종 delivery receipt에 기록한다.',
        '', '## 한계와 다음 연구에 남긴 질문', '',
        '이번 연구는 제한된 세포 쌍에 새 잔차 전문가를 배정하고 이를 다단계 계획에 사용하는 실행 경로를 검증했다. 넓은 환경의 전체 예측 정확도 개선, 안정적인 망각 방지, 최소 구조의 자동 발명, 긴 지평선 추론을 함께 해결한 결과는 아니다. 목표 성적과 평균 MSE가 다르게 움직이는 이유, 사전 배정과 성장의 비용-성능 차이, 변한 환경의 최근 증거와 과거 재사용의 충돌이 후속 질문이다. 관측으로 구분할 수 없는 즉시 환경 변화는 처음 겪기 전에 알 수 없다. 반복 홀드 검사·유한 관계 후보·설계된 비선형 특징·결정론·작은 모델 표본이 일반화 범위를 제한한다.',
        '', '## 방법 조사 자료', '',
        '- [Experience Replay for Continual Learning](https://arxiv.org/abs/1811.11682): 실제 과거 경험을 재사용하는 학습의 근거. 여기서는 일반 Adam 잔차 학습에 적용했으며 논문의 전체 시스템을 재현한 것은 아니다.',
        '- [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796): 중요한 가중치의 변화를 제약하는 대안. 이번에는 원래 예측 좌표계를 보존하려고 본체 동결과 잔차 모듈을 선택했으며 EWC 구현 우열을 주장하지 않는다.',
        '- [Progressive Neural Networks](https://arxiv.org/abs/1606.04671), [Lifelong Learning with Dynamically Expandable Networks](https://arxiv.org/abs/1708.01547): 용량 확장과 이전 지식 보존의 대안. 여기서는 전체 네트워크 열 대신 기존 셀 방향 쌍의 제한된 전문가를 검증 증거로 추가했다. 논문 아키텍처 자체의 비교 재현은 아니다.', '']
    (ROOT/'docs/TRACK_B_V0_9_REPORT_KO.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Korean report generated from 50 runs')

if __name__=='__main__':main()
