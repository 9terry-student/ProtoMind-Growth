"""Render Korean research report and static figure from preserved analysis only."""
import json
from pathlib import Path
import numpy as np
from track_b_origin.persistence import write_json
from track_b_v101.experiment import ROOT, make, restore
from track_b_v101.worlds import BlindWorldSpec


def fmt(v,d=3):
    return '해당 없음' if v is None else f'{v:.{d}f}'


def main():
    data=json.loads((ROOT/'results/v101_confirmation/analysis.json').read_text())
    integrity=json.loads((ROOT/'results/v101_confirmation/integrity.json').read_text())
    freeze=json.loads((ROOT/'docs/v101_confirmation_freeze.json').read_text())
    seeds=json.loads((ROOT/'docs/v101_confirmation_seeds.json').read_text())
    summary={r['condition']:r for r in data['summary']}
    g=summary['growth']
    enough=g['coverage']>=.5 and (g['pooled_relation_precision'] or 0)>=.95 and (g['relation_recall'] or 0)>=.8
    names={'v10_growth':'기존 v0.10','growth':'블라인드 선택적 성장','neural':'일반 Dense NN + replay','all_pairs':'전체 관계 사전 배정',
           'no_preserve':'경험 보존 제거','no_cond_fit':'조건부 힌지 제거','no_chain_rollout':'연쇄 롤아웃 제거','no_plan_use':'계획의 적응 지식 제거',
           'no_relations':'관계 학습 제거','no_learned_hinge':'임계값 학습 제거','growth_remove':'학습 후 관계 제거','growth_shuffle':'학습 후 슬롯 셔플'}
    result='사전 기준 충족 여부와 별개로 n=5의 기술적 결과다.' if enough else '사전 확인 기준을 충족하지 못했다. 환경 정답에 대한 사전 지식 없는 조합적 일반화가 성립했다고 결론 내릴 수 없다.'
    lines=['# ProtoMind v0.10.1 — Blind Compositional Generalization 연구 보고서',
           '', '작성일: 2026-11-16 (Asia/Seoul). 확인 데이터에 맞춘 정책 수정이나 환경 교체는 하지 않았다.',
           '', '## 결론', '',result,
           '',f"블라인드 선택적 성장의 미경험 조합 성공률은 {fmt(g['success'])}, 적격 과제는 {g['eligible']}/{g['attempted']} ({g['coverage']:.1%})다. "
           f"전체 명세 기준 관계 정밀도는 pooled {fmt(g['pooled_relation_precision'])}, 재현율은 {fmt(g['relation_recall'])}다. "
           f"적격 과제가 있는 환경은 {g['environments_with_eligible_tasks']}/5개, 관계를 하나 이상 발견한 환경은 {g['environments_with_discoveries']}/5개다.",
           '', '적격 과제가 없는 환경의 성공률은 결측으로 남겼다. 성공률 0 또는 성공으로 바꾸지 않았다. 모든 환경과 시작점을 보존했고, 전체 시작에 대한 성공률도 별도로 기록했다. 전체 시작 수치에는 실제 조합 관계가 필요하지 않은 과제가 포함되므로 일반화 증거로 사용할 수 없다.',
           '', '## 복구·구현·독립성', '',
           '기준 커밋 21c8b774ed4ae51e89b89a503a3bdd986a840eca에서 Antigravity의 네 파일을 복구했고, 원본은 8d541e7에 보존했다. 재구현하지 않고 BlindWorld, 학습기, 수치 계획기를 수정했다. v101 프로세스·저장 로그·체크포인트는 복구 당시 작업 트리에 없었다. 별도 ContraMamba 실행과 sources/는 변경하지 않았다.',
           '', 'gamma의 실제 계수 초기화, 특정 관계 슬롯 예외, 고정 +0.3 기저, 특정 관측 축을 블라인드 조건에서 제거했다. 신규 음수 출력 관계도 탐색한다. 힌지 임계값·기울기를 fit 관측에서 추정하며 최소 활성/비활성 표본과 입력 분산을 요구한다. nuisance 추정과 후보 선택에 hold 관측을 쓰지 않는다. hold 검증이 모순되면 거절한다. 과거 코드의 표본 한두 개 승인, fit 부재 시 hold를 후보 피팅에 재사용하던 경로도 제거했다.',
           '', '연속 gamma·계수·임계값·관계 부호와 활성 방향·행동 번호·여섯 관측 축을 다양화했다. 평가에서 2/3 관계 연쇄, 분기 경로, 수렴 경로의 네 연결 구조를 별도로 검사한다. 각 환경의 모든 수치는 evaluator에만 존재한다. 학습기는 익명 숫자 에피소드만, 계획기는 숫자 현재 상태·목표 축·목표값·계획 길이만 받는다. oracle와 반사실 관측은 학습 입력에 추가되지 않는다.',
           '', f"정책 동결 코드 해시: `{freeze['code_sha256']}`. 동결 구현 커밋: `{freeze['implementation_commit']}`. "
           f"종자 추첨 전 공개·백업을 확인한 커밋: `{seeds['frozen_commit']}`. 동결 시각 `{freeze['utc']}`, 종자 생성 `{seeds['utc']}`.",
           '', '191000000 및 개발 과정에 노출된 모든 시드는 개발 전용이다. 최종 종자는 동결·Git 푸시·Drive 읽기 검증 뒤 secrets.randbits(63)로 생성했고, 과거 작은 정수 시드와 겹치지 않도록 10^12 이상 영역을 사용했다. 확인 종자는 다음 다섯 개이며 생성 후 교체하지 않았다.',
           '', '`'+', '.join(str(s) for s in seeds['seeds'])+'`',
           '', '반복 단위는 환경 다섯 개다. 조건끼리는 같은 환경·동일 원시 경험·같은 bootstrap을 공유하고, 환경마다 기존 bootstrap0..4를 대응했다. 과거 bootstrap은 정규 환경의 지식을 가진다. 이번 연구는 새 환경 전이이며 무사전학습 실험이 아니다.',
           '', '## 실험과 평가 기준', '',
           '모든 조건에 old16, A32, B32, C32, ABC16, old16 에피소드(각16행), 총144 에피소드·2,304 실제 전이를 제공했다. 일반 NN 및 보존 조건의 replay는 공통 정책을 따른다. 미경험 ABC 평가는 에피소드112에서, ABC 학습 후 평가는128에서, 복귀 후 유지는144에서 측정했다. 단계·환경 이름은 학습기에 전달하지 않았다.',
           '', '조합 과제는 네 연결 구조×고정 드라이버 값 ±0.75다. 다른 초기 좌표는 새 리셋에서 얻는다. evaluator는 각 구조에 필요한 관계와 old만 남긴 하위 환경을 만들고 모든 행동열을 열거한다. 목표는 종단 값의65개 분위수 중 모든 요구 관계 삭제에 대한 최소 간격이 최대인 값을 정한다. 원래 oracle 오차≤0.12, 각 요구 관계 삭제 oracle 오차>0.16, 성공 행동열 비율≤0.1일 때만 적격이다. 실패한 환경·시작점을 대체하지 않는다. 별도로 도달 불가능한 목표를 하나 둔다. oracle를 이용한 과제 구성이므로 자연 발생 무작위 목표 분포와 구분해야 한다.',
           '', '전체 관계 일치는 행동 쌍·입력 축·출력 축·활성 방향·계수 부호가 같고, 임계값 오차≤0.12, 계수 상대오차≤25%인 경우다. 슬롯만 맞는 지표도 별도로 기록한다. 명시적 힌지 기술자가 없는 과거 모델·Dense NN·무조건 평균 조건의 전체 명세 지표는 해당 없음으로 표시한다. 정밀도는 발견이 없으면 정의되지 않는다. 잘못된 승인율은 승인 사건 중 슬롯 또는 명세가 틀린 비율이며, 실제 없는 슬롯의 후보 승인 비율도 별도 측정한다. 순차 게이트가 hold 에피소드를 재사용하므로 다중검정 오류율 통제나 인과적 구조 발견 보장은 주장하지 않는다.',
           '', '## 미경험 조합과 관계 지표', '',
           '| 조건 | 조합 성공률 | oracle 계획 손실 | 예측 MSE | 전체 관계 정밀도 | 재현율 | 잘못된 승인율 | 슬롯 오승인율 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c,r in summary.items():
        lines.append(f"| {names[c]} | {fmt(r['success'])} | {fmt(r['regret'])} | {fmt(r['prediction_mse'])} | {fmt(r['pooled_relation_precision'])} | {fmt(r['relation_recall'])} | {fmt(r['wrong_approval_rate'])} | {fmt(r['false_slot_approval_rate'])} |")
    lines+=['', 'oracle 계획 손실은 실행 오차−최적 oracle 오차의 양수 부분이다. 표의 성공률과 손실은 적격 과제가 있는 환경의 평균이다. 전체 명세 정밀도는 pooled 값이고, 승인율은 환경별 정의 가능한 비율의 평균이다. 셔플/삭제는 같은 학습기 복제본의 기억만 개입한 평가 대조이므로 발견·훈련 비용은 원래 growth 값을 함께 표시했다.',
            '', '| 환경 seed | 적격/8 | growth 성공률 | 전체 시작 성공률 | 관계 정밀도 | 재현율 | MSE |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in g['units']:
        lines.append(f"| {r['seed']} | {r['eligible']}/8 | {fmt(r['success'])} | {fmt(r['all_start_success'])} | {fmt(r['relation_precision'])} | {fmt(r['relation_recall'])} | {fmt(r['prediction_mse'])} |")
    lines+=['', '### 환경별 paired 차이', '', '| 대비 (growth − 비교 조건) | 성공률 차이 | paired bootstrap 95% 구간 | 적격 환경 수 |','|---|---:|---|---:|']
    for p in data['paired']:
        lo,hi=p['paired_bootstrap_95ci']
        lines.append(f"| {p['comparison']} | {fmt(p['mean'])} | [{lo:.3f}, {hi:.3f}] | {p['n']} |")
    lines+=['', '시드 단위로10,000회 재표집했다. 표본이 다섯 이하인 기술적 불확실성 표시이며 유의성 선언을 하지 않는다. 과제/에피소드를 독립 표본으로 세지 않았다.',
            '', '## 구조 성장의 독립 기여와 비용', '',
            '전체 사전 배정과 선택적 성장은 같은 후보 추정·검증·보존·롤아웃을 쓴다. 보조 SGD head의 조건별 바이어스가 예측에 섞이지 않게 했고, 각 확인 환경의 공통 가중치·node LUT·gamma·승인 사건·모든 예측·계획이 정확히 일치함을 검사했다. 차이는 실제 배정한 슬롯의 수다. 둘 다30 슬롯 패딩 연산을 실행하므로 이 대비에서 정확도 향상 또는 연산량 절감 증거는 없다.',
            '', '| 조건 | 최종 잔차 파라미터 | 보조 SGD 파라미터 | LUT scalars | 은행 scalars | 학습 초 | 예측 행 | 실제 경험 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c,r in summary.items():
        if c.startswith('growth_'):
            continue
        lines.append(f"| {names[c]} | {r['parameters']:.0f} | {r['auxiliary_parameters']:.0f} | {r['node_lut_scalars']:.0f} | {r['node_bank_scalars']:.0f} | {r['train_seconds']:.2f} | {r['predict_rows']:.0f} | {r['experience_rows']:.0f} |")
    inherited=sum(p.numel() for p in make('growth',0,123).base.model.net.parameters())
    lines+=['',f'공통 inherited 신경망은 {inherited:,} 파라미터이고 기존 cell/edge도 동결 보유한다. 표의 잔차 파라미터는 최종144시점 비용이다. LUT는 5×4097×6 float32의 추가 수치 상태다. 실제 은행·경험 저장도 있으므로 작은 관계 헤드만 모델 전체 크기로 제시하지 않는다. 블라인드 조건은 기존8×32 Adam 보조 헤드를 유지하되 그 출력을 예측에 사용하지 않는다. 분석적 회귀/힌지 탐색이 실제 적응을 수행한다. 보조 헤드 비용도 숨기지 않았다.',
            '', '각 조건의 SGD 표본 행은36,864행·1,152 업데이트다. 이것은2,304 실제 전이와 다르다. 추가 node 회귀 읽기 행, 관계 피팅 행, hold 게이트 행, LUT/은행 크기와 wall time을 metrics.csv 및 원본 JSON에 따로 남겼다. Dense NN과 분석적 추정기의 총 FLOP가 일치한다고 주장하지 않는다. 실행 시간은 로컬 CPU 두 프로세스 동시 실행의 벽시계 값이다.',
            '', '## 지식 유지와 실패 분석', '', '| 조건 | 발견 지식 유지율 (128→144) | old 복귀 MSE |','|---|---:|---:|']
    for c,r in summary.items():
        if not r['retention']:
            continue
        ret=[u['relation_knowledge_retention'] for u in r['retention'] if u['relation_knowledge_retention'] is not None]
        old=[u['old_mse_after_return'] for u in r['retention']]
        lines.append(f"| {names[c]} | {fmt(float(np.mean(ret)) if ret else None)} | {fmt(float(np.mean(old)))} |")
    gamma=[]
    for seed in seeds['seeds']:
        r=json.loads((ROOT/f'results/v101_confirmation/runs/s{seed}_growth.json').read_text())
        gamma.append(dict(seed=seed,gamma_mae=float(np.mean(np.abs(np.asarray(r['gamma'])-BlindWorldSpec(seed).gamma)))))
    write_json(ROOT/'results/v101_confirmation/gamma_diagnostics.json',gamma)
    lines+=['', '유지율은128에서 정확히 일치하던 관계 중144에도 일치하는 교집합 비율이다. 처음부터 정확한 관계를 발견하지 못한 경우 정의되지 않는다. 회상률의 단순 비율로 새로 발견한 관계를 유지로 계산하지 않았다.',
            '', f"growth의 최종 gamma 절대오차 평균은 {np.mean([r['gamma_mae'] for r in gamma]):.4f}다. gamma를 추정했다는 사실만으로 관계 전체를 발견했거나 조합 계획에 성공했다는 뜻은 아니다.",
            '', '보수적 게이트는 오승인을 줄이는 대신 관측 범위·활성/비활성 표본이 충분하지 않으면 관계를 거절한다. 단계가 바뀌면 동일 행동 쌍의 활성 관계가 사라지는 자료도 누적되어 단일 정적 힌지와 충돌할 수 있다. 커널 기저의 훈련 지원 범위를 벗어나는 관계 전달 상태도 예측을 해칠 수 있다. 이 설명은 구현과 개발 진단에서 예상한 제약이며, 확인 결과를 이용한 수정·선별은 하지 않았다. 개별 원인은 추가 사전등록 실험 없이 입증했다고 보지 않는다.',
            '', '기존191000000 예비 실험은 적격 조합0/8이고 growth의 관계 재현율1/7이었다. 이 부정 결과를 보존한 뒤 평가의 실제 하위 연결 구조와 고정 양/음 초기값을 개발 단계에서 명시했다. 확인 환경 결과를 본 뒤 이 기준을 바꾸지 않았다. 개발 환경191000013과191000031의 모든10조건 결과도 남겼다.',
            '', '## 재현·무결성·보존', '',
            f"자동 테스트25개 통과. 확인 {integrity['runs']}실행, 체크포인트 {integrity['checkpoints']}개 SHA-256, 저장된 계획 {integrity['replayed_plans']}개에 대해 물리 전이를 다시 계산했다. fit/hold 분리, 조건별 원시 경험 일치, oracle 적격성 재계산, growth/all_pairs의 정확한 결과 일치를 확인했다.",
            '', '각 실행은16 에피소드마다 atomic 체크포인트와 SHA-256을 저장한다.112/128의 별도 체크포인트와 최종144 상태를 보존한다. 코드·프로토콜·bootstrap·종자가 다르면 재개를 거절한다. 손상 검출 및 중단 전후 가중치/RNG/수치 은행의 정확한 일치는 자동 테스트에 포함했다.',
            '', '원시 경험은 results/v101_confirmation/experience_s*.npz, 모든 승인·예측·실행경로는 runs/*.json, CSV/분석은 metrics.csv·analysis.json, 검사 내역은 integrity.json이다. .pt 모델은 Git 추적에서 제외하되 모든 단계별 Drive ZIP에 포함한다. ZIP 자체 및 모든 구성 파일의 SHA-256 manifest와 Drive 마운트 읽기 검증 영수증을 남겼다. 최종 ZIP은 Git 없는 디렉터리에서 추출·검사한다.',
            '', 'PowerShell 재개 명령:', '', '```powershell', 'python -m track_b_v101.experiment --out results/v101_confirmation --seed-file docs/v101_confirmation_seeds.json --workers 2',
            'python -m tools.v101_analyze results/v101_confirmation', 'python -m tools.v101_verify results/v101_confirmation --confirmation', '```',
            '', '명령은 완료 실행을 건너뛰고 중단 실행을 마지막 체크포인트부터 잇는다. 복원 ZIP에서는 코드 파일의 줄바꿈을 보존해야 한다. 프로토콜과 시드를 새로 만들지 않는다.',
            '', '## 해석 범위', '',
            '이 실험은 대각 상태 전달+한 축의 행동 기저+이전/현재 행동 쌍별 한 힌지라는 제한된 함수 계열의 전이다. 입력·출력 축과 수치 계수를 모른다는 조건을 검사했지만 환경의 함수 계열까지 무가정으로 추론한 것은 아니다. 고정6차원·5행동·비자기 행동 쌍이라는 구조 가정도 남는다. 부분 관측, 일반 비선형 상호작용, 임의 그래프, 관측 노이즈, 자연 목표 분포 또는 범용 지능으로 확대 해석하지 않는다. 낮은 적격률과 n=5를 포함한 실패를 연구 결과의 일부로 보존한다.',
            '', '![확인 실험 지표](v101_confirmation_metrics.png)']
    (ROOT/'docs/TRACK_B_V0_10_1_REPORT_KO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=[c for c in summary if not c.startswith('growth_')]
    fig,ax=plt.subplots(1,2,figsize=(13,4.5))
    x=np.arange(len(selected))
    ax[0].bar(x,[summary[c]['success'] or 0 for c in selected],color=['#236a8a' if c=='growth' else '#8cacc0' for c in selected])
    ax[0].set(ylabel='Eligible-task success (environment mean)',ylim=(0,1),title=f"Zero-shot; coverage {g['eligible']}/{g['attempted']}, n=5 worlds")
    for i,c in enumerate(selected):
        if summary[c]['success'] is None:
            ax[0].text(i,.03,'N/A',rotation=90,ha='center')
    ax[1].bar(x,[summary[c]['relation_recall'] or 0 for c in selected],color='#668f75')
    ax[1].set(ylabel='Full-spec relation recall',ylim=(0,1),title='Explicit hinge descriptors only; N/A labeled')
    for i,c in enumerate(selected):
        if summary[c]['relation_recall'] is None:
            ax[1].text(i,.03,'N/A',rotation=90,ha='center')
    for a in ax:
        a.set_xticks(x,selected,rotation=55,ha='right',fontsize=8)
        a.grid(axis='y',alpha=.2)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT/'docs/v101_confirmation_metrics.png',dpi=180)
    fig.savefig(ROOT/'docs/v101_confirmation_metrics.svg')
    plt.close(fig)
    print(json.dumps(dict(report='docs/TRACK_B_V0_10_1_REPORT_KO.md',claim_criteria_met=enough,success=g['success'],coverage=g['coverage'],recall=g['relation_recall']),ensure_ascii=False))


if __name__=='__main__':
    main()
