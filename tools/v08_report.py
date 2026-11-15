"""Korean report from complete frozen experiments; all conditions are retained."""
import json
import subprocess
from pathlib import Path
from track_b_v08.experiment import ROOT,CONDITIONS
from .v08_analyze import COMPARISONS

NAMES={'D':'기존 D, open loop','I':'기존 I, open loop','N_OL':'관계 없음, open loop',
    'N_CL':'관계 없음, closed loop','G_CL':'고정 관계, closed loop','A_CL':'D 온라인 적응, closed loop',
    'I_CL':'I 탐색·조기 검증, closed loop','U_CL':'관계 분포 전파, closed loop',
    'U_mean':'관계 평균 효과만 전파','U_no_probe':'U에서 능동 탐색 제거','U_no_validation':'U에서 온라인 검증·수정 제거'}

def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def table(analysis):
    lines=['| 조건 | 성공 / 전체 | 도달 가능 목표 성공 | 최종 절대 오차 | oracle 계획 손실 | 후속 성공 |',
           '|---|---:|---:|---:|---:|---:|']
    for c in CONDITIONS:
        r=analysis['overall'][c]
        lines.append(f"| {c} | {r['successes']}/{r['episodes']} ({100*r['goal_success_rate']:.2f}%) | {r['reachable_successes']}/{r['reachable']} ({100*r['reachable_goal_success_rate']:.2f}%) | {r['final_goal_error_mean']:.6f} | {r['oracle_planning_loss']:.6f} | {r['followup_successes']}/{r['followup_episodes']} |")
    return '\n'.join(lines)

def main():
    dev=read('results/v08_development_analysis.json');confirm=read('results/v08_confirmation_analysis.json')
    legacy=read('results/v08_legacy_followup_ceiling.json')['conditions']
    diag=read('results/v08_initial_diagnosis.json');freeze=read('docs/v08_confirmation_freeze.json')
    verification=read('results/v08_verification.json');environment=read('results/v08_environment.json')
    bench=read('results/v08_planner_benchmark.json')
    receipt=read('docs/v08_backup_receipt.json');commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else 'archive mode (no Git metadata)'
    a=confirm['overall'];d=a['D'];i=a['I'];cl=a['I_CL'];node=a['N_CL'];u=a['U_CL']
    text=f'''# ProtoMind v0.8 — Adaptive Closed-Loop Reasoning & Goal-Oriented Planning

연구일: 2026-11-16, Asia/Seoul. 기준 커밋: `539e97e5eb13becff67da4893786b784c1e286fc`.

## 1. 실제 실행 결과와 결론

개발 198개 실행과 독립 확인 198개 실행을 모두 완료했다. 각 단계는 3개 보존 모델 × 6개 기존 시나리오 × 11개 조건이다. 확인 단계의 조건별 환경 행동 수는 모두 {d['environment_actions']:,}회다. 추가 GPU 학습이나 Colab은 사용하지 않았다.

기존 v0.7.1의 후속 192개 목표를 따로 감사하니 oracle 상한은 103/192였다. D/I는 모두 101/103의 도달 가능 목표에 성공했으며, 피할 수 있었던 두 실패는 E5-Shift에 있었다. Switch-Changed와 Switch-Null의 후속 도달 가능 목표는 이미 모두 성공했다. 따라서 관계 판정 지연 감소가 이 후속 성공률에서 큰 개선으로 나타날 여지는 없었다. 원시 분모 감사는 `results/v08_legacy_followup_ceiling.json`에 보존한다.

v0.8의 새 확인 시드에서 기존 I의 성공은 {i['successes']}/{i['episodes']}, 같은 정보 탐색·검증에 관측 기반 재계획을 추가한 I_CL은 {cl['successes']}/{cl['episodes']}였다. oracle 계획 손실은 {i['oracle_planning_loss']:.6f}에서 {cl['oracle_planning_loss']:.6f}로 변했다. 이는 재계획의 효과를 포함하며 관계 학습 자체의 개선으로 해석하지 않는다.

관계 없는 N_CL은 {node['successes']}/{node['episodes']} 성공, 고정 관계를 추가한 G_CL은 {a['G_CL']['successes']}/{node['episodes']} 성공이었다. 관계 분포를 전파한 U_CL은 {u['successes']}/{u['episodes']} 성공, 평균 효과만 사용하는 U_mean은 {a['U_mean']['successes']}/{u['episodes']} 성공이었다. 모든 조건의 오차·손실·비용 및 부정적 결과를 아래에 함께 제시한다. 확인 결과를 본 뒤 정책을 수정하거나 유리한 조건만 남기지 않았다.

## 2. 초기 실패 분석: 기존 확인 데이터는 진단에만 사용

v0.7.1의 후속 목표 성공 D/I 101/192는 전체 계획 실패를 충분히 설명하지 못했다. 기존 전체 792회 중 도달 가능한 목표는 442회였고, 350회는 같은 행동 공간·같은 시점의 oracle도 허용 오차 안에 도달하지 못했다. D는 도달 가능 목표 427/442, I는 433/442에 성공했다. 성공률에 대한 기존 I의 개선 여지는 9/792 = 1.14%p에 불과했다. 반면 도달 불가능한 목표에서도 최종 오차를 줄일 여지는 남아 있었다.

실제 관측 이력을 공급하는 teacher forcing, 관계 후보 중 실제 다음 관측에 가장 잘 맞는 후보를 고르는 평가 전용 oracle, 원래 다단계 rollout을 구분했다. 관계 oracle은 보존된 기존 실행 전체에서 저장된 null/original/revision 후보만 사용한다. 미래에 얻은 수정 후보도 사후 진단에는 포함될 수 있으므로 낙관적 후보군 상한이며, 물리적 관계 정답이나 인과성 판정이 아니다.

| 기존 조건 | 피할 수 있었던 실패 | 그 실패의 rollout 말단 목표축 MSE | 실제 이력 기반 마지막 한 단계 MSE | graph teacher MSE, 전체 축 | 후보 관계 oracle 이후 MSE, 전체 축 |
|---|---:|---:|---:|---:|---:|
'''
    for r in diag['summary']:
        x=r['avoidable_failure_means']
        text+=f"| {r['condition']} | {r['avoidable_failures']} | {x['terminal_rollout_axis_mse']:.6f} | {x['terminal_teacher_axis_mse']:.6f} | {x['graph_teacher_mse']:.6f} | {x['relation_oracle_mse']:.6f} |\n"
    text+='\n기존 후속 지표의 도달 가능성 분모는 다음과 같고, D/I 결과는 동일했다. 실패 91건 중 89건은 oracle도 도달 불가능했다. 이 감사는 실패 원인 분석이며 고정된 v0.8 정책을 바꾸는 데 사용하지 않았다.\n\n| 기존 후속 시나리오 | 성공 | 도달 가능 | 전체 | 피할 수 있었던 실패 |\n|---|---:|---:|---:|---:|\n'
    for scenario,r in legacy['I']['by_scenario'].items():
        text+=f"| {scenario} | {r['successes']} | {r['reachable']} | {r['episodes']} | {r['avoidable_failures']} |\n"
    text+='''
관계 선택을 사후 최적화해도 남는 오차가 크고, 피할 수 있었던 실패에서 실제 관측 이력의 공급 효과가 컸다. 따라서 관계 탐색 알고리즘을 다시 확장하기보다 관측 피드백과 목표 의사결정 연결을 연구했다. 다만 대부분의 전체 실패는 도달 불가능한 목표에서 발생한다. 이는 재계획으로 제거할 수 있는 실패와 구분해야 한다.

관계 오류는 후보 관계 대체 전후의 teacher-forced 예측 차이, 세계모델의 잔여 오류는 후보 oracle 이후에도 남는 수치 예측 오류, 다단계 누적은 실제 이력/자체 예측 이력의 차이로 조사했다. 이 MSE 차이들은 서로 상호작용하므로 더해서 독립적인 원인 비율로 만들지 않았다. 역사적 coherent sibling mask는 매 에피소드에 완전히 저장되지 않았으므로 active-token 재구성 결과의 검색 점수 차이를 기존 계획기의 버그로 단정하지 않았다.

원래 계획기는 후보 전체를 열거한다. 새 계획기도 예측 점수의 argmin을 정확히 선택했고 확인 실행의 solver gap은 모두 0이었다. 행동 선택의 문제는 검색 누락과 모델에 의한 잘못된 순위 매김을 구분해야 한다. 평가용 실제 전이로 후보 점수를 대체하면 oracle 상한을 얻으며, 그 정보는 정책에 전달하지 않았다.

원시 진단: `results/v08_initial_diagnosis.json`, 재현: `python -m tools.v08_diagnose`.

## 3. 구현한 정책과 독립 제거 조건

| 조건 | 의미 |
|---|---|
'''
    for c in CONDITIONS:text+=f'| {c} | {NAMES[c]} |\n'
    text+='''
D/I는 보존된 v0.7.1 클래스 그대로 실행한다. D는 v0.7.1 비교 프로토콜에서 사용한 v0.6 온라인 적응 알고리즘이며, 모든 조건에서 warmup 16회·검증 간격 4회의 동일한 비교 설정을 사용한다. 원래 v0.6 및 v0.7.1 정책과의 수치 궤적 회귀 검사는 보존 테스트로 확인했다.

N의 관계 없음은 명시적 관계 그래프를 목표 예측에 쓰지 않는다는 뜻이다. 보존된 이력 기반 세계모델과 node cell은 남기므로 backbone의 암묵적 시간 의존성까지 제거했다는 뜻은 아니다.

N_OL→N_CL은 재계획만의 비교다. N_CL→G_CL은 관계 그래프의 독립 기여다. 두 조건은 에피소드 간 모델 적응이 없고 환경이 매번 재설정되므로 목표 이후 탐색 궤적의 차이가 다음 목표의 학습으로 전달되지 않는다. G_CL→A_CL은 온라인 관계 적응을 추가한다. A_CL→I_CL은 기존 I의 탐색과 조기 검증을 함께 추가하므로 두 기능의 개별 효과를 이 비교 하나에서 분리하지 않는다. U_CL→U_no_probe는 같은 조기 검증 규칙 아래에서 능동 탐색만 제거한다. U_no_validation은 warmup 이후 관계 승인·중지·수정을 멈추지만, 관측 기반 기존 후보의 확률 갱신은 남긴다.

각 목표 행동 이후 실제 관측으로 이력을 갱신하고 최초 목표 시점까지 남은 행동 공간만 다시 탐색한다. 원래 horizon을 연장하지 않는다. 재계획 첫 전이에 실제 직전의 라우팅 셀을 전달한다. 이를 -1로 초기화하면 관계 전이가 사라지는 오류가 생기므로 별도 의미 검사를 두었다. 관계 검증·수정은 기존과 같이 에피소드 끝에서만 수행하며, 관계 후보 확률은 받은 관측으로 갱신한다.

U_CL은 null/original/현재 가능한 revision의 사후확률을 미래 결과와 목표 손실에 연결한다. 12개 고정 층화 joint scenario에서 관계 가설을 rollout 전체에 일관되게 유지하고, 말단 절대 목표 오차의 기대값을 최소화한다. 환경 물리식, 레짐 정보, 특정 간선/행동 조합, oracle 정답을 사용하지 않는다. 제안 중인 revision이 확률적 예측 후보로 들어갈 수 있으며, 이를 검증 완료 관계라고 표시하지 않는다.

U_mean은 같은 사후확률과 후보군을 쓰되 기대 관계 효과 하나만 전파한다. 따라서 U_CL−U_mean이 분포 전파의 제거 비교다. U_CL−I_CL에는 후보군·사후확률·rollout masking 방식 차이도 포함되므로 순수 불확실성 효과로 부르지 않는다. 12개 유한 시나리오 및 episode-tempered 사후확률은 근사이며, 확률 보정이나 최적 belief-space 제어를 보장하지 않는다.

## 4. 프로토콜, 예산 및 독립 oracle

원래 E5, E5-Null, E5-Shift, E5-Changed 각 36회, Switch-Changed와 Switch-Null 각 12+24+24회를 유지했다. 초기 warmup은 조건마다 16×12=192 행동, 각 온라인 에피소드는 12 행동, 목표 horizon은 2/3/4 순환이다. 목표축·목표값·허용오차와 후속 평가 구간도 그대로다. 능동 탐색은 목표 평가 시점 이후의 continuation 행동만 바꾼다. 같은 에피소드의 이미 평가된 목표를 개선하는 효과로 설명하지 않는다.

프로토콜의 shared warmup은 같은 행동 수와 reset 시드를 뜻한다. N_OL/N_CL은 고정 관계 predictor가 없어 disagreement가 0이므로 해당 warmup 분기는 균등 탐색으로 환원된다. 나머지 조건은 기존 관계 disagreement warmup을 유지한다. N/G 조건에는 에피소드 간 예측 모델 적응이 없으므로 이 탐색 차이가 이후 목표 계획에 영향을 주지 않는다. warmup 행동열까지 모든 조건에서 동일하다는 주장은 하지 않는다.

새 개발 offset 3,250,000, 확인 offset 7,250,000, 테스트 offset 10,250,000을 사용했다. 환경 시드는 offset + 보존 모델의 원래 환경 시드 + 시나리오 인덱스×1000이다. 기존 확인 시드는 실패 분석 이외의 정책 선택에 사용하지 않았다. `seed_registry.json`에 실제 18개 환경 시드가 있다. 개발에서 하이퍼파라미터 탐색을 하지 않았고, 사전에 정한 모든 메커니즘 조건을 그대로 확인했다.

평가 oracle은 시뮬레이터의 복사본으로 동일한 초기 상태·원래 horizon의 모든 행동 시퀀스를 탐색한다. 새 정책은 전체 궤적을 실행한 후에만 oracle 지표를 계산한다. D/I에는 기존의 격리된 평가 로깅 oracle을 보존했다. oracle 출력은 계획기·관계 사후확률·관계 검증에 입력하지 않는다. 정책 모듈의 의존성 검사와 oracle 호출 차단 검사도 통과했다.

주요 지표: 목표 성공률, oracle 기준 도달 가능 목표에서의 성공률, 최종 절대 목표 오차, `실제 오차 − oracle 최소 오차`인 계획 손실이다. 결정론적 환경이므로 각 실제 행동에서 oracle의 남은 최소 오차 증가량을 계산할 수 있고, 그 합은 최종 계획 손실로 망원합된다. 이는 행동 시점별 손실 분해이며 모델 오류의 인과적 분해는 아니다.

## 5. 독립 확인 결과 — 모든 조건

'''+table(confirm)+'''

비교별 차이는 A−B다. 성공률은 양수가, 오차·손실은 음수가 개선이다. 시드별 차이는 각 모델에서 여섯 시나리오를 합친 결과다. 아래의 표본 단위는 세 보존 모델이며 에피소드를 독립 반복으로 취급하지 않는다.

| A − B | 해석 | 전체 성공률 차이 (%p) | oracle 손실 차이 | 시드별 oracle 손실 차이 |
|---|---|---:|---:|---|
'''
    for cmp in confirm['comparisons']:
        m=cmp['metrics'];deltas=', '.join(f'{v:+.6f}' for v in m['oracle_planning_loss']['per_seed'])
        text+=f"| {cmp['a']} − {cmp['b']} | {cmp['label']} | {100*m['goal_success_rate']['pooled_delta']:+.3f} | {m['oracle_planning_loss']['pooled_delta']:+.6f} | {deltas} |\n"
    text+='''
### 시나리오별 성공과 손실

| 시나리오 | 조건 | 성공 / 전체 | 도달 가능 성공 | oracle 손실 |
|---|---|---:|---:|---:|
'''
    for scenario,conditions in confirm['by_scenario'].items():
        for c in CONDITIONS:
            r=conditions[c];text+=f"| {scenario} | {c} | {r['successes']}/{r['episodes']} | {r['reachable_successes']}/{r['reachable']} | {r['oracle_planning_loss']:.6f} |\n"
    text+='''
### 행동 시점별 oracle 손실 및 불확실성 사용량

마지막 행동의 손실은 남은 한 단계에서 발생한 실제 선택 손실이다. 그 이전 손실은 이미 선택한 prefix 때문에 남은 oracle 최선값이 악화된 양이다. 재계획이 이전 선택을 되돌릴 수 없음을 보여 주며, 마지막 행동의 잔여 손실은 추가 rollout 없이도 수치 모델의 순위 매김이 실패할 수 있음을 뜻한다.

| 조건 | 앞선 행동 손실 / 회 | 마지막 행동 손실 / 회 | oracle 최적 오차 달성 회수 | 선택 결과 분산이 0보다 큰 계획 호출 |
|---|---:|---:|---:|---:|
'''
    for c,r in a.items():text+=f"| {c} | {r['earlier_actions_oracle_loss']:.6f} | {r['last_action_oracle_loss']:.6f} | {r['oracle_optimal_episodes']}/{r['episodes']} | {r['nonzero_uncertainty_plans']}/{r['goal_plan_calls']} |\n"
    text+='''
## 6. 계산량과 동일한 환경 예산

| 조건 | 환경 행동 | 목표 계획 예측 행 | 진단용 node/fixed 비교 행 | 탐색 예측 행 | 목표 계획 호출 | 루프 벽시간 합 (초) |
|---|---:|---:|---:|---:|---:|---:|
'''
    for c,r in a.items():text+=f"| {c} | {r['environment_actions']:,} | {r['goal_planning_rows']:,} | {r['comparison_rows']:,} | {r['probe_model_rows']:,} | {r['goal_plan_calls']:,} | {r['loop_wall_seconds']:.1f} |\n"
    text+='''
예측 행은 goal planner의 모델 평가 수이며 실행 중 한 단계 예측·관계 검증과 합친 전체 FLOPs가 아니다. 진단용 node/fixed 비교는 행동 선택에 쓰이지 않으므로 별도로 제시했다. D/I의 기존 마지막 검증 전 graph counterfactual 진단은 이 비교 행에 포함되지 않는다. 불확실성 조건의 시나리오 수와 재계획 횟수 증가도 예측 행에 드러난다.

벽시간은 3개 CPU 작업을 병렬 실행한 각 루프 시간의 합이다. D/I는 기존 사전 oracle 로깅을 포함하고, 새 정책은 매 에피소드 체크포인트 쓰기를 포함하므로 이 값만으로 알고리즘의 순수 속도 비율을 주장하지 않는다. 별도 posthoc oracle 벽시간은 raw metrics에 있고, 전체 stage wall time은 `orchestration.json`에 있다. 계산량 비교의 주된 공통 기준은 목표 계획 예측 행 수다.

## 7. 개발 결과와 부정적 결과 보존

'''+table(dev)+'''

개발과 확인의 모든 조건을 보존한다. 성공률과 연속 오차가 서로 다른 방향으로 변할 수 있으므로 성공 증가만으로 정책을 평가하지 않는다. 그래프 추가, 탐색 추가, 온라인 검증, 불확실성 전파의 효과가 0이거나 음수인 행도 삭제하지 않았다. `v08_preflight`는 초기에 세 조건을 반까지만 실행한 연결 검사이며, 정책 성능 선택에 쓰지 않았다. 초기 연결 검사 뒤 N/G controller 복구 시 가상의 sync event를 추가하지 않도록 보존된 v0.7 controller의 기존 복구 수정을 사용했고, 정식 검사에서 모든 새 정책의 상태 일치를 확인했다. 테스트 이전 연결 검사와 최종 실행의 runtime digest 차이는 이 수정 및 검증 모듈 추가 이력을 그대로 보존한 것이다. 공식 개발/확인은 동일한 고정 runtime을 사용했다.

## 8. 검증·복구·보존

전용 검사 16개 및 보존 회귀 검사를 합쳐 105 passed, 7 CUDA skipped였다. 모든 아홉 새 정책에 대해 전환 환경에서 중단/복구 후 행동·관측 궤적, 에피소드 기록, 관계 사후확률, controller 및 planner 상태가 연속 실행과 일치했다. CLI stop/resume도 별도 검증해 exact=true였다. 손상된 체크포인트와 변경된 schedule은 복구를 거부했다.

새 정책은 매 에피소드 checkpoint를 원자적으로 저장한다. 중단되면 마지막 완료 에피소드부터 재개한다. 실행 디렉터리의 runtime/protocol lock은 다른 정책으로 이어 달리는 것을 막는다. D/I에는 보존된 원래 실행/복구 방식을 사용하며, 미완료 run은 저장된 checkpoint부터 재개한다. worker별 디렉터리는 모델 시드마다 분리돼 있다.

'''
    text+=f"최종 검증에서 개발/확인 {sum(s['runs'] for s in verification['stages'])}개 실행과 같은 수의 최종 체크포인트를 검사했다. 시나리오×모델마다 조건 간 초기 이력이 같고, 모든 환경 행동 예산·원본 모델 SHA-256·원본 관계 무결성·경험 digest가 일치했다. 기존 v0.5~v0.7.1 소스와 공식 결과 디렉터리는 기준 커밋에서 변경되지 않았다. 검증 내역: `results/v08_verification.json`.\n\n"
    text+=f"확인 전 고정 커밋: `{freeze['commit']}`. 고정 runtime SHA-256: `{freeze['code_sha256']}`. 이 보고서 생성 당시 HEAD: `{commit}`. 최종 배포 커밋과 Drive readback은 별도 `docs/v08_delivery_receipt.json`에 기록한다.\n\n"
    text+=f"실행 환경: Python {environment['python']}, torch {environment['torch']}, NumPy {environment['numpy']}, {environment['platform']}; local PowerShell, CPU, 작업당 torch thread 1. 정확한 환경은 `results/v08_environment.json`에 보존했다.\n\n"
    text+='''## 9. 해석 한계 및 다음 판단

세 보존 모델과 짧은 결정론적 합성 환경의 기술적 비교다. 새로운 backbone 학습이나 장기 지평선 일반화, 통계적 우월성을 입증하지 않는다. 도달 가능성 상한이 높은 기존 정책에서는 전체 성공률 개선 폭이 작을 수 있다. oracle은 동일 예산의 에이전트가 얻을 수 없는 실제 전이 분기 접근권을 가지므로 배포 정책이 아니라 진단 상한이다.

관계의 예측적 유용성과 물리적 인과성을 구분한다. 사후확률은 라우팅된 전이에서 얻은 잔차를 사용하며 라우터의 오류와 후보군의 불완전성을 포함한다. 유한 12개 시나리오가 관계의 모든 결합을 정확히 열거하지 않고, 상태/관측 불확실성과 모델 파라미터 불확실성도 완전히 표현하지 않는다. 추가 관측의 가치를 미래 belief update까지 계획하는 최적 dual control은 구현하지 않았다. 기존 continuation 탐색의 미래 목표 기여만 제거 비교로 측정했다.

다음 연구에서는 확인 결과의 연속 손실과 마지막 한 단계 손실을 함께 근거로 목표 조건부 세계모델 정확도와 후보 관계의 적용 범위를 검토할 수 있다. 이번 확인 결과를 사용해 새 정책을 선택·튜닝한 뒤 같은 시드를 재확인하는 일은 하지 않았다.

## 10. 재현과 전달물

로컬 통합 ZIP과 Drive의 세 독립 ZIP을 합친 전달물은 전체 원본 의존 소스, v0.8 소스와 검사, 세 보존 graph checkpoint, 개발·확인 raw JSON/CSV, 모든 최종 checkpoint와 무결성 sidecar, 단계별 manifest와 로그, 이 보고서를 포함한다. Drive에서는 세 ZIP을 같은 빈 폴더에 모두 풀면 된다. 별도 바이너리 결합은 필요 없다. Git 메타데이터가 없는 ZIP 복원에서도 검증·보고서 명령은 작동하고, Git diff 검사는 생략한 사실을 표시하며 보존된 v0.7.1 runtime SHA-256 및 모든 체크포인트 검사는 수행한다. 소스 파일의 바이트 SHA-256을 잠그므로 정확 재현에는 ZIP을 빈 디렉터리에 풀어 그 바이트를 유지한다. Git checkout의 자동 줄바꿈 변환은 runtime digest를 바꿀 수 있다. 같은 결과 디렉터리에서는 명시적 `--resume`을 사용한다.

```powershell
python -m track_b_v08.validation
python -m tools.v08_parallel --stage development --out results/v08_development
python -m tools.v08_parallel --stage confirmation --out results/v08_confirmation
# 이미 전달된 완성 디렉터리라면 결과/체크포인트 무결성 검사:
python -m tools.v08_verify
python -m tools.v08_analyze --stage development
python -m tools.v08_analyze --stage confirmation
python -m tools.v08_report
# 단일 실행 재개:
python -m track_b_v08.experiment --stage test --out results/new_resume_check --seeds 0 --conditions U_CL --scenarios E5 --stop
python -m track_b_v08.experiment --stage test --out results/new_resume_check --seeds 0 --conditions U_CL --scenarios E5 --resume --verify-resume
```

공식 병렬 명령은 완성된 canonical 결과가 있으면 실험이나 메타데이터를 다시 쓰지 않고 재사용한다. 이 빠른 재개 경로도 396개 실행에 대해 메타데이터 SHA-256 불변을 확인했다. 진행 중 worker가 남아 있으면 해당 worker 결과를 재개·병합한다. 새로 다시 계산하려면 다른 `--out` 이름을 사용한다. 확인은 보존된 freeze의 runtime digest가 일치해야 시작한다. 테스트 seed의 추가 결과는 공식 확인 집계에 넣지 않는다.

각 공식 단계의 `transitions.csv.gz`에는 온라인 목표 행동과 continuation을 포함한 실제 전환 104,544행이 있으며, 모든 입력 이력·익명 행동 번호·실제 관측을 제공한다. warmup은 온라인 CSV에 중복 계상하지 않고 monitor/bank 증거 상태와 시드로 보존한다. CSV는 체크포인트 수치를 그대로 추출했고 float32 바이트 digest로 무손실 round trip을 검증했다. `transitions_schema.json`에 열 정의와 파일 SHA-256이 있다. 그림 생성만 별도 격리 설치한 matplotlib 3.11.2를 사용했으며, 실험용 NumPy/torch 환경은 바꾸지 않았다.

저장소: https://github.com/9terry-student/ProtoMind-Growth/tree/research/v08-closed-loop

'''
    text+=f"Drive 단계별 백업 폴더: {receipt['folder_url']}\n\n"
    text+='단계별 업로드 파일은 인증된 Drive raw fetch로 다시 다운로드해 SHA-256을 대조했다. 세부 Git 커밋·Drive 파일 링크·바이트 수·해시는 `docs/v08_backup_receipt.json` 및 최종 delivery receipt에서 확인할 수 있다.\n'
    timing='동일한 기록 이력·같은 최종 관계 상태에서 oracle·환경 실행·checkpoint I/O를 제외한 계획기 전용 CPU 벤치마크도 수행했다. 각 보존 모델과 horizon에 대해 1회 warmup 후 5회 반복했고, 실행 순서를 회전했다. 진단용 node/fixed 비교는 포함한다. 추가 환경 행동은 0회다.\n\n| 계획기 | 평균 초 / 목표 | 기존 open 대비 |\n|---|---:|---:|\n'
    for mode,item in bench['aggregate'].items():
        timing+=f"| {mode} | {item['mean_seconds']:.6f} | {item['ratio_to_legacy_open']:.2f}× |\n"
    timing+='\n시나리오와 horizon별 raw 반복 시간은 `results/v08_planner_benchmark.json`에 있다. 벽시간은 시스템 부하에 영향을 받으므로 예측 행 수와 함께 해석한다.\n\n'
    text=text.replace('## 7. 개발 결과와 부정적 결과 보존',timing+'## 7. 개발 결과와 부정적 결과 보존')
    interpretation='확인 실험의 기능별 해석은 다음과 같다. 수치는 다른 기능이 함께 달라지는 범위를 위 조건 정의에 따라 한정한다.\n\n'
    for cmp in confirm['comparisons']:
        m=cmp['metrics'];values=m['oracle_planning_loss']['per_seed']
        direction='세 모델 모두 손실 감소' if all(v<0 for v in values) else '세 모델 모두 손실 증가' if all(v>0 for v in values) else '세 모델에서 동일' if all(abs(v)<1e-12 for v in values) else '모델별 방향 또는 효과 크기가 다름'
        interpretation+=f"- {cmp['label']} ({cmp['a']}−{cmp['b']}): 성공률 {100*m['goal_success_rate']['pooled_delta']:+.3f}%p, oracle 손실 {m['oracle_planning_loss']['pooled_delta']:+.6f}. {direction}.\n"
    interpretation+='\n탐색·관계 검증의 유용성은 관련 제거 비교의 최종 목표 지표로 판단하며, 관계 판정이 빨라졌다는 사실만으로 목표 달성 기여를 주장하지 않는다. 3개 모델의 기술적 결과이므로 양의 차이도 일반적인 우월성의 증거로 확대하지 않는다.\n\n'
    text=text.replace('### 시나리오별 성공과 손실',interpretation+'### 시나리오별 성공과 손실')
    prefix_share=100*a['I_CL']['earlier_actions_oracle_loss']/a['I_CL']['oracle_planning_loss']
    bottleneck=f'\nI_CL의 남은 oracle 손실 중 {prefix_share:.1f}%는 마지막 행동 이전에 선택한 prefix에서 발생했다. 실제 관측 후 다시 계획해도 이미 선택한 prefix를 되돌릴 수 없으므로, 관측 피드백만으로 잔여 손실이 사라지지는 않는다. 이는 검색 후보를 누락한 solver 오류와 구분되는, 이른 시점의 예측·순위 매김 문제를 조사할 근거다.\n'
    text=text.replace('## 9. 해석 한계 및 다음 판단','## 9. 해석 한계 및 다음 판단\n'+bottleneck)


    text=text.replace('## 5. 독립 확인 결과 — 모든 조건','## 5. 독립 확인 결과 — 모든 조건\n\n![독립 확인 주요 지표](v08_confirmation_metrics.png)')
    file=ROOT/'docs/TRACK_B_V0_8_REPORT_KO.md';file.write_text(text,encoding='utf-8');print(file)

if __name__=='__main__':main()
