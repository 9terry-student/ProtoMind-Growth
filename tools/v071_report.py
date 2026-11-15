"""Korean mechanism/primary-metric report from completed frozen CPU runs."""
import json
from pathlib import Path
from xml.etree import ElementTree
import numpy as np

from track_b_v071.experiment import ROOT,SCENARIOS,CONDITIONS


def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def fmt(values,digits=3):return f'{np.mean(values):.{digits}f} ± {np.std(values,ddof=1):.{digits}f}'


def main():
    data=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((ROOT/'results/v071_confirmation/runs').glob('*.json'))]
    assert len(data)==144
    def group(sc,c):return sorted([r for r in data if r['scenario']==sc and r['condition']==c],key=lambda r:r['seed_index'])
    def metric(sc,c,key):return float(np.mean([r['metrics'][key] for r in group(sc,c)]))
    freeze=read('docs/v071_confirmation_freeze.json')
    validation=read('results/v071_verification.json')
    audit=read('results/v071_audit/legacy_instrumentation.json')['mechanism_audit']
    summary=read('results/v071_confirmation/summary.json')
    def goals(condition):
        runs=[r for r in data if r['condition']==condition]
        successes=sum(r['metrics']['goal_success_count'] for r in runs)
        total=sum(r['metrics']['total_planning_episodes'] for r in runs)
        later=[p for r in runs for p in r['independent_evaluation']['followup_windows']
               if len(r['schedule'])==1 or p['phase']>0]
        return successes,total,sum(p['successes'] for p in later),sum(p['episodes'] for p in later)
    d,e,i=goals('D'),goals('E'),goals('I')
    root=ElementTree.parse(ROOT/'results/v071_validation.xml').getroot()
    suites=root.findall('testsuite') if root.tag=='testsuites' else [root]
    total_tests=sum(int(s.attrib['tests']) for s in suites);skipped=sum(int(s.attrib.get('skipped',0)) for s in suites)
    lines=['# ProtoMind-Growth v0.7.1 — Active Probing Mechanism Audit & Information-Gain Correction','',
        '실험 완료일: 2026-11-11. 중단 후 최종 검증·보존일: 2026-11-16 (Asia/Seoul). 기준 커밋: `68028d62973eef988c58738e569945ed2b90eeeb`. 고정 실행 코드: `a29bb40134556fe1b6fdfee9803d27fcd995b21a`. CPU 실험.','',
        '## 핵심 결과','',
        f'새 독립 확인 시드에서 **144회**(6시나리오 × 3개 기존 고정 모델 × 8조건)를 완료했다. '
        f'동일한 후속 목표 창에서 D는 {d[2]}/{d[3]}({d[2]/d[3]:.2%}), 기존 E는 {e[2]}/{e[3]}({e[2]/e[3]:.2%}), '
        f'개선 I는 {i[2]}/{i[3]}({i[2]/i[3]:.2%}) 성공했다. I−D는 {(i[2]/i[3]-d[2]/d[3])*100:+.3f}%p이다. '
        '목표 개수는 독립 모델 반복 수가 아니며 통계적 반복 단위는 세 고정 모델이다.','',
        f'전체 계획 목표 성공은 D {d[0]}/{d[1]}({d[0]/d[1]:.2%}), E {e[0]}/{e[1]}({e[0]/e[1]:.2%}), '
        f'I {i[0]}/{i[1]}({i[0]/i[1]:.2%})였다. 전체 성공률보다 아래의 관계 판정 시간과 고정된 후속 창 성과를 우선한다.','',
        '**결론: 예측 관계 판정 지연은 두 전환 시나리오에서 줄었지만, 우선 지표인 후속 목표 성공률 개선은 확인되지 않았다.** '
        '점수·조기 검증·탐색 행 사용은 판정 지연에 기여하는 기술통계가 있으나, 이를 후속 목표의 전반적 개선으로 확대 해석하지 않는다. '
        '적응형 예산은 고정 예산과 대부분 같은 궤적을 만들어 독립 이득을 입증하지 못했다.','',
        '## 중단 후 재개 감사 (2026-11-16)','',
        '사용량 한도로 중단된 시점의 코드·결과를 먼저 별도 ZIP과 Git bundle로 백업했다. 이후 원시 결과와 복구 체크포인트를 '
        '원격 보존 커밋 `333a2c48ce06c3825420d91890daac27af3e9e6b`에 푸시하고, '
        '`preservation/v071-a29bb40` 참조도 원격에 보존했다. 확인 실험은 이미 144/144회 완료돼 미완료 0회였으므로 '
        '**이번 재개에서 실험 재실행은 0회**다. 저장된 중단·재개 18회와 무중단 결과를 다시 대조했다. '
        '기존 테스트 89통과/7제외 기록을 보존했으며, 완료한 자동 테스트를 다시 실행했다고 주장하지 않는다. '
        '확인 144·CLI 18·개발 72·개발 재실행 6·사전 동작 확인 2의 총 242개 체크포인트를 sidecar SHA-256 및 경험 해시로 재검증했다. '
        '코드 fingerprint와 확인 시드는 고정값 그대로다. 백업 및 재개 목록은 `docs/v071_resume_preservation_20261116.json`, '
        '`results/v071_resume_inventory_20261116.json`에 있다. 사전 동작 확인(v071_smoke)은 초기 warmup 지표 보정 전 자료로, 비교·정책 선택·확인 통계에서 제외하고 보존했다.','',
        '## 먼저 수행한 다섯 메커니즘 재현','',
        '| 문제 | 보존된 v0.7 재현 | v0.7.1 처리 |','|---|---|---|',
        f'| 효과 크기와 가설 구별 혼동 | 실제 감사에서 동일 관계 가설인데 양의 점수인 {audit["identical_hypothesis_positive_score_events"]}건; 동일한 큰 효과 합성 테스트도 재현 | null/원본/가용 개정 가설의 예측 분포 사이 기대 상호정보량 사용; 모든 가설이 같으면 0 |',
        f'| 결과 전 observed 표시 | 실제 결과 전 플래그 {audit["premature_observed_flags"]}건; 바로 다음 이벤트가 환경 step 시작 | 개선 탐색은 실제 결과가 없으면 갱신 거부. 결과 수신 뒤 posterior·오차·증거 ID 기록 |',
        f'| 안정 ACTIVE에도 계속 소비 | 같은 감사에서 양의 검증 이득·충분한 지지를 가진 ACTIVE에 {audit["stable_active_budget_events"]}건; 합성 안정 관계에 3회 연속 상한 전부 사용 | 충분한 지지·높은 posterior 집중도의 안정 관계를 탐색 후보에서 제외. 별도 예산 적응 대조 포함 |',
        '| 고정 검증 지연 | 8개 계획 에피소드에서 검증은 4·8에만 발생; 최초 3회에는 탐색이 있어도 검증 없음 | 두 개의 서로 다른 새 에피소드에서 surprise/재검증 지지가 있을 때 에피소드 말 조기 검증, 승인 임계치는 유지 |',
        '| horizon 이후 탐색의 연결 불명 | 같은 에피소드 첫 목표 결과는 D/E에서 동일; continuation이 자기 목표를 바꿀 수 없음 | 증거 ID→관계 검증→다음 계획의 반사실 비교 로그 및 탐색 행 제거 대조 |','',
        '재현 테스트와 계측을 수정 탐색기보다 먼저 작성했다. 구 확인 시드 753101은 이 보존 코드 감사와 오류 재현에만 사용했다. '
        '구버전 플래그는 실제 인과 전이 관측이 아니라, 예측된 세포 경로가 타깃 쌍과 일치한다는 뜻이었다. '
        '개정 로그도 세포 경로를 물리적 정답으로 부르지 않고 `predicted_route_match`와 실제 결과 수신을 분리한다.','',
        '## 수정 범위와 실험 통제','',
        '새 대형 기능 대신 `track_b_v071`에 정보 탐색기·계측·평가를 추가했다. 기존 v0.5/v0.6/v0.7의 코드·체크포인트·결과는 변경하지 않았다. '
        '공식 Git 원격을 fetch해 기준 커밋이 일치함을 먼저 확인했으며, 새 브랜치 `research/v071-active-probing-mechanism-audit`에서 작업했다.','',
        '각 관계의 가설은 관계 없음, 원본, 가용 개정이다. 온라인 잔차로 공통 Gaussian 잡음 크기를 추정하며, 에피소드 내 반복 관측의 과신을 줄이기 위해 likelihood를 1/12로 완화하고 에피소드마다 posterior를 할인한다. '
        '기대 정보 획득량은 6차원 대칭 Gaussian cubature로 근사한 I(H;Y), 단위 nats이다. 정확한 환경 정보량이나 보정된 posterior라는 주장은 하지 않는다. '
        '후보는 정보량에서 2개 탐색 슬롯 비용(슬롯당 0.01 nats)과 모델 탐색 행 비용(행당 0.0001 nats)을 뺀 양의 순효용으로 선택한다. '
        '이 수치는 명시적 휴리스틱 비용 환산이며 화폐 비용이 아니다. 동일 revision 번호에 계수가 달라지는 후보는 계수·지지 영역 fingerprint로 구분한다.','',
        '| 조건 | 정보 점수 | 예산 | 검증 | 탐색 행의 모니터 사용 |','|---|---|---|---|---|',
        '| D | 보존된 기본 continuation | 기존 | 4에피소드 | 전체 |',
        '| E | 보존된 효과 제곱 크기 | 최대 4 | 4에피소드 | 전체 |',
        '| R | 보존된 균일 두 행동 탐색 | 최대 4 | 4에피소드 | 전체 |',
        '| I | 기대 정보−비용 | 0/2/4 적응 | 4주기 + 조기 | 전체 |',
        '| I_no_info | 정보 점수 제거, feasible 상수 점수 | 적응 | 조기 포함 | 전체 |',
        '| I_no_early | 정보−비용 | 적응 | 고정 4주기 | 전체 |',
        '| I_fixed_budget | 정보−비용 | 상한 4 고정 | 조기 포함 | 전체 |',
        '| I_no_feedback | 정보−비용 | 적응 | 조기 포함 | probe 행만 제외 |','',
        'I_no_info는 정보량을 계측·계산하지만 선택 점수에 사용하지 않아 계산량 차이와 선택 기준을 구분한다. '
        'I_no_feedback는 모니터의 학습·검증 표본에서 probe 행을 제외한다. 원래 전체 이력에서 계산한 라우팅을 보존하며, '
        '탐색 posterior와 조기 검증 요청에는 실제 결과가 남는다. 따라서 모든 정보 경로를 완전히 차단한 대조는 아니다.','',
        '정적: warmup 16 + 계획 36에피소드 = 624 실제 행동. 전환: warmup 16 + 계획 60 = 912 실제 행동. '
        '모든 조건에서 에피소드당 12행동, horizon 2/3/4 순환, 동일 초기 상태·목표다. 추가 환경 행동 없이 기존 continuation 최대 4행동을 교체한다. '
        '추가 계산과 검증 횟수는 별도 기록한다. 평가용 복제 simulator의 reachability 계산은 정책 입력이 아니다.','',
        '## 우선 지표 정의와 누출 방지','',
        '관계 판정은 독립된 64에피소드 공통 평가에서 원본 관계가 유익/유해하다는 근거가 충분할 때, '
        '실제 관측 증거에 근거한 올바른 USE/MASK 결정이 두 전체 에피소드 유지되는 최초 시점이다. '
        '유익한 관계를 모두 마스킹하는 정책은 정답으로 인정하지 않는다. 유해 원본은 마스킹하거나 독립 평가상 유익한 개정으로 교체해야 한다. '
        '초기 환경은 공통 warmup의 192행동을 포함하고, 이미 warmup에 내려진 정답 결정도 계상한다. 전환은 실제 변경 시점부터 센다. '
        '미결정은 phase 예산에서 우측 검열한다. 따라서 평균 지연과 판정 완료율·검열 수를 함께 해석해야 한다. '
        '이 gold는 예측 유용성 판정이며 물리적 인과관계 존재의 정답과 동일하지 않다.','',
        '후속 목표는 모든 정책에 같은 phase offset 1–8을 적용한다. 전환 시나리오는 변경 이후 phase만, 정적 시나리오는 해당 단일 phase를 사용한다. '
        '관계 결정 시점에 따라 창을 옮기지 않아 늦은 판정 정책에 유리한 선택을 피한다. 가설 구별 정확도는 phase 종료 posterior의 최상위 가설이 '
        '공통 데이터 최소 MSE 가설과 같은지 평가하며, 표본 부족·차이 0.0005 이하 동률은 제외하고 분모를 제시한다. '
        '정책마다 개정 후보가 다를 수 있으므로 정확도만으로 전체 성능 우위를 주장하지 않는다.','',
        '새 개발 offset 2250000, 새 확인 offset 6250000에 모델의 기존 환경 시드와 시나리오 index×1000을 더했다. '
        '공통 평가 offset은 +190000이다. 구 v0.7 확인 시드는 새 정책 선택·확인에 사용하지 않았고, warmup/reset/RNG/평가 파생 시드도 분리 검증했다. '
        '세 기존 고정 모델을 재사용한 것이며 새 모델 학습 3회를 뜻하지 않는다.','',
        f'개발 72회 후 수정안과 평가 정의를 고정했다. 고정 커밋 `{freeze["commit"]}`, '
        f'확인 runtime fingerprint `{freeze["runtime_sha256"]}`. 개발 효과가 혼재한 초기안을 튜닝 없이 유지했으며, 확인 결과를 보고 정책·임계치를 바꾸지 않았다.','',
        '## D/E/R/I 우선 지표 (3모델 평균 ± SD)','',
        '| 시나리오 | 조건 | 올바른 관계 판정 경험 | 판정 완료율 | 후속 목표 성공률 | 후속 목표 오차 | 공통 최종 MSE | 가설 정확도 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for sc in SCENARIOS:
        for c in ('D','E','R','I'):
            selected=group(sc,c)
            vals=lambda k:[r['metrics'][k] for r in selected]
            acc=vals('hypothesis_accuracy')
            lines.append(f"| {sc} | {c} | {fmt(vals('relation_decision_steps'),2)} | {fmt(vals('relation_decision_resolved_rate'))} | {fmt(vals('followup_goal_success_rate'))} | {fmt(vals('followup_goal_error'),4)} | {fmt(vals('common_final_mse'),6)} | {fmt(acc) if all(v is not None for v in acc) else '분모 부족'} |")
    lines += ['','정적 초기 판정이 동일한 192행동인 경우는 공통 warmup에서 이미 내려진 결정이다. 조기 검증이 이를 새 성과로 만들지 않는다. '
        '전체 행동 MSE는 정책에 따른 수집 분포의 영향을 받으므로 공통 MSE와 구분한다.','',
        '## 구성 요소별 대응 제거 비교','',
        'Δ는 I−대조조건이다. 판정 지연·오차·비용은 음수, 완료율·성공률은 양수가 개선이다. 3개 모델의 기술통계이며 유의성 주장을 하지 않는다.','',
        '| 시나리오 | 대조조건 | 판정 스텝 Δ | 완료율 Δ | 후속 성공 Δ(%p) | 공통 MSE Δ | probe 행동 Δ | 조기 검증 Δ |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for sc in SCENARIOS:
        for c in ('D','E','R','I_no_info','I_no_early','I_fixed_budget','I_no_feedback'):
            delta=lambda k:metric(sc,'I',k)-metric(sc,c,k)
            lines.append(f"| {sc} | {c} | {delta('relation_decision_steps'):+.2f} | {delta('relation_decision_resolved_rate'):+.3f} | {delta('followup_goal_success_rate')*100:+.3f} | {delta('common_final_mse'):+.6f} | {delta('probe_actions'):+.1f} | {delta('early_validation_calls'):+.1f} |")
    lines += ['','## 구성 요소 효과 요약','',
        '| 대조 | 판정 지연 개선/악화 시나리오 | 후속 성공 개선/악화 시나리오 | I와 동일 수치 궤적(18회 중) |',
        '|---|---:|---:|---:|']
    for c in ('D','E','R','I_no_info','I_no_early','I_fixed_budget','I_no_feedback'):
        ds=[metric(sc,'I','relation_decision_steps')-metric(sc,c,'relation_decision_steps') for sc in SCENARIOS]
        gs=[metric(sc,'I','followup_goal_success_rate')-metric(sc,c,'followup_goal_success_rate') for sc in SCENARIOS]
        equal=sum(a['integrity']['trajectory_sha256']==b['integrity']['trajectory_sha256'] for sc in SCENARIOS for a,b in zip(group(sc,'I'),group(sc,c)))
        lines.append(f"| {c} | {sum(x < -1e-10 for x in ds)}/{sum(x > 1e-10 for x in ds)} | {sum(x > 1e-10 for x in gs)}/{sum(x < -1e-10 for x in gs)} | {equal} |")
    lines += ['','제거 대조의 차이가 없으면 해당 구성 요소의 이득을 확인하지 못한 것이다. 특히 적응 예산이 대부분 상한 4로 포화돼 '
        '고정 예산과 행동이 같다면, 이는 충분한 예산 대비가 만들어지지 않았다는 뜻이며 적응 예산의 일반적 무효를 증명하지 않는다. '
        '조기 검증이 지연만 줄이고 후속 목표를 높이지 못한 경우도 분리해 기록한다.','',
        '### 구성 요소별 결론','',
        '- **탐색 정보 점수:** 정보 점수 제거 대비 I의 판정 지연은 Changed 전환에서 4.91, Null 전환에서 8.69행동 낮았다. '
        '그러나 후속 목표 성공은 동일했다. 가설 분류 정확도와 공통 MSE도 조건·시나리오에 따라 엇갈려 정보 점수의 일관된 성능 우위를 입증하지 못했다.',
        '- **조기 검증:** 조기 검증 제거 대비 판정 지연은 각각 13.04, 7.87행동 낮았다. I에서 추가 조기 검증 61회가 발생했지만 후속 목표 성공은 동일했다. '
        '관계 판정 지연 단축과 목표 성능 향상을 구분한다.',
        '- **적응형 예산:** 고정 예산과 17/18회에서 동일한 수치 궤적, 동일한 두 전환의 평균 판정 지연 및 후속 성공을 보였다. '
        'probe 슬롯은 총 3168→3164로 4개만 줄었다. 독립적인 성능 이득은 미확인이고, 예산 대비 자체가 약했다. 전체 실제 환경 행동 수는 모든 조건에서 같았다.',
        '- **탐색 증거의 모니터 사용:** probe 행 제거 대비 판정 지연은 각각 17.29, 8.89행동 낮았다. 후속 성공은 100/192→101/192로 1회 높았으나 '
        '기본 D의 101/192보다 높지는 않았다. 이 제거 조건도 posterior·검증 요청에는 결과가 남아 있으므로 모든 피드백 경로를 완전히 차단한 인과 실험은 아니다.','',
        '## 실제 증거·검증·후속 계획과 비용','',
        '| 시나리오 | 조건 | probe 행동 | 안정 관계 제외 건수 | 예산 0/2/4 에피소드 | 추가 모델 예측 행 | 검증/조기 횟수 | 확인 창의 probe 행 사용 | 다음 계획 변경 횟수 |',
        '|---|---|---:|---:|---|---:|---|---:|---:|']
    for sc in SCENARIOS:
        for c in CONDITIONS:
            selected=group(sc,c);budgets=[b for r in selected for b in r['mechanism']['budget_logs']]
            caps=[sum(b['cap']==n for b in budgets) for n in (0,2,4)]
            stable=sum(len(b['stable_relations']) for b in budgets)
            lines.append(f"| {sc} | {c} | {metric(sc,c,'probe_actions'):.1f} | {stable} | {'/'.join(map(str,caps))} | {metric(sc,c,'probe_compute_rows'):.0f} | {metric(sc,c,'validation_calls'):.1f}/{metric(sc,c,'early_validation_calls'):.1f} | {metric(sc,c,'probe_rows_used_in_confirmation'):.1f} | {metric(sc,c,'next_plans_changed_by_validation'):.1f} |")
    lines += ['','probe 행 사용은 반복 검증 창에서 재사용된 행을 중복 계상한 연결 계측이며 고유 경험 수가 아니다. '
        '다음 계획 변경은 같은 다음 초기 상태에서 직전 검증 전 그래프와 검증 후 그래프의 선택을 비교한 것이다. '
        '계획 변경 자체가 목표 개선이나 probe만의 인과 효과를 뜻하지 않는다. I_no_feedback 대조도 함께 본다. '
        '벽시계 비용은 평가용 oracle·독립 평가 및 동시 실행의 영향을 받으므로 엄밀한 단독 agent 시간 벤치마크로 해석하지 않는다. '
        '추가 예측 행은 탐색 rollout 행이며 Gaussian cubature의 모든 연산을 FLOP로 합산한 값은 아니다.','',
        '## 판정 분모와 핵심 관계 사후 진단','',
        '| 시나리오 | 조건 | 판정 사례 평균/검열 평균 | 가설 분류 사례 평균 | 선행 진단 핵심 간선 1의 전환 후 판정 스텝 |',
        '|---|---|---|---:|---:|']
    for sc in SCENARIOS:
        for c in ('D','E','I','I_no_info','I_no_early','I_fixed_budget','I_no_feedback'):
            selected=group(sc,c)
            key=[x['experience_steps'] for r in selected for x in r['independent_evaluation']['relation_decisions'] if x['relation']==1 and (len(r['schedule'])==1 or x['phase']>0)]
            lines.append(f"| {sc} | {c} | {metric(sc,c,'relation_decision_cases'):.1f}/{metric(sc,c,'relation_decision_censored'):.1f} | {metric(sc,c,'hypothesis_cases'):.1f} | {np.mean(key):.1f} |")
    lines += ['','간선 1 표는 선행 v0.5 진단에서 알려진 관계의 사후 부분집합 분석이다. 정책에 간선 1을 하드코딩하거나 이 부분집합으로 정책을 선택하지 않았다.','',
        '## 검증·체크포인트·보존','',
        f'- 전체 자동 테스트: **{total_tests-skipped} passed, {skipped} skipped**. CUDA 전용 7개 제외.',
        '- 보존 D/E/R은 새 시험 시드에서 구버전과 수치 궤적이 동일했다.',
        '- 구 버전의 다섯 문제 재현, 동일 가설 정보량 0, 안정 관계 예산, 결과 수신 순서, 조기 검증 제거, probe 행 제거의 라우팅 보존, 올바른 판정 지표와 warmup 비용을 테스트했다.',
        f'- 새 개발 재실행 {len(validation["development_replays"])}/6에서 궤적·증거·관계·평가·시간 외 지표가 정확히 일치했다.',
        f'- 새 확인 I의 CLI 중단·재개 {len(validation["cli_resume_checks"])}/18에서 무중단 실행과 정확히 일치했다.',
        '- 체크포인트는 posterior·잡음·가설 계수 fingerprint·RNG·probe 큐·예산·조기 검증 상태·증거 제외 ID·직전 검증 전 그래프까지 보존한다. 지원하는 중단 경계는 에피소드 사이이며 CPU의 같은 실행 환경에서 검증했다.',
        '- v0.5/v0.6/v0.7 패키지·기존 결과 Git diff 0, 공식 모델/복원 증거 SHA-256 불변, 신규 개발·확인 시드 분리, 모델 불변성을 확인했다.','',
        '## 한계와 판단','',
        '이번 수정은 메커니즘 오류와 계측 의미를 바로잡는 감사다. 근사 정보량·Gaussian 잡음·posterior 할인·비용 환산은 휴리스틱이며 '
        '정보 점수가 높다는 이유만으로 유익한 관계 판정이 빨라지거나 후속 목표가 개선된다고 가정하지 않는다. '
        '조기 검증도 기존 승인 임계치를 유지할 뿐, 반복 관측·적응적 표집·반복 확인에 대한 순차 검정의 오류율을 보장하지 않는다. '
        '세 모델과 작은 합성 환경군에 한정된 기술통계이며, 개선되지 않은 조건과 원시 자료를 모두 보존했다. '
        '고정 예산과 궤적이 같아지는 경우처럼 제거 개입의 노출 차이가 약하면 해당 요소의 효과 판단을 유보한다. '
        '확인 시드를 본 뒤 추가 튜닝한 결과를 이 확인 집계에 섞지 않는다.','',
        '원시 시드별 비교는 `results/v071_confirmation/per_seed.csv`, 관계 판정·독립 가설 평가·증거/계획 계측은 각 `runs/*.json`, '
        '재현 검증은 `results/v071_verification.json`, 시드 목록은 `results/v071_seed_registry.json`에 있다. '
        '소스·결과·체크포인트 ZIP과 SHA-256 manifest, Git/Drive 전달 영수증을 별도 제공한다.','']
    # Add direct primary findings near the top without hiding adverse components.
    findings=[]
    for sc in ('Switch-Changed','Switch-Null'):
        findings.append(f"{sc}: D→I 관계 판정 {metric(sc,'D','relation_decision_steps'):.2f}→{metric(sc,'I','relation_decision_steps'):.2f}행동, 후속 성공률 {metric(sc,'D','followup_goal_success_rate'):.2%}→{metric(sc,'I','followup_goal_success_rate'):.2%}.")
    lines[8:8]=['',' '.join(findings),'']
    (ROOT/'docs/TRACK_B_V0_7_1_VERIFIED_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Report: followup D {d[2]}/{d[3]}, I {i[2]}/{i[3]}; total goals D {d[0]}/{d[1]}, I {i[0]}/{i[1]}')


if __name__=='__main__':main()
