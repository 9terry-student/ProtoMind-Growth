"""Generate the Korean report from completed artifacts; no agent changes."""
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import numpy as np

from track_b_v07.experiment import ROOT, SCENARIOS, CONDITIONS


def j(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def mean(runs,key):
    return float(np.mean([r["metrics"][key] for r in runs]))


def ms(vals, digits=4):
    return f"{np.mean(vals):.{digits}f} ± {np.std(vals,ddof=1):.{digits}f}"


def report():
    folder=ROOT/"results/v07_confirmation"
    runs=[json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder/"runs").glob("*.json"))]
    summary=j("results/v07_confirmation/summary.json")
    common=j("results/v07_confirmation/common_evaluation.json")
    dev=j("results/v07_development/summary.json")
    verification=j("results/v07_verification.json")
    freeze=j("docs/v07_confirmation_freeze.json")
    lock=j("results/v07_confirmation/execution_lock.json")
    def selected(sc,cond):
        return sorted([r for r in runs if r["scenario"]==sc and r["condition"]==cond],key=lambda r:r["seed_index"])
    d=[r for r in runs if r["condition"]=="D"]
    e=[r for r in runs if r["condition"]=="E"]
    success_d=sum(r["metrics"]["goal_success_count"] for r in d)
    success_e=sum(r["metrics"]["goal_success_count"] for r in e)
    attempts=sum(r["metrics"]["total_planning_episodes"] for r in d)
    total_probes=sum(r["metrics"]["probe_actions"] for r in e)
    changed=sum(r["metrics"]["probe_action_changes"] for r in e)
    counts=[]
    for path in ("results/v07_validation.xml","results/v07_diagnostic_regression.xml"):
        xml=ElementTree.parse(ROOT/path).getroot()
        suites=xml.findall('testsuite') if xml.tag=='testsuites' else [xml]
        counts.extend(suites)
    tests=sum(int(x.attrib.get("tests",0)) for x in counts)
    skipped=sum(int(x.attrib.get("skipped",0)) for x in counts)
    fail=sum(int(x.attrib.get("failures",0))+int(x.attrib.get("errors",0)) for x in counts)
    assert fail==0
    lines=["# ProtoMind Track B v0.7 관계 능동 탐색 검증 보고서", "",
        "작성일: 2026-11-11 (Asia/Seoul). 별도 로컬 재구현이며 Antigravity 미커밋 코드의 복구본이 아니다.", "",
        "## 결론", "",
        f"새 확인 시드에서 6개 시나리오 × 3개 기존 모델 × 9개 조건 = **{len(runs)}회**를 완료했다. "
        f"전체 목표 평가 {attempts}회/조건에서 D는 {success_d}회({success_d/attempts:.2%}), E는 {success_e}회({success_e/attempts:.2%}) 성공했다. "
        f"차이는 {(success_e-success_d)/attempts*100:+.3f}%p다. 이 집계는 시나리오별 에피소드 수로 가중한 기술통계이며 독립 반복 수가 792라는 의미가 아니다.", "",
        f"능동 탐색은 E에서 {total_probes}개 행동 슬롯을 사용했고 기본 탐색 행동과 {changed}회 달랐다. "
        "구현의 실제 개입과 성능 개선은 별개다. 아래 목표 오차·공통 데이터 예측 오차·적응 지연·제거 실험을 함께 해석해야 한다. "
        "일부 시나리오 개선만으로 v0.7의 전반적인 우위를 주장하지 않는다.", "",
        "이번 재구현의 **전반적 성능 개선 가설은 지지되지 않았다.** E5-Changed에서는 목표 오차가 개선됐지만, "
        "전체 행동 MSE는 6개 시나리오 모두 E가 더 높았다. 공통 최종 평가 MSE는 3개 개선·3개 악화로 혼재했다. "
        "전환 적응은 Switch-Changed에서 동일했고 Switch-Null에서 144→192스텝으로 48스텝 느려졌다. "
        "추가 실제 행동 없이 probing이 작동하고 상태를 바꿀 수 있다는 구현 검증과, 탐색의 성능상 이득은 구분해야 한다.", "",
        "## 복구·보존 상태", "",
        "Antigravity의 사용량 한도 중단을 사용자 취소로 처리하지 않았다. 접근 가능한 로컬 폴더, Git 원격, Drive 연구 폴더와 공식 원격 CLI 재개 경로를 조사했다. "
        "원격 프로젝트는 조회됐으나 기존 대화 목록은 비어 있고 기록의 대화 ID는 찾을 수 없었다. 원본 v0.7의 영구 소실은 확인하지 못했다. "
        "원본 원격 파일에 삭제·덮어쓰기·reset을 수행하지 않았다. 상세 근거는 `TRACK_B_V0_7_RECOVERY.md`에 있다.", "",
        "v0.6 기준 커밋 `dd717f7300c93b4c992c3935420a2c1ca6a95e97`과 보존 참조를 유지했다. "
        "기존 v0.5/v0.6 패키지·결과는 Git diff가 없으며 공식 checkpoint 세 개와 복원 ZIP의 SHA-256도 일치한다. "
        "재구현은 `track_b_v07/`와 새 결과 폴더에만 추가했다.", "",
        "## 설계·통제·시드", "",
        "A: node-only, B: v0.5 고정 그래프, C: v0.6 정적 관계 검증, D: v0.6 온라인 적응, E: D + 능동 관계 탐색이다. "
        "E_no_probe는 탐색 제거, E_random은 균일 무작위 두 행동 제어, E_no_uncertainty는 관계별 우선순위 가중 제거, "
        "E_no_online은 정적 모니터와 능동 탐색을 사용한다. E_no_uncertainty는 상태·표본 수에 따른 가중도 함께 균일화하므로 순수한 불확실성 한 항의 효과로만 해석할 수 없다.", "",
        "탐색기는 익명 세포 라우팅, 관계 원본·현재·후보 예측의 크기, 지지 영역, 검증 표본 수와 불확실성만 받는다. "
        "시뮬레이터 이름·물리식·oracle 출력·고정 행동 쌍은 입력하지 않는다. 두 행동의 모델 rollout에서 목표 관계를 통과할 후보를 선택한다. "
        "실제 실행 후 목표 라우팅 전이의 관측을 로그에 남기되, 이는 인과관계의 정답 확인이 아니다.", "",
        "세 모델은 기존 v0.5 공식 고정 모델 `(157,8101)`, `(283,9301)`, `(409,10901)`이며 새 학습 시드가 아니다. "
        "개발 환경 시드는 `225000 + env_seed + scenario_idx*1000`, 새 확인 환경 시드는 `745000 + env_seed + scenario_idx*1000`이다. "
        "v0.6 최종 확인 시드와 개발·확인 집합은 warmup/reset/audit 파생 시드까지 분리 검증했다. 기존 v0.6 최종 확인 시드에서는 실행하지 않았다.", "",
        f"개발 실험 {dev['runs']}회 후 코드·프로토콜을 고정했다. 고정 당시 Git 커밋: `{freeze['commit']}`. "
        f"확인 실행 fingerprint: `{lock['code_sha256']}`. 확인 결과를 본 뒤 agent나 임계치를 변경하지 않았다.", "",
        "정적 환경: warmup 16 + 계획 36 에피소드 = 624 실제 행동/조건/시드. 전환 환경: warmup 16 + 계획 60 = 912 행동이다. "
        "각 에피소드는 12행동이고 목표 horizon은 2/3/4로 순환한다. 능동 탐색 최대 4행동은 목표 horizon 이후의 기존 continuation을 대체하므로 추가 환경 행동은 없다. "
        "그만큼 두 행동 모델 탐색 계산은 추가된다. 즉, 이 설계는 즉시 목표를 포기하는 탐색 비용을 평가하지 않는다.", "",
        "## D/E 핵심 비교 (3개 모델 평균 ± 표준편차)", "",
        "| 시나리오 | 조건 | 목표 성공률 | 최종 목표 오차 | 목표 horizon MSE | 전체 행동 MSE | 공통 최종 MSE | 적응 경험 수 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for sc in SCENARIOS:
        for c in ("D","E"):
            rs=selected(sc,c)
            vals=lambda k:[r["metrics"][k] for r in rs]
            cv=common["by_scenario"][sc][c]["per_seed"]
            lines.append(f"| {sc} | {c} | {ms(vals('goal_success_rate'))} | {ms(vals('final_goal_error_mean'))} | {ms(vals('horizon_one_step_mse'),6)} | {ms(vals('one_step_mse'),6)} | {ms(cv,6)} | {ms(vals('adaptation_experience_steps_mean'),1)} |")
    lines += ["", "전체 행동 MSE는 정책이 선택한 경험 분포의 영향을 받는다. 공통 최종 MSE는 모든 조건에 같은 48개 독립 에피소드를 사용하고 "
        "최종 그래프를 마지막 환경에서 평가한 값이다. 이 데이터는 agent에 전달하지 않았다. 전환 중간 단계의 평균 성능을 대체하지 않는다.", "",
        "적응 경험 수는 v0.6와 동일하게 평가상 해로운 토큰이 활성 집합에서 처음 사라지는 시점이다. A처럼 관계를 쓰지 않으면 0이므로 학습 속도의 일반적 우위가 아니다. "
        "실패 시 phase 길이를 대입한 값은 우측 검열이며 아래 별도 건수를 제시한다.", "",
        "## 대응 차이와 제거 실험", "",
        "아래 Δ는 E−비교조건이며 성공률은 양수, 오차·비용·지연은 음수가 개선이다. 3개 기존 모델의 대응 비교이므로 결과는 기술통계다. "
        "시나리오·지표 다중 비교를 감안하면 작은 차이에 통계적 유의성을 부여하지 않는다.", "",
        "| 시나리오 | 비교 | 성공률 Δ(%p) | 목표 오차 Δ | horizon MSE Δ | 전체 MSE Δ | 공통 최종 MSE Δ | 적응 스텝 Δ |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for sc in SCENARIOS:
        for c in ("D","E_random","E_no_uncertainty","E_no_online","E_no_probe"):
            ee,cc=selected(sc,"E"),selected(sc,c)
            diff=lambda key:mean(ee,key)-mean(cc,key)
            common_delta=common["by_scenario"][sc]["E"]["mean"]-common["by_scenario"][sc][c]["mean"]
            lines.append(f"| {sc} | E−{c} | {diff('goal_success_rate')*100:+.3f} | {diff('final_goal_error_mean'):+.5f} | {diff('horizon_one_step_mse'):+.6f} | {diff('one_step_mse'):+.6f} | {common_delta:+.6f} | {diff('adaptation_experience_steps_mean'):+.1f} |")
    lines += ["", "## A/B/C/D/E 및 전체 제거 조건", "",
        "| 시나리오 | 조건 | 성공률 | 목표 오차 | 전체 MSE | 잘못된 관계 사용률 | 중지/재활성/개정 평균 |",
        "|---|---|---:|---:|---:|---:|---|"]
    for sc in SCENARIOS:
        for c in CONDITIONS:
            rs=selected(sc,c)
            lines.append(f"| {sc} | {c} | {mean(rs,'goal_success_rate'):.4f} | {mean(rs,'final_goal_error_mean'):.5f} | {mean(rs,'one_step_mse'):.6f} | {mean(rs,'invalid_relation_usage_rate'):.4f} | {mean(rs,'suspension_count'):.2f}/{mean(rs,'reactivation_count'):.2f}/{mean(rs,'revision_count'):.2f} |")
    lines += ["", "## 탐색 비용·전이 노출·실제 작용", "",
        "| 시나리오 | 조건 | continuation 행동 | probe 행동/변경 | 목표 라우팅 전이 관측 | 추가 탐색 예측 행 | 루프 wall초 평균 | 적응 실패 phase 수 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for sc in SCENARIOS:
        for c in ("D","E","E_random","E_no_uncertainty","E_no_online"):
            rs=selected(sc,c)
            censored=sum(not ev["adapted"] for r in rs for ev in r["metrics"]["adaptation_events"])
            lines.append(f"| {sc} | {c} | {mean(rs,'exploration_steps'):.0f} | {mean(rs,'probe_actions'):.1f}/{mean(rs,'probe_action_changes'):.1f} | {mean(rs,'targeted_transition_hits'):.1f} | {mean(rs,'probe_compute_rows'):.0f} | {np.mean([r['metrics']['compute_cost']['wall_seconds'] for r in rs]):.3f} | {censored} |")
    lines += ["", "wall 시간은 CPU 루프의 평가용 oracle reachability 계산도 포함하고, post-hoc 공통 평가·해로운 간선 감사·파일 저장 비용은 모두 포함하지 않는다. "
        "동시 실행과 Windows 프로세스 누적 peak RSS의 영향을 받으므로 엄밀한 단독 agent 성능 벤치마크로 해석하지 않는다. "
        "원시 compute_cost와 peak RSS는 각 run JSON에 보존했다. 예측 행 수는 탐색기 자체 추가 rollout 행이며 전체 비용을 모두 합한 값은 아니다.", "",
        "목표 전이 관측은 정책이 지명한 세포 쌍과 실제 숫자 라우팅 쌍의 일치다. 무작위 제어의 타깃 지명 여부에 영향을 받으므로 이 수치만으로 능동 정책의 우위를 판단하지 않는다. "
        "정책 지명과 무관한 모든 관계의 실제 경험 노출 행·에피소드 수는 `common_evaluation.json/details/relation_exposures`에 별도로 기록했다.", "",
        "## 재현·누출·중단/재개 검증", "",
        f"- 자동화 테스트: **{tests-skipped} passed, {skipped} skipped**, failures/errors={fail}. CUDA 전용 항목만 제외했다.",
        "- A/B/C/D는 새 시험 시드에서 기존 v0.6 루프와 행동·경험·관계 상태가 일치했다.",
        f"- 개발 시드 재실행: {len(verification['development_replays'])}/6에서 별도 프로세스의 궤적 SHA-256, 에피소드 로그, 탐색 로그, 관계 상태 및 시간 외 지표가 정확히 일치했다.",
        f"- CLI 중단/재개: E의 6개 시나리오 × 3개 모델 = {len(verification['cli_resume_checks'])}/18에서 `--stop` 후 별도 프로세스의 `--resume` 결과가 무중단 확인 실험과 정확히 일치했다.",
        "- 체크포인트는 원본 모델·checkpoint 해시, 전체 모니터, 탐색 RNG와 큐·통계, 기본 정책 RNG, 환경 reset용 시드, 경험과 진행률, schedule 및 예산을 저장한다. 다른 프로토콜·시드·예산 복원과 손상된 SHA-256은 거부한다.",
        "- 지원하는 저장 경계는 에피소드 사이이다. 임의 행동 중간의 프로세스 강제 종료/전원 장애까지 복구한 것은 아니다. 원자적 checkpoint 파일 쓰기와 해시 검증은 있으나 integrity sidecar와의 2파일 트랜잭션은 아니다.",
        "- 목표 horizon 이후에만 probing이 실행됐고, 모든 조건의 실제 환경 행동 예산이 같았다.",
        "- 탐색 제거 조건은 18/18에서 D와 동일한 수치 궤적을 재현했다.",
        "- 새로운 관계 승인에는 기존 모니터의 에피소드 단위 선택/확인 분리를 유지했다. 같은 확인 창을 여러 주기에 반복 사용하는 v0.6 설계는 유지하므로 엄밀한 순차 검정의 독립성/다중 검정 보장은 아니다.", "",
        "## 시드별 핵심 원시 지표", "",
        "| 시나리오 | 모델 idx | 조건 | 평가 시드 | 성공/전체 | 목표 오차 | 전체 MSE | 공통 최종 MSE | 적응 스텝 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for sc in SCENARIOS:
        for idx in range(3):
            for c in ("D","E"):
                r=selected(sc,c)[idx];m=r["metrics"]
                v=common["by_scenario"][sc][c]["per_seed"][idx]
                lines.append(f"| {sc} | {idx} | {c} | {r['eval_seed']} | {m['goal_success_count']}/{m['total_planning_episodes']} | {m['final_goal_error_mean']:.6f} | {m['one_step_mse']:.6f} | {v:.6f} | {m['adaptation_experience_steps_mean']:.1f} |")
    lines += ["", "전체 162회 시드별 수치는 `results/v07_confirmation/per_seed.csv`, 전체 상태 전이·계획·탐색 로그는 `runs/*.json`, "
        "공통 평가와 노출 통계는 `common_evaluation.json`, 재개 검증은 `results/v07_verification.json`에 있다.", "",
        "## 제한 및 후속 판단", "",
        "이 연구는 하나의 작은 합성 관계 환경군과 기존 3개 고정 모델에서 시행했다. 정적 환경의 도달 불가능 목표가 전체 성공률을 제한하므로 reachable_goal_success_rate도 원시 결과에 함께 제공한다. "
        "기존 단일 관계 그래프를 더 잘 점검하는 실험이며 새로운 관계 종류 발견·일반 지능·현실 환경 안전성까지 증명하지 않는다. "
        "탐색 점수의 보정량 크기는 정보 이득의 대리값이다. 엔트로피 감소나 실제 확인 검정의 예상 개선을 직접 최적화한 것은 아니다. "
        "모니터의 4에피소드 검증 주기와 독립 확인 최소 에피소드 수는 D/E에서 같으므로, 한 에피소드 내 표본을 늘려도 검증 주기 자체를 앞당기지는 못한다. "
        "이 설계에서 성공률·적응 속도가 그대로라면 탐색 전이 수 증가만으로 연구 가설이 지지됐다고 볼 수 없다. "
        "단계별 성능이 혼재하면 성공으로 포장하지 않고, 향후 개발 시드에서 탐색 정보가 실제 관계 확인을 얼마나 빨리 바꾸는지 우선 검토해야 한다. "
        "확인 시드를 이용한 추가 튜닝은 이 버전의 확인 결과에 섞지 않는다.", "",
        "## 산출물과 실행 환경", "",
        f"Python {lock['python']}, PyTorch {lock['torch']}, NumPy {lock['numpy']}, CPU. "
        "출처 ZIP·checkpoint 해시는 `evidence/manifest.json`, 프로토콜은 `track_b_v07/protocol.json`, 실행법은 해당 README에 있다. "
        "소스·결과 ZIP 및 파일별 SHA-256 manifest를 별도 배포하며 Git과 Drive 수신 검증은 배포 영수증에 기록한다.", ""]
    (ROOT/"docs/TRACK_B_V0_7_VERIFIED_REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Report written; E-D success delta {(success_e-success_d)/attempts*100:+.3f} percentage points")


if __name__ == "__main__":
    report()
