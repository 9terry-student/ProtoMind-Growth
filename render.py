"""Render research summaries from allowlisted evidence."""
INDEX = "PROJECT_STATUS_INDEX.json"
LATEST = "PROJECT_STATUS_LATEST.md"
HISTORY = "PROJECT_STATUS_HISTORY.jsonl"
LEDGER = "CROSS_TRACK_EVIDENCE_LEDGER.jsonl"
SYNTHESIS = "CROSS_TRACK_RESEARCH_SYNTHESIS.md"
OPEN = "CROSS_TRACK_OPEN_PROBLEMS.md"
PROPOSALS = "INTEGRATION_EXPERIMENT_PROPOSALS.md"


def refs(items, limit=None):
    return " · ".join(f"[{i['label']}]({i['url']})" for i in items[:limit])


def latest(settings, index):
    rows, details = [], []
    for sid, entry in index["streams"].items():
        title = settings["streams"][sid]["name"]
        row = [title, *(entry.get(k) for k in (
            "status", "process_observation", "revision", "source_updated_utc", "freshness",
        ))]
        rows.append("| " + " | ".join(str(x) if x is not None else "—" for x in row) + " |")
        details.append(
            f"- **{title}** · Cycle {entry.get('cycle') or '—'} · {entry.get('validity', 'UNVERIFIED')} · "
            f"무결성 {entry.get('integrity', 'UNVERIFIED')}\n"
            f"  - {entry.get('last_independent_verification') or '검증 미확인'} · "
            f"커밋 {entry.get('verified_commit') or '미확인'} · 확인 {entry['collected_utc']}"
        )
        if entry.get("reason"):
            details.append(f"  - {entry['reason']}")
        copy = entry.get("drive_report_observation")
        if copy:
            details.append(f"  - Drive 보고서 비교 {copy['status']} · 사본 갱신 {copy.get('mount_updated_utc', '미확인')}")
        if entry.get("sources"):
            details.append(f"  - {refs(entry['sources'])}")
    return "\n".join([
        "# ProtoMind-Growth 공식 연구 상태", "",
        f"수집 시각 **{index['collected_utc']}** · 스냅샷 {index['snapshot_id']}", "",
        "표는 마지막으로 검증된 관측입니다. 현재 상태는 각 스트림의 공식 원천에서 다시 확인합니다.", "",
        "| 연구 | 상태 | 프로세스 관측 | Revision | 원천 갱신 (UTC) | 신선도 |",
        "|---|---|---|---:|---|---|", *rows, "", *details, "",
        f"[상태 인덱스]({INDEX}) · [교차 분석]({SYNTHESIS}) · [조회 규칙](CHATGPT_RESEARCH_STATUS_QUERY_RULES.md)", "",
    ])


def analyses(index, evidence):
    rank = {key: n for n, key in enumerate(index["current_evidence_ids"])}
    current = sorted((row for row in evidence if row["id"] in rank), key=lambda row: rank[row["id"]])

    def identified(key):
        return next((row for row in reversed(current) if row["id"].endswith(f":{key}")), None)

    def cite(*rows):
        links = {item["url"]: item for row in rows if row for item in row["sources"][:2]}
        return " " + refs(list(links.values())) if links else ""

    p18 = identified("retention-inquiry-reuse")
    contract = identified("representation-contract")
    guard = identified("margin-guard")
    track = identified("H3-revisit-causal-control")
    plan = identified("H5-planning-gate")
    false = identified("H2-abc-noninferiority")
    probe = identified("H4-onpolicy-probe-direct")
    c_rows = [row for row in current if row.get("topic") == "C"]
    cpu_last = c_rows[-1] if c_rows else None
    cpu_false = next((row for row in reversed(c_rows) if row["assessment"] == "FALSIFIED"), None)
    headings = f"\n스냅샷 {index['snapshot_id']} · {index['collected_utc']}\n"
    synthesis = ["# 교차 연구 증거 분석", headings, "## 관측된 결과", ""]
    if p18:
        m = p18["metrics"]
        synthesis.append(
            f"- P18 동결 확증의 기능 보존은 {m['functional_retention']:.1%}, 엄격 revision 보존은 "
            f"{m['strict_retention']:.1%}였습니다. 게이트 {m['gates_passed']}/{m['gates_total']}, "
            f"Holm 대비 {m['holm_passed']}/{m['holm_total']}가 통과했습니다. 적대적 Null의 오승인 "
            f"{m['adversarial_null_any_fp']}/{m['adversarial_null_worlds']}의 95% 상한은 "
            f"{m['adversarial_null_upper95']:.2%}입니다.{cite(p18)}"
        )
    if track and plan:
        m, p = track["metrics"], plan["metrics"]
        synthesis.append(
            f"- Track B의 재방문 무추가학습 성공률은 {m['revisit_zero_training']:.1%}, 기억 제거 뒤에는 "
            f"{m['revisit_removed_memory']:.1%}였습니다. 같은 Study A 환경에서 비계획 게이트를 계획에 적용하면 "
            f"제로샷 성공률이 {p['planning_zs_baseline']:.1%}에서 {p['planning_zs_nonplanning_gate']:.1%}로 "
            f"감소했고, 도달성 폴백은 {p['planning_zs_reachability']:.1%}였습니다.{cite(track, plan)}"
        )
    if cpu_last:
        synthesis.append(
            f"- Continuous CPU의 최근 인과 개입 가설 {cpu_last['hypothesis_id']} 판정은 "
            f"{cpu_last['assessment']}입니다. 실험자 설계 합성 개발 증거입니다.{cite(cpu_last)}"
        )
    if cpu_false:
        synthesis.append(f"- 같은 연구 갈래의 반증 가설 {cpu_false['hypothesis_id']}도 기록했습니다.{cite(cpu_false)}")
    if contract:
        synthesis.append(f"- P18 E2 표현 생성의 현재 등급은 CONTRACT_ONLY입니다.{cite(contract)}")
    if guard:
        synthesis.append(f"- P18 개발 비교에서 경계 반례를 단순히 무시하는 마진 가드가 기각됐습니다.{cite(guard)}")
    synthesis.extend(["", "## 공통 병목과 증거 범위", ""])
    if p18 and plan:
        synthesis.append(
            "- **변화 판별과 재사용의 균형**. P18 수정 승인과 Track B 문맥별 비활성화의 관찰을 함께 보면 "
            "경계 보정, 구조 수정, 계획 시 재활성화를 서로 분리해 시험할 근거가 있습니다." + cite(p18, plan)
        )
        synthesis.append(
            "- **탐구와 계획의 시간 범위**. 현재 닫힌 관계가 장기 목표 경로에는 필요할 수 있습니다. "
            "능동 질문이 이 오류를 줄인다는 연결은 제안 단계입니다." + cite(plan, p18)
        )
    if probe and cpu_last and probe["assessment"] == "INCONCLUSIVE":
        synthesis.append(
            "- **능동 검증과 대조**. Track B의 프로브 추가 효과는 직접 비교에서 미결입니다. "
            "CPU의 인과 개입 설계는 독립된 대조를 설계하는 데 참고합니다." + cite(probe, cpu_last)
        )
    if false and false["assessment"] == "FALSIFIED":
        synthesis.append("- Track B의 새 문맥 오차 상한 비열등성은 사전 기준을 충족하지 못했습니다." + cite(false))
    topics = {
        "relation": "관계와 문맥", "revision": "지식 수정", "composition": "조합 계획",
        "intervention": "능동 개입", "retention": "지식 보존", "representation": "표현 생성",
    }
    links = []
    for tag, name in topics.items():
        latest_by_stream = {row["stream_id"]: row for row in current if tag in row["tags"]}
        if len(latest_by_stream) > 1:
            observations = list(latest_by_stream.values())
            labels = " · ".join(f"{r.get('hypothesis_id', r['id'].split(':')[-1])} "
                                f"({r['basis']}, {r['assessment']})" for r in observations)
            links.append(f"- **{name}**. {labels}.{cite(*observations)}")
    if links:
        synthesis.extend(["", "## 공통 메커니즘별 최근 연결", "", *links])
    missing = [sid for sid, row in index["streams"].items()
               if row.get("freshness") in {"UNVERIFIED", "STALE", "CONFLICT", "UNVERIFIED_NEWER_CANDIDATE"}]
    if missing:
        synthesis.extend(["", "최신 원천 재확인이 필요한 스트림 " + ", ".join(missing) + "."])
    cpu = index["streams"]["codex_continuous_cpu"]
    if "topic_counts" in cpu:
        c, delta = cpu["topic_counts"], cpu["since_baseline"]["counts"]
        synthesis.extend([
            "", "## 연구 방향 편중", "",
            f"- 누적 기존 공분산 {c['legacy_covariance_scorer']}건, "
            f"{', '.join(f'{k} {c[k]}' for k in 'ABCDEFG')}. "
            f"Rev.165 이후 A–G 추가 분포 {', '.join(f'{k} {delta[k]}' for k in 'ABCDEFG')}.",
            "- 기능적 공백은 새 표현의 독립 생성, 반례 뒤 선택적 지식 수정, 수정된 표현의 후속 질문·계획 재사용입니다. "
            "주제 변경은 이를 구별할 새 시험이 있을 때 제안합니다.",
        ])
    synthesis.extend(["", f"[근거 원장]({LEDGER}) · [열린 문제]({OPEN}) · [제안]({PROPOSALS})", ""])
    problems = ["# 교차 연구 열린 문제", headings]
    if guard or false:
        problems.append("- **선택적 수정**. 구조 변화와 경계 오차를 구별하면서 과거 관계를 복구할 수 있는가?" + cite(guard, false))
    if plan or p18:
        problems.append("- **계획 중 관계 검증**. 즉시 예측 기준으로 닫힌 관계를 장기 계획에서 다시 확인할 조건은 무엇인가?" + cite(plan, p18))
    if probe or cpu_last:
        problems.append("- **프로브의 정보 가치와 비용**. 추가 개입이 오승인과 탐색 기아를 동시에 줄이는가?" + cite(probe, cpu_last))
    if contract:
        problems.append("- **표현의 기능적 신규성**. 스스로 만든 표현이 고정 후보군보다 재사용 가능한가?" + cite(contract))
    problems.extend(["", "같은 평가군의 대조·재생·측정치는 독립 복제 수와 별도로 기록합니다.", ""])
    proposals = [
        "# 통합 실험 제안", headings, "## 승인 전 연구 설계", "",
        "독립 개발 환경에서 평가 정의만 공유합니다. 학습된 기억, 평가 정답, 숨은 규칙 및 시드는 격리합니다.", "",
    ]
    if p18 and plan:
        proposals.extend([
            "### 1. 가역적 비활성화와 구조 수정", "",
            "같은 관측·행동 예산으로 즉시 수정, 가역적 비활성화, 전향적 증거 통과 후 수정을 비교합니다. "
            "변화 감지 지연, 무관 관계 보존, 계획 성공, 오승인을 계측합니다. 오승인을 줄이며 무관 관계를 "
            "보존한다는 공동 기준에 미달하면 제안을 기각합니다." + cite(p18, plan), "",
            "### 2. 능동 질문을 사용한 계획 경로 재검증", "",
            "계획의 막힌 관계를 질문 기반 선택, 무작위 선택, 도달성 폴백에 같은 개입 예산으로 제공합니다. "
            "첫 시도 계획 성공률과 휴면 관계 오활성화를 독립 환경 단위로 비교합니다. "
            "같은 예산의 폴백 대비 계획 개선이 재현되지 않으면 이점을 보류합니다." + cite(plan, probe), "",
        ])
    if contract and cpu_last:
        proposals.extend([
            "### 3. 내부 표현 후보의 반례와 전이", "",
            "고정 후보군과 내부 표현 생성 조건에 같은 신규 관측을 제공합니다. 후보 생성 시점, 경쟁 가설의 구별 개입, "
            "반례 뒤 부분 수정, 별도 환경에서의 기능 전이를 비교합니다. 비공개 평가와 누출 감사 뒤에 시험합니다."
            + cite(contract, cpu_last), "",
        ])
    proposals.extend(["이 자료는 연구 관리용입니다. 새 실험과 확증 실행에는 기존 승인 절차가 적용됩니다.", ""])
    return {SYNTHESIS: "\n".join(synthesis), OPEN: "\n".join(problems), PROPOSALS: "\n".join(proposals)}
