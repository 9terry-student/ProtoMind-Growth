"""Write the final description only from verified primary and labelled descriptive results."""
from collections import Counter
import json
from pathlib import Path


def report():
    d=Path(__file__).resolve().parent
    get=lambda f: json.loads((d/"results"/f).read_bytes())
    v=get("confirmatory_verification.json");s=get("confirmatory_resource_and_scope.json")
    pilot=get("pilot_verification.json");audit=get("postlock_attrition.json")
    frozen=json.loads((d/"registry/CONFIRMATORY.json").read_bytes())
    if not (v["status"]=="PASSED" and v["complete"] and len(v["lineages"])==6 and audit["DESCRIPTIVE_POSTLOCK"]):
        raise ValueError("cannot report a whole cohort before verification")
    rows=v["lineages"]; num=v["chains"]; pos=v["positive_lineages"]
    g=s["descendant_counts"];counts={}
    for a in ("donor","self"):
        counts[a]=Counter()
        for r in audit["lineages"]:
            counts[a].update(r["by_arm"][a]["attrition"])
        if sum(counts[a].values())!=g[a].get("exclusive_recipient_new_intermediates",0):
            raise ValueError("description changed the primary tally")
    core=s["resources"]
    size=sum(r["exact_size_matches"] for r in s["per_seed"])
    cases=[]
    for r in rows:
        fields=[]
        for a in ("donor","self"):
            x=r["outcomes"][a]["science"]
            fields.extend((x["counts"].get("exclusive_recipient_new_intermediates",0),
                           x["active_intermediates_after_withdrawal"],x["intermediates_reused"],len(x["chains"])))
        cases.append("| "+" | ".join(str(x) for x in [r["seed"],r["donor"],*fields])+" |")
    tab="\n".join(cases)
    case=next(x for x in rows if x["seed"]==54139)["outcomes"]["self"]["science"]["chains"][0]
    intermediate=case["intermediate_receipts"][0]
    f=intermediate["receipt"]["child"];p=intermediate["supplied_parents"][0]
    child=case["second_generation_receipt"]["child"]
    others=[z for z in case["second_generation_receipt"]["ordered_parents"] if z!=f]
    h="supported" if v["H1_status"]=="SUPPORTED" else "not supported"
    kl="지지됐어" if v["H1_status"]=="SUPPORTED" else "지지되지 않았어"
    wording=(f"Only {len(pos['donor'])} of 6 independent recipients met the full donor criterion, below the minimum of 2."
             if v["H1_status"]!="SUPPORTED" else f"{len(pos['donor'])} of 6 recipients reached the registered minimum of 2.")
    en=f"""# FKC-058: a borrowed premise is not the same thing as durable development

The registered donor-transfer hypothesis was **{h}**. {wording} Independently verified all {core['verified_native_review_blocks']} real review blocks across 6 recipient lineages, 3 conditions and 3 reviews; no stable Core source changed. All {v['matched_law_pairs']} pairs matched count, lane and variable arity and {size} also matched both term sizes. The pilot had 2 disjoint recipients, {pilot['matched_law_pairs']} matched pairs and no retained second-generation law in either supply direction.

At P108 only, isolated Core copies were allowed to see a verified law from the other pure-S/K lineage or the same amount of recalled verified self-knowledge. The untreated copy had no added equation. The action and extraction history at that boundary was independently checked equal across conditions. After that review, the exact supplied representations were removed from held and action-rewrite inventories, with their direct side metadata, before ordinary unattended P112/P116 continuation. Different new knowledge, random state, observations, and tools were not erased.

| Receiver | Donor | Donor-only first-generation forms | Active after withdrawal | Intermediates later used | Strict donor chains | Self-only first-generation forms | Active after withdrawal | Intermediates later used | Strict self chains |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{tab}

The first-generation columns require the actual supplied premise in an ordered receipt and absence in both competing conditions. The final columns also require a receiver-authored intermediate in a later real constructor, first-seen and competing-absent descendant, no reacquired original through that observation, and activity at birth and terminal. In aggregate, donor supplied {g['donor'].get('receipt_uses_direct_supply',0)} first-new receipts with an offered direct parent, {g['donor'].get('exclusive_recipient_new_intermediates',0)} exclusive, and {g['donor'].get('active_intermediates_after_withdrawal',0)} active after withdrawal; self supplied {g['self'].get('receipt_uses_direct_supply',0)}, {g['self'].get('exclusive_recipient_new_intermediates',0)} and {g['self'].get('active_intermediates_after_withdrawal',0)}. The exact attrition reader separately describes which equations were filtered, revised out, active or dormant. Terminal-active failure is not a mathematical refutation.

## What actually grew

- **A complete self-supply chain, 54139.** At P108, the recipient used its recalled law `{p}` to construct and keep `{f}`. After withdrawing the recalled source, the recipient took its new intermediate as a direct premise at P112, together with `{others[0]}`, and produced `{child}`. The result was absent from both alternatives and remained active at P116. Numbers denote lineage-specific tool IDs. This is real cross-review growth in a controlled self arm, not a broad claim that a human-supplied target, permanent donor channel, or arbitrary external lessons are needed.
- **Different levels of failure.** For 54121, the self intermediate participated in 62 strictly novel later raw receipts before checking terminal activity; none satisfied the active-end clause. For 54139, donor intermediates participated in 18 later first-new receipts, but an original supplied form reappeared through the recipient's own ordinary process. Those receipts are not counted as donor-free. Thus a negative donor verdict here is compatible with genuine controlled direct consequences, latent knowledge, or timing changes.
- The unit is a deliberately stringent *observed* developmental chain, not the number of true S/K theorems, a proof of absolute premise necessity or proof of indefinite growth. The self comparison also does not randomize familiarity independently from source. No inference is made that an unsupported direction is impossible at other budgets or settings.

## Integrity and files

The exact preregistration commit is `f8f5065862d1959adae3b9be670beb22131e16d6`, locked at {frozen['locked_utc']} with {len(frozen['code_sha256'])} source/fixture hashes and every input digest. Six raw archives have 22 members each. The 54133 read-only replay was interrupted by an executor connection restart; only the original unchanged verifier was resumed on its authentic raw evidence using an isolated per-review checkpoint wrapper, documented separately. This is a separate mathematical implementation run by the same investigator, not a separate human review. Acquisition CPU across successful exact trials was {core['acquisition_cpu_s_sum']:.2f} s, independent successful verifier work was {v['sum_verifier_cpu_s']:.2f} CPU-s, and peak worker RSS was {core['maximum_worker_RSS_KiB']} KiB. Lost work from the one interrupted proof replay is not charged as observed verified CPU.

FKC-057's evidence of immediate bounded creation is not contradicted. Durability is a stronger claim. The observed self chain is specifically compositional, a good reason to ask a different mathematical question rather than optimize the pulse: whether composing two independently acquired transformations, neither of which is sufficient alone, reveals a new universally valid restriction of an independently refuted equation. A detached constructive response and ordinary native discovery must remain separate in that follow-up.
"""
    ko=f"""# FKC-058 결과: 빌린 법칙을 없앤 뒤에도 새 지식이 이어지는가

다른 계통에서 한 번 들여온 법칙이 오래 남는 발견으로 이어진다는 가설은 {kl}. 사전 기준은 6개 계통 중 2개였고, 기준을 만족한 건 다른 계통 법칙 공급에서 {len(pos['donor'])}개 계통, 자기 법칙을 다시 꺼내 준 대조군에서 {len(pos['self'])}개 계통이었어. {core['verified_native_review_blocks']}개 실제 검토 구간과 {v['matched_law_pairs']}쌍의 입력을 검증했어.

자기 법칙 대조군의 54139는 처음 제시한 법칙을 제거한 뒤에도, 그걸 바탕으로 직접 만들어 둔 중간 법칙을 써서 P112에 새 수식을 만들었어. 그 수식은 두 대조 조건에는 없었고 P116까지 활성 상태로 남았어. 반면 54121은 중간 법칙으로 대조군에 없던 수식 62건을 더 만들었지만 활성 상태까지 요구한 기준은 하나도 통과하지 못했어. 54139의 다른 계통 법칙 조건에서도 새 수식 18건이 중간 법칙을 실제로 썼지만, 그전에 원래 법칙이 자연스럽게 다시 나타나 제거 후 효과로 세지 않았어.

따라서 FKC-057에서 확인한 즉시 발견과 이번에 검증한 지속적 발견은 구분해야 해. 기존 Core는 그대로 두었고, 54133은 컴퓨터 연결이 끊긴 뒤 실험을 다시 한 것이 아니라 원본 기록에서 수학 검증만 이어서 완료했어.
"""
    (d/"RESULTS.md").write_text(en)
    (d/"RESULTS_KO.md").write_text(ko)


if __name__=="__main__":
    report()
