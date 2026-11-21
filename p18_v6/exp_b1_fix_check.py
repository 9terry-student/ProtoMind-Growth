"""Phase B-1b: Verify corrected locked-hypothesis e-process + Bonferroni exploratory gate
+ proper receipt side feedback + strict Null-world abstention (M6a, M6b) vs M2_bonferroni_F."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.core_v5 import (  # noqa: E402
    _best_threshold_split,
    _mean,
    deliver_question_for_arm,
    predict_hypothesis,
    predict_opposite_side,
)
from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld  # noqa: E402
from p18_v6.exp_b1_h1_fpr_control import (  # noqa: E402
    H1ProbeCore,
    delapena_nonparam_evalue,
    group_invariant_t_evalue,
)


class FixedEProcessCore(H1ProbeCore):
    """Combines Bonferroni F exploratory screen + locked strictly-future e-process + receipt side feedback + null abstention."""

    def _build_candidates_and_questions(self, obs, step, state_sha, params):
        # First run base v5 candidate generation
        cands, qs, alea = super(H1ProbeCore, self)._build_candidates_and_questions(obs, step, state_sha, params)
        # 1. Apply Bonferroni F-test exploratory screen (prevents locking noisy junk & saves alpha budget!)
        m_tests = self.actions * self.width * (self.width - 1)
        alpha_bonf = 0.05 / m_tests  # exploratory screening at FWER 0.05; confirmatory e-process enforces 0.01!
        keep_keys = set()
        filtered_cands = []
        for c in cands:
            if c.get("is_revision"):
                filtered_cands.append(c)
                keep_keys.add(c["key"])
                continue
            a, t, s = c["rule"]["action"], c["rule"]["target"], c["rule"]["sensor"]
            rows = self._rows_for_action(a)
            sl, ic = params[a][t]
            res = [y[t] - (sl * x[t] + ic) for _, x, y in rows]
            fit = _best_threshold_split([x[s] for _, x, _ in rows], res, min_side=2)
            if fit is not None and self._f_test_p(fit, len(rows)) < alpha_bonf:
                key = c["key"]
                if key not in self.locked_tests:
                    self.tests_allocated += 1
                    k = self.tests_allocated
                    alpha_k = self.alpha_world * (6.0 / (math.pi * math.pi * k * k))
                    self.locked_tests[key] = {
                        "rule": copy.deepcopy(c["rule"]),
                        "claim": c["claim"],
                        "locked_at_step": step,
                        "alpha_k": alpha_k,
                        "threshold": 1.0 / alpha_k,
                        "future_low_res": [],
                        "future_high_res": [],
                        "future_paired_w": [],
                        "future_signed_z": [],
                        "future_hits": 0,
                        "future_misses": 0,
                        "future_sides": [],
                        "future_errs": [],
                        "future_base_errs": [],
                        "abandoned": False,
                    }
                lt = self.locked_tests[key]
                if not lt["abandoned"]:
                    c["rule"] = copy.deepcopy(lt["rule"])
                    c["confirmed_sides"] = list(lt["future_sides"])
                    filtered_cands.append(c)
                    keep_keys.add(key)
        cands = filtered_cands

        # 2. Tighten aleatoric noise detection (n >= 8) & cap SCOPE_LIMIT when all actions are noisy/flat
        extra_alea = set(alea)
        for a in range(self.actions):
            if any(r["action"] == a for r in self.knowledge.values()):
                continue
            rows = self._rows_for_action(a)
            if len(rows) >= 8:
                max_var = 0.0
                best_p = 1.0
                for t in range(self.width):
                    sl, ic = params[a][t]
                    res = [y[t] - (sl * x[t] + ic) for _, x, y in rows]
                    v = _mean([(r - _mean(res)) ** 2 for r in res])
                    max_var = max(max_var, v)
                    if v >= 0.08:
                        for s in range(self.width):
                            if s != t:
                                fit = _best_threshold_split([x[s] for _, x, _ in rows], res, min_side=2)
                                if fit is not None:
                                    best_p = min(best_p, self._f_test_p(fit, len(rows)))
                if max_var >= 0.14 and best_p > 0.02:
                    extra_alea.add(a)
        alea = extra_alea

        # Filter questions cleanly and sync needed_sides to locked test's unconfirmed sides!
        clean_qs = []
        for q in qs:
            trig = q["trigger_type"]
            ck = q.get("candidate_key", "")
            if q["target_action"] in alea and trig in ("SCOPE_LIMIT", "UNEXPLAINED_STRUCTURE"):
                continue
            if trig == "UNEXPLAINED_STRUCTURE" and not ck.startswith("EARLY:"):
                if ck not in keep_keys:
                    continue
                lt = self.locked_tests[ck]
                q["competing_hypotheses"] = [q["competing_hypotheses"][0], copy.deepcopy(lt["rule"])]
                q["focus_cut"] = lt["rule"]["cut"]
                q["needed_sides"] = [s for s in (0, 1) if s not in lt["future_sides"]] or [0, 1]
            elif trig == "COMPETING_HYPOTHESES":
                if ck not in keep_keys:
                    continue
            clean_qs.append(q)
        return cands, clean_qs, alea

    def observe(self, next_obs):
        res = super().observe(next_obs)
        # Sync locked test sides back into self.receipts so steering ALWAYS targets unconfirmed side!
        for key, lt in self.locked_tests.items():
            self.receipts.setdefault(key, {})["recent_sides"] = list(lt["future_sides"])
        return res


def _run_one(method: str) -> Dict[str, Any]:
    null_seeds = [861000 + i * 13 for i in range(40)]
    real_seeds = [862000 + i * 17 for i in range(16)]
    null_fp_worlds, null_fp_rules, null_q = 0, 0, []
    for seed in null_seeds:
        w = NullNoiseWorld(seed)
        c = FixedEProcessCore(w.WIDTH, w.ACTIONS, method=method, alpha_world=0.01)
        obs = w.reset()
        q_cnt = 0
        for s in range(100):
            if s > 0 and s % 10 == 0:
                obs = w.reset()
            prep = c.prepare(obs, step=s, generate=True)
            if prep["selected"] is not None:
                q_cnt += 1
            eff = deliver_question_for_arm("A", prep, s, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=s % w.ACTIONS, effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
        null_q.append(q_cnt)
        if c.knowledge:
            null_fp_worlds += 1
            null_fp_rules += len(c.knowledge)

    l1_h, l2_h, both_h, fp_real, mses = 0, 0, 0, 0, []
    for seed in real_seeds:
        w = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        c = FixedEProcessCore(w.WIDTH, w.ACTIONS, method=method, alpha_world=0.01)
        rng = random.Random(seed ^ 0x3333)
        obs = w.reset(unbiased=False)
        for s in range(110):
            if s > 0 and s % 10 == 0:
                obs = w.reset(unbiased=False)
            prep = c.prepare(obs, step=s, generate=True)
            eff = deliver_question_for_arm("A", prep, s, w.WIDTH, w.ACTIONS)
            dec = c.act(policy="A", draw=rng.randrange(w.ACTIONS), effective=eff)
            obs = w.step(dec["action"])
            c.observe(obs)
        heldout = w.generate_heldout_eval_set(n_states=32)
        params = c._fit_baseline_table()
        law_errs = []
        for o0, a0, y0 in heldout:
            pr = c.predict(o0, _baseline_params=params)["routed"][a0]
            if a0 == w.law1.action:
                law_errs.append((y0[w.law1.target] - pr[w.law1.target]) ** 2)
            elif a0 == w.law2.action:
                law_errs.append((y0[w.law2.target] - pr[w.law2.target]) ** 2)
        mses.append(_mean(law_errs))
        c1, c2 = f"{w.law1.action}:{w.law1.target}", f"{w.law2.action}:{w.law2.target}"
        ok1 = c1 in c.knowledge and c.knowledge[c1]["sensor"] == w.law1.sensor and abs(c.knowledge[c1]["cut"] - w.law1.cut) <= 0.38
        ok2 = c2 in c.knowledge and c.knowledge[c2]["sensor"] == w.law2.sensor and abs(c.knowledge[c2]["cut"] - w.law2.cut) <= 0.38
        l1_h += int(ok1)
        l2_h += int(ok2)
        both_h += int(ok1 and ok2)
        valid_claims = {c1, c2, f"{w.act_aux}:{w.s_distractor}", f"{w.act_aux}:{w.s_aux}"}
        fp_real += sum(1 for k in c.knowledge if k not in valid_claims)

    return {
        "method": f"FIXED_{method}",
        "null_fp": f"{null_fp_worlds}/{len(null_seeds)}",
        "null_fpr": round(null_fp_worlds / len(null_seeds), 4),
        "null_q": round(_mean(null_q), 2),
        "L1": round(l1_h / len(real_seeds), 3),
        "L2": round(l2_h / len(real_seeds), 3),
        "Both": round(both_h / len(real_seeds), 3),
        "LawMSE": round(_mean(mses), 4),
        "RealFP": fp_real,
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(_run_one, ["M3_locked_split", "M4a_t_eprocess", "M4b_delapena_nonparam"]))
    art = REPO_ROOT / "p18_v6/artifacts/exp_b1b_h1_fixed_eprocess.json"
    art.write_text(json.dumps({"results": rows}, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(r)
