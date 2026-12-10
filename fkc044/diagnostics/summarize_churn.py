"""Summarize diag_churn_v170 outputs. Usage: python -B summarize_churn.py <file.json.gz> [...]"""
import gzip
import json
import sys
from collections import Counter


def _grp(c):
    if c.startswith("rederived_after_delete__"):
        return "rederived_after_delete"
    return c


def main():
    for fp in sys.argv[1:]:
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            res = json.load(fh)
        print(f"=== seed {res['seed']} scale {res['scale']} wall {res['wall_sec']} disc {res['discovered_unique']}")
        tot = Counter()
        tot_j_exp = Counter()
        tot_j_rev = Counter()
        tot_fate = {}
        tot_src = {}
        tot_mod_parent = Counter()
        tot_bidir = Counter()
        for cy in res["cycles"]:
            cats = Counter()
            for c, v in cy["categories"].items():
                cats[_grp(c)] += v
            print(
                f"P{cy['period']:>2} in={cy['n_revision_input']:>6} carried={cy['n_carried_in']:>6} base={cy['n_base']:>5} "
                f"active_out={cy['n_active_out']:>6} dorm={cy['n_dormant_out']:>4} del={cy['n_deleted']:>6} mod={cy['n_modified']:>5} "
                f"fkc043={cy['fkc043_rederived_counter']:>6} exp_vops={cy['expansion_vops']:>10} rev_vops={cy['revision_vops']:>9} "
                f"exp_wall={cy['expansion_wall']:>8} rev_wall={cy['revision_wall']:>8} proved_all={cy['expansion_proved_all']:>6} "
                f"proved_join6={cy['expansion_proved_join6_from_input']:>6}"
            )
            print("     cats:", dict(sorted(cats.items())))
            for c, v in cy["categories"].items():
                tot[c] += v
            for c, v in cy["join6_expansion_order_by_cat"].items():
                tot_j_exp[c] += v
            for c, v in cy["join6_revision_order_by_cat"].items():
                tot_j_rev[c] += v
            for c, fd in cy["fate_by_cat"].items():
                tf = tot_fate.setdefault(c, Counter())
                for a, v in fd.items():
                    tf[a] += v
            for c, sd in cy["source_by_cat"].items():
                ts = tot_src.setdefault(c, Counter())
                for a, v in sd.items():
                    ts[a] += v
            for c, v in cy["modified_parent_by_cat"].items():
                tot_mod_parent[c] += v
            for c, v in cy["bidir_sample_status"].items():
                tot_bidir[c] += v
        print("--- totals over cycles (categories of revision-input laws not carried)")
        for c in sorted(tot):
            if c == "carried":
                continue
            fate = tot_fate.get(c, Counter())
            removed = sum(v for a, v in fate.items() if a.startswith("DELETE") or a.startswith("MODIFY") or a.startswith("DEACT") or a.startswith("DORMANT_DELETE"))
            print(
                f"  {c:<60} n={tot[c]:>7} join6_exp={tot_j_exp.get(c, 0):>7} join6_rev={tot_j_rev.get(c, 0):>7} "
                f"modparent={tot_mod_parent.get(c, 0):>6} removed_same_cycle={removed:>7}"
            )
            if fate:
                print("      fate:", dict(fate.most_common(6)))
            if c in tot_src:
                print("      src:", dict(tot_src[c].most_common(6)))
        print("  bidir sample:", dict(sorted(tot_bidir.items())))


if __name__ == "__main__":
    main()
