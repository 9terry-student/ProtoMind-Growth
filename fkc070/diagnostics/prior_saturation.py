"""Post-bank descriptive verification of inherited pairwise discriminatory knowledge."""
import argparse,json
from collections import Counter,defaultdict
from itertools import combinations
from fkc047.observe import digest
from fkc065.ground import Ledger
from fkc070.bank import closed_receipt,closed_values,load_plan
from fkc070.source import operational


def replay(cp,p):
    d=p['boundary'];l=Ledger({d:cp},[d]);c=closed_values(cp)
    keys=sorted({i for i in l.tools if i>=2 and i in cp['actions']});m=defaultdict(dict)
    for i,(f,a,r) in enumerate(l.rows):
        if r is not None:m[f][a]=(r,i)
    out=[];scope=Counter()
    for f,g in combinations(keys,2):
        scope['learned_tool_pairs']+=1
        cand=sorted((max(m[f][a][1],m[g][a][1]),a) for a in m[f].keys()&m[g].keys() if m[f][a][0]!=m[g][a][0]);hit=None
        if cand:scope['literal_observed_pair_distinction']+=1
        for when,a in cand:
            one,two=m[f][a],m[g][a]
            try:
                q,w=c(one[0]),c(two[0])
                if q==w:
                    scope['different_eids_same_normalized_value']+=1;continue
                roots=[closed_receipt(l,x[1],c) for x in (one,two)]
            except (AssertionError,RecursionError):
                scope['unresolved_independent_witness_try']+=1;continue
            hit={'tool_pair_eids':[f,g],'argument':a,'observed_result_eids':[one[0],two[0]],
                 'earliest_verified_common_receipt_ordinal':when,'actual_roots':roots,
                 'independent_result_digests':[digest(q),digest(w)]}
            out.append(hit);scope['independently_verified_inherited_semantic_distinction']+=1;break
        scope['no_independently_verified_distinction']+=int(hit is None)
    return {'scope':dict(scope),'exact_prior_tape_rows':len(l.rows),'exact_prior_tape_digest':digest(l.rows),
            'latest_first_independently_verified_distinction_ordinal':max((a['earliest_verified_common_receipt_ordinal'] for a in out),default=None),
            'distinct_arguments_used_by_selected_earliest_certs':len({a['argument'] for a in out}),
            'two_historical_receipts_for_each_verified_pair':out}


def main(case):
    p=load_plan(case);z=[]
    for s in p['seeds']:
        o,h=operational(p,s);q=replay(o['final_checkpoint'],p);q.update(seed=s,original_verified_checkpoint_sha256=h,original_state_digest=o['state_digest']);z.append(q)
    return {'cohort':case,'scope':'descriptive_prior_coverage_not_H1_or_future_foresight','lineages':z}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cohort');x=a.parse_args();print(json.dumps(main(x.cohort),indent=2),flush=True)
