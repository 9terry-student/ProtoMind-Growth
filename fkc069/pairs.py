"""Cohort-level comparison without any cross-world learner communication."""
from collections import Counter
from itertools import combinations


def alternate_roles(a,b):
    """Distinct proved old premises must differ from the other full actual list."""
    return tuple([q for q in x['old_actual_roles'] if q['signature'] not in set(y['ordered_parent_signatures'])]
                 for x,y in ((a,b),(b,a)))


def possible(catalogues):
    pairs={};wanted={s:{} for s in catalogues}
    for s,t in combinations(catalogues,2):
        a,b=catalogues[s],catalogues[t];overlap=sorted(a.keys()&b.keys());out=[]
        for m in overlap:
            left,right=alternate_roles(a[m],b[m]);
            if left and right:
                out.append(m);wanted[s][m]=a[m];wanted[t][m]=b[m]
        pairs[s,t]={'same_interpreted_expression_at_birth':len(overlap),
                    'overlap_without_two_distinct_actual_older_roles':len(overlap)-len(out),
                    'potential_different_actual_derivations':out}
    return pairs,wanted


def exact_matching(edges):
    """Return the exact maximum disjoint-edge set, deterministically."""
    best=()
    for n in range(1,len(edges)+1):
        if 2*n>len({x for p in edges for x in p}):break
        for selected in combinations(sorted(edges),n):
            ids=tuple(x for pair in selected for x in pair)
            if len(ids)==len(set(ids)) and len(selected)>len(best):best=selected
    return [list(p) for p in best]


def combine(catalogues,pairs,checks,older):
    out=[];yes=[];scope=Counter()
    for (s,t),b in pairs.items():
        c=Counter(); proof=[]
        c['same_interpreted_expression_at_birth']=b['same_interpreted_expression_at_birth']
        c['overlap_without_two_distinct_actual_older_roles']=b['overlap_without_two_distinct_actual_older_roles']
        for sig in b['potential_different_actual_derivations']:
            a,z=(checks[k][sig] for k in (s,t));x,y=(catalogues[k][sig] for k in (s,t))
            codes={a['status'],z['status']}
            if 'OLD_DIRECT_ONE_LAW' in codes:
                c['aligned_overlap_excluded_by_earlier_single_law']+=1
                continue
            if codes!={'VERIFIED_NEW'}:
                c['independent_mathematics_unresolved']+=1
                continue
            own=[min(r,key=lambda v:v['position']) for r in alternate_roles(x,y)]
            proof.append({'signature':sig,'lineages':[s,t],'native_births':[x,y],'distinct_old_roles':own,
                          'shared_direct_premise_count':len(set(x['ordered_parent_signatures'])&set(y['ordered_parent_signatures'])),
                          'own_selected_premise_previously_proved_in_other_lineage':[
                              own[0]['signature'] in older[t][y['period']],own[1]['signature'] in older[s][x['period']]],
                          'earlier_schemas_checked':[a['earlier_explicit_and_foundational_schemas'],z['earlier_explicit_and_foundational_schemas']]})
            c['verified_convergent_proof_forms']+=1
            c['both_active_at_birth']+=int(x['active_trajectory'][0][1] and y['active_trajectory'][0][1])
            c['both_active_at_terminal']+=int(x['active_trajectory'][-1][1] and y['active_trajectory'][-1][1])
        if proof:yes.append((s,t))
        scope.update(c);out.append({'seeds':[s,t],'scope':dict(c),'certificates':proof})
    return {'all_lineage_pairs':out,'pairs_with_certificates':[list(x) for x in yes],
            'maximum_disjoint_pair_witness':exact_matching(yes),'scope':dict(scope)}
