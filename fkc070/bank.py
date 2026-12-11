"""Prospectively derive new functional distinctions from old native proofs and old exact rows only."""
import argparse,json
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import equation,need
from fkc054.run import checksum
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning,tools
from fkc058.run import write
from fkc063.ancestry import reviews
from fkc065.ground import Ledger
from .source import BASE,ROOT,histories,operational


def closed_values(cp):
    @lru_cache(maxsize=None)
    def go(i):
        if i==0:return L.K
        if i==1:return L.S
        a,b=cp['id_pair'][i];need(0<=a<i and 0<=b<i,'noncausal closed tool DAG')
        return L.norm(('A',go(a),go(b)))
    return go


def closed_receipt(ld,index,closed):
    f,a,b=ld.rows[index]
    need(b is not None and L.norm(('A',closed(f),closed(a)))==closed(b),'recorded closed application failed independent proof')
    return [index,f,a,b]


def dependency_tree(ld,t,a,closed,cut):
    if type(t) is int:return ld.tools[t],['tool',ld.tools[t]]
    if t[0]=='V':return a,['argument',a]
    f,x=dependency_tree(ld,t[0],a,closed,cut);g,y=dependency_tree(ld,t[1],a,closed,cut)
    i,expected=ld.pairs[f,g];need(0<=i<cut and expected is not None,'new or missing row leaked into prospective value')
    record=closed_receipt(ld,i,closed)
    need(record[1:]==[f,g,expected],'wrong raw row for earlier computation')
    return expected,['application',record,x,y]


def unary_rules(key,ids):
    a,b=(V.T(x) for x in equation(key))
    for l,r in ((a,b),(b,a)):
        if V.is_app(l) and type(l[0]) is int and V.is_var(l[1]) and V.tvars(r)<=V.tvars(l) and l!=r:
            yield ids[l[0]],r


def from_boundary(cp,prior,p):
    boundary=p['boundary']; ld=Ledger({boundary:cp},[boundary]); ids=ld.tools
    named=tools(cp,ids); closed=closed_values(cp)
    val=L.tool_terms(cp,ids)
    tag=lru_cache(maxsize=None)(lambda k:meaning(k,named)); historical={}; c=Counter()
    expected=0
    for t,rel,_,_ in reviews(prior):
        expected+=4;need(t==expected<=boundary,'wrong historical chronology for forecast bank')
        for q in rel['events']:
            k=q['child'];historical.setdefault(tag(k),{'key':k,'period':t,'lane':q['lane'],'source':q['source']})
    need(expected==boundary,'histories do not cover actual boundary')
    learned=sorted(set(ids)&{x for x in cp['actions'] if x>=2});rules=defaultdict(list)
    for box in ('active_red','active_bal'):
        for z in cp['online_theory'][box]:
            k=row_key(z); shapes=[q for q in unary_rules(k,ids) if q[0] in learned]
            if not shapes:continue
            o=historical.get(tag(k));c['active_unary_rule_representations']+=1
            if not o:
                c['active_unary_rule_without_earlier_native_proof']+=1
                continue
            try:ok=L.opens(equation(k),val) and L.opens(equation(o['key']),val)
            except (AssertionError,RecursionError):
                c['active_open_normalization_unresolved']+=1;continue
            need(ok,'active named unary rule disagreed with independent S/K equality')
            for f,r in shapes:rules[f].append((o['period'],k,r,o))
    for f in rules:rules[f].sort(key=lambda r:r[:2])
    raw=defaultdict(dict);freq=Counter()
    for i,(f,a,r) in enumerate(ld.rows):
        if r is None:continue
        freq[a]+=1
        if f in learned:raw[f][a]=(r,i)
    ranked=sorted(freq,key=lambda a:(-freq[a],a));end=len(ld.rows); forecasts=[]
    index={f:dict(raw[f]) for f in learned}
    c['promoted_tools']=len(learned);c['earlier_successful_right_arguments']=len(freq)
    @lru_cache(maxsize=300_000)
    def rhs(f,a):
        for t,k,r,o in rules[f]:
            ans=ld.eval(r,a)
            if ans is not None:
                need(ans[1]<end,'future evidence in earlier RHS lookup')
                return ans[0],k,r,o
        return None
    for f,g in combinations(learned,2):
        c['earlier_learned_tool_pairs']+=1
        common=sorted(index[f].keys()&index[g].keys())
        if any(index[f][a][0]!=index[g][a][0] for a in common):
            c['already_distinguished_by_earlier_joint_rows']+=1;continue
        if len(common)<p['old_same_min']:
            c['fewer_than_two_earlier_joint_successes']+=1;continue
        c['earlier_jointly_observed_but_not_distinguished_pairs']+=1
        if f not in rules or g not in rules:
            c['no_independently_true_prior_active_unary_rule_on_both_sides']+=1;continue
        qualified=0; prior_examples=None
        for a in ranked:
            if (f,a) in ld.pairs or (g,a) in ld.pairs:continue
            l,r=rhs(f,a),rhs(g,a)
            if not l or not r:continue
            if l[0]==r[0]:
                c['cached_rhs_values_equal']+=1;continue
            try:
                c_l,c_r=closed(l[0]),closed(r[0])
                if c_l==c_r:
                    c['different_result_ids_but_same_independent_value']+=1;continue
                proofs=[]
                for x,func in ((l,f),(r,g)):
                    v,k,z,o=x
                    w,node=dependency_tree(ld,z,a,closed,end)
                    need(v==w and L.norm(('A',closed(func),closed(a)))==closed(v),'open proof does not specialize to exact earlier right-side result')
                    proofs.append({'tool_eid':func,'formula_key':k,'native_earlier_proof':o,'rhs_receipt_tree':node,
                                   'result_eid':v,'result_independent_digest':digest(closed(v))})
                if prior_examples is None:
                    prior_examples=[{'argument':u,'result_eid':index[f][u][0],
                                     'actual_prior_root_rows':[closed_receipt(ld,index[v][u][1],closed) for v in (f,g)]}
                                    for u in common[:p['old_same_min']]]
            except (AssertionError,RecursionError):
                c['closed_mathematical_normalization_unresolved']+=1;continue
            forecasts.append({'tool_pair_eids':[f,g],'argument':a,'argument_prior_actual_uses':freq[a],
                              'earlier_joint_success_count':len(common),'earlier_equal_joint_examples':prior_examples,
                              'anticipated_result_eids':[l[0],r[0]],'source_proofs':proofs})
            qualified+=1
            if qualified==p['forecast_cap_per_pair']:
                c['pair_reached_fixed_forecast_cap']+=1;break
        c['pairs_with_forecasts']+=int(qualified>0)
    c['forecasts_sealed']=len(forecasts)
    return {'scope':dict(c),'application_tape_sha256':digest(ld.rows),'application_prefix_rows':end,'forecasts':forecasts}


def load_plan(cohort):
    f=ROOT/'registry'/('PILOT.json' if cohort=='pilot' else 'CONFIRMATORY-DRAFT.json')
    p=json.loads(f.read_bytes());need(p['cohort']==cohort and p['parent']==BASE,'wrong prospective forecast registry');return p


def bank(cohort,scratch):
    p=load_plan(cohort);scratch.mkdir(exist_ok=True,parents=True); rows=[]
    for s in p['seeds']:
        f=scratch/f'{cohort}-{s}.json'; o,h=operational(p,s)
        if f.is_file():
            x=json.loads(f.read_bytes())
            need(x['seed']==s and x['initial_checkpoint_sha256']==h and x['prior_state_sha256']==o['state_digest'],'wrong resumable forecast checkpoint')
        else:
            x=from_boundary(o['final_checkpoint'],histories(p,s),p)
            x.update(seed=s,period=p['boundary'],initial_checkpoint_sha256=h,prior_state_sha256=o['state_digest']);write(f,x)
        rows.append(x);print(s,cohort,x['scope'],flush=True)
    a=ROOT/'results'/f'{cohort}_forecasts.json';need(not a.exists(),'do not replace earlier prospective forecast bank')
    z={'cohort':cohort,'exact_predecessor_commit':BASE,'lineages':rows,'forecast_count':sum(len(x['forecasts']) for x in rows)}
    write(a,z);print('SEALED PROSPECTIVE FORECAST BANK',cohort,z['forecast_count'],checksum(a),flush=True)


def verify_frozen(p,s,source):
    a=ROOT/'results'/f'{p["cohort"]}_forecasts.json';h=checksum(a);z=json.loads(a.read_bytes());x,=(r for r in z['lineages'] if r['seed']==s)
    need(z['cohort']==p['cohort'] and z['exact_predecessor_commit']==BASE and {q['seed'] for q in z['lineages']}==set(p['seeds']) and
         z['forecast_count']==sum(len(r['forecasts']) for r in z['lineages']) and p.get('forecast_bank_sha256',h)==h and
         x['prior_state_sha256']==source['state_digest'] and x['period']==p['boundary']==source['end_period'],'wrong frozen prospective forecast bank')
    return x,h


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('cohort',choices=('pilot','confirmatory'));a.add_argument('scratch',type=Path)
    x=a.parse_args();bank(x.cohort,x.scratch)
