"""Prove an unobserved difference using a native equation and earlier observed differences."""
import argparse,json,subprocess
from collections import Counter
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
from fkc070.bank import closed_values,dependency_tree
from .run import plan_for
from .source import ROOT,BASE,operational,histories

X=('V',0); HOLE=('V',1)


def standard(t):
    if not V.is_app(t):return X if V.is_var(t) else t
    return tuple(map(standard,t))


def shapes(key):
    l,r=(V.T(x) for x in equation(key))
    if len(V.tvars(l)|V.tvars(r))!=1:return
    l,r=standard(l),standard(r)
    def subtrees(x):
        if V.is_app(x):
            for q in x:
                if V.is_app(q) and X[1] in V.tvars(q):yield q
                yield from subtrees(q)
    for orient,(a,b) in enumerate(((l,r),(r,l))):
        if not V.is_app(b) or not V.tvars(b):continue
        for inner in sorted(set(subtrees(a)),key=lambda q:json.dumps(q,separators=(',',':'))):
            def hole(t):
                if t==inner:return HOLE
                return tuple(map(hole,t)) if V.is_app(t) else t
            outer=hole(a)
            if V.tvars(outer)=={1}:
                yield orient,standard(outer),inner,b


def signature(parts,env):
    def encode(x):
        if type(x) is int:return ['tool',env[x]]
        if V.is_var(x):return ['x']
        return [encode(x[0]),encode(x[1])]
    return json.dumps([encode(x) for x in parts],separators=(',',':'))


def natural_normal(t,a,tools):
    if type(t) is int:return tools[t]
    if V.is_var(t):return a
    return L.norm(('A',natural_normal(t[0],a,tools),natural_normal(t[1],a,tools)))


def extract(ld,t,a):
    """Only old rows determine the operands of a missing application, not its result."""
    l,r=(ld.eval(q,a) for q in t)
    if l is None or r is None:return None
    key=(l[0],r[0])
    return key if key not in ld.pairs else None


def build(cp,past,p):
    origin=p['boundary'];ld=Ledger({origin:cp},[origin]);cut=len(ld.rows)
    env=L.tool_terms(cp,ld.tools);closed=closed_values(cp); names=tools(cp,ld.tools)
    tag=lru_cache(maxsize=None)(lambda k:meaning(k,names)); seen={};n=0;c=Counter()
    for when,rel,_,_ in reviews(past):
        n+=4;need(n==when<=origin,'source proof chronology not exact')
        for r in rel['events']: seen.setdefault(tag(r['child']),{'key':r['child'],'lane':r['lane'],'period':when,'source':r['source']})
    need(n==origin,'missing historic proof reviews')
    @lru_cache(maxsize=80_000)
    def norm(x):return L.norm(L.lower(x,env))
    pivots={}
    for box in ('active_red','active_bal'):
        for q in cp['online_theory'][box]:
            k=row_key(q); o=seen.get(tag(k))
            if o is None:continue
            for side,d,e,r in shapes(k):
                c['literal_context_factorizations']+=1
                try:
                    nd,ne,nr=map(norm,(d,e,r))
                    if ('F',0) in (nd,ne) or ne==nr:
                        c['identity_or_unchanged_context_exclusions']+=1;continue
                    need(L.opens(equation(k),env) and L.opens(equation(o['key']),env),'actual source proof disagreed with pure S/K')
                except (AssertionError,RecursionError):
                    c['unresolved_open_factorization']+=1;continue
                s=signature((d,e,r),env)
                x=(o['period'],k,side,d,e,r,o);before=pivots.get(s)
                if before is None or x[:3]<before[:3]:pivots[s]=x
    ranked=sorted(pivots.items(),key=lambda q:(q[1][0],q[1][1],q[0]));c['distinct_nontrivial_contexts']=len(ranked)
    freq=Counter(a for _,a,v in ld.rows if v is not None)
    earlier_args=sorted(freq,key=lambda a:(-freq[a],a))[:p['argument_cap']];c['arguments_screened_per_context']=len(earlier_args)
    found=[];used=set()
    for sig,(when,key,side,d,e,r,proof) in ranked[:p['decomposition_cap']]:
        c['screened_native_contexts']+=1; valid=[]
        for a in earlier_args:
            outer=extract(ld,e,a)
            if outer is None:continue
            ar=ld.eval(r,a)
            if ar is None or ar[2]<0:continue
            valid.append((a,outer,ar))
        c['arguments_with_prior_R_and_missing_E_root']+=len(valid)
        local=0;valid_forms=set()
        for (u,rr,a),(v,ss,b) in combinations(valid,2):
            if a[0]==b[0] or a[2]==b[2] or rr==ss:continue
            c['candidate_root_pairs']+=1
            try:
                ao,bo=closed(a[0]),closed(b[0])
                if ao==bo:continue
                ea,eb=(L.norm(('A',closed(f),closed(t))) for f,t in (rr,ss))
                need(ea!=eb,'learned distinction transport contradicts independent E outcomes')
                xr,yr=(dependency_tree(ld,r,x,closed,cut) for x in (u,v))
                xa,ya=(tuple(dependency_tree(ld,q,x,closed,cut) for q in e) for x in (u,v))
                need([xr[0],yr[0]]==[a[0],b[0]] and tuple(w[0] for w in xa)==rr and tuple(w[0] for w in ya)==ss,
                     'old exact dependency proof failed on transported outputs')
                need(natural_normal(e,closed(u),env)==ea and natural_normal(e,closed(v),env)==eb,
                     'full independent closed E evaluation disagrees with missing root proof')
            except (AssertionError,RecursionError):
                c['unresolved_independent_closed_transport']+=1;continue
            pair=tuple(sorted((u,v)))
            if pair in valid_forms:continue
            valid_forms.add(pair);used.add(pair)
            found.append({'source_native_key':key,'source_native_earlier_proof':proof,'orientation':side,'D':V.J(d),'E':V.J(e),'R':V.J(r),
                          'context_signature':sig,'arguments':[u,v],'earlier_distinct_R_result_eids':[xr[0],yr[0]],
                          'earlier_actual_R_root_ordinals':[a[2],b[2]],'earlier_actual_R_receipts':[xr[1],yr[1]],
                          'missing_actual_E_root_pairs':[list(rr),list(ss)],'old_actual_E_operand_receipts':[[w[1] for w in xa],[w[1] for w in ya]],
                          'independent_E_normal_form_sha256':[digest(ea),digest(eb)]})
            local+=1
            if local>=p['pairs_per_decomposition']:break
        c['contexts_with_certified_transport']+=int(local>0)
    c['distinct_argument_pairs_with_transport']=len(used);c['certified_pre_future_transports']=len(found)
    return {'scope':dict(c),'prior_transports':found,'inherited_application_tape_sha256':digest(ld.rows),
            'inherited_application_rows':cut}


def make(cohort,dest):
    p=plan_for(cohort);dest.mkdir(exist_ok=True,parents=True); rows=[]
    f=ROOT/'registry'/(cohort.upper()+'.json');lock=checksum(f)
    if cohort=='confirmatory':
        tree=subprocess.check_output(['git','show',f'HEAD:{f.relative_to(ROOT.parent)}'],cwd=ROOT.parent)
        need(tree==f.read_bytes(),'mature derivation cannot begin without the exact committed preregistration')
    for s in p['seeds']:
        a,h=operational(p,s);w=dest/f'{cohort}-{s}.json'
        if w.exists():
            z=json.loads(w.read_bytes());need(z['seed']==s and z['source_checkpoint_sha256']==h and z['registry_sha256']==lock,'wrong exact stored derivation')
        else:
            z=build(a['final_checkpoint'],histories(p,s),p)
            z.update(seed=s,source_checkpoint_sha256=h,source_state_digest=a['state_digest'],registry_sha256=lock);write(w,z)
        rows.append(z);print('pre-future transport census',s,z['scope'],flush=True)
    w=ROOT/'results'/f'{cohort}_transport_bank.json';need(not w.exists(),'do not replace prospective transport certificates')
    z={'cohort':cohort,'source_exact_commit':BASE,'registry_sha256':lock,'lineages':rows,
       'certificates':sum(len(x['prior_transports']) for x in rows),'positive_lineages':[x['seed'] for x in rows if x['prior_transports']]}
    write(w,z);print('SEALED PROSPECTIVE TRANSPORT BANK',cohort,z['certificates'],z['positive_lineages'],checksum(w),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('cohort',choices=('pilot','confirmatory'));a.add_argument('scratch',type=Path)
    x=a.parse_args();make(x.cohort,x.scratch)
