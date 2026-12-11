"""Descriptive cross-world vocabulary overlap after the frozen FKC-069 outcome."""
import argparse,json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need
from fkc054.run import checksum
from fkc069.run import plan_for
from fkc069.source import member,operational


def serial(x):return json.dumps(x,separators=(',',':'))
def leaves(term):
    if term[0]=='t':yield serial(term[1])
    if term[0]=='a':
        yield from leaves(term[1]);yield from leaves(term[2])

def inventory(cp):
    return {serial(x) for x in L.tool_terms(cp,cp['online_theory']['teids'])}

def audit(case):
    p=plan_for(case); pack=Path(f'../fkc069-{"confirm" if case=="confirmatory" else "pilot"}-pack')
    reviews=pack.with_name(pack.name.replace('-pack','-review'))
    main=json.loads((Path('fkc069/results')/f'{case}_verification.json').read_bytes())
    need(main['status']=='PASSED' and main['complete'],'postlock diagnosis needs a complete official result')
    data={}; vocab={}; q={}
    for s in p['seeds']:
        rq,=(a for a in main['lineages'] if a['seed']==s);f=reviews/f'{s}.json'
        need(checksum(f)==rq['original_verifier_sha256'],'not the exact original replayed catalogue')
        c=json.loads(f.read_bytes())['local_catalogue']; r=json.loads((pack/f'{s}.json').read_bytes());f=pack/r['name']
        need(c['candidate_digest']==digest(c['candidates']) and checksum(f)==r['sha256'],'changed signed source material')
        data[s]={sig:{y for side in json.loads(sig) for y in leaves(side)} for sig in c['candidates']}
        o,h=operational(p,s)
        with ZipFile(f) as ar:z,_=member(ar,r,f'{s}/shared-P{p["periods"]:02d}.checkpoint.json.gz')
        need(h==rq['initial_checkpoint_sha256'] and z['state_digest']==rq['end_state_digest'],'unbound independent replay')
        a,b=inventory(o['final_checkpoint']),inventory(z['final_checkpoint']);need(a<=b,'vocabulary identities changed')
        vocab[s]=(a,b);q[s]={'first_open_candidate_count':len(data[s]),'entry_tool_meanings':len(a),'exit_tool_meanings':len(b)}
    rows=[]
    for s,t in combinations(p['seeds'],2):
        a,b=vocab[s],vocab[t]; overlaps=[sum(1 for defs in data[x].values() if defs<=vocab[y][1]) for x,y in ((s,t),(t,s))]
        rows.append({'seeds':[s,t],'common_tool_meanings_entry':len(a[0]&b[0]),'common_tool_meanings_terminal':len(a[1]&b[1]),
                     'fully_expressible_in_other_terminal_inventory':overlaps,
                     'forms_first_proved_in_both':len(data[s].keys()&data[t].keys())})
    return {'scope':'postlock_description_only_not_H1_or_causal','seed_catalogues':q,'pair_compatibility':rows}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cohort');x=a.parse_args();print(json.dumps(audit(x.cohort),indent=2),flush=True)
