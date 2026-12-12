"""Independently certify the primary transport result before any future native acquisition."""
import argparse,json
from pathlib import Path
from fkc053.verify import need
from fkc054.run import checksum
from fkc058.run import write
from .assay import verify_priors
from .run import plan_for
from .source import ROOT,BASE,histories,operational


def open_bank(p):
    f=ROOT/'results'/f"{p['cohort']}_transport_bank.json"; d=json.loads(f.read_bytes())
    r=ROOT/'registry'/(p['cohort'].upper()+'.json')
    need(d['cohort']==p['cohort'] and d['source_exact_commit']==BASE and d['registry_sha256']==checksum(r)
         and [x['seed'] for x in d['lineages']]==p['seeds'] and d['certificates']==sum(len(x['prior_transports']) for x in d['lineages'])
         and d['positive_lineages']==[x['seed'] for x in d['lineages'] if x['prior_transports']], 'wrong exact registered transport bank')
    return d,checksum(f)


def certify(cohort):
    p=plan_for(cohort); x,h=open_bank(p); out=[]; r=ROOT/'results'/f'{cohort}_prior_certification.json'
    need(not r.exists(),'do not replace original pre-future independent transport report')
    for a in x['lineages']:
        s=a['seed']; o,sha=operational(p,s)
        need(sha==a['source_checkpoint_sha256'] and o['state_digest']==a['source_state_digest'],'wrong exact prior native state')
        n=verify_priors(o['final_checkpoint'],histories(p,s),p,a)
        out.append({'seed':s,'prior_boundary':p['boundary'],'source_checkpoint_sha256':sha,'certified':n})
        print('independent pre-future transport certificate verification',s,n,flush=True)
    z={'status':'PASSED','cohort':cohort,'transport_bank_sha256':h,'lineages':out,'certificates':sum(a['certified'] for a in out),
       'positive_lineages':[a['seed'] for a in out if a['certified']],
       'scope':'primary_inequality_proof_before_any_future_execution'}
    need(z['certificates']==x['certificates'] and z['positive_lineages']==x['positive_lineages'],'primary verifier disagreed with prospective transport bank')
    write(r,z);print(z,flush=True)


def verified(p,s,source,sha):
    z,h=open_bank(p); a,=(q for q in z['lineages'] if q['seed']==s)
    f=ROOT/'results'/f"{p['cohort']}_prior_certification.json"; c=json.loads(f.read_bytes()); q,=(x for x in c['lineages'] if x['seed']==s)
    need(c['status']=='PASSED' and c['cohort']==p['cohort'] and c['transport_bank_sha256']==h and a['source_checkpoint_sha256']==sha
         and q['source_checkpoint_sha256']==sha and a['source_state_digest']==source['state_digest']
         and q['certified']==len(a['prior_transports']),'primary independent certification was not sealed on exact original input')
    return a,h,q['certified']


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('cohort',choices=('pilot','confirmatory'));x=a.parse_args();certify(x.cohort)
