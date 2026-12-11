"""Validate exact per-world archives and compare all preregistered world pairs."""
import argparse
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile

from fkc047.observe import digest
from fkc053.verify import need
from fkc054.run import checksum
from fkc058.run import write
from .assay import certify_local
from .pairs import combine,possible
from .run import plan_for
from .source import histories,member,operational


def archive(path,r,p,s,end):
    need(path.stat().st_size==r['bytes'] and checksum(path)==r['sha256'],'wrong exact native archive')
    snaps={};logs=[]
    with ZipFile(path) as f:
        need(set(f.namelist())==set(r['members']) and len(f.namelist())==2*len(p['blocks']),'unexpected archive shape')
        for t in p['blocks']:
            a,b=(member(f,r,f'{s}/shared-P{t:02d}.{k}.json.gz')[0] for k in ('checkpoint','trace'))
            need(a['state_digest']==b['state_digest'] and a['end_period']==t,'invalid sealed native pair')
            snaps[t]=a['final_checkpoint'];logs.append(b)
    need(a['state_digest']==end,'native terminal was not independently replayed')
    return logs,snaps


def collect(p,reports,pack,dest):
    c=process_time();data={};roster={};receipts={}; tested={}
    for s in p['seeds']:
        a=json.loads((reports/f'{s}.json').read_bytes());r=json.loads((pack/f'{s}.json').read_bytes());x=a['local_catalogue']
        need(a['status']=='PASSED' and a['seed']==s and a['cohort']==p['cohort'] and a['verified_end']==p['periods'] and r['seeds']==[s]
             and [q['period'] for q in a['verified_replays']]==p['blocks'] and x['candidate_digest']==digest(x['candidates'])
             and x['candidate_count']==len(x['candidates']),'wrong authenticated replay output or incomplete local catalogue')
        data[s]=x['candidates'];roster[s]={**a,'local_catalogue':{k:v for k,v in x.items() if k!='candidates'},
                                          'original_verifier_sha256':checksum(reports/f'{s}.json')}
        receipts[s]=r
        f=pack/r['name'];archive(f,r,p,s,a['end_state_digest']);tested[s]=f
        keep=dest/f.name
        if not keep.exists():
            tmp=keep.with_suffix('.prepared');tmp.write_bytes(f.read_bytes());tmp.replace(keep)
        need(checksum(keep)==r['sha256'],'exact archive copy disagreed')
    pairs,wanted=possible(data);check={};older={}
    for s,laws in wanted.items():
        if not laws:
            check[s]={};older[s]={};continue
        o,h=operational(p,s);r=receipts[s]; a=roster[s]
        need(h==a['initial_checkpoint_sha256'],'mismatched native boundary watched by pair verifier')
        logs,snaps=archive(tested[s],r,p,s,a['end_state_digest']);snaps[p['boundary']]=o['final_checkpoint']
        check[s],older[s]=certify_local(histories(p,s),logs,snaps,p,laws)
    z=combine(data,pairs,check,older); M=len(z['maximum_disjoint_pair_witness'])
    z.update(status='PASSED',cohort=p['cohort'],complete=True,lineages=list(roster.values()),
             H1_status='PILOT_ONLY' if p['cohort']=='pilot' else 'SUPPORTED' if M>=p['positive_disjoint_pair_min'] else 'NOT_SUPPORTED')
    cpu={'native_workers_cpu_s':sum(a['acquisition']['cpu_s'] for a in roster.values()),
         'native_replay_workers_cpu_s':sum(x['cpu_s'] for a in roster.values() for x in a['verified_replays']),
         'local_catalogue_workers_cpu_s':sum(a['catalogue_worker_cpu_s'] for a in roster.values()),
         'cohort_pair_worker_cpu_s':process_time()-c,'raw_archives_bytes':sum(a['bytes'] for a in receipts.values()),
         'peak_native_rss_kib':max(a['peak_native_rss_kib'] for a in roster.values()),
         'native_verified_boundaries':[{'seed':s,'period':a['verified_end'],'state_digest':a['end_state_digest']} for s,a in roster.items()]}
    for suffix,x in (('verification',z),('archive_receipts',list(receipts.values())),('resource_and_scope',cpu)):
        f=dest/f'{p["cohort"]}_{suffix}.json';need(not f.exists(),'will not replace original cohort result');write(f,x)
    return {k:v for k,v in z.items() if k not in ('lineages','all_lineage_pairs')},cpu


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('cohort');a.add_argument('reports',type=Path)
    a.add_argument('pack',type=Path);a.add_argument('dest',type=Path);x=a.parse_args()
    print(collect(plan_for(x.cohort),x.reports,x.pack,x.dest),flush=True)
