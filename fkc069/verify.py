"""Independently replay exact native blocks and collect local open proof candidates."""
import argparse
from pathlib import Path
from time import process_time,perf_counter
from fkc047.observe import digest
from fkc053.verify import need
from fkc055.source import extend
from fkc055.verify import source_roles
from fkc058.run import write
from fkc063.replay import attest
from .assay import universe
from .run import plan_for
from .source import histories,operational


def report(dest,p,s):
    source,h=operational(p,s); snaps={p['boundary']:source['final_checkpoint']}
    cp=extend(source,p); tape=source_roles(source); logs=[]; reruns=[]
    ident={'cohort':p['cohort'],'seed':s,'plan_digest':digest(p),'fkc068_checkpoint_sha256':h}
    for period in p['blocks']:
        cp,row,tape,_,_,elapsed,receipt=attest(dest/str(s),ident,p,period,cp,tape,dest.with_name(dest.name+'-replay')/str(s))
        logs.append(row);snaps[period]=cp['final_checkpoint']
        reruns.append({'period':period,'verified_replay_sha256':receipt,'end_state_digest':cp['state_digest'],'cpu_s':elapsed})
    c=process_time(); result,*_=universe(histories(p,s),logs,snaps,p)
    rows=result['candidate_rows']; catalog={'scope':result['scope'],'review_census':result['review_census'],
        'historical_native_proofs':result['hist_proof_forms'],'candidate_count':len(rows),'candidate_digest':digest(rows),'candidates':rows}
    return {'status':'PASSED','cohort':p['cohort'],'seed':s,'verified_end':p['periods'],'end_state_digest':cp['state_digest'],
            'initial_checkpoint_sha256':h,'verified_replays':reruns,'local_catalogue':catalog,
            'acquisition':{'cpu_s':sum(q['acquisition']['cpu_s'] for q in logs),'wall_s':sum(q['acquisition']['wall_s'] for q in logs)},
            'catalogue_worker_cpu_s':process_time()-c,'peak_native_rss_kib':max(q['maxrss_process_kib'] for q in logs)}


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('cohort');a.add_argument('source',type=Path)
    a.add_argument('output',type=Path);a.add_argument('seed',type=int);x=a.parse_args()
    p=plan_for(x.cohort); need(x.seed in p['seeds'] and not x.output.exists(),'unexpected seed or existing exact verifier')
    c,w=process_time(),perf_counter(); z=report(x.source,p,x.seed)
    z['verify_process_cpu_s']=process_time()-c;z['verify_wall_s']=perf_counter()-w
    write(x.output,z)
    print('verified FKC-069 native first proof census',x.seed,z['local_catalogue']['scope'],flush=True)
