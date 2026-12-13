"""Post-ballot, nonvoting counts of already-recorded ordinary active law successes.
Read only small metadata prefixes after seals, not rules, programs, or raw state.
Do not estimate causal influence. No search, refits or evaluator calls.
"""
from pathlib import Path
from hashlib import sha256,file_digest
import gzip,json,time,resource
from collections import Counter
base=Path("../fkc116-machine/confirmatory")
proof=Path("fkc116/results/confirmatory_verification.json")
def inspect(s):
    p=base/str(s)
    f=p/"D.json.gz"
    with f.open("rb") as x:h=file_digest(x,"sha256").hexdigest()
    assert json.loads((p/"D.seal").read_bytes())==dict(bytes=f.stat().st_size,sha256=h)
    with gzip.open(f,"rb")as g:prefix=g.read(2<<20).decode("utf8",errors="replace")
    # The two top-level records precede the snapshot and serialized state.
    def field(k):
        marker='"'+k+'":'
        i=prefix.index(marker)
        assert '"state":' not in prefix[:i]
        return json.JSONDecoder().raw_decode(prefix,i+len(marker))[0]
    periods=field("periods");feed=field("feedback")
    assert sorted(map(int,periods))==list(range(321,333)) and set(feed)<=set(periods)
    totals=Counter();ex=[]
    for t,events in sorted(feed.items()):
        lo,hi,b,limit=periods[t]
        for event in events:
            assert event["period"]==int(t) and event["trace"]
            y=event["resolved_eid"];assert 0<=y<limit
            kind=event["resolution_kind"];assert kind in ("cached_shortcut","uncached_rewrite_exec")
            totals[kind]+=1
            if kind=="cached_shortcut":continue
            n=event["rw_intermediate_new_bank"]
            totals["fresh_subcalls"]+=n
            if n:totals["any_fresh_subcall"]+=1
            if y>=b:totals["resolved_since_period_open"]+=1
            if n and y>=b:
                totals["overlap"]+=1
                k=event["rw_intermediate_evals"]
                if k==1:totals["one"]+=1
                if event["used_derived_or_revised_law"]:totals["derived_or_revised"]+=1
                if len(ex)<3:ex.append(dict(period=int(t),root=[event["fi"],event["ai"]],value=y,bank_at_open=b,computed=k,created=n,steps=len(event["trace"])))
    return dict(seed=s,original_member_sha256=h,counts=totals,examples=ex)
if __name__=="__main__":
    start=time.process_time()
    name="POST_BALLOT_ORDINARY_LOG_ONLY"
    sample=[inspect(s)for s in (92113,92123,92131,92143,92153)]
    print(json.dumps(dict(label=name,voting=False,closed_sha256=sha256(proof.read_bytes()).hexdigest(),observed=sample,cpu_s=time.process_time()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
