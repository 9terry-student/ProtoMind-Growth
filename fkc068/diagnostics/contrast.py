"""Find one literal pre-existing source and one real new proof as separate descriptive examples.
This audit never alters or supports the locked H1 verdict.
"""
import gzip,json,sys
from pathlib import Path
from fkc053.verify import equation,kpair,need
from fkc053 import lambda_check as L
from fkc054.run import checksum
from fkc057.transfer import tools
from fkc063.ancestry import reviews
from fkc064.algebra import foundational,independent_has,match
from fkc064.assay import verify_receipt
from fkc064.census import track
from fkc065.assay import prepared
from fkc065.ground import Ledger,unary
from fkc068.bank import verified_bank
from fkc068.run import plan_for
from fkc068.source import histories,operational
from collections import Counter

def fname(t):return f'shared-P{t:02d}'
def begin(s):
    p=plan_for('confirmatory');s=int(s)
    prev,h=operational(p,s); old=prev['final_checkpoint'];dates=p['blocks'];d=Path('../fkc068-confirm')/str(s)
    q=json.loads((Path('../fkc068-confirm-review')/f'{s}.json').read_bytes())['lineages'][0]
    receipts=json.loads((Path('../fkc068-confirm-pack')/f'{s}.json').read_bytes())['members']
    def raw(t,kind):
        n=f'{fname(t)}.{kind}.json.gz'; path=d/n
        need(checksum(path)==receipts[f'{s}/{n}'],'unbound diagnostic')
        return json.loads(gzip.decompress(path.read_bytes()))
    snaps={p['boundary']:old}; traces=[]
    for t in dates:
        snaps[t]=raw(t,'checkpoint')['final_checkpoint'];traces.append(raw(t,'trace'))
    led=Ledger(snaps,[p['boundary'],*dates]);ks=tools(led.core,led.tools);past=histories(p,s)
    book,aliases,tag,term=track(past,traces,old,ks,p)
    anchor,_=verified_bank(p,s,prev);a={tag(x['law']['key']):x for x in anchor['anchors']}
    base=tuple(x['term'] for x in foundational(L.tool_terms(led.core,led.tools),aliases))
    considered=Counter();result={}
    for t,rel,call,cy in reviews(traces):
        eligible=set(cy['carried_in_keys'])&{kpair(r) for f in ('red','bal') for r in call['context'][f]}
        for e in call['events']:
            o=book['generalizers'].get(tag(e['key']))
            if not o or o['lane']!='expand' or o['period']!=t or o['ordinal']!=e['ordinal'] or not unary(o['key']):continue
            oldp={tag(x['key']):x for x in book['old_bank'][t]}
            parents=[kpair(x) for x in e['evidence'].get('parent_laws',[])]
            ix=next((i for i,k in enumerate(parents) if k in eligible and tag(k) in oldp and tag(k) not in a),None)
            if ix is None:continue
            pkey=parents[ix];raw_parent=oldp[tag(pkey)]
            z=term(o['key']);basis=(*base,*(term(h['key']) for h in oldp.values()))
            if any(match(h,z) is not None for h in basis):continue
            if prepared(led,o,considered) is not True or prepared(led,{'key':pkey},considered) is not True:continue
            need(all(not independent_has(h,z) for h in basis),'old one-law instance')
            verify_receipt(o,tag,past,traces,old)
            result={'seed':s,'first_checked_example_outside_anchors':o,'earlier_actual_checked_parent':raw_parent,'exact_parent_key':pkey,'parent_role':ix,'foundation_plus_earlier_explicit_proof_count':len(basis),'consumer_active_review_trajectory':[[u,tag(o['key']) in {tag(k) for k in x['active_out_keys']}] for u,_,_,x in reviews(traces) if u>=t], 'initial_anchor_count':len(a),'scope':'postlock_descriptive_illustration_only_not_H1'}
            return result
    return {'seed':s,'initial_anchor_count':len(a),'scope':'postlock_descriptive_illustration_only_not_H1','example':'no qualifying contrast in this lineage'}
if __name__=='__main__':print(json.dumps(begin(sys.argv[1]),indent=2),flush=True)
