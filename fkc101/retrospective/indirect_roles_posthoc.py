import json,resource,hashlib,sys,gzip,zipfile,os,time
from pathlib import Path
from fkc045 import verify as V
from fkc053 import lambda_check as L
from fkc076.retrospective.bounded_beta import Referee
resource.setrlimit(resource.RLIMIT_AS,(700*2**20,700*2**20));resource.setrlimit(resource.RLIMIT_CPU,(60,62))
clock=time.monotonic();base=Path('fkc101')
g=json.loads((base/'results/confirmatory_verification.json').read_bytes())
assert g['status']=='PASSED'and g['complete']
w=json.loads((base/'retrospective/witness.json').read_bytes())
seeds={z['seed']:z for z in g['lineages']}
S=[]
for r in w['records']:
 s=r['seed'];o=seeds[s]['binding'];name=str(s)+'/J.json.gz'
 incoming=[v for v in r['profile']if v['arm']=='J' and v['trace']['direct_roles']]
 if not incoming:continue
 with zipfile.ZipFile(base/'results'/o['name'])as z:part=z.read(name)
 assert hashlib.sha256(part).hexdigest()==o['members'][name]
 cp=json.loads(gzip.decompress(part))['state'];pg=cp['joint_review']['pages']
 assert (pg[-2]['period'],pg[-1]['period'])==(172,176)
 keys=L.tool_terms(cp,cp["online_theory"]["teids"]);first={}
 for page in pg:
  for i,ev in enumerate(page['receipts']):
   k=ev['child'];first.setdefault(min(k,"==".join(k.split("==")[::-1])),(page['period'],i))
 def earliest(k):return first[min(k,"==".join(k.split("==")[::-1]))]
 def check(k):
  a,b=[L.lower(V.J(q),keys)for q in V.parse_key(k)]
  assert Referee(5000000).full(a)==Referee(5000000).full(b)==L.norm(a)==L.norm(b)
 for v in incoming:
  for t,idx,link,p,sr in v['trace']['direct_roles']:
   assert sr=='MODIFY_SR_TO_SR' and t==172 and v['k']in p and len(p)>=2 and pg[-2]['receipts'][idx]['child']==link
   hit=any(link in lane for lane in pg[-2]['held'][:2])
   check(link);further=[]
   for j,it in enumerate(pg[-1]['receipts']):
    if link in it['parents']:
     check(it['child'])
     further.append([j,it['source'],earliest(it['child'])== (176,j),len(it['parents']),it['child'],it['parents']])
   S.append([s,earliest(v['k'])[1],idx,hit,link,further])
 del cp,pg,part
print(json.dumps(dict(data=S,wall=time.monotonic()-clock,cpu=time.process_time(),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
