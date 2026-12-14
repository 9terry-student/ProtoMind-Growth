export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 LC_ALL=C.UTF-8; nice -n 19 /usr/bin/python3 -BS - <<'PY'
"""Offline pre-test after the external strict and physical handoff."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import os,json,sys,platform,zlib,ctypes,shutil,subprocess as sp,resource
assert __debug__ and sys.platform=='linux' and sys.version_info[:3]==(3,13,5) and zlib.ZLIB_RUNTIME_VERSION=='1.3.1' and platform.machine()=='x86_64'
assert ctypes.CDLL("libzstd.so.1").ZSTD_versionNumber()==10507 and b'v1.5.7' in sp.check_output(['zstd','--version'])
assert os.getenv('PYTHONHASHSEED')=='0' and os.getenv('OMP_NUM_THREADS')=='1' and sys.dont_write_bytecode
assert sys.gettrace() is None and not sys.getprofile()
assert resource.getrlimit(resource.RLIMIT_AS)[1] in (-1,) or resource.getrlimit(resource.RLIMIT_AS)[1]>=3200*1024*1024
assert resource.getrlimit(resource.RLIMIT_CPU)[1] in (-1,) or resource.getrlimit(resource.RLIMIT_CPU)[1]>=1502
W=Path.cwd();OLD=W/'A3-owner-custody/130';S=W/'A3-owner-custody/131';A132=W/'A3-owner-custody/132'
L=W/'A2-research-continuity/Lab';A=W/'A2-preservation-128'
def pin(p,exp):
 b=p.read_bytes();assert sha256(b).hexdigest()==exp and not p.is_symlink() and p.is_file()
 return json.loads(b)
def used(p):
 seen=set();u=0
 for x in p.rglob('*'):
  if x.is_file() and not x.is_symlink():
   st=x.stat()
   if st.st_ino not in seen:u+=st.st_blocks*512;seen.add(st.st_ino)
 return u
def git(*a):return sp.check_output(['git',*a],cwd=L)
assert not git('status','--porcelain','--untracked-files=all') and not git('remote')
assert git('rev-parse','HEAD','HEAD^{tree}','HEAD:protomind_core').decode().splitlines()==['fe7f10128d9dff2f071bafdcecd15eddeefb0b0e','f6d0ee49eeecfa7dd8ff65b531d411e642d5b43f','dd1e3f572f408dff9a76d6fb5723de435820b9b5']
assert sha256(git('ls-files','--stage','-z')).hexdigest()=='d4e1119cdcb780090abdd21bd6ac2ffdc6374ac8e51b26609ce75760d8448318'
A133=W/'A3-owner-custody/133'
p132=pin(A132/'returned-receipt-final/FKC-132_FINAL_VERIFIED_RESUME.json','77e8bcce47a20c7fe77b9339ba4bd9d9c5addf9dfe44f96a28bc891dcf7e0d1f')
assert p132['state']=='FINAL_VERIFIED_OWNER_PRIVATE_SCIENCE_INCOMPLETE' and p132['external_report_absent'] and not p132['confirmatory_lock'] and not p132['independent_science_reproduction']
assert p132['registration_type']=='PILOT_ONLY' and p132['bundle']['sha256']=='737e3aa305b8adf9e0b19df42043cebf8b41ded80649d9daf038f6c0d4ff02cb'
A134=W/'A3-owner-custody/134'
p133=pin(A133/'returned-receipt-final/FKC-133_FINAL_VERIFIED_RESUME.json','277d649148f3e3b2b9848a2fe9f03b51ab25a4b17b4e122d8fcde6f138f68ec6')
assert p133['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY' and p133['parent']==p132['commit'] and p133['bundle']['sha256']=='ae50b39101d3185d2438ef02e7c4fb9495ea8e40c2e2fc5a0bed31e8c881b4c1'
A135=W/'A3-owner-custody/135'
p134=pin(A134/'returned-receipt-final/FKC-134_FINAL_VERIFIED_RESUME.json','e4ff0fb5c59f06c82426e769fddab0bc5abbce2625cdfb30e009fc97d5317b96')
assert p134['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY' and p134['parent']==p133['commit'] and p134['bundle']['sha256']=='1ac0f5507d38d4766d49847a49f70d6c9c169044e40f55684ebc1c961e4437bc'
p135=pin(A135/'returned-receipt-final/FKC-135_FINAL_VERIFIED_RESUME.json','30934c210545587478b56238f1fb84c3c81ad38031a855f34f83bc978b29a3ef')
assert p135['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY' and p135['parent']==p134['commit'] and p135['bundle']['sha256']=='a87716312cebfff74723671827ba7ab4dbe26bcf0cce19588da84f4648e46b73'
A136=W/'A3-owner-custody/136'
p136=pin(A136/'returned-receipt-final/FKC-136_FINAL_VERIFIED_RESUME.json','2db2113b143fd9285078af406d44f8d073e7e515693fa016789546d39bca192b')
assert p136['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY' and p136['parent']==p135['commit'] and p136['bundle']['sha256']=='788dc5bebc893ae8e107912673e5e0879e01868ca21c78401e835fd85164e6a9'
A137=W/'A3-owner-custody/137'
e=pin(A137/'returned-receipt-final/FKC-137_FINAL_VERIFIED_RESUME.json','250ad0cdb58b8c674733e7ac7be8aaba2482ee55ddecd0539f917eaa4b7aa940')
assert e['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY' and e['parent']==p136['commit']
assert e['restored_independent_Git_audit']['full_index_sha256']==sha256(git('ls-files','--stage','-z')).hexdigest()
assert e['bundle']['sha256']=='8be2709114d8aaabfc41e12b1871fe952492c150f1fe29cd1d46607c99e1e8d8' and e['bundle']['bytes']==7820871
M=A137/'final-fe7f10128d9d/independent-returned.git';assert M.is_dir() and not M.is_symlink()
alist=(M/'objects/info/alternates').read_text().splitlines()
assert len(alist)==len(set(alist))==18 and all('Lab' not in a and Path(a).is_dir() for a in alist)
r='refs/heads/'+e['branch'];assert e['branch']==git('branch','--show-current').decode().strip()
assert sp.check_output(['git','--git-dir='+str(M),'rev-parse',r,r+'^{tree}',r+':protomind_core'])==git('rev-parse','HEAD','HEAD^{tree}','HEAD:protomind_core')
f137=pin(L.parent/'fkc137-machine/final-frozen.json','e7fbefa3c586461ad96f769bf91f63cbbebc2b4e1941ea7923fa63327f3887e9')
assert len(f137['files'])==74 and f137['commit']==e['commit']==git('rev-parse','HEAD').decode().strip()
assert sum(v['bytes'] for v in f137['files'].values())==8794722
n137=pin(A137/'FKC-137_D_NATIVE_CARDS.json','2d108619b5fe69ab5e839c229936d4d77aa873d864c996d4966470848c23ecad')
j137=pin(A137/'FKC-137_D_JOINT_CARDS.json','b6c147a25a1b6835043584d61737195193a84efaeaa79f7cbf241b5fa1f186af')
assert n137==e['embedded_native_cards'] and j137==e['embedded_joint_cards'] and set(n137['cases'])==set(j137['cases'])==set(map(str,range(1370001,1370007)))
for s,t in n137['cases'].items():
 jv=j137['cases'][s]
 assert t['terminal']['seed']==int(s) and t['terminal']['period']==32 and jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert 0<t['raw']<=11877312 and 0<jv['full']['bytes']<=527662 and t['physical']['bytes']<=1499470
 assert t['physical']['bytes']<64<<20 and t['logical_zip']['bytes']<64<<20 and t['member']['bytes']<64<<20
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20) <= (329<<20)
stop=pin(L/'fkc132/results/UNASSESSED.json','dacae41a65fa4eea5fea7b43be8eea9a483dde660cdc086429cd98512ca17a2d')
assert not stop['votes'] and not stop['started'] and len(stop['decisions'])==12 and set(stop['decisions'].values())=={'INCOMPLETE'}
# No reading of a prior actor or pilot report. The old stop is a custody fact only.
c=pin(S/'returned-receipt-final/FKC-131_FINAL_VERIFIED_RESUME.json','595657ad797795ba0753a8c51fe2151b25ef35a62bc20def15360237e78bd036')
I=S/'final-f663decbbf29/independent-returned.git';assert I.is_dir() and not I.is_symlink()
assert not any('Lab' in v for v in (I/'objects/info/alternates').read_text().splitlines())
ref='refs/heads/'+c['branch'];assert c['commit']==p132['parent'] and c['bundle']['sha256']=='93d8748cb6306503a79e84224e642bdae3805df755460c3e248d76d0b1aeea5e'
assert sp.check_output(['git','--git-dir='+str(I),'rev-parse',ref,ref+'^{tree}',ref+':protomind_core'])==git('rev-parse',ref,ref+'^{tree}',ref+':protomind_core')
n=pin(S/'FKC-131_D_NATIVE_CARDS.json','0957e31281ff8faecbf2203b420b4e30c3558ba6249404b6e9916629a267f632')
j=pin(S/'FKC-131_D_JOINT_CARDS.json','69719677d69822bc82a139b6b7117b8039003216de1af8ff9154cfa14eac144a')
k=pin(OLD/'FKC-130_D_JOINT_CARDS.json','120c5bd7dc78b064a78ddafce5273e5854ad54dbd2891f532b6309ce6b261bce')
f=pin(L.parent/'fkc131-machine/final-frozen.json','7f4ae7fb2e96e5d46c84eb57d3f1b7aaec6fd89a464ecf2f61aa685816064327')
assert sum(x['bytes'] for x in f['files'].values())==32486598 and c['commit']==f['commit']==git('rev-parse',ref).decode().strip()
for fkey,lk in [('current_direct_cards','NATIVE'),('current_joint_cards','JOINT')]:
 p=S/('FKC-131_D_'+lk+'_CARDS.json')
 assert sha256(p.read_bytes()).hexdigest()==c[fkey]['sha256'] and p.stat().st_size==c[fkey]['bytes']
assert c["embedded_native_cards"]==n and c["embedded_joint_cards"]==j
assert n['cases'].keys()==j['cases'].keys()==k['cases'].keys()=={'92009','92113','92123','92131','92143','92153'}
assert '__debug__' in (L/'fkc131/source.py').read_text()
dmax=0;jmax=0;maxzip=0;incoming=[];LIMIT=256<<20
for s,r in n['cases'].items():
 v=j['cases'][s];old=k['cases'][s]
 assert v['begin']==old['end'] and v['end']==r['terminal']['period']==(388 if s=='92009' else 468)
 assert v['frames'][:9]==old['frames'] and len(v['frames'])==11 and v['prefix_sha256']==old['prefix_sha256'] and v['prior_pin']==old['prior_pin']
 assert v['tip']==r['terminal']['formation_head']
 assert r['physical']['bytes']<64<<20 and r['logical_zip']['bytes']<64<<20 and r['member']['bytes']<64<<20
 assert 2*r['logical_zip']['bytes']+r['physical']['bytes']+(64<<20)+(32<<20) <= (329<<20)
 D=r['raw'];J=v['full']['bytes'];packet=D-v['wire']['bytes']+J+65536
 assert all(0<x<=LIMIT for x in (D,J,packet))
 dmax=max(dmax,D);jmax=max(jmax,J);maxzip=max(maxzip,r['physical']['bytes'])
 incoming.append([s,D,J,packet])
# Verify absent reserved seeds and stage. The old failed test is a negative
# control for admission, not a route to read any state into a new learner.
assert dmax==58467730 and jmax==216490428 and maxzip==4763686
assert jmax + 3*8*1600000 + 16000000 == 270890428 > LIMIT
assert not (L.parent/'fkc138-machine').exists() and not (L/'fkc138').exists()
assert sp.run(['git','show-ref','--verify','--quiet','refs/heads/research/protomind-fkc-138-matched-return-paths'],cwd=L).returncode==1
a=sp.run(['git','grep','-nIE',r'138000[1-6]', 'HEAD','--','fkc*/registry/*.json'],cwd=L,stdout=sp.PIPE)
assert a.returncode==1 and not a.stdout
# Only aggregate historical feasibility records and static numerical settings.
def fixed(name,digest):
 b=git('show','HEAD:'+name);assert sha256(b).hexdigest()==digest;return json.loads(b)
catalog=fixed("fkc045/registry/PROTOCOL.json","8ca0d3e23245bad522fd8f07f9b2c028ccc1ed1fc61e3f0e6bfb9a1bb609b1f4")
cfg=json.loads('{"charge_theory_to_budget":false,"coherent_gate_witness_sample":32,"endo_lgg_bucket_cap":80,"endo_max_lift_vars":4,"endo_max_pat_size":11,"endo_max_tree_leaves":7,"endo_min_erase_support":3,"endo_min_lgg_support":2,"endo_min_shared_support":2,"endo_subsumption_max_steps":4,"expand":true,"extract_mode":"compact_rel","flush_final_batch":true,"hindsight_backoff_weights":{"goal_sig":3,"marginal":1,"stack_sig":2,"stack_x_exact_goal":50,"stack_x_goal_sig":10},"hindsight_epsilon_explore":0.15,"hindsight_iter_decay":0.6,"hindsight_update_every_eps":128,"horizon":9,"limits":{"max_allocs":1200,"max_arity":6,"max_canon_tree":1200,"max_lambda_depth":12,"max_steps":400,"max_visits":4800},"max_consec_cached_eps":20000,"online_eval_uncached_rewrite":true,"online_law_max_tools_2var":12,"online_law_max_tools_3var":8,"online_revision_max_observed_terms":400,"online_revision_phase2_enable_cm":false,"online_revision_phase2_max_cands":200,"online_revision_phase2_max_nodes":18,"online_revision_phase2_max_term_size":14,"online_revision_phase2_short_steps":2,"online_revision_rw_steps":6,"online_revision_verify_max_depth":512,"online_revision_verify_max_ops":500000,"online_revision_verify_max_steps":6000,"online_rewrite_max_steps":4,"online_unified_max_rounds":1,"policy_mode":"survival","policy_prune_threshold":0.00001,"policy_retain":true,"policy_retain_decay":0.5,"tool_add_schedule":[4,4,4,4,4,4,4,4,4],"online_theory_mode":"coherent","coherent_gate":true,"coherent_delta":true,"coherent_schedule":true,"coherent_base_reconsider":true,"coherent_retention":"experience","online_revision_phase2_order":"largest_first","online_revision_enable_phase2":true,"periods":32,"allocs_per_period":22500,"law_refresh_periods":[4,8,12,16,20,24,28,32],"online_law_feedback":true,"law_feedback_source":"endogenous_unified"}')
assert cfg=={**catalog['core_config_fixed'],**{a:v for a,v in catalog['arms']['ERE'].items() if a not in ['provenance','role']},
"periods":32,"allocs_per_period":22500,"law_refresh_periods":list(range(4,33,4)),"online_law_feedback":True,"law_feedback_source":"endogenous_unified"}
p92=fixed('fkc092/registry/CONFIRMATORY.json','b459d3a27d45292b87f4d67586b78e2de970fc9590fb536cd1bc43dbf46b9e99')
assert [p92[a] for a in ['boundary','allocs_per_period','review_stride','periods']]==[0,22500,4,48]
# FKC-137 sealed resource and checkpoint metadata only. No trajectory reads or replay.
scope=fixed("fkc137/results/confirmatory_resource_and_scope.json","8245230f62dd7e10479288d9b7ff0e6a0b61f6ce1a6f8605aec47ea4dbe96bb6")
cost=fixed("fkc137/results/confirmatory_observed_cost.json","46c6b3ab460657904f08e6a6d3ed27fa6e918cabd4f88ebf904852be5c25f90f")
assert len(scope["all_original_boundaries"])==5 and all(d['D']['period']==32 and d['D']==n137['cases'][str(d['D']['seed'])]['terminal'] for d in scope["all_original_boundaries"])
assert not scope['reproduced'] and scope["arm_totals"]["D"]["episodes"]==170576
assert cost["summary"]["successes"]==cost["summary"]["complete"]==11 and not cost["summary"]["fault_or_incomplete"]
top_cpu=max(x["close"]["cpu_s"]for x in cost["measurements"]);top_mem=cost['summary']['external_peak_observed_tree_with_observer_kib']
assert top_cpu*4.4<1500 and top_mem*4.4<3200*1024
grow=lambda x:(11*x+9)//10
ledger={"domain_bytes":639817,"head_bytes":1786701}
assert max(grow(2*n) for n in ledger.values())<4000000
# Menu <= 38, at most 16 indirect targets per slate; also charge a second receipt.
q=999999999999
samp={'period':24,'ep':q,'step':5,'f':q,'before':q,'bank':q,'cut':20,'model':'f'*64,'guarded':False,'ordinary':38,
 'tests':[[q,38,38,'available','available','f'*64,False] for _ in range(16)],'W':q,'B':q,'lot':'W','chosen':38,'next':38,'total':1444}
second={'ticket':'f'*64,'period':24,'ep':q,'step':6,'f':q,'u':q,'ordinary':38,'chosen':38,'before':q,'bank':q}
sz=sum(len(json.dumps(dict(data=i,seal='f'*64),separators=(',',':'),sort_keys=True)) for i in (samp,second))
slates=grow(sz*64*8)
extra=4*64*5900+4*60000
assert slates+extra<4000000
maxzip=max(x['physical']['bytes']for x in n137['cases'].values())
assert maxzip==1499470
mem={}
for q,k0 in [('/proc/meminfo','MemAvailable:'),('/proc/vmstat','oom_kill ')]:
 mem[k0.strip(' :')]=next(int(x.split()[1])for x in Path(q).read_text().splitlines()if x.startswith(k0))
assert mem['MemAvailable']>8250000 and mem['oom_kill']==0
u=used(L/'.git');free=shutil.disk_usage(W).free
growth=3*32*1600000+16000000;initial=1<<20
prev=12652519424-12610498560;prev_s=8794722
zipplan=grow(4*maxzip);trans=15*zipplan+8000000
limits={'min_floor':4880000001,'plan_all_in':4624000000+grow(prev*4)+3*grow(prev_s*4)+2097152,
 'high_water_stress':4936307773,'prior_pre_return':prev,'frozen':prev_s,'plan_prior':grow(prev*4),'plan_stages_110':grow(prev_s*4),
 'extra':2097152,'trans':trans,'trans_floor':4380000000+2*trans,
 'primary_limit':500000000,'git_projection':u+trans,'projected_physical_largest':zipplan,
 'initial_state_max':initial,'head_growth_max':initial+growth+65536,'joint_growth_max':initial+growth,'limit':LIMIT}
assert max(limits['head_growth_max'],limits['joint_growth_max'])<=LIMIT
assert free>=max(limits['min_floor'],limits['plan_all_in'],limits['high_water_stress'],limits['trans_floor'])
assert u+trans<500000000 and trans<350000000 and max(used(L/'fkc137'),used(L/'fkc136'))<350000000 and grow(prev*4)<1600000000
assert not any(k.startswith('fkc') or k.startswith('protomind_core') for k in sys.modules)
doc=dict(utc=datetime.now(timezone.utc).isoformat(),memory=mem,limits=limits,
 system=dict(free=free,prior_stage=used(L/'fkc137'),local_index_and_git=u,margin=free-4380000000),
 metadata_note='Six native and joint cards bound to the original private receipt; no learner state imported.',
 feasibility=dict(commitment_max=sz,choice_count_limit=512,total_choice_commitments_stress=slates+extra,legacy_choice_bytes=slates,new_route_reserve=extra,prior_137_episodes=170576,
    preceding_ledger_bytes=ledger,prior_max_cpu_s=top_cpu,prior_max_peak_kib=top_mem,
    projected_cpu_s=4.4*top_cpu,projected_peak_kib=top_mem*4.4,projected_ledgers={k:grow(2*v) for k,v in ledger.items()}),
 continuity_precheck='LONG_TRAJECTORY_UNSTARTED',incoming_actor_histories=[],git_parent_only=e['commit'],prior_stage_132='PILOT_STOP_PRESERVED_NO_REPORT')
print(json.dumps(doc,separators=(',',':'),sort_keys=True))
PY
