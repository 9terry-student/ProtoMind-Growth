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
assert git('rev-parse','HEAD','HEAD^{tree}','HEAD:protomind_core').decode().splitlines()==['fff1acddb47c5da846b4fd84fede6ea181f6a114','7b381f705cf1d32f33a3356fc913048cd4e196bb','dd1e3f572f408dff9a76d6fb5723de435820b9b5']
assert sha256(git('ls-files','--stage','-z')).hexdigest()=='03ba9d68a54487f5e97300a134b6bc6f2036f8572cedb04459a2a29a2bfbfe5d'
e=pin(A132/'returned-receipt-final/FKC-132_FINAL_VERIFIED_RESUME.json','77e8bcce47a20c7fe77b9339ba4bd9d9c5addf9dfe44f96a28bc891dcf7e0d1f')
assert e['state']=='FINAL_VERIFIED_OWNER_PRIVATE_SCIENCE_INCOMPLETE' and e['external_report_absent'] and not e['confirmatory_lock'] and not e['independent_science_reproduction']
assert e['restored_independent_Git_audit']['full_index_sha256']==sha256(git('ls-files','--stage','-z')).hexdigest()
assert e['registration_type']=='PILOT_ONLY' and e['bundle']['sha256']=='737e3aa305b8adf9e0b19df42043cebf8b41ded80649d9daf038f6c0d4ff02cb' and e['bundle']['bytes']==1505790
M=A132/'final-fff1acddb47c/independent-returned.git';assert M.is_dir() and not M.is_symlink()
alist=(M/'objects/info/alternates').read_text().splitlines()
assert len(alist)==len(set(alist))==13 and all('Lab' not in a and Path(a).is_dir() for a in alist)
r='refs/heads/'+e['branch'];assert e['branch']==git('branch','--show-current').decode().strip()
assert sp.check_output(['git','--git-dir='+str(M),'rev-parse',r,r+'^{tree}',r+':protomind_core'])==git('rev-parse','HEAD','HEAD^{tree}','HEAD:protomind_core')
f132=pin(L.parent/'fkc132-machine/final-frozen.json','a26dde9aeab09e905efdb21039215efd15a94c729d48502274e65af36b01a403')
assert len(f132['files'])==61 and f132['commit']==e['commit']==git('rev-parse','HEAD').decode().strip()
stop=pin(L/'fkc132/results/UNASSESSED.json','dacae41a65fa4eea5fea7b43be8eea9a483dde660cdc086429cd98512ca17a2d')
assert not stop['votes'] and not stop['started'] and len(stop['decisions'])==12 and set(stop['decisions'].values())=={'INCOMPLETE'}
# No reading of a prior actor or pilot report. The old stop is a custody fact only.
c=pin(S/'returned-receipt-final/FKC-131_FINAL_VERIFIED_RESUME.json','595657ad797795ba0753a8c51fe2151b25ef35a62bc20def15360237e78bd036')
I=S/'final-f663decbbf29/independent-returned.git';assert I.is_dir() and not I.is_symlink()
assert not any('Lab' in v for v in (I/'objects/info/alternates').read_text().splitlines())
ref='refs/heads/'+c['branch'];assert c['commit']==e['parent'] and c['bundle']['sha256']=='93d8748cb6306503a79e84224e642bdae3805df755460c3e248d76d0b1aeea5e'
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
assert not (L.parent/'fkc133-machine').exists() and not (L/'fkc133').exists()
assert sp.run(['git','show-ref','--verify','--quiet','refs/heads/research/protomind-fkc-133-local-calculations'],cwd=L).returncode==1
a=sp.run(['git','grep','-nIE',r'133000[1-6]', 'HEAD','--','fkc*/registry/*.json'],cwd=L,stdout=sp.PIPE)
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
r92=fixed('fkc092/results/confirmatory_resource_and_scope.json','52410a4292f0e30af02b347695bc2bb33b7f7d35518ccb73b832c0834bfcded2')
assert len(r92['native_verified_boundaries'])==6 and all(t['period']==48 for t in r92['native_verified_boundaries'])
v92=fixed('fkc092/results/confirmatory_verification.json','7117c0a757dd37af752333374a2d888c6d371be0d56046102d3b58c4eb7f4593')
resources=[t['resource']for t in v92['lineages']]
cold32=max(x['memory']['C']['32']['bytes'] for x in resources)
assert cold32==3185823 and max(x['workers']['C']['peak_kib']for x in resources)==202132
resources=None; v92=None
g=git('show','HEAD:fkc131/results/confirmatory_verification.json')
r=[i['histories']['D']for i in json.loads(g)['lineages']]
assert sha256(g).hexdigest()=='c4490fc1ce223503f7322044aed58698e4ce8556a37b3fb35070eedb9487aac7'
assert len(r)==5 and all(d['scoped']['gates'][str(t)]['code']=='e209af72132c1eb84bf6f686ace09e55993d534798a5cef31e21516806b9e4af'for d in r for t in (460,464))
ledger={a:max(t[a]for t in r) for a in ('domain_bytes','twice_bytes')}
logs=[json.loads(line[6:]) for y in (L.parent/'fkc131-machine/logs').glob('run-confirmatory*.log') for line in y.read_text().splitlines() if line.startswith('CLOSE ')]
assert len(logs)==5 and all(t['exit']==0 for t in logs)
top_cpu=max(d['cpu_s']for d in logs);top_mem=max(d['peak_kib']for d in logs)
assert top_cpu*4.4<1500 and top_mem*1.1<3200*1024
grow=lambda x:(11*x+9)//10
assert max(grow(4*n) for n in ledger.values())<4000000
decisions=max(a['resource']['D']['decisions'] for a in json.loads(g)['lineages'])
assert decisions==1542
# Two 8-period windows. Stress over all uncached contacts, including primitives,
# self, all seven statuses available at maximum digest size. Allow 10% on top.
hmax=len(json.dumps(dict(cut=28,versions='f'*64,readings={k:['available','f'*64,False]for k in 'LSEUXOG'}),separators=(',',':'),sort_keys=True))
hstress=grow(2*decisions*hmax)
assert hstress<4000000 and hmax<=850
# Dedicated 4,000,000 B ceiling per new ledger, no relief from donor count.
mem={}
for q,k0 in [('/proc/meminfo','MemAvailable:'),('/proc/vmstat','oom_kill ')]:
 mem[k0.strip(' :')]=next(int(x.split()[1])for x in Path(q).read_text().splitlines()if x.startswith(k0))
assert mem['MemAvailable']>8250000 and mem['oom_kill']==0
u=used(L/'.git');free=shutil.disk_usage(W).free
growth=3*32*1600000+16000000;initial=1<<20
prev=13158367232-13018689536;prev_s=32486598
zipplan=grow(4*maxzip);trans=15*zipplan+8000000
limits={'min_floor':4880000001,'plan_all_in':4624000000+grow(prev*4)+3*grow(prev_s*4)+2097152,
 'high_water_stress':4936307773,'prior_pre_return':prev,'frozen':prev_s,'plan_prior':grow(prev*4),'plan_stages_110':grow(prev_s*4),
 'extra':2097152,'trans':trans,'trans_floor':4380000000+2*trans,
 'primary_limit':500000000,'git_projection':u+trans,'projected_physical_largest':zipplan,
 'initial_state_max':initial,'head_growth_max':initial+growth+65536,'joint_growth_max':initial+growth,'limit':LIMIT}
assert max(limits['head_growth_max'],limits['joint_growth_max'])<=LIMIT
assert free>=max(limits['min_floor'],limits['plan_all_in'],limits['high_water_stress'],limits['trans_floor'])
assert u+trans<500000000 and trans<350000000 and max(used(L/'fkc132'),used(L/'fkc131'))<350000000 and grow(prev*4)<1600000000
assert not any(k.startswith('fkc') or k.startswith('protomind_core') for k in sys.modules)
doc=dict(utc=datetime.now(timezone.utc).isoformat(),memory=mem,limits=limits,
 system=dict(free=free,prior_stage=used(L/'fkc132'),local_index_and_git=u,margin=free-4380000000),
 feasibility=dict(head_commitment_max=hmax,total_head_commitments_stress=hstress,reference8_max_contacts=decisions,cold92_c32_memory_max=cold32,cold92_c48_peak_max_kib=202132,cold92_verified_histories=6,prior_131_echoes=10,
   prior_131_log_sha256=sha256(g).hexdigest(),preceding_ledger_bytes=ledger,prior_max_cpu_s=top_cpu,prior_max_peak_kib=top_mem,
   projected_cpu_s=4.4*top_cpu,projected_peak_kib=top_mem*1.1,projected_ledgers={k:grow(4*v) for k,v in ledger.items()}),
 continuity_precheck='LONG_TRAJECTORY_UNSTARTED',incoming_actor_histories=[],git_parent_only=e['commit'],prior_stage_132='PILOT_STOP_PRESERVED_NO_REPORT')
print(json.dumps(doc,separators=(',',':'),sort_keys=True))
PY
