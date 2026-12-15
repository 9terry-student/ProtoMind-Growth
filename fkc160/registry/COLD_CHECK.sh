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
assert git('rev-parse','HEAD','HEAD^{tree}','HEAD:protomind_core').decode().splitlines()==['e1439b6e68a830225c736cb9a2c5fffbb0c82b21','0458669ec1e295dbfa919f9ec44b91dd251417d1','dd1e3f572f408dff9a76d6fb5723de435820b9b5']
assert sha256(git('ls-files','--stage','-z')).hexdigest()=='a4faf6253a54e1c7a31b1381674f3790aea837af8ffddea3b9e43dbf57bd35a7'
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
p137=pin(A137/'returned-receipt-final/FKC-137_FINAL_VERIFIED_RESUME.json','250ad0cdb58b8c674733e7ac7be8aaba2482ee55ddecd0539f917eaa4b7aa940')
assert p137['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY' and p137['parent']==p136['commit'] and p137['bundle']['sha256']=='8be2709114d8aaabfc41e12b1871fe952492c150f1fe29cd1d46607c99e1e8d8'
A138=W/'A3-owner-custody/138'
e=pin(A138/'returned-receipt-final/FKC-138_FINAL_VERIFIED_RESUME.json','b49280ff62f19e8f3a393a2ce99e73d93c90815cc86ab99d587cf7175fe2c5d9')
assert e['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY' and e['parent']==p137['commit']
assert e['restored_independent_Git_audit']['full_index_sha256']=='37bc7370eac8bf690703789259c7ccf8b8977b7cb7f123c7c6a6b218234d9cc9'
assert e['bundle']['sha256']=='4953265b2274355a8255c47730e066a5105c0966edf59ddd5c59d9e10b0ba1bd' and e['bundle']['bytes']==7783671
M=A138/'final-c7c4d4fb4177/independent-returned.git';assert M.is_dir() and not M.is_symlink()
alist=(M/'objects/info/alternates').read_text().splitlines()
assert len(alist)==len(set(alist))==19 and all('Lab' not in a and Path(a).is_dir() for a in alist)
r='refs/heads/'+e['branch'];assert e['branch']=='research/protomind-fkc-138-matched-return-paths'
assert sp.check_output(['git','--git-dir='+str(M),'rev-parse',r,r+'^{tree}',r+':protomind_core'])==git('rev-parse',r,r+'^{tree}',r+':protomind_core')
f138=pin(L.parent/'fkc138-machine/final-frozen.json','f8bd162ce79c26e94014687939405efa962049ff0c5b96943e192cdbf24ab600')
assert len(f138['files'])==74 and f138['commit']==e['commit']==git('rev-parse',r).decode().strip()
assert sum(v['bytes'] for v in f138['files'].values())==8956426
n138=pin(A138/'FKC-138_D_NATIVE_CARDS.json','484b91959395fbe5643988d0a7fbb7018a4cb903836e74f3274952511edf26b4')
j138=pin(A138/'FKC-138_D_JOINT_CARDS.json','ca052ebe2385313e8ab7a2a5dd0b88e9b354c42583b1673a7d0dfd9d0797d9ff')
assert n138==e['embedded_native_cards'] and j138==e['embedded_joint_cards'] and set(n138['cases'])==set(j138['cases'])==set(map(str,range(1380001,1380007)))
for s,t in n138['cases'].items():
 jv=j138['cases'][s]
 assert t['terminal']['seed']==int(s) and t['terminal']['period']==32 and jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert 0<t['raw']<=12975694 and 0<jv['full']['bytes']<=510649 and t['physical']['bytes']<=1685897
 assert t['physical']['bytes']<64<<20 and t['logical_zip']['bytes']<64<<20 and t['member']['bytes']<64<<20
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20) <= (329<<20)
A139=W/'A3-owner-custody/139'
j139=pin(A139/'returned-receipt-final/FKC-139_FINAL_VERIFIED_RESUME.json','63641f574452588ef1f5710327c2db990bfecadcf1ecc7a09d19eedf61da4eb7')
assert j139['state']=='FINAL_VERIFIED_OWNER_PRIVATE_SCIENCE_INCOMPLETE' and j139['parent']==e['commit']
assert j139['bundle']['sha256']=='92c86fd9666d160535360aea021ac43411b96e009a0a14f15ff6ee4cc29c4ee2' and j139['bundle']['bytes']==1551426
assert j139['commit']=='7105d407a56bd3d07bda7fb3568cdec1d1885fa5' and j139['tree']=='05be3eadfe90b6c81d5a4e3faef0a8f80bdc389a'
R139=A139/'final-7105d407a56b/independent-returned.git'
assert not R139.is_symlink() and R139.is_dir()
bases=(R139/'objects/info/alternates').read_text().splitlines()
assert len(bases)==len(set(bases))==20 and all('Lab' not in s and Path(s).is_dir() for s in bases)
r139='refs/heads/'+j139['branch']
assert j139['branch']=="research/protomind-fkc-139-recurrent-choices"
assert sp.check_output(['git','--git-dir='+str(R139),'rev-parse',r139,r139+'^{tree}',r139+':protomind_core'])==git('rev-parse',r139,r139+'^{tree}',r139+':protomind_core')
f139=pin(L.parent/'fkc139-machine/final-frozen.json','478002c638b033d9226b1a9f418afb06eec83d0669d1194a8046b0a4a627d0a4')
assert len(f139['files'])==66 and sum(v['bytes'] for v in f139['files'].values())==2416555 and f139['commit']==j139['commit']
s139=pin(L/'fkc139/results/STOP.json','9b8c14813f1a875b609eddf06272e69dd064c9478a7b55a8f937c1ec148433ee')
u139=pin(L/'fkc139/results/UNASSESSED.json','91466afdcbe0382bf4b65810368065ae1b8508ea3a08baa5fb5d034dacad728b')
assert s139['status']=='PILOT_COLLECTION_STOP' and s139['collector_exit']==1 and s139['collector_tallies']==0
assert not u139['votes'] and u139['measures'] is None and u139['denominator']==5 and u139['started']==[] and len(u139['decisions'])==12 and set(u139['decisions'].values())=={'INCOMPLETE'}
cost139=pin(L/'fkc139/results/pilot_observed_cost.json','b8e4484b45150e4004abe191339018ebc4b7afeeb5d911ad256389a2d7fef02f')
assert cost139['summary']['fault_or_incomplete']==['collect-pilot.log']
stop=pin(L/'fkc132/results/UNASSESSED.json','dacae41a65fa4eea5fea7b43be8eea9a483dde660cdc086429cd98512ca17a2d')
assert not stop['votes'] and not stop['started'] and len(stop['decisions'])==12 and set(stop['decisions'].values())=={'INCOMPLETE'}
# No reading of a prior actor or pilot report. The old stop is a custody fact only.
# Predecessor 140: documentary continuity only. Never load its trajectory or scores.
A140=W/'A3-owner-custody/140'
e140=pin(A140/'returned-receipt-final/FKC-140_FINAL_VERIFIED_RESUME.json','5f4d456ba9660f5a05543b7adfc059e13181aa36d36b2dcd4e5bb3a8e1c3cc17')
assert e140['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e140['commit']=='779deee866d0c78d30cdafe6e44411b6a6d6891c' and e140['tree']=='b6957b70eb2d235f2da70b10736edc673bc71289' and e140['parent']=='7105d407a56bd3d07bda7fb3568cdec1d1885fa5'
assert e140['bundle']['bytes']==7692369 and e140['bundle']['sha256']=='3314318785be51459ce6cf113c4915d17b158c3345a982c475c7ebd22480cf8d'
assert e140['restored_independent_Git_audit']['full_index_sha256']=='e48eb10ab9e06684bee9a88f31f918fe4ba9ae1f58542e1752f356a5678dc96f'
D140=A140/'final-779deee866d0/independent-returned.git'
alt140=(D140/'objects/info/alternates').read_text().splitlines()
assert len(alt140)==len(set(alt140))==21 and all('Lab' not in s and Path(s).is_dir() for s in alt140)
r140='refs/heads/'+e140['branch']
assert not D140.is_symlink() and D140.is_dir()
assert sp.check_output(['git','--git-dir='+str(D140),'rev-parse',r140,r140+'^{tree}',r140+':protomind_core'])==git('rev-parse',r140,r140+'^{tree}',r140+':protomind_core')
f140=pin(L.parent/'fkc140-machine/final-frozen.json','80646ecc1e2e44d98b11df3034bb9bcd970eebeb0a1992f7981f7275fb7fe737')
assert len(f140['files'])==86 and sum(v['bytes'] for v in f140['files'].values())==9410138 and f140['commit']==e140['commit']
for named,ref in [('NATIVE','fcd44889c266bf051b7f71515ae060d771a1add4f7308d9fc59025de1f7aef94'),('JOINT','022de3d7da4686826091c83ca22ab89fcc02d67b1c748caa0a80616c6e80ab6e')]:
 card=pin(A140/('FKC-140_D_'+named+'_CARDS.json'),ref)
 assert card==e140['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1400001,1400007))
n140=e140["embedded_native_cards"]
j140=e140["embedded_joint_cards"]
assert f140['commit']==git('rev-parse',r140).decode().strip()
for sid,t in n140['cases'].items():
 jv=j140['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc140=pin(L/'fkc140/results/confirmatory_resource_and_scope.json','29e870404fc8aefeba0b4f5f90b0c04690db45c46369dd1e66ca179421d309e5')
cost140=pin(L/'fkc140/results/confirmatory_observed_cost.json','bc1059240eb0c16c63733d99f57056ac6e2f2e02c8b25fb4aaf779ab8b4cedac')
assert not sc140['reproduced'] and len(sc140["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n140['cases'][str(d['D']['seed'])]['terminal']for d in sc140['all_original_boundaries'])
assert not cost140['summary']['fault_or_incomplete'] and cost140['summary']['successes']==11
assert e140["branch"]=="research/protomind-fkc-140-recurrent-bridges"
assert alt140==bases+[str(R139/'objects')]
# Predecessor 141: documentary continuity only. Never load its trajectory or scores.
A141=W/'A3-owner-custody/141'
e141=pin(A141/'returned-receipt-final/FKC-141_FINAL_VERIFIED_RESUME.json','8c81fc9d1fd375d20b2648f58a6eabd6b463b485064d283a1fd7c81523658e8a')
assert e141['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e141['commit']=='ce761ce6502c5451eab491028725e14d4ce8bdc5' and e141['tree']=='eb931abb950bff513d046ed4e6069d7920c82bf1' and e141['parent']=='779deee866d0c78d30cdafe6e44411b6a6d6891c'
assert e141['bundle']['bytes']==8864405 and e141['bundle']['sha256']=='21541294fb6a68049689017af667835a48e34d3de8ba5455df798750b17da446'
assert e141['restored_independent_Git_audit']['full_index_sha256']=='39faccef5437a96627bd73c4fe68e719c5e674cc84e72e90d071e62e299b82c1'
D141=A141/'final-ce761ce6502c/independent-returned.git'
alt141=(D141/'objects/info/alternates').read_text().splitlines()
assert len(alt141)==len(set(alt141))==22 and all('Lab' not in s and Path(s).is_dir() for s in alt141)
r141='refs/heads/'+e141['branch']
assert not D141.is_symlink() and D141.is_dir()
assert sp.check_output(['git','--git-dir='+str(D141),'rev-parse',r141,r141+'^{tree}',r141+':protomind_core'])==git('rev-parse',r141,r141+'^{tree}',r141+':protomind_core')
f141=pin(L.parent/'fkc141-machine/final-frozen.json','2e42d486babae227e2de3ab7f3690e946ff5f153b956a462384761087c14400e')
assert len(f141['files'])==86 and sum(v['bytes'] for v in f141['files'].values())==11946392 and f141['commit']==e141['commit']
for named,ref in [('NATIVE','5019518d7b5f77b3b4a859dedd2b76eefafcc38435de92ba73918d34abbdc34a'),('JOINT','40022783d76cd2b16da1c95dc22fadb04e1813998b5ce36912b748c5e74b5f54')]:
 card=pin(A141/('FKC-141_D_'+named+'_CARDS.json'),ref)
 assert card==e141['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1410001,1410007))
n141=e141["embedded_native_cards"]
j141=e141["embedded_joint_cards"]
assert f141['commit']==git('rev-parse',r141).decode().strip()
for sid,t in n141['cases'].items():
 jv=j141['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc141=pin(L/'fkc141/results/confirmatory_resource_and_scope.json','b68acaad309ea6733075c98fab2dc616108ac7be85f810fa37b34e1628589187')
cost141=pin(L/'fkc141/results/confirmatory_observed_cost.json','18c1e76e103f9bdc31505afe8c23c76a20eae1d317efd24b515442434f90e558')
assert not sc141['reproduced'] and len(sc141["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n141['cases'][str(d['D']['seed'])]['terminal']for d in sc141['all_original_boundaries'])
assert not cost141['summary']['fault_or_incomplete'] and cost141['summary']['successes']==11
assert e141["branch"]=="research/protomind-fkc-141-matched-bridges"
assert alt141==alt140+[str(D140/'objects')]
# Predecessor 142: documentary continuity only. Never load its trajectory or scores.
A142=W/'A3-owner-custody/142'
e142=pin(A142/'returned-receipt-final/FKC-142_FINAL_VERIFIED_RESUME.json','e9e90fafb28d77ddb75ace2fdec4c2d0994bdd98b74d7001c56c7fb90ab4f561')
assert e142['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e142['commit']=='25f0c5d6e7cc8444d43792b7a46d4c29f46dd27b' and e142['tree']=='3ed452464f0a23b44f2e533394df47ebe07ae510' and e142['parent']=='ce761ce6502c5451eab491028725e14d4ce8bdc5'
assert e142['bundle']['bytes']==9120207 and e142['bundle']['sha256']=='fc484d8424784146fc914d11a3851987ba31dc0d1d3fc53ecd801e58e649f575'
assert e142['restored_independent_Git_audit']['full_index_sha256']=='0f8b807a65947a97202852593180bfcf8e5e9c700638ff58790c8a48ff585c77'
D142=A142/'final-25f0c5d6e7cc/independent-returned.git'
alt142=(D142/'objects/info/alternates').read_text().splitlines()
assert len(alt142)==len(set(alt142))==23 and all('Lab' not in s and Path(s).is_dir() for s in alt142)
r142='refs/heads/'+e142['branch']
assert not D142.is_symlink() and D142.is_dir()
assert sp.check_output(['git','--git-dir='+str(D142),'rev-parse',r142,r142+'^{tree}',r142+':protomind_core'])==git('rev-parse',r142,r142+'^{tree}',r142+':protomind_core')
f142=pin(L.parent/'fkc142-machine/final-frozen.json','ae16d6b9d776caf8e0d835ea9af8fb63b2ad640c8f26266cc5eff6e41d3cd7bb')
assert len(f142['files'])==86 and sum(v['bytes'] for v in f142['files'].values())==14045356 and f142['commit']==e142['commit']
for named,ref in [('NATIVE','aa026ddd7dbff58c1c2ceb91662e9e08aab6ff023fc41494bc56c573c432ca83'),('JOINT','4a255db0b34d809299aba9abc2b5a6a09345a35b0ac6a41b1c3fdfda30cfb7e4')]:
 card=pin(A142/('FKC-142_D_'+named+'_CARDS.json'),ref)
 assert card==e142['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1420001,1420007))
n142=e142["embedded_native_cards"]
j142=e142["embedded_joint_cards"]
assert f142['commit']==git('rev-parse',r142).decode().strip()
for sid,t in n142['cases'].items():
 jv=j142['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc142=pin(L/'fkc142/results/confirmatory_resource_and_scope.json','1291820f4ead5bb30ac1583e739bb51543c7da4763bf53e80b589aa3cdad586b')
cost142=pin(L/'fkc142/results/confirmatory_observed_cost.json','b664bdad95ca46c7934d5cc3a072a01ab17eaf1f0c2337e978c901a18d79d493')
assert not sc142['reproduced'] and len(sc142["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n142['cases'][str(d['D']['seed'])]['terminal']for d in sc142['all_original_boundaries'])
assert not cost142['summary']['fault_or_incomplete'] and cost142['summary']['successes']==11
assert e142["branch"]=="research/protomind-fkc-142-choosing-receivers"
assert alt142==alt141+[str(D141/'objects')]
# Predecessor 143: documentary continuity only. Never load its trajectory or scores.
A143=W/'A3-owner-custody/143'
e143=pin(A143/'returned-receipt-final/FKC-143_FINAL_VERIFIED_RESUME.json','335692a82d27469d2e5b0a3ebc36f27fe812ea928c37e2cae87b4fb7e4692919')
assert e143['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e143['commit']=='03fe83df210a5c34eaf5f992dfcd44c4a096fbcc' and e143['tree']=='801ccd2a4d7d01f9c9f2e6cd3ebde6ff32350f9e' and e143['parent']=='25f0c5d6e7cc8444d43792b7a46d4c29f46dd27b'
assert e143['bundle']['bytes']==9584418 and e143['bundle']['sha256']=='c3637233a1a40bd95ce6028d649d3add77a5c58307ba0377da988f76f09f077a'
assert e143['restored_independent_Git_audit']['full_index_sha256']=='dde76e05695f8a778578c934666c4551646b1987230481aa3e8881dbeefd4e2d'
D143=A143/'final-03fe83df210a/independent-returned.git'
alt143=(D143/'objects/info/alternates').read_text().splitlines()
assert len(alt143)==len(set(alt143))==24 and all('Lab' not in s and Path(s).is_dir() for s in alt143)
r143='refs/heads/'+e143['branch']
assert not D143.is_symlink() and D143.is_dir()
assert sp.check_output(['git','--git-dir='+str(D143),'rev-parse',r143,r143+'^{tree}',r143+':protomind_core'])==git('rev-parse',r143,r143+'^{tree}',r143+':protomind_core')
f143=pin(L.parent/'fkc143-machine/final-frozen.json','79de80fa30f48c7726954175e1e8f3ede15e9d5b31ef76de28295ebaeb33a56f')
assert len(f143['files'])==86 and sum(v['bytes'] for v in f143['files'].values())==15397335 and f143['commit']==e143['commit']
for named,ref in [('NATIVE','86a141d4cbb12a9779ad99880dce168c6401df6c7895bd455be914f0aff65d34'),('JOINT','162d52ddd6ae662d0e548f6515c93f40e72c4e93c0a201b5bf26bfd7a14ac13d')]:
 card=pin(A143/('FKC-143_D_'+named+'_CARDS.json'),ref)
 assert card==e143['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1430001,1430007))
n143=e143["embedded_native_cards"]
j143=e143["embedded_joint_cards"]
assert f143['commit']==git('rev-parse',r143).decode().strip()
for sid,t in n143['cases'].items():
 jv=j143['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc143=pin(L/'fkc143/results/confirmatory_resource_and_scope.json','3d81dd633c9c18e3c9bf7ddce476245267076e063744937d3b9b529e9eb20ceb')
cost143=pin(L/'fkc143/results/confirmatory_observed_cost.json','38d01e93c76169fbb4a0748f55bcb16f80a1b20d8307ae87b46f66ba890a59e9')
assert not sc143['reproduced'] and len(sc143["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n143['cases'][str(d['D']['seed'])]['terminal']for d in sc143['all_original_boundaries'])
assert not cost143['summary']['fault_or_incomplete'] and cost143['summary']['successes']==11
assert e143["branch"]=="research/protomind-fkc-143-testing-applicability"
assert alt143==alt142+[str(D142/'objects')]
# Predecessor 144: documentary continuity only. Never load its trajectory or scores.
A144=W/'A3-owner-custody/144'
e144=pin(A144/'returned-receipt-final/FKC-144_FINAL_VERIFIED_RESUME.json','8e09b34acf72b0e16c2f06968b31979af53a6bd2e7f3a2e9c0553f1b2b37df60')
assert e144['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e144['commit']=='1b463c76f1049fb826097a81981726ce80049dac' and e144['tree']=='1ea8eea1cc1c1db9e8b8d028bd62022232ed25d2' and e144['parent']=='03fe83df210a5c34eaf5f992dfcd44c4a096fbcc'
assert e144['bundle']['bytes']==10011224 and e144['bundle']['sha256']=='35c50184f14604f34785a771ebbb2ecf38ee29c0afc0604b5ea4f1f9162f88bd'
assert e144['restored_independent_Git_audit']['full_index_sha256']=='022b50353f9df18b941fc8db4a8020f8e5d329423913e3e3075db8722fc5f5a9'
D144=A144/'final-1b463c76f104/independent-returned.git'
alt144=(D144/'objects/info/alternates').read_text().splitlines()
assert len(alt144)==len(set(alt144))==25 and all('Lab' not in s and Path(s).is_dir() for s in alt144)
r144='refs/heads/'+e144['branch']
assert not D144.is_symlink() and D144.is_dir()
assert sp.check_output(['git','--git-dir='+str(D144),'rev-parse',r144,r144+'^{tree}',r144+':protomind_core'])==git('rev-parse',r144,r144+'^{tree}',r144+':protomind_core')
f144=pin(L.parent/'fkc144-machine/final-frozen.json','dcf05267a4a5b112f6a8917e9da11b99b91f8a01798ec1334c22f67ebc3ead7d')
assert len(f144['files'])==86 and sum(v['bytes'] for v in f144['files'].values())==16399777 and f144['commit']==e144['commit']
for named,ref in [('NATIVE','85fa59981330ff5c7cd8cdd330f300bb9079d40c2c8533bb8366fcb3644aa7c9'),('JOINT','cbc3e43a38f33e000a86f54e3a9d775018ce00b48d2b34dd69c18286c26151a7')]:
 card=pin(A144/('FKC-144_D_'+named+'_CARDS.json'),ref)
 assert card==e144['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1440001,1440007))
n144=e144["embedded_native_cards"]
j144=e144["embedded_joint_cards"]
assert f144['commit']==git('rev-parse',r144).decode().strip()
for sid,t in n144['cases'].items():
 jv=j144['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc144=pin(L/'fkc144/results/confirmatory_resource_and_scope.json','3dd6ff634d61fa9759530f7aeb0cf07663541ceda6877e33f0ec51cc5c24d559')
cost144=pin(L/'fkc144/results/confirmatory_observed_cost.json','502ad18946d85f30c11de35b3a5b30a685a48f3b5e491e2fa3158415773d845b')
assert not sc144['reproduced'] and len(sc144["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n144['cases'][str(d['D']['seed'])]['terminal']for d in sc144['all_original_boundaries'])
assert not cost144['summary']['fault_or_incomplete'] and cost144['summary']['successes']==11
assert e144["branch"]=="research/protomind-fkc-144-revisiting-errors"
assert alt144==alt143+[str(D143/'objects')]
# Predecessor 145: documentary continuity only. Never load its trajectory or scores.
A145=W/'A3-owner-custody/145'
e145=pin(A145/'returned-receipt-final/FKC-145_FINAL_VERIFIED_RESUME.json','25438272eb24a6fa24ff88d2a43a6dc35db176777d2e7880253417d8b641ccdd')
assert e145['state']=='FINAL_VERIFIED_OWNER_PRIVATE_SCIENCE_INCOMPLETE'
assert e145['commit']=='317e1a47003b9304d8f9ad3db9dba056238caadc' and e145['tree']=='c151e34b8de246b3fa81cae0d48f51d19a28feab' and e145['parent']=='1b463c76f1049fb826097a81981726ce80049dac'
assert e145['bundle']['bytes']==1923727 and e145['bundle']['sha256']=='f53ee7fd8aa2fba86a9ca8634c2e983f447b316c2b53426f2fcf8ce792f08651'
assert e145['restored_independent_Git_audit']['full_index_sha256']=='41ce20b432e46e60f9cc9d551085d0096fbbe0ef88e8910edf64d832995c3d2c'
D145=A145/'final-317e1a47003b/independent-returned.git'
alt145=(D145/'objects/info/alternates').read_text().splitlines()
assert len(alt145)==len(set(alt145))==26 and all('Lab' not in s and Path(s).is_dir() for s in alt145)
r145='refs/heads/'+e145['branch']
assert not D145.is_symlink() and D145.is_dir()
assert sp.check_output(['git','--git-dir='+str(D145),'rev-parse',r145,r145+'^{tree}',r145+':protomind_core'])==git('rev-parse',r145,r145+'^{tree}',r145+':protomind_core')
f145=pin(L.parent/'fkc145-machine/final-frozen.json','1b34509b6907d7c5e2afeed17ca24f78a03a83ea437c5af63b7a8dd14a32d6d7')
assert len(f145['files'])==78 and sum(v['bytes'] for v in f145['files'].values())==2614922 and f145['commit']==e145['commit']
assert f145['commit']==git('rev-parse',r145).decode().strip()
assert sha256(git('ls-tree','-r',r145,'--','fkc145')).hexdigest()=='dfd91481103f51e2c325db0b29fac9a4271dacd8f271de2512df04d3d6639f1c'
s145=pin(L/'fkc145/results/STOP.json','5f5468c98002cd18833d74da61ec0054839715b1893522746e4e2d1ec3c45f56')
u145=pin(L/'fkc145/results/UNASSESSED.json','aec66e0902db42c990fad8d24edd5457607663e12dffcc4f3909b52ee3c3e6e6')
assert s145['status']=='PILOT_REPORT_STOP' and s145['report_exit']==1 and s145['report_saved']==False and s145['collect_attempts']==s145['collector_tallies']==0
assert s145['external_report_absent'] and not u145['votes'] and u145['measures'] is None and u145['denominator']==5 and u145['started']==[] and len(u145['decisions'])==12 and set(u145['decisions'].values())=={'INCOMPLETE'}
cost145=pin(L/'fkc145/results/pilot_observed_cost.json','6c779f18bc1bd6d985aee4aac337d589851719cb205742fec48c4d40eb43923c')
assert cost145['summary']['fault_or_incomplete']==['report-pilot-1450001.log'] and cost145['summary']['successes']==1
assert not (L/'fkc145/registry/CONFIRMATORY.json').exists()
assert e145["branch"]=="research/protomind-fkc-145-witness-omission"
assert alt145==alt144+[str(D144/'objects')]
A146=W/'A3-owner-custody/146'
e146=pin(A146/'returned-receipt-final/FKC-146_FINAL_VERIFIED_RESUME.json','b1c4fdb1e58c6d3388cfa18c05fea2f30b6fbe445c14cae6c27046c28031df60')
assert e146['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e146['commit']=='b3cc882502fb256260a2a8eb0f90a385a2c23788' and e146['tree']=='56ffea39a6e0cf65e5a1871378968b41355d4e08' and e146['parent']=='317e1a47003b9304d8f9ad3db9dba056238caadc'
assert e146['bundle']['bytes']==9354889 and e146['bundle']['sha256']=='c2e42434cb46ed1b4bb8225a86d43756d74e0cf35d4f79496e2e670e153bf568'
assert e146['restored_independent_Git_audit']['full_index_sha256']=='8c817b6d3eeb1b93ae9796491397ee8f3b293eb8dbca30c446cef479f83f26eb'
D146=A146/'final-b3cc882502fb/independent-returned.git'
alt146=(D146/'objects/info/alternates').read_text().splitlines()
assert len(alt146)==len(set(alt146))==27 and all('Lab' not in s and Path(s).is_dir() for s in alt146)
r146='refs/heads/'+e146['branch']
assert not D146.is_symlink() and D146.is_dir()
assert sp.check_output(['git','--git-dir='+str(D146),'rev-parse',r146,r146+'^{tree}',r146+':protomind_core'])==git('rev-parse',r146,r146+'^{tree}',r146+':protomind_core')
f146=pin(L.parent/'fkc146-machine/final-frozen.json','fce1697ea4b0f3c86971db61660b6b1a7b730be7e7449ea692512b02e5248535')
assert len(f146['files'])==88 and sum(v['bytes'] for v in f146['files'].values())==15747291 and f146['commit']==e146['commit']
for named,ref in [('NATIVE','8d62378fabefefd5167cd3d98ef09b38d8e0d2217334934ce52b0b02b450a633'),('JOINT','4d8f78a9493a5b566dfbf35e57120a2b24779d044a62cf1b66e8a254194c9198')]:
 card=pin(A146/('FKC-146_D_'+named+'_CARDS.json'),ref)
 assert card==e146['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1460001,1460007))
n146=e146["embedded_native_cards"]
j146=e146["embedded_joint_cards"]
assert f146['commit']==git('rev-parse',r146).decode().strip()
for sid,t in n146['cases'].items():
 jv=j146['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc146=pin(L/'fkc146/results/confirmatory_resource_and_scope.json','b2bec060fdffbb4ade4967aba8d6077804719d92da6faea817aafcbbeb5927e7')
cost146=pin(L/'fkc146/results/confirmatory_observed_cost.json','850b855d85c0b5e8150de1ead7cc0027bf6587284d741eb62a2b30c601134e5d')
assert not sc146['reproduced'] and len(sc146["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n146['cases'][str(d['D']['seed'])]['terminal']for d in sc146['all_original_boundaries'])
assert not cost146['summary']['fault_or_incomplete'] and cost146['summary']['successes']==11
assert e146["branch"]=="research/protomind-fkc-146-matched-witnesses"
assert alt146==alt145+[str(D145/'objects')]
A147=W/'A3-owner-custody/147'
e147=pin(A147/'returned-receipt-final/FKC-147_FINAL_VERIFIED_RESUME.json','be961e5a53ddea3b1b05a568e8d3191a25748893cd73990a0c900a7baf3d923e')
assert e147['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e147['commit']=='e0945a5952c529d7f5e378abd904f92400ed1f87' and e147['tree']=='8267b1fe8e95ca2c8176c7439591ed8472283a1c' and e147['parent']=='b3cc882502fb256260a2a8eb0f90a385a2c23788'
assert e147['bundle']['bytes']==9636642 and e147['bundle']['sha256']=='8c99da3bd693c52d276a42dee84c986d4d09f837162c7bddcfb5c43565e2bc92'
assert e147['restored_independent_Git_audit']['full_index_sha256']=='288d5fb5e6b277363329a630f6b24e3c64c084c60d95dec0f2bacee2f8978d47'
D147=A147/'final-e0945a5952c5/independent-returned.git'
alt147=(D147/'objects/info/alternates').read_text().splitlines()
assert len(alt147)==len(set(alt147))==28 and all('Lab' not in s and Path(s).is_dir() for s in alt147)
r147='refs/heads/'+e147['branch']
assert not D147.is_symlink() and D147.is_dir()
assert sp.check_output(['git','--git-dir='+str(D147),'rev-parse',r147,r147+'^{tree}',r147+':protomind_core'])==git('rev-parse',r147,r147+'^{tree}',r147+':protomind_core')
f147=pin(L.parent/'fkc147-machine/final-frozen.json','c779340a9fb9011c7387734792fcb552a3a3317df39e5425bcc3311a5e32a438')
assert len(f147['files'])==90 and sum(v['bytes'] for v in f147['files'].values())==15896438 and f147['commit']==e147['commit']
for named,ref in [('NATIVE','ea179594086eec1247dfd6231a3626fa7505075189bc6c65c9362aa48dd50b72'),('JOINT','f81e3a061f0619bf6fde33276f68b68d625d3a2e1c74e56342f34938402e68e4')]:
 card=pin(A147/('FKC-147_D_'+named+'_CARDS.json'),ref)
 assert card==e147['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1470001,1470007))
n147=e147["embedded_native_cards"]
j147=e147["embedded_joint_cards"]
assert f147['commit']==git('rev-parse',r147).decode().strip()
for sid,t in n147['cases'].items():
 jv=j147['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc147=pin(L/'fkc147/results/confirmatory_resource_and_scope.json','5a87498543c3ce0db5b0c799ed732b09836b013b2a719fce33d3af70ca849656')
cost147=pin(L/'fkc147/results/confirmatory_observed_cost.json','f181d0c9a80742f0952bfb1aced7ec85e9cf3f1415a9a6908574cb431da621fc')
assert not sc147['reproduced'] and len(sc147["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n147['cases'][str(d['D']['seed'])]['terminal']for d in sc147['all_original_boundaries'])
assert not cost147['summary']['fault_or_incomplete'] and cost147['summary']['successes']==11
assert e147["branch"]=="research/protomind-fkc-147-full-reference"
assert alt147==alt146+[str(D146/'objects')]
# 148 records Git chronology only. There was NO accepted independent calibration custody exit.
A148=W/'A3-owner-custody/148'
e148=pin(A148/'returned-receipt-final/FKC-148_PARTIAL_CUSTODY.json','aab01bb3b3ab91ee58bc61cdcb46fcb8ce365bd01008ad1e7e715e2b984d039f')
assert e148['state']=='PILOT_CUSTODY_INCOMPLETE_GIT_BYTES_ONLY'
assert e148['commit']=='836d0226caee0f4c943f45cd0cd9c2a0b7fd24a0' and e148['tree']=='99f49935fc3b5fbf7fab4256bc15e9a6e8a6ee79' and e148['parent']==e147['commit']
assert e148['bundle']['bytes']==2110128 and e148['bundle']['sha256']=='ff15fb30702e2860853057adb8d57a58d1d27323d9047e4c6821a482538e1b6e'
assert e148['restored_independent_Git_audit']['full_index_sha256']=='0f16a353235c14d7aa32a64212462adbcd9ac68c7a2b5f61a57f86ff9274dc4f'
D148=A148/'final-836d0226caee/independent-returned.git'
alt148=(D148/'objects/info/alternates').read_text().splitlines()
assert len(alt148)==len(set(alt148))==29 and all('Lab' not in s and Path(s).is_dir() for s in alt148)
r148='refs/heads/'+e148['branch']
assert not D148.is_symlink() and D148.is_dir()
assert sp.check_output(['git','--git-dir='+str(D148),'rev-parse',r148,r148+'^{tree}',r148+':protomind_core'])==git('rev-parse',r148,r148+'^{tree}',r148+':protomind_core')
f148=pin(L.parent/'fkc148-machine/final-frozen.json','92da106b10fac924848085be0501d794c71eac399c4a4601e297eb693ebd9f55')
assert len(f148['files'])==84 and sum(v['bytes'] for v in f148['files'].values())==4066807 and f148['commit']==e148['commit']
assert f148['commit']==git('rev-parse',r148).decode().strip()
assert sha256(git('ls-tree','-r',r148,'--','fkc148')).hexdigest()=='41edca01183cc69d24e0ffd2c2581b4e34dc97037f62d53d44263063ec577ba5'
s148=pin(L/'fkc148/results/STOP.json','3fa1f819460b2d47fce6d2545dc6f9febddbc72ce8fbf5ca6528e7dab19e9049')
u148=pin(L/'fkc148/results/UNASSESSED.json','116a9fec7d575b989fb8ec071cd0fabb31035c21b2e709eeacbddeaa691a8b69')
assert s148['status']=='PILOT_CUSTODY_STOP' and s148['independent']['pass'] is False and s148['independent']['limited_exception']['reader_exit'] is None
assert not u148['votes'] and u148['measures'] is None and u148['denominator']==5 and u148['started']==[] and len(u148['decisions'])==12 and set(u148['decisions'].values())=={'INCOMPLETE'}
assert not (L/'fkc148/registry/CONFIRMATORY.json').exists()
assert e148["branch"]=="research/protomind-fkc-148-parts-across-reviews"
assert alt148==alt147+[str(D147/'objects')]
# Pre-opening non-scientific qualification: no actor and no existing D input.
waitq=W/'A3-owner-custody/wait-recorder-qualification-01'
assert waitq.is_dir() and not waitq.is_symlink() and waitq.stat().st_mode & 0o777==0o700
for name,(digest,sz) in {"observer.py":["dd358cbca2b91ff74dff3555753dffefd74f31aaf3559679f9872fc0485175d7",9188],"standin.py":["0e3bf8845fac999a73ab929e94e1ea25cf95f075f63d16c09a00042d477ae758",691],"qualification.py":["3f1df91232b372739c61592e29bc805a07c4b05812c7002db4ed0f9249e6ac2d",7149]}.items():
 qf=waitq/name
 assert qf.is_file() and not qf.is_symlink() and qf.stat().st_size==sz and sha256(qf.read_bytes()).hexdigest()==digest
qr=pin(waitq/'suite/qualification.json','d0541d36f644fdba7e8d1d02a2e2d2425c32a3f03e3153f2c1acbf3f57ae284c')
assert qr['state']=="QUALIFIED_ON_MOCKS_ONLY" and qr["atime_excluded"] is True
assert qr["observer_sha256"]=="dd358cbca2b91ff74dff3555753dffefd74f31aaf3559679f9872fc0485175d7" and qr['suite_sha256']=="3f1df91232b372739c61592e29bc805a07c4b05812c7002db4ed0f9249e6ac2d"
assert qr['changed_stat_rejected']==["dev","ino","mode","nlink","uid","gid","size","mtime_ns","ctime_ns"] and qr["exclusive_file_collision"] and len(qr["exclusive_start_blocks"])==6
# Pre-opening non-scientific qualification: no actor and no existing D input.
waitq=W/'A3-owner-custody/wait-recorder-qualification-02'
assert waitq.is_dir() and not waitq.is_symlink() and waitq.stat().st_mode & 0o777==0o700
for name,(digest,sz) in {"observer.py":["1bdda3412ccd0aec499ddf0e3d2b70492340fbafba7a24bde028dd05ddf875f9",9441],"standin.py":["63e6f844a7ba873d80a943025749d2143bc859384dbd77b5014e249272db08f8",1365],"qualification.py":["a2572c518fb0062717006ecc542536db84a71365fef61a4a06d84856a20efa27",7909]}.items():
 qf=waitq/name
 assert qf.is_file() and not qf.is_symlink() and qf.stat().st_size==sz and sha256(qf.read_bytes()).hexdigest()==digest
qr=pin(waitq/'suite/qualification.json','f87e1a253512f1590725f9fd312109ba197be147bdae2d4f732a4b143525c7d5')
assert qr['state']=="QUALIFIED_ON_MOCKS_ONLY" and qr["atime_excluded"] is True
assert qr["observer_sha256"]=="1bdda3412ccd0aec499ddf0e3d2b70492340fbafba7a24bde028dd05ddf875f9" and qr['suite_sha256']=="a2572c518fb0062717006ecc542536db84a71365fef61a4a06d84856a20efa27"
assert qr['changed_stat_rejected']==["dev","ino","mode","nlink","uid","gid","size","mtime_ns","ctime_ns"] and qr["exclusive_file_collision"] and len(qr["exclusive_start_blocks"])==6
assert not e148['custody_attested'] and not e148['science_complete'] and not e148['votes']
assert e148['decisions_count']==12 and e148['confirmatory_originals']==0
A149=W/'A3-owner-custody/149'
e149=pin(A149/'returned-receipt-final/FKC-149_FINAL_VERIFIED_RESUME.json','d83f73c45a25d342858dcb4d4b0c046adc8d9116d3f388dd17d4022540944f2e')
assert e149['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e149['commit']=='db0a2fb7c84a15feae1c51aa6b250580d4e364b2' and e149['tree']=='8c5cdeb735a97e276d965735df2b03063e6d0c68' and e149['parent']=='836d0226caee0f4c943f45cd0cd9c2a0b7fd24a0'
assert e149['bundle']['bytes']==9677752 and e149['bundle']['sha256']=='d1ab6693651459a740e440a07b0e4852daa521a84deb2b427ce03aa2f61c06a7'
assert e149['restored_independent_Git_audit']['full_index_sha256']=='207d0f291b45c32a101386f42b1875c022dea12d27c313d9625078a358eedbe8'
D149=A149/'final-db0a2fb7c84a/independent-returned.git'
alt149=(D149/'objects/info/alternates').read_text().splitlines()
assert len(alt149)==len(set(alt149))==30 and all('Lab' not in s and Path(s).is_dir() for s in alt149)
r149='refs/heads/'+e149['branch']
assert not D149.is_symlink() and D149.is_dir()
assert sp.check_output(['git','--git-dir='+str(D149),'rev-parse',r149,r149+'^{tree}',r149+':protomind_core'])==git('rev-parse',r149,r149+'^{tree}',r149+':protomind_core')
f149=pin(L.parent/'fkc149-machine/final-frozen.json','7106fbfc0ed67bb0cb96de6a3008c1a97ee2ee5f94a3cfd0563928ce1673a438')
assert len(f149['files'])==94 and sum(v['bytes'] for v in f149['files'].values())==18594473 and f149['commit']==e149['commit']
for named,ref in [('NATIVE','934a5d6b01810437ead8c4f03383fa47b59dc0257f7250aec3db69eaf28c668a'),('JOINT','d77ffa12d41e3919e6da2221f2844705aff8f9da572b45eaf31627e64d8d8902')]:
 card=pin(A149/('FKC-149_D_'+named+'_CARDS.json'),ref)
 assert card==e149['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1490001,1490007))
n149=e149["embedded_native_cards"]
j149=e149["embedded_joint_cards"]
assert f149['commit']==git('rev-parse',r149).decode().strip()
for sid,t in n149['cases'].items():
 jv=j149['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc149=pin(L/'fkc149/results/confirmatory_resource_and_scope.json','61ea87ccac89fb1289c88d23f70fd2c5abf62ebe432aff08abd7a41488163e9c')
cost149=pin(L/'fkc149/results/confirmatory_observed_cost.json','97c64a5f49a0f58582ee58aac7225b053c3afd8c0f52a3d14a002163e3e968f6')
assert not sc149['reproduced'] and len(sc149["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n149['cases'][str(d['D']['seed'])]['terminal']for d in sc149['all_original_boundaries'])
assert not cost149['summary']['fault_or_incomplete'] and cost149['summary']['successes']==11
assert e149["branch"]=="research/protomind-fkc-149-nested-assembly"
assert alt149==alt148+[str(D148/'objects')]
A150=W/'A3-owner-custody/150'
e150=pin(A150/'returned-receipt-final/FKC-150_FINAL_VERIFIED_RESUME.json','3d67bc4e10c721468810a7a52e8996a2d85d6a5e415f567f286cf798259a6ebd')
assert e150['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e150['commit']=='cd59f0c2e60a389b0b017206971c4c82d5ffa4b9' and e150['tree']=='25e9b8ed6dcc22e9d72ded9d5accca0c7fab652e' and e150['parent']=='db0a2fb7c84a15feae1c51aa6b250580d4e364b2'
assert e150['bundle']['bytes']==10352978 and e150['bundle']['sha256']=='8ea9afe1350156a87c6119cf655fddd71d42e8512f8d01b64b01c20a4c4e65cc'
assert e150['restored_independent_Git_audit']['full_index_sha256']=='cb32134e1d7e9d4f399bbfd6d07df868971558ee531a3dd81b5a8e58764e12f4'
D150=A150/'final-cd59f0c2e60a/independent-returned.git'
alt150=(D150/'objects/info/alternates').read_text().splitlines()
assert len(alt150)==len(set(alt150))==31 and all('Lab' not in s and Path(s).is_dir() for s in alt150)
r150='refs/heads/'+e150['branch']
assert not D150.is_symlink() and D150.is_dir()
assert sp.check_output(['git','--git-dir='+str(D150),'rev-parse',r150,r150+'^{tree}',r150+':protomind_core'])==git('rev-parse',r150,r150+'^{tree}',r150+':protomind_core')
f150=pin(L.parent/'fkc150-machine/final-frozen.json','01cf244b5fb1885863def497b430cf2d68ea7f542cc5d6fa28d794996d9d1495')
assert len(f150['files'])==96 and sum(v['bytes'] for v in f150['files'].values())==20689280 and f150['commit']==e150['commit']
for named,ref in [('NATIVE','9c4d55374116d474941264ae6d3898b91c79548260d9e5860c925037154cd867'),('JOINT','f180101a4614c396702da6098eb5317a09ce446e73c2c40e36d889475922c655')]:
 card=pin(A150/('FKC-150_D_'+named+'_CARDS.json'),ref)
 assert card==e150['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1500001,1500007))
n150=e150["embedded_native_cards"]
j150=e150["embedded_joint_cards"]
assert f150['commit']==git('rev-parse',r150).decode().strip()
for sid,t in n150['cases'].items():
 jv=j150['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc150=pin(L/'fkc150/results/confirmatory_resource_and_scope.json','e2c204231d065650ee214a5138a27e02bc0eb2e54e07253c9585388865d0bdbf')
cost150=pin(L/'fkc150/results/confirmatory_observed_cost.json','cb341afb74f9440cc378ca7ac8e8be6507c57718896f535e70117d251eb8fce1')
assert not sc150['reproduced'] and len(sc150["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n150['cases'][str(d['D']['seed'])]['terminal']for d in sc150['all_original_boundaries'])
assert not cost150['summary']['fault_or_incomplete'] and cost150['summary']['successes']==11
assert e150["branch"]=="research/protomind-fkc-150-changing-frames"
assert alt150==alt149+[str(D149/'objects')]
A151=W/'A3-owner-custody/151'
e151=pin(A151/'returned-receipt-final/FKC-151_FINAL_VERIFIED_RESUME.json','0b0a39053f46bbaa0759507975a0dae11455180bcda49b258df3861ad9abb387')
assert e151['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e151['commit']=='1ca42dfafd6f4a2def2266ff5c2be2c4b140dec8' and e151['tree']=='8950c29f3d2a13ac518991438adbdc9ce304719e' and e151['parent']=='cd59f0c2e60a389b0b017206971c4c82d5ffa4b9'
assert e151['bundle']['bytes']==10220004 and e151['bundle']['sha256']=='2e880568bf4a9033b1fedc130bce2311ae6f6a268e91f4a443cf1e18386681dc'
assert e151['restored_independent_Git_audit']['full_index_sha256']=='b684d888c65b32a2427f5e57db16db7b386582bbe0eceeb9a8bb276961f7e203'
D151=A151/'final-1ca42dfafd6f/independent-returned.git'
alt151=(D151/'objects/info/alternates').read_text().splitlines()
assert len(alt151)==len(set(alt151))==32 and all('Lab' not in s and Path(s).is_dir() for s in alt151)
r151='refs/heads/'+e151['branch']
assert not D151.is_symlink() and D151.is_dir()
assert sp.check_output(['git','--git-dir='+str(D151),'rev-parse',r151,r151+'^{tree}',r151+':protomind_core'])==git('rev-parse',r151,r151+'^{tree}',r151+':protomind_core')
f151=pin(L.parent/'fkc151-machine/final-frozen.json','1e6a2b3a564885a803e75460d7d1724d0416716ece63fa35e831ff4f0ef82f72')
assert len(f151['files'])==98 and sum(v['bytes'] for v in f151['files'].values())==20795416 and f151['commit']==e151['commit']
for named,ref in [('NATIVE','98b35d977dd7327330c751a430ca4d194cc85db39bec9a4a08c7e31d6e2a28df'),('JOINT','ebc557589867dd61e5d6a12fe2ce79ab681e26b6f3e4812c4a1c32dbe2a06e9f')]:
 card=pin(A151/('FKC-151_D_'+named+'_CARDS.json'),ref)
 assert card==e151['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1510001,1510007))
n151=e151["embedded_native_cards"]
j151=e151["embedded_joint_cards"]
assert f151['commit']==git('rev-parse',r151).decode().strip()
for sid,t in n151['cases'].items():
 jv=j151['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc151=pin(L/'fkc151/results/confirmatory_resource_and_scope.json','73b26c6deb789cca8d98689ab52c8335d471a396f5d48b76f2b97b5b48117d38')
cost151=pin(L/'fkc151/results/confirmatory_observed_cost.json','86b8d59de45cb9d7e052a943a99834e568da98a80bd77bd0efeabe921a3e61b1')
assert not sc151['reproduced'] and len(sc151["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n151['cases'][str(d['D']['seed'])]['terminal']for d in sc151['all_original_boundaries'])
assert not cost151['summary']['fault_or_incomplete'] and cost151['summary']['successes']==11
assert e151["branch"]=="research/protomind-fkc-151-opposite-positions"
assert alt151==alt150+[str(D150/'objects')]
A152=W/'A3-owner-custody/152'
e152=pin(A152/'returned-receipt-final/FKC-152_FINAL_VERIFIED_RESUME.json','487518075ab89981be7771fbb75dfbaec69745fcdbb3a33eaf508df62f613ae3')
assert e152['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e152['commit']=='e95cc79503988a4db606cbdf58c4585a2c1147c9' and e152['tree']=='5e5c881e0d19acd02b2e577773f435f791686353' and e152['parent']=='1ca42dfafd6f4a2def2266ff5c2be2c4b140dec8'
assert e152['bundle']['bytes']==9474336 and e152['bundle']['sha256']=='b31b760ecdc8e48b78abe32a60398625f9aadf0fb2782d083d038afaf620bd77'
assert e152['restored_independent_Git_audit']['full_index_sha256']=='6d3e29f4923ac37c347f05d81948c4d1e25aab92f30d2b2ffc36e9715b48499b'
D152=A152/'final-e95cc7950398/independent-returned.git'
alt152=(D152/'objects/info/alternates').read_text().splitlines()
assert len(alt152)==len(set(alt152))==33 and all('Lab' not in s and Path(s).is_dir() for s in alt152)
r152='refs/heads/'+e152['branch']
assert not D152.is_symlink() and D152.is_dir()
assert sp.check_output(['git','--git-dir='+str(D152),'rev-parse',r152,r152+'^{tree}',r152+':protomind_core'])==git('rev-parse',r152,r152+'^{tree}',r152+':protomind_core')
f152=pin(L.parent/'fkc152-machine/final-frozen.json','2da45b52d0512a193a123b87f3953e05c88cbec756fbefd521fd20dd48cbb00a')
assert len(f152['files'])==98 and sum(v['bytes'] for v in f152['files'].values())==18582761 and f152['commit']==e152['commit']
for named,ref in [('NATIVE','50ab176938c7fe2734786346de7dee3fd259540a234a52793c66e4bc305a33bb'),('JOINT','d45e04c0ebf07c5c8a7cc09c65a2d657af189e3ab85de900ba4ce85690744079')]:
 card=pin(A152/('FKC-152_D_'+named+'_CARDS.json'),ref)
 assert card==e152['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1520001,1520007))
n152=e152["embedded_native_cards"]
j152=e152["embedded_joint_cards"]
assert f152['commit']==git('rev-parse',r152).decode().strip()
for sid,t in n152['cases'].items():
 jv=j152['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc152=pin(L/'fkc152/results/confirmatory_resource_and_scope.json','688b3b00c1011f043ae60e380cd1ffb909f3aa26e9c6c89063cea6aa8b6ccfbd')
cost152=pin(L/'fkc152/results/confirmatory_observed_cost.json','2b9214fbee3eb5588be4a2123d97f9db3b6637ec90a6e3bfe42b8e18889aa8a9')
assert not sc152['reproduced'] and len(sc152["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n152['cases'][str(d['D']['seed'])]['terminal']for d in sc152['all_original_boundaries'])
assert not cost152['summary']['fault_or_incomplete'] and cost152['summary']['successes']==11
assert e152["branch"]=="research/protomind-fkc-152-forecasting-continuations"
assert alt152==alt151+[str(D151/'objects')]
A153=W/'A3-owner-custody/153'
e153=pin(A153/'returned-receipt-final/FKC-153_FINAL_VERIFIED_RESUME.json','410dc4fa0acfd7e2582352e5132da1c497ebe9b701a031e902700941d65566aa')
assert e153['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e153['commit']=='990b31b85155d6c7b9bc6981a6938180b560f7b6' and e153['tree']=='d0024cd61536c867cacf7f0dcf213a3cbd0d2bac' and e153['parent']=='e95cc79503988a4db606cbdf58c4585a2c1147c9'
assert e153['bundle']['bytes']==9667848 and e153['bundle']['sha256']=='011a2eaf50e828b30b1ca233f57da1b83cb35280fee2b493bede88b6db4de3b8'
assert e153['restored_independent_Git_audit']['full_index_sha256']=='08226398570b369128bcb068bb5e3798752277b83419ad2e0ab5c74f13ccaee0'
D153=A153/'final-990b31b85155/independent-returned.git'
alt153=(D153/'objects/info/alternates').read_text().splitlines()
assert len(alt153)==len(set(alt153))==34 and all('Lab' not in s and Path(s).is_dir() for s in alt153)
r153='refs/heads/'+e153['branch']
assert not D153.is_symlink() and D153.is_dir()
assert sp.check_output(['git','--git-dir='+str(D153),'rev-parse',r153,r153+'^{tree}',r153+':protomind_core'])==git('rev-parse',r153,r153+'^{tree}',r153+':protomind_core')
f153=pin(L.parent/'fkc153-machine/final-frozen.json','194cbd3cac5bf84358e227dcfe7d8e8bbdd2ce1d9557bf16f6c3ed1efabd669b')
assert len(f153['files'])==98 and sum(v['bytes'] for v in f153['files'].values())==19164454 and f153['commit']==e153['commit']
for named,ref in [('NATIVE','b3f0a4d077ade211dcc11e59354d52636055d82aa847f286912814f1ee2fc302'),('JOINT','3a6edb33e8d2dc93a5f5d336610c549a38f7fb07b74f471fbe727da9120bd5c0')]:
 card=pin(A153/('FKC-153_D_'+named+'_CARDS.json'),ref)
 assert card==e153['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1530001,1530007))
n153=e153["embedded_native_cards"]
j153=e153["embedded_joint_cards"]
assert f153['commit']==git('rev-parse',r153).decode().strip()
for sid,t in n153['cases'].items():
 jv=j153['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc153=pin(L/'fkc153/results/confirmatory_resource_and_scope.json','c1c0fed0f0f3405290e93c6c0da0e3adb2a7e952ecfbd21018bce01f0d3cd3ce')
cost153=pin(L/'fkc153/results/confirmatory_observed_cost.json','4a7c4eb963ae5a0fe92ec35b81486a89a0100651c7131b3cfac1fc1b1d451404')
assert not sc153['reproduced'] and len(sc153["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n153['cases'][str(d['D']['seed'])]['terminal']for d in sc153['all_original_boundaries'])
assert not cost153['summary']['fault_or_incomplete'] and cost153['summary']['successes']==11
assert e153["branch"]=="research/protomind-fkc-153-consulting-forecasts"
assert alt153==alt152+[str(D152/'objects')]
A154=W/'A3-owner-custody/154'
e154=pin(A154/'returned-receipt-final/FKC-154_PREACTOR_GIT_ONLY.json','81bf0b900a78f4715fe9487e803f7b011a0dc6d34f2b58480da02955abb855eb')
assert e154['state']=='PREACTOR_INCOMPLETE_GIT_BYTES_ONLY' and e154['branch']=='research/protomind-fkc-154-prior-partners'
assert e154['commit']=='39da2a86f647e48024b5ed407345f4777820ac9e' and e154['tree']=='aff784a75c360ca0de26fad149040a00150cc4c1' and e154['parent']=='990b31b85155d6c7b9bc6981a6938180b560f7b6'==e153['commit']
assert e154['bundle']['bytes']==330021 and e154['bundle']['sha256']=='7850929eb1e5842b820182dfd59892606e7ad4b043aba4982a37c03eafdbc470'
assert e154['restored_independent_Git_audit']['preactor_git_bytes_only'] is True and e154['custody_attested'] is False
assert e154['full_index_sha256']=='1479b7c218777de9920baf0f4a4ef0f6f85338b2dd99e2837f098ce662dc52be' and e154['source_listing_sha256']=='448bf2934bec9103b73d4e792778e881083d5d44e219a910918a82aff18c89f6' and e154['decision_status']=='INCOMPLETE'
D154=A154/'final-39da2a86f647/independent-returned.git'
assert not D154.is_symlink() and D154.is_dir()
alt154=(D154/'objects/info/alternates').read_text().splitlines()
assert alt154==alt153+[str(D153/'objects')]
assert len(alt154)==len(set(alt154))==35 and all('Lab' not in s and Path(s).is_dir() for s in alt154)
r154='refs/heads/'+e154['branch']
assert sp.check_output(['git','--git-dir='+str(D154),'rev-parse',r154,r154+'^{tree}',r154+':protomind_core'])==git('rev-parse',r154,r154+'^{tree}',r154+':protomind_core')
f154=pin(L.parent/'fkc154-machine/final-frozen.json','7aea53a71332730c1d274f1956c2777d163be709b1ffc751efb0ea4871b346f3')
assert len(f154['files'])==94 and sum(v['bytes'] for v in f154['files'].values())==1150046 and f154['commit']==e154['commit']
assert f154['commit']==git('rev-parse',r154).decode().strip()
assert sha256(git('ls-tree','-r',r154,'--','fkc154')).hexdigest()=='448bf2934bec9103b73d4e792778e881083d5d44e219a910918a82aff18c89f6'
b154=L/'fkc154'
pl154=pin(b154/'registry/PILOT.json','e100be3cea0f46f7eb75cec3b34bf272756467afe2f4a5b5951281455044304e')
stop154=pin(b154/'results/STOP.json','fca92f56a330b82bb47d40edc80418b50d65c89826d1232a6bd75312e2e9db1a')
assert stop154['status']=='PRE_ACTOR_READINESS_STOP' and not stop154['scientific_sampling_started'] and not stop154['confirmatory_lock']
assert stop154['scientific_tasks_started']=={'actor':0,'report':0,'collect':0} and stop154['scientific_cost_observed'] is None
assert pl154['status']=='PILOT_ONLY' and len(pl154['pins'])==138
assert not (b154/'registry/CONFIRMATORY.json').exists()
assert sha256((b154/'registry/SCOPE.md').read_bytes()).hexdigest()=='f5e93c9b74f3a0e4f16746a17570a481c8734aac0abc63caecd81d5fa5b68c45'
assert sha256((b154/'results/READINESS.log').read_bytes()).hexdigest()=='b2479a92fb9c69e0dd70ebfa92a4d71469c4fb573d094072cab2bfd13e89ea32'
un154=pin(b154/'results/UNASSESSED.json','bccc890563faa69defb1f14207e19bb1499afe75f25a7fbdee7a71442aa82812')
assert len(un154['decisions'])==12 and set(un154['decisions'].values())=={'INCOMPLETE'} and not un154['votes']
A155=W/'A3-owner-custody/155'
e155=pin(A155/'returned-receipt-final/FKC-155_FINAL_VERIFIED_RESUME.json','16928b55e0991b4a24d280b7d094d9580731e317979a3a2c5d9d118cc9424437')
assert e155['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e155['commit']=='0a131d3bb37377d7f39e7d2ff041a264582c653b' and e155['tree']=='079dcd1800fedd3ef4a3ce6ec621d969138a7538' and e155['parent']=='39da2a86f647e48024b5ed407345f4777820ac9e'
assert e155['bundle']['bytes']==9611926 and e155['bundle']['sha256']=='ef54d23adb8c2e6c21400c96bfbb3a0dd6484c12b83968195d7feb2e3fdbe5e9'
assert e155['restored_independent_Git_audit']['full_index_sha256']=='62e1af6e229c447f453615c09d1b6fad86163ffc86b5aa32c7fceaee9aad12d3'
D155=A155/'final-0a131d3bb373/independent-returned.git'
alt155=(D155/'objects/info/alternates').read_text().splitlines()
assert len(alt155)==len(set(alt155))==36 and all('Lab' not in s and Path(s).is_dir() for s in alt155)
r155='refs/heads/'+e155['branch']
assert not D155.is_symlink() and D155.is_dir()
assert sp.check_output(['git','--git-dir='+str(D155),'rev-parse',r155,r155+'^{tree}',r155+':protomind_core'])==git('rev-parse',r155,r155+'^{tree}',r155+':protomind_core')
f155=pin(L.parent/'fkc155-machine/final-frozen.json','32434b0c184cb180d76502dc4791b6e9d7822fda78a8e9280fcf06a399d92393')
assert len(f155['files'])==98 and sum(v['bytes'] for v in f155['files'].values())==18964070 and f155['commit']==e155['commit']
for named,ref in [('NATIVE','38c46e826cdfbef05590c5dfe06562f6583dba8ddf24ebb28e9dffe46b49be8a'),('JOINT','156c2c9e35db0219b9b1842f9fdfca3e7dfd627c0fe06d6a980498704b2b6caa')]:
 card=pin(A155/('FKC-155_D_'+named+'_CARDS.json'),ref)
 assert card==e155['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1550001,1550007))
n155=e155["embedded_native_cards"]
j155=e155["embedded_joint_cards"]
assert f155['commit']==git('rev-parse',r155).decode().strip()
for sid,t in n155['cases'].items():
 jv=j155['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc155=pin(L/'fkc155/results/confirmatory_resource_and_scope.json','26a850f4ff35b28385111f95bd4440065d369131ad6fad9936d3f619c2a8b2e3')
cost155=pin(L/'fkc155/results/confirmatory_observed_cost.json','e8d16df58c852eab19b649e425ff25ed815a3b70f340e4ce9ba97f717e2f1d77')
assert not sc155['reproduced'] and len(sc155["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n155['cases'][str(d['D']['seed'])]['terminal']for d in sc155['all_original_boundaries'])
assert not cost155['summary']['fault_or_incomplete'] and cost155['summary']['successes']==11
assert e155["branch"]=="research/protomind-fkc-155-matched-exposure"
assert alt155==alt154+[str(D154/'objects')]
assert sha256(git('ls-tree','-r',r155,'--','fkc155')).hexdigest()=='d52303267d371f7393f6adc88f485959cf85b26b6af2184491eb51b42a625fd3'
assert (A155/'returned-receipt-final/FKC-155_FINAL_VERIFIED_RESUME.json').stat().st_size==146371
A156=W/'A3-owner-custody/156'
e156=pin(A156/'returned-receipt-final/FKC-156_FINAL_VERIFIED_RESUME.json','6a195a02ed16c81af71337e386da42aa4d313f9100519a46f9b090f817bf9c02')
assert e156['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e156['commit']=='10d9ce46e9abd42218154d6751ea7f1e05f932a2' and e156['tree']=='0668855ac5a27f1867e80feaf088d0393bf0e40d' and e156['parent']=='0a131d3bb37377d7f39e7d2ff041a264582c653b'
assert e156['bundle']['bytes']==9425603 and e156['bundle']['sha256']=='f65d4420ef2fe986276c7f5ea41f5f5415b4248f3666f1a2995bbda928feddcd'
assert e156['restored_independent_Git_audit']['full_index_sha256']=='a9ea86b0bae7ea1c221c903db41e267fa958c7bb92e1c4ca0cbb4d6286e5c315'
D156=A156/'final-10d9ce46e9ab/independent-returned.git'
alt156=(D156/'objects/info/alternates').read_text().splitlines()
assert len(alt156)==len(set(alt156))==37 and all('Lab' not in s and Path(s).is_dir() for s in alt156)
r156='refs/heads/'+e156['branch']
assert not D156.is_symlink() and D156.is_dir()
assert sp.check_output(['git','--git-dir='+str(D156),'rev-parse',r156,r156+'^{tree}',r156+':protomind_core'])==git('rev-parse',r156,r156+'^{tree}',r156+':protomind_core')
f156=pin(L.parent/'fkc156-machine/final-frozen.json','2188f1b8dbdf2ab0596250281b7b2c4580a057692293a12d9bcfd9a09409e7fb')
assert len(f156['files'])==98 and sum(v['bytes'] for v in f156['files'].values())==15791137 and f156['commit']==e156['commit']
for named,ref in [('NATIVE','a11d145e44ed244d4ab55f878bc45e19d8d955eaa82c58461207aeed94f41075'),('JOINT','fef9f65d28d57e50d4b6c78fc7d9e01e2e12e594d7eafee7a24915ecb9dc88af')]:
 card=pin(A156/('FKC-156_D_'+named+'_CARDS.json'),ref)
 assert card==e156['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1560001,1560007))
n156=e156["embedded_native_cards"]
j156=e156["embedded_joint_cards"]
assert f156['commit']==git('rev-parse',r156).decode().strip()
for sid,t in n156['cases'].items():
 jv=j156['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc156=pin(L/'fkc156/results/confirmatory_resource_and_scope.json','b581529520bb188d2ba6291c208f6c50e39ef9915d2231f01f7b3dea5d180582')
cost156=pin(L/'fkc156/results/confirmatory_observed_cost.json','9ed86641c5a1c40d8f3e6b9bbcaa22d591b479a6d7ee26f37a5e7345b08c04c7')
assert not sc156['reproduced'] and len(sc156["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n156['cases'][str(d['D']['seed'])]['terminal']for d in sc156['all_original_boundaries'])
assert not cost156['summary']['fault_or_incomplete'] and cost156['summary']['successes']==11
assert e156["branch"]=="research/protomind-fkc-156-regeneration-room"
assert alt156==alt155+[str(D155/'objects')]
assert sha256(git('ls-tree','-r',r156,'--','fkc156')).hexdigest()=='987c8c57a48cb392386d33efca3d474c04b1d23f4384d15f84e29c0dddaee24e'
assert (A156/'returned-receipt-final/FKC-156_FINAL_VERIFIED_RESUME.json').stat().st_size==154435
assert e156['parent']==e155['commit']
A157=W/'A3-owner-custody/157'
e157=pin(A157/'returned-receipt-final/FKC-157_FINAL_VERIFIED_RESUME.json','5c8f9f09d7e0b37a162d2c9e54e3bebca21d912f0b8b1c510391ba9ec0ee5fa3')
assert e157['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e157['commit']=='9235550020c0bfe1f91cbd6abd1bb69f92464045' and e157['tree']=='70188dcd29e369451add69256b2fbd6c37443c41' and e157['parent']=='10d9ce46e9abd42218154d6751ea7f1e05f932a2'
assert e157['bundle']['bytes']==8833465 and e157['bundle']['sha256']=='73583534c80cc8c52a7f33bedc02e05999a995b450d7d96f42f881b872fbaea7'
assert e157['restored_independent_Git_audit']['full_index_sha256']=='a1f892eeb27062816eb0ded66b4d00ba28840c1dae36af333ecdd9f0d787f5de'
D157=A157/'final-9235550020c0/independent-returned.git'
alt157=(D157/'objects/info/alternates').read_text().splitlines()
assert len(alt157)==len(set(alt157))==38 and all('Lab' not in s and Path(s).is_dir() for s in alt157)
r157='refs/heads/'+e157['branch']
assert not D157.is_symlink() and D157.is_dir()
assert sp.check_output(['git','--git-dir='+str(D157),'rev-parse',r157,r157+'^{tree}',r157+':protomind_core'])==git('rev-parse',r157,r157+'^{tree}',r157+':protomind_core')
f157=pin(L.parent/'fkc157-machine/final-frozen.json','94ef6ddaa68d5fe1cffbac33f2974356a73b826356c3bf172803a8c9c04de79f')
assert len(f157['files'])==98 and sum(v['bytes'] for v in f157['files'].values())==16193131 and f157['commit']==e157['commit']
for named,ref in [('NATIVE','f1787df4877853034e0718edcc356b02b891fecf70eb8bbd53aa600ceb80736b'),('JOINT','b3b7da0911c9bc30317219c4bf52050e1ea7c691a7d9a1845ea5c4a604d63bbf')]:
 card=pin(A157/('FKC-157_D_'+named+'_CARDS.json'),ref)
 assert card==e157['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1570001,1570007))
n157=e157["embedded_native_cards"]
j157=e157["embedded_joint_cards"]
assert f157['commit']==git('rev-parse',r157).decode().strip()
for sid,t in n157['cases'].items():
 jv=j157['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc157=pin(L/'fkc157/results/confirmatory_resource_and_scope.json','ea1ee8c04e3e23e511011a47489499fc4a98bb17e1b77bc26b6c89ead9bb12d5')
cost157=pin(L/'fkc157/results/confirmatory_observed_cost.json','05f86e572b34a83460e6c491e049120da64f208a807982942d6dca7986a1b2ec')
assert not sc157['reproduced'] and len(sc157["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n157['cases'][str(d['D']['seed'])]['terminal']for d in sc157['all_original_boundaries'])
assert not cost157['summary']['fault_or_incomplete'] and cost157['summary']['successes']==11
assert e157["branch"]=="research/protomind-fkc-157-distributed-screen"
assert alt157==alt156+[str(D156/'objects')]
assert sha256(git('ls-tree','-r',r157,'--','fkc157')).hexdigest()=='57dbe200203a963796ac5fdc957a0638d2c1cb07d65b8c4cbd31e866ddca5a36'
assert (A157/'returned-receipt-final/FKC-157_FINAL_VERIFIED_RESUME.json').stat().st_size==156001
assert e157['parent']==e156['commit']
assert e157['parent']==e156['commit']
A158=W/'A3-owner-custody/158'
e158=pin(A158/'returned-receipt-final/FKC-158_PREPILOT_GIT_ONLY.json','6f33498acf85f1c9748ca55b3691d4a8bf30095d3f7db915373cf47bd8e02cb0')
assert (A158/'returned-receipt-final/FKC-158_PREPILOT_GIT_ONLY.json').stat().st_size==14260
assert e158['state']=='PREPILOT_INCOMPLETE_GIT_BYTES_ONLY' and e158['branch']=='research/protomind-fkc-158-learning-room'
assert e158['commit']=='4f7e0a80310d9edb76032d82a8f63dbde1564dd5' and e158['tree']=='ae4c73b56ba1933b6e1a6092e63034b6097b7a24' and e158['parent']=='9235550020c0bfe1f91cbd6abd1bb69f92464045'==e157['commit']
assert e158['bundle']['bytes']==65669 and e158['bundle']['sha256']=='3cb766fc597fa6440739cd69a64eed712a55da5c3cc5206396ddd14e477ee139'
assert e158['restored_independent_Git_audit']['full_index_sha256']=='a9cbd108b9afb189b5ab64db12303c2068ae71b76b38eedb8a409bc4c52fc481'
D158=A158/'final-4f7e0a80310d/independent-returned.git'
assert not D158.is_symlink() and D158.is_dir()
alt158=(D158/'objects/info/alternates').read_text().splitlines()
assert alt158==alt157+[str(D157/'objects')]
assert len(alt158)==len(set(alt158))==39 and all('Lab' not in s and Path(s).is_dir() for s in alt158)
assert len({(Path(s).stat().st_dev,Path(s).stat().st_ino)for s in alt158})==39
r158='refs/heads/'+e158['branch']
assert sp.check_output(['git','--git-dir='+str(D158),'rev-parse',r158,r158+'^{tree}',r158+':protomind_core'])==git('rev-parse',r158,r158+'^{tree}',r158+':protomind_core')
f158=pin(L.parent/'fkc158-machine/final-frozen.json','68dbf20702a29ecc43f204972cef90554b213740026a58d5ef4e257506cca1c5')
assert len(f158['files'])==14 and sum(v['bytes'] for v in f158['files'].values())==189652 and f158['commit']==e158['commit']
assert f158['commit']==git('rev-parse',r158).decode().strip()
assert git('rev-list','--parents','-n','1',r158).decode().split()==['4f7e0a80310d9edb76032d82a8f63dbde1564dd5','ab9ed6f987553f7a26d85207f12e77be0b8533de']
assert git('rev-list','--parents','-n','1','ab9ed6f987553f7a26d85207f12e77be0b8533de').decode().split()==['ab9ed6f987553f7a26d85207f12e77be0b8533de','9235550020c0bfe1f91cbd6abd1bb69f92464045']
assert sha256(git('ls-tree','-r',r158,'--','fkc158')).hexdigest()=='a1b69d0b7924b4828c74bb8349e828e65ddf30110bf34defd56e05f398af4b65'
b158=L/'fkc158'
stop158=pin(b158/'results/STOP.json','e880ab97f2fffd3b7fade4c46a2b2156a29ac9fc2a8d6848f3d41ede6e50b047')
assert stop158['status']=='PRE_ACTOR_MOCK_STOP' and not stop158['scientific_sampling_started'] and not stop158['confirmatory_lock']
assert stop158['scientific_tasks_started']=={'actor':0,'report':0,'collect':0} and stop158['scientific_cost_observed'] is None
assert stop158['reader_synthetic']['audit_calls']==0 and stop158['reader_synthetic']['exit']==1
assert stop158['independent_reader']['mock_calls']==stop158['independent_reader']['real_calls']==0
assert not (b158/'registry/CONFIRMATORY.json').exists() and not (b158/'registry/PILOT.json').exists()
assert sha256((b158/'results/READER_MOCK.log').read_bytes()).hexdigest()=='a37db3cf71b6bd1cda689394feb99fb8585fefeabead681cb8e689312715d563'
assert sha256((b158/'SHA256SUMS.txt').read_bytes()).hexdigest()=='7422995d292b29f13330d6312ed9053eaf42d046bec8dcc7424f909542be56aa'
un158=pin(b158/'results/UNASSESSED.json','67cba4b2dbb312e3dbeaaee117cd7f9a032759d35c66db46e257886b8ef0a681')
assert len(un158['decisions'])==12 and set(un158['decisions'].values())=={'INCOMPLETE'} and not un158['votes']
assert not un158['started'] and not un158['pilot_registered'] and not un158['confirmatory_registered']
A159=W/'A3-owner-custody/159'
e159=pin(A159/'returned-receipt-final/FKC-159_FINAL_VERIFIED_RESUME.json','fc3999fee1200f9e5e35165d2482a4571b3b7437fe17f4885b020fec33bd9fd2')
assert e159['state']=='FINAL_VERIFIED_OWNER_PRIVATE_ORIGINAL_RUN_ONLY'
assert e159['commit']=='e1439b6e68a830225c736cb9a2c5fffbb0c82b21' and e159['tree']=='0458669ec1e295dbfa919f9ec44b91dd251417d1' and e159['parent']=='4f7e0a80310d9edb76032d82a8f63dbde1564dd5'
assert e159['bundle']['bytes']==11030325 and e159['bundle']['sha256']=='d0f9881c309df5f6dcb0297aa6b6bb66466c24273dbc5f73aa6c61ad4c656c6d'
assert e159['restored_independent_Git_audit']['full_index_sha256']=='a4faf6253a54e1c7a31b1381674f3790aea837af8ffddea3b9e43dbf57bd35a7'
D159=A159/'final-e1439b6e68a8/independent-returned.git'
alt159=(D159/'objects/info/alternates').read_text().splitlines()
assert len(alt159)==len(set(alt159))==40 and all('Lab' not in s and Path(s).is_dir() for s in alt159)
r159='refs/heads/'+e159['branch']
assert not D159.is_symlink() and D159.is_dir()
assert sp.check_output(['git','--git-dir='+str(D159),'rev-parse',r159,r159+'^{tree}',r159+':protomind_core'])==git('rev-parse',r159,r159+'^{tree}',r159+':protomind_core')
f159=pin(L.parent/'fkc159-machine/final-frozen.json','1ad7d8737908fafbeb310a778ec1c03d800b10e50311ff538a81d017f4c180c7')
assert len(f159['files'])==98 and sum(v['bytes'] for v in f159['files'].values())==19961260 and f159['commit']==e159['commit']
for named,ref in [('NATIVE','698c57c89bd2d0d7ba95c08df486a6762736dbab4479c841476f29c373894754'),('JOINT','c098094ad2a1a48ced5426ddcb804210b346508f29ddf38c77e35939db00d3c2')]:
 card=pin(A159/('FKC-159_D_'+named+'_CARDS.json'),ref)
 assert card==e159['embedded_'+named.lower()+'_cards']
 assert sorted(map(int,card["cases"]))==list(range(1590001,1590007))
n159=e159["embedded_native_cards"]
j159=e159["embedded_joint_cards"]
assert f159['commit']==git('rev-parse',r159).decode().strip()
for sid,t in n159['cases'].items():
 jv=j159['cases'][sid]
 assert t['terminal']['seed']==int(sid) and t['terminal']['period']==jv['end']==32 and t['terminal']['formation_head']==jv['tip']
 assert all(0<v<=(256<<20) for v in [t['raw'],jv['full']['bytes']])
 assert all(0<t[k]['bytes']<64<<20 for k in ['physical','logical_zip','member'])
 assert 2*t['logical_zip']['bytes']+t['physical']['bytes']+(64<<20)+(32<<20)<=(329<<20)
sc159=pin(L/'fkc159/results/confirmatory_resource_and_scope.json','c9172f320d4392bfa32abdbfe37021a445f4504623828e0ed1dec851c1f11021')
cost159=pin(L/'fkc159/results/confirmatory_observed_cost.json','85f90e65efb165c7de1973f4b86f46fcfcc70ae64c83ea57b749f3ecb309d2ba')
assert not sc159['reproduced'] and len(sc159["all_original_boundaries"])==5
assert all(d['D']['period']==32 and d['D']==n159['cases'][str(d['D']['seed'])]['terminal']for d in sc159['all_original_boundaries'])
assert not cost159['summary']['fault_or_incomplete'] and cost159['summary']['successes']==11
assert e159["branch"]=="research/protomind-fkc-159-learning-signals"
assert alt159==alt158+[str(D158/'objects')]
assert sha256(git('ls-tree','-r',r159,'--','fkc159')).hexdigest()=='0777529b38325ab0429e39b417343444b0c648af1fc2e28a823ec18cda58baf1'
assert (A159/'returned-receipt-final/FKC-159_FINAL_VERIFIED_RESUME.json').stat().st_size==171358
assert e159['parent']==e158['commit']
assert not (W/'A3-owner-custody/160').exists()
assert not (L.parent/'fkc160-auxiliary').exists()
assert e159["branch"]==git("branch","--show-current").decode().strip()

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
assert not (L.parent/'fkc160-machine').exists() and not (L/'fkc160').exists()
assert sp.run(['git','show-ref','--verify','--quiet','refs/heads/research/protomind-fkc-160-same-product'],cwd=L).returncode==1
a=sp.run(['git','grep','-nIE',r'160000[1-6]', 'HEAD','--','fkc*/registry/*.json'],cwd=L,stdout=sp.PIPE)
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
# FKC-138 sealed resource and checkpoint metadata only. No trajectory reads or replay.
scope=fixed("fkc138/results/confirmatory_resource_and_scope.json","32aa30e68381df9795d6e622ffc654eb4bdf3faa6a33b4f0da0b3fc6496ccb18")
cost=fixed("fkc138/results/confirmatory_observed_cost.json","5ac2ce3454441c977563876125ef66e065d9b5a02b3366a79b8a15fc5a1a744f")
assert len(scope["all_original_boundaries"])==5 and all(d['D']['period']==32 and d['D']==n138['cases'][str(d['D']['seed'])]['terminal'] for d in scope["all_original_boundaries"])
assert not scope['reproduced'] and scope["arm_totals"]["D"]["episodes"]==161202
assert cost["summary"]["successes"]==cost["summary"]["complete"]==11 and not cost["summary"]["fault_or_incomplete"]
top_cpu=max(x["close"]["cpu_s"]for x in cost["measurements"]);top_mem=cost['summary']['external_peak_observed_tree_with_observer_kib']
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost139['measurements']));top_mem=max(top_mem,cost139['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost140['measurements']));top_mem=max(top_mem,cost140['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost141['measurements']));top_mem=max(top_mem,cost141['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost142['measurements']));top_mem=max(top_mem,cost142['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost143['measurements']));top_mem=max(top_mem,cost143['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost144['measurements']));top_mem=max(top_mem,cost144['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost145['measurements']));top_mem=max(top_mem,cost145['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost146['measurements']));top_mem=max(top_mem,cost146['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost147['measurements']));top_mem=max(top_mem,cost147['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost149['measurements']));top_mem=max(top_mem,cost149['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost150['measurements']));top_mem=max(top_mem,cost150['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost151['measurements']));top_mem=max(top_mem,cost151['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost152['measurements']));top_mem=max(top_mem,cost152['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost153['measurements']));top_mem=max(top_mem,cost153['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost155['measurements']));top_mem=max(top_mem,cost155['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost156['measurements']));top_mem=max(top_mem,cost156['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost157['measurements']));top_mem=max(top_mem,cost157['summary']['external_peak_observed_tree_with_observer_kib'])
top_cpu=max(top_cpu,max(x['close']['cpu_s']for x in cost159['measurements']));top_mem=max(top_mem,cost159['summary']['external_peak_observed_tree_with_observer_kib'])
assert top_cpu*8.8<1500 and top_mem*4.4<3200*1024
grow=lambda x:(11*x+9)//10
# Independent H7 qualification. Only a prospective serialization bound. No trial removed.
cert=pin(W/'A3-owner-custody'/'H7-qualification-FKC138-v1.json','53855fe7d706008989ecca2c06b366da4d770626701484d5eee8a6c06cceb5ad')
assert cert['outcome']=='PASS_INTEGRITY_ONLY' and cert['max']['old']==2135106 and cert['max']['head_only_stress_ceil']==3569896
assert cert['protocol']['external_codec']=={'bytes':2206,'sha256':'bd87a7c17d5a73578e5a28cfcd1510eeafa71627b476899a2d7a454ad56b0ab1'} and cert['protocol']['spec']=={'bytes':2495,'sha256':'32bd3ef4296dda252f593bbb36f6f1e71201a5d39d8593caabb5b3233d0a2262'}
assert cert['authority']['receipt']['sha256']=='b49280ff62f19e8f3a393a2ce99e73d93c90815cc86ab99d587cf7175fe2c5d9' and cert['total']==dict(H7=3743843,count=21178,old=7954149,restored=7954149)
assert [c['seed'] for c in cert['cases']]==list(range(1380001,1380007)) and all(c['old']==c['restored'] and c['external_codec_equal'] and c['per_record_matches'] and c['H7']['bytes']<=c['ceiling'] for c in cert['cases'])
old=2135106
htest={'verified_evidence_sha256':'53855fe7d706008989ecca2c06b366da4d770626701484d5eee8a6c06cceb5ad','source_sha256':'bd87a7c17d5a73578e5a28cfcd1510eeafa71627b476899a2d7a454ad56b0ab1','full_prior_max':old,'coded_bound':(old*76)//100}
for k in range(8):assert (81+67*k)*100<=(276+65*k)*76
ledger={"domain_bytes":744152,"head_bytes":htest['coded_bound']}
for key,value in {"head_bytes":742739,"choice_bytes":1079012,"domain_bytes":560524}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":952010,"choice_bytes":1583775,"domain_bytes":648318}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":535688,"choice_bytes":1955931,"domain_bytes":376445}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":725481,"choice_bytes":2562327,"domain_bytes":521227}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":976559,"choice_bytes":2251150,"domain_bytes":588021}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":728483,"choice_bytes":2201989,"domain_bytes":496389}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":916577,"choice_bytes":2182156,"domain_bytes":647985}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":828770,"choice_bytes":2213701,"domain_bytes":537083}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":977307,"choice_bytes":2239719,"domain_bytes":641306}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":829868,"choice_bytes":2158953,"domain_bytes":572099}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":850363,"choice_bytes":1623222,"domain_bytes":591926}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":1193903,"choice_bytes":1768541,"domain_bytes":721862}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":818410,"choice_bytes":1749633,"domain_bytes":585146}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":1258995,"domain_bytes":801109,"choice_bytes":1393423}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"domain_bytes":521099,"head_bytes":677004,"choice_bytes":1423042}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
for key,value in {"head_bytes":1221589,"choice_bytes":1605976,"domain_bytes":679233}.items():
 if key in ledger:ledger[key]=max(ledger[key],value)
assert max(grow(2*n) for n in ledger.values())<4000000
# Equal y, same word, first PUSH may differ; charge all nine actions, at most 16 dual tests in each of 64 paid slates per active period.
q=999999999999
samp={'period':32,'ep':q,'y':q,'before':q,'bank':q,'ordinary':38,'version':'f'*64,'total':q,
 'width':q,'B':q,'R':q,'tests':[[q,'available','available','f'*64,False] for _ in range(16)],'target':q,'lot':'R','word':[38,38,38,38,0,0,0],'rows':[q,q,q]}
second={'ticket':'f'*64,'ep':q,'step':8,'ordinary':38,'chosen':38}
sz,debit=[len(json.dumps(dict(data=x,seal='f'*64),separators=(',',':'),sort_keys=True))for x in (samp,second)]
slates=grow((sz+9*debit)*64*12)
extra=grow(3*8192)
assert slates+extra<4000000
q=999999999999
active=[[q,"available","available","f"*64,False] for _ in range(8)]
slate=[[q,"available","f"*64,False,"available","f"*64,False] for _ in range(4)]
screen=dict(samp,tests=active,look=slate)
newsz=len(json.dumps(dict(data=screen,seal="f"*64),sort_keys=True,separators=(",",":")))
assert newsz==2102 and newsz<=sz and grow((newsz+9*debit)*64*12)+extra<4000000
assert 8*64*12+2*4*64*4==8192<24576

assert sz==2249 and debit==213 and grow((newsz+9*debit)*64*12)+extra==3422286
assert 3829056+256*480+45000==3996936<4000000
recheck=dict(samp,tests=active,look=active[:4],cue=[24,q,q,"f"*64])
cuebytes=len(json.dumps(dict(data=recheck,seal="f"*64),sort_keys=True,separators=(",",":")))
assert cuebytes==1914 and cuebytes<=newsz and grow((cuebytes+9*debit)*64*12)+extra==3263463
assert 8*64*12+4*64*4==7168<8192 and 64*4==256
pairtest=dict(samp,tests=active,look=[[256,256] for _ in active],cue=q)
pairbytes=len(json.dumps(dict(data=pairtest,seal="f"*64),sort_keys=True,separators=(",",":")))
assert pairbytes==1461 and pairbytes<=cuebytes and grow((pairbytes+9*debit)*64*12)+extra==2880769
assert 8*64*12==6144 and 256*8*7//2==7168 and 256*17==4352
exptest=dict(pairtest,look=[[256,256,256] for _ in active])
expbytes=len(json.dumps(dict(data=exptest,seal="f"*64),sort_keys=True,separators=(",",":")))
assert expbytes==1493 and expbytes<=cuebytes and grow((expbytes+9*debit)*64*12)+extra==2907802 and 256*25==6400
lengthtest=dict(samp,tests=active,look=[[q,7] for _ in active],cue=[3,7])
lengthbytes=len(json.dumps(dict(data=lengthtest,seal="f"*64),sort_keys=True,separators=(",",":")))
assert lengthbytes==1510 and lengthbytes<=cuebytes and grow((lengthbytes+9*debit)*64*12)+extra==2922164
assert 8*64*4+64*8==2560 and 4*4*64*4==4096
assert 4*64*4+64*8==1536 and 4*64*4==1024 and 8*64*12==6144
signaltest=dict(lengthtest,cue=[3,7,256,256,256,256,256,256,7,7,5,"I"])
signalbytes=len(json.dumps(dict(data=signaltest,seal="f"*64),sort_keys=True,separators=(",",":")))
assert signalbytes==1544 and signalbytes<=cuebytes and grow((signalbytes+9*debit)*64*12)+extra==2950887
assert 4*64*4+2*4*64==1536 and 1536<=4096
emptest=dict(lengthtest,cue=[3,7,256,256,256,256,7,7,2,"N"])
empbytes=len(json.dumps(dict(data=emptest,seal="f"*64),sort_keys=True,separators=(",",":")))
assert empbytes==1536 and empbytes<=cuebytes and grow((empbytes+9*debit)*64*12)+extra==2944129
assert 4*64*4+4*64==1280 and 1280<=4096
assert 4*64*4==1024 and 1024<=4096
# H7 itself is unchanged. Every fully charged mask pair adds exactly seven
# bytes to the canonical string-keyed pre dict. A wire note costs >=81 B.
overhead=len(',"om":8'.encode('ascii'));assert overhead==7
head_envelope=grow(2*ledger["head_bytes"])
pairs=head_envelope//81
max_paired_head=head_envelope+pairs*overhead
assert max_paired_head<4000000
mask_stress=dict(opening_count=3,head_cap=4,examples=256,training_slots=2*3*4*255*31,
 opening_bytes=extra,pre_pair_bytes=overhead,queries_per_view=pairs,query_slot_ceiling=2*5*(4000000//81),
 padded_heads=max_paired_head,witness_record_limit=8192)
assert mask_stress['training_slots']==189720
maxzip=max(x['physical']['bytes']for x in n138['cases'].values())
assert maxzip==1685897
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n140['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n141['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n142['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n143['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n144['cases'].values()))
maxzip=max(maxzip,s145['persisted_original']['bytes'])
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n146['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n147['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n149['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n150['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n151['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n152['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n153['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n155['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n156['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n157['cases'].values()))
maxzip=max(maxzip,max(x['physical']['bytes'] for x in n159['cases'].values()))
mem={}
for q,k0 in [('/proc/meminfo','MemAvailable:'),('/proc/vmstat','oom_kill ')]:
 mem[k0.strip(' :')]=next(int(x.split()[1])for x in Path(q).read_text().splitlines()if x.startswith(k0))
assert mem['MemAvailable']>8250000 and mem['oom_kill']==0
u=used(L/'.git');free=shutil.disk_usage(W).free
growth=3*32*1600000+16000000;initial=1<<20
prev=12586024960-12543332352;prev_s=8956426
prev=max(prev,12504678400-12436639744);prev_s=max(prev_s,9410138)
prev=max(prev,12436639744-12353794048);prev_s=max(prev_s,11946392)
prev=max(prev,12353794048-12260671488);prev_s=max(prev_s,14045356)
prev=max(prev,12260671488-12162347008);prev_s=max(prev_s,15397335)
prev=max(prev,12162347008-12058132480);prev_s=max(prev_s,16399777)
prev=max(prev,12058132480-12043460608);prev_s=max(prev_s,2614922)
prev=max(prev,12043460608-11944873984);prev_s=max(prev_s,15747291)
prev=max(prev,11944873984-11844554752);prev_s=max(prev_s,15896438)
prev=max(prev,11844554752-11824812032);prev_s=max(prev_s,4066807)
prev=max(prev,11824812032-11714007040);prev_s=max(prev_s,18594473)
prev=max(prev,11714007040-11591720960);prev_s=max(prev_s,20689280)
prev=max(prev,11591720960-11470127104);prev_s=max(prev_s,20795416)
prev=max(prev,11470127104-11360518144);prev_s=max(prev_s,18582761)
prev=max(prev,11360518144-11248750592);prev_s=max(prev_s,19164454)
prev=max(prev,11248750592-11245379584);prev_s=max(prev_s,1150046)
prev=max(prev,11245379584-11133407232);prev_s=max(prev_s,18964070)
prev=max(prev,11133407232-11034587136);prev_s=max(prev_s,15791137)
prev=max(prev,11034587136-10936315904);prev_s=max(prev_s,16193131)
prev=max(prev,10936315904-10935271424);prev_s=max(prev_s,189652)
prev=max(prev,10935271424-10812698624);prev_s=max(prev_s,19961260)
zipplan=grow(4*maxzip);trans=15*zipplan+8000000
limits={'min_floor':4880000001,'plan_all_in':4624000000+grow(prev*4)+3*grow(prev_s*4)+2097152,
 'high_water_stress':4936307773,'prior_pre_return':prev,'frozen':prev_s,'plan_prior':grow(prev*4),'plan_stages_110':grow(prev_s*4),
 'extra':2097152,'trans':trans,'trans_floor':4380000000+2*trans,
 'primary_limit':500000000,'git_projection':u+trans,'projected_physical_largest':zipplan,
 'initial_state_max':initial,'head_growth_max':initial+growth+65536,'joint_growth_max':initial+growth,'limit':LIMIT}
assert max(limits['head_growth_max'],limits['joint_growth_max'])<=LIMIT
assert free>=max(limits['min_floor'],limits['plan_all_in'],limits['high_water_stress'],limits['trans_floor'])
assert u+trans<500000000 and trans<350000000 and max(used(L/'fkc159'),used(L/'fkc158'),used(L/'fkc157'),used(L/'fkc156'),used(L/'fkc155'),used(L/'fkc154'),used(L/'fkc153'),used(L/'fkc152'),used(L/'fkc151'),used(L/'fkc150'),used(L/'fkc149'),used(L/'fkc148'),used(L/'fkc146'),used(L/'fkc147'),used(L/'fkc145'),used(L/'fkc144'),used(L/'fkc143'),used(L/'fkc142'),used(L/'fkc141'),used(L/'fkc140'),used(L/'fkc139'),used(L/'fkc138'),used(L/'fkc137'))<350000000 and grow(prev*4)<1600000000
assert not any(k.startswith('fkc') or k.startswith('protomind_core') for k in sys.modules)
assert 4.4*top_mem+768*1024<2700000
assert u+trans+44000000<500000000 and trans+44000000<350000000 and free>limits["plan_all_in"]+4*44000000
limits.update(report_increment=44000000,report_memory_kib=768*1024,report_tree_projection_kib=4.4*top_mem+768*1024)
doc=dict(utc=datetime.now(timezone.utc).isoformat(),memory=mem,limits=limits,
 system=dict(free=free,prior_stage=used(L/'fkc159'),local_index_and_git=u,margin=free-4380000000),
 metadata_note='158 stopped at author fixture before any registration; 154 Git-only, no pilot actor; completed stages use native and joint cards; 148 partial byte-custody record is NOT evidence of original recovery or science progress. Incomplete 145 uses sealed pilot, cost and stop metadata only, with no report. No learner state imported.',
 feasibility=dict(same_product=dict(slate=lengthbytes,attempts=6144,c_attempts=0,max_inputs=1536,aligned=1024,origin_checks="middle_visits",choice_stress=2922164),learning_signals=dict(slate=signalbytes,attempts=6144,c_attempts=0,max_inputs=2560,aligned=1024,appointments=256,indexed=256,supported=256,visible=256,rank=512,choice_stress=2950887),learning_room=dict(slate=empbytes,attempts=6144,c_attempts=0,max_inputs=2560,aligned=1024,appointments=256,indexed=256,supported=256,visible=256,rank=256,choice_stress=2944129),distributed_screen=dict(slate=lengthbytes,attempts=6144,c_attempts=0,max_inputs=2560,pairs=1024,choice_stress=2922164),regeneration_room=dict(slate=lengthbytes,attempts=6144,c_attempts=0,max_inputs=2560,pairs=4096,choice_stress=2922164),matched_exposure=dict(slate=expbytes,attempts=6144,c_attempts=0,indexed=256,appointments=256,recall=256,slot_access=6400,pairs=7168,choice_stress=2907802),partners=dict(slate=pairbytes,attempts=6144,c_attempts=0,indexed=256,recall=256,slot_access=4352,pairs=7168,choice_stress=2880769),continuation_recall=dict(slate=cuebytes,attempts=7168,c_attempts=1024,indexed=256,recall=256,choice_stress=3263463),shadow_masks=mask_stress,horizon=dict(screen_max=newsz,first_max=6144,continuation_max=2048,total_attempts=8192,combined_extension=3996936,choice_bytes=grow((newsz+9*debit)*64*12)+extra),commitment_max=sz,choice_count_limit=768,matched_choice=True,operator_push_billed=True,dual_projections_max=24576,updated_mask_test=True,total_choice_commitments_stress=slates+extra,debit_width=debit,head_stress_before_encoding=old,head_encoding_certified=htest,prior_138_episodes=161202,
    preceding_ledger_bytes=ledger,prior_max_cpu_s=top_cpu,prior_max_peak_kib=top_mem,
    projected_cpu_s=8.8*top_cpu,projected_peak_kib=top_mem*4.4,projected_ledgers={k:(max_paired_head if k=="head_bytes" else grow(2*v)) for k,v in ledger.items()}),
 continuity_precheck='LONG_TRAJECTORY_UNSTARTED',incoming_actor_histories=[],git_parent_only=e159['commit'],prior_158='PREPILOT_INCOMPLETE_GIT_BYTES_ONLY',prior_154='PREACTOR_INCOMPLETE_GIT_BYTES_ONLY',prior_stage_148='PILOT_CUSTODY_STOP_GIT_BYTES_ONLY',prior_stage_145='REPORT_STOP_NO_SCIENTIFIC_READOUT',prior_stage_139='COLLECTION_STOP_PRE_TALLY_NO_SCORE',prior_stage_132='PILOT_STOP_PRESERVED_NO_REPORT')
print(json.dumps(doc,separators=(',',':'),sort_keys=True))
PY
