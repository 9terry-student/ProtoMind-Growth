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
W=Path.cwd();OLD=W/'A3-owner-custody/130';S=W/'A3-owner-custody/131'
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
assert git('rev-parse','HEAD','HEAD^{tree}','HEAD:protomind_core').decode().splitlines()==['f663decbbf2986bcb937a15e549109ac76948916','0fefa6fb453992add61f9f7bb43613ae0aeaa606','dd1e3f572f408dff9a76d6fb5723de435820b9b5']
assert sha256(git('ls-files','--stage','-z')).hexdigest()=='899bcfcd7ad27768177c92404c615df838181ca351d982dd722df8ac2e085f4b'
c=pin(S/'returned-receipt-final/FKC-131_FINAL_VERIFIED_RESUME.json','595657ad797795ba0753a8c51fe2151b25ef35a62bc20def15360237e78bd036')
I=S/'final-f663decbbf29/independent-returned.git';assert I.is_dir() and not I.is_symlink()
assert not any('Lab' in v for v in (I/'objects/info/alternates').read_text().splitlines())
ref='refs/heads/'+c['branch'];assert c['branch']==git('branch','--show-current').decode().strip() and c['bundle']['sha256']=='93d8748cb6306503a79e84224e642bdae3805df755460c3e248d76d0b1aeea5e'
assert sp.check_output(['git','--git-dir='+str(I),'rev-parse',ref,ref+'^{tree}',ref+':protomind_core'])==git('rev-parse','HEAD','HEAD^{tree}','HEAD:protomind_core')
n=pin(S/'FKC-131_D_NATIVE_CARDS.json','0957e31281ff8faecbf2203b420b4e30c3558ba6249404b6e9916629a267f632')
j=pin(S/'FKC-131_D_JOINT_CARDS.json','69719677d69822bc82a139b6b7117b8039003216de1af8ff9154cfa14eac144a')
k=pin(OLD/'FKC-130_D_JOINT_CARDS.json','120c5bd7dc78b064a78ddafce5273e5854ad54dbd2891f532b6309ce6b261bce')
f=pin(L.parent/'fkc131-machine/final-frozen.json','7f4ae7fb2e96e5d46c84eb57d3f1b7aaec6fd89a464ecf2f61aa685816064327')
assert sum(x['bytes'] for x in f['files'].values())==32486598 and c['commit']==f['commit']==git('rev-parse','HEAD').decode().strip()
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
growth=3*8*1600000+16000000
assert 0<maxzip<64<<20 and dmax==58467730 and jmax==216490428 and max(t[3] for t in incoming)==249011501
mem={}
for q,k0 in [('/proc/meminfo','MemAvailable:'),('/proc/vmstat','oom_kill ')]:
 mem[k0.strip(' :')]=next(int(x.split()[1])for x in Path(q).read_text().splitlines()if x.startswith(k0))
assert mem['MemAvailable']>8250000 and mem['oom_kill']==0
u=used(L/'.git');free=shutil.disk_usage(W).free
grow=lambda x:(x*11+9)//10
prev=13158367232-13018689536;prev_s=32486598
trans=15*maxzip+8000000
limits={'min_floor':4880000001,'plan_all_in':4624000000+grow(prev)+3*grow(prev_s)+2097152,
  'high_water_stress':4936307773,'used_before_final_return':prev,'frozen':prev_s,'plan_prior':grow(prev),'plan_stages_110':grow(prev_s),
  'extra':2097152,'trans':trans,'trans_floor':4380000000+2*trans,
  'primary_limit':500000000,'git_projection':u+trans,'largest':maxzip,'head_growth_max':dmax+growth+65536,
  'joint_growth_max':jmax+growth,'limit':LIMIT}
if max(limits['head_growth_max'],limits['joint_growth_max'])>LIMIT:print('BLOCKED_BY_PROSPECTIVE_VOLUME',json.dumps(dict(incoming=incoming,limits=limits,used=u,free=free),separators=(',',':')))
assert max(limits['head_growth_max'],limits['joint_growth_max'])<=LIMIT
assert free>=max(limits['min_floor'],limits['plan_all_in'],limits['high_water_stress'],limits['trans_floor'])
assert u+trans<500000000 and used(L/'fkc131')<350000000
assert (L.parent/'fkc131-machine').exists() and not (L.parent/'fkc132-machine').exists() and not (L/'fkc132').exists()
assert not any(k.startswith('fkc') or k.startswith('protomind_core') for k in sys.modules)
doc=dict(utc=datetime.now(timezone.utc).isoformat(),memory=mem,limits=limits,
 system=dict(free=free,prior_stage=used(L/'fkc131'),local_index_and_git=u,margin=free-4380000000,working_restored=used(L.parent/'fkc131-machine'),previous_machine_directory_materialized=True),
 incoming=incoming)
print(json.dumps(doc,separators=(',',':'),sort_keys=True))

PY
