from pathlib import Path
import os,json,shutil,subprocess,hashlib,stat
root=Path(__file__).resolve().parents[1]
os.chdir(root)
os.umask(0o077)
S=root/'private'
B=root.parent/'bench'
P=root.parent/'policyik-ur5-wuji'
A=root.parent/'cap_offline_20261223'
revs={B:'84f482cab325e67a110177221a5298cfc472f736',P:'a9fcc93dd388bb5a896f3b027c094af591efdc9d',A:'e17204cea6417f38b446748a09a7615f24ef97ed'}
def git(repo,*args):
 return subprocess.check_output(['git','--no-optional-locks','-C',str(repo),*args],env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_TERMINAL_PROMPT='0'))
def digest(p):
 with p.open('rb') as fp:
  h=hashlib.sha256()
  for chunk in iter(lambda:fp.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def write(p,v):
 p=Path(p)
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,sort_keys=True)
 p.chmod(0o400)
def seal(src,dst):
 if src.resolve()!=src.absolute() or not src.is_file():raise ValueError(str(src))
 dst.parent.mkdir(exist_ok=True,parents=True)
 if not dst.exists():
  with src.open('rb') as r,dst.open('xb') as w:shutil.copyfileobj(r,w,1048576)
  dst.chmod(0o400)
 assert digest(dst)==digest(src)
 return digest(dst)
def grab(repo,prefix,out,only=None):
 r=revs[repo]
 for line in git(repo,'ls-tree','-r',r,'--',prefix or '.').decode().splitlines():
  meta,n=line.split('\t',1)
  mode,typ,oid=meta.split()
  if typ!='blob' or mode not in ('100755','100644') or (only and not only(n)):continue
  dst=S/out/Path(n).relative_to(prefix)
  if not dst.exists():
   dst.parent.mkdir(parents=True,exist_ok=True)
   data=git(repo,'cat-file','blob',oid)
   assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid
   with dst.open('xb') as fp:fp.write(data)
   dst.chmod(0o400)
  yield [str(repo.name),r,n,oid,str(dst.relative_to(root)),digest(dst)]
if __name__=='__main__':
 items=list(grab(A,'','cap',lambda n:n in 'PROTOCOL.md PRIOR.md README.md EVIDENCE.md archive.json archive_inputs.json source.json recheck.json withdraw.csv camera_candidates.json history.py cameras.py pinned.py'.split()))
 items+=list(grab(P,'p4','p4'))
 items+=list(grab(B,'research/work/golf27/B/rep1/mesh_cartesian_v2','old'))
 items+=list(grab(B,'docs/research/golf27','rules',lambda n:n.endswith('.md') and n.count('/')==3))
 items+=list(grab(B,'','protocol',lambda n:n in ['AGENTS.md','README.md']))
 write(S/'source.json',items)
 print(len(items))
 for name in 'full.csv main01/cases.csv main01/prefixes.csv main01/effects.csv main01/groups.csv table_replay.csv support_nominal.csv compare284_285.csv full315_316.png threshold.png'.split():
  src=P/'outputs/p4'/name
  if src.is_file():print(name,seal(src,S/'p4results'/name)[:12])
