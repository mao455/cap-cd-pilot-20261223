from box import *
from concurrent.futures import ThreadPoolExecutor
base2=Path('audit/parity')
base2.mkdir(exist_ok=True)
def get(kind):
 dst=base2/(kind+'.jsonl')
 k='G315'
 code='TAKE=297\n'+Path('tools/recalc.py').read_text()
 opts={'/impl':S/'reference','/cfg':S/'archive'/k/'control_parameters.json','/data':S/'feed'/k}
 if kind=='module':
  opts['/impl']=S/'implementation/module'
  opts['/work/task']=S/'implementation'
  code=code.replace("from controller import Policy","")
  code=code[:code.index('p=Policy(layout)')]+'''from task.entry import Controller
controller=Controller(layout)
p=controller.engine
'''+code[code.index('p.event='):]
  code=code[:code.index(' p.observe(obs)')]+''' if t<TAKE:
  controller.prefix(obs,t,last)
  a=np.float32(p.control_report["issued"])
 else:
  action,intent,handoff=controller.step(obs,t,last)
  a=action[0]
  assert intent==bool(getattr(p.mesh,'release_authorized',False)) and handoff==bool(p.second_finished)
'''+code[code.index(' print(json.dumps(dict(t=t,'):]
 rc,s=box(root/'stage',code,1100,opts)
 if dst.exists():dst.rename(dst.with_suffix('.failed'))
 dst.write_text(s)
 if rc:print(kind,rc,s[-750:],flush=True);return None
 d=[json.loads(x) for x in s.splitlines()]
 print(kind,len(d),s[-290:],flush=True)
 return d
def compare(a,b):
 if not a or not b:return
 diff=[];maxerr=0
 for i,j in zip(a,b):
  if 't' not in i or 't' not in j:
   if i!=j:diff.append([i,j])
   continue
  err=max(abs(u-v) for u,v in zip(i['action'],j['action']))
  maxerr=max(err,maxerr)
  if err>1e-6 or any(i[k]!=j[k] for k in i if k not in ['action','dt']):diff.append([i['t'],err])
 r=dict(lengths=[len(a),len(b)],diff=diff[:2],max_abs_rad=maxerr,first_historical_divergence=next(([i['t'],i['hist']] for i in a if i.get('hist',0)>1e-6),None),conditioned=any('conditioned'in i for i in a),last={k:v for k,v in a[-1].items() if k!='action'})
 write(base2/'compare.json',r)
 print(r)
if __name__=='__main__':
 with ThreadPoolExecutor(2) as pool:compare(*pool.map(get,['reference','module']))
