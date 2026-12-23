from pathlib import Path
import cv2,numpy as np,sys,json,time,hashlib,contextlib,io
cv2.setNumThreads(1)
from contract import Obs,JointLayout
sys.path.insert(0,'/impl')
from controller import Policy
layout=JointLayout.from_dict(json.load(open('layout.json')))
params=json.load(open('/cfg'))
p=Policy(layout)
p.configure(params)
p.reset()
p.event=lambda *a,**kw:None
def obs_frame(t):
 with np.load('/data/'+str(t)+'.npz',allow_pickle=False) as x:
  rgb={k:cv2.cvtColor(cv2.imdecode(x[k],1),cv2.COLOR_BGR2RGB) for k in x if k.startswith('cam_')}
  return Obs(x['q'],rgb,''),x['last'],x['issued']
start=time.monotonic()
for t in range(815):
 obs,last,issued=obs_frame(t)
 p.observe(obs)
 p.last_target=last.copy()
 if t==TAKE and p.second_started==None:
  print(json.dumps(dict(conditioned=t)),flush=True)
  p.second_started=t-1;p.mode='second_observe';p.first_retention_tick=t-1
 a=p.act(obs)[0]
 print(json.dumps(dict(t=t,action=a.tolist(),hist=float(np.max(abs(a-issued))),owner=p.control_report.get('owner'),guard=p.control_report['guard'].get('selected'),error=p.failure_reason,mode=p.mode,started=p.second_started,intent=bool(getattr(p.mesh,'release_authorized',False)),done=bool(p.second_finished),dt=round(time.monotonic()-start,3))),flush=True)
 if p.second_finished or p.second_failed or t>=TAKE+15 and p.mesh is None:break
