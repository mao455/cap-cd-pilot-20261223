import numpy as np
from pathlib import Path
import json
F=640*15./20.955
BASE_R=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
BASE_T=np.array([.5,-.43,.75])
def base(world):return BASE_R.T@(np.asarray(world)-BASE_T)
def world(p):return BASE_R@np.asarray(p)+BASE_T
SF=640*7.34/20.955
ORIGIN=np.array([-.06,-.3,1.5])
Z=np.array([0.,.3,-.68]);Z/=np.linalg.norm(Z)
ROT=np.column_stack(([1.,0.,0.],np.cross(Z,[1.,0.,0.]),Z))
def project(p,view="cam_overhead"):
 w=world(p)
 if view=="cam_overhead":return [320+F*w[0]/(1.8-w[2]),240-F*w[1]/(1.8-w[2])]
 if view not in ("cam_stereo_left","cam_stereo_right"):raise KeyError(view)
 x,y,z=ROT.T@(w-ORIGIN)
 return [320+SF*(x-0.12*(view=="cam_stereo_right"))/z,240+SF*y/z]
WRISTS=json.loads(Path(__file__).with_name('wrist.json').read_text())
