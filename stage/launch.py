import sys,json,random
from pathlib import Path
import cv2,numpy as np
from contract import JointLayout, Obs
from collision import Geometry
from safety import select
ROOT=Path(__file__).resolve().parent
URDF=(ROOT/'robot/urdf/Multi_UR5_wuji_with_flange.urdf').resolve()
def layout():
    return JointLayout.from_dict(json.loads((ROOT/'layout.json').read_text()))
def sample():
    x=np.load(ROOT/'sample/input.npz',allow_pickle=False)
    rgb={p.stem:cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB) for p in sorted((ROOT/'sample').glob('*.png'))}
    return Obs(x['q'],rgb,''),int(x['tick']),x['last']
def build(spec):
    from task.entry import Controller
    return Controller(spec)
def checked(result,spec,geom,q,last):
    cmd,i,h=result
    if not isinstance(cmd,np.ndarray) or cmd.dtype!=np.float32 or cmd.shape!=(1,len(spec.names)) or type(i)!=bool or type(h)!=bool: raise TypeError("contract")
    spec.pack(spec.unpack(cmd[0]))
    a,guard=select(spec,geom,q,last,cmd[0])
    if a is None:raise RuntimeError("rejected")
    return spec.pack(spec.unpack(np.float32(a)))[None,:],i,h
if __name__=='__main__':
    random.seed(0)
    np.random.seed(0)
    cv2.setNumThreads(1)
    spec=layout()
    ctrl=build(spec)
    print("initialized")
    if "--sample" in sys.argv:
        obs,t,last=sample()
        print(checked(ctrl.step(obs,t,last),spec,Geometry(URDF),obs.q,last))
