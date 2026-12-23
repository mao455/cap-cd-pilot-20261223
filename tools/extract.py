from source import *
import ast,re
pub=root/'stage'
old=S/'old'
priv=S/'reference'
task=S/'implementation'
def emit(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(s)
def dump(p,v):emit(p,json.dumps(v,ensure_ascii=False,indent=2))
def clean(s):
 tree=ast.parse(s)
 for n in ast.walk(tree):
  if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.Module)):
   n.body=[z for z in n.body if not (isinstance(z,ast.Expr) and isinstance(z.value,ast.Constant) and isinstance(z.value.value,str))]
   if not n.body:n.body=[ast.Pass()]
 return ast.unparse(ast.fix_missing_locations(tree))+'\n'
def cp(p,v):
 if not v.exists():shutil.copytree(p,v)
def generate():
 for p in [pub,priv,task]:p.mkdir(exist_ok=True)
 lay=json.load(open(S/'archive/G315/layout.json'))
 dump(pub/'layout.json',{k:lay[k] for k in ['active_joint_names','groups','initial_hold_target','lower','upper']})
 cp(S/'robot',pub/'robot')
 emit(pub/'contract.py',clean((S/'lib/b2d/control.py').read_text().split('    @classmethod\n    def from_remote')[0]+'\n@dataclass(frozen=True)\nclass JointLayout:'+ (S/'lib/b2d/control.py').read_text().split('class JointLayout:')[1]))
 geo=(S/'lib/b2d/lab/geometry.py').read_text().replace('from .core import sha','def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()')
 emit(pub/'kinematics.py',clean(geo.split('def clearances')[0]+'def minimum_hand_z'+geo.split('def minimum_hand_z')[1]))
 emit(pub/'collision.py',clean((old/'path_geometry.py').read_text().replace('reach27-M-v1','nominal')))
 emit(pub/'safety.py',clean((old/'tracking_guard.py').read_text()))
 emit(pub/'optics.py','''import numpy as np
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
''')
 dump(pub/'wrist.json',json.load(open(old/'calibration.json')))
 dump(task/'config.json',json.load(open(S/'archive/G315/control_parameters.json')))
 for dst in [priv,task/'module']:
  cut=dst!=priv
  emit(dst/'hold.py',clean((S/'lib/b2d/policies/custom.py').read_text().replace('from b2d.control','from contract')))
  for f in old.glob('*.py'):
   s=f.read_text()
   if cut and f.stem in ['soccer_silhouette','bimanual','path_geometry','tracking_guard']:continue
   if f.stem=='first_ball':
    s=s.replace("Path(__file__).resolve().parents[6]/'data/dex2bench_dataset/Robots_p/ur5+wuji/urdf/Multi_UR5_wuji_with_flange.urdf'","Path('robot/urdf/Multi_UR5_wuji_with_flange.urdf').resolve()").replace('from b2d.policies.custom','from hold').replace('from b2d.lab.geometry','from kinematics')
   if cut:
    s=s.replace('from path_geometry import','from collision import').replace('from tracking_guard import','from safety import')
    if f.stem=='controller':
     s=s.replace('import bimanual','').replace('Retention, soccer, overhead_identity, still_visible','Retention')
     s=s[:s.index('    def observe_third')]+s[s.index('    def act(self,obs):'):]
     s=s.replace('return self.observe_third(obs,environment_valid)','raise StopIteration')
     s=s.replace("self.parameters={'grasp_index':0,'grasp_objective':'travel'}","self.parameters=json.loads((folder.parent/'config.json').read_text())")
     s=s.replace("self.grasps=json.loads((folder/'mesh_nominal_grasps.json').read_text())['plans']","self.grasps=[None,json.loads((folder/'mesh_nominal_grasps.json').read_text())['plans'][0]]")
     s=s[:s.index('        if target is not None and self.carry')]+s[s.index('        elif target is not None and self.safety_route'):].replace('        elif target is not None and self.safety_route','        if target is not None and self.safety_route',1)
     for a,z in [("        if 'handoff_goal'","        if 'box_acquisition'"),("        if 'pad_support'","        if 'trial_condition'"),("        if 'route_preference'","        if 'transport_route'")]:
      s=s[:s.index(a)]+s[s.index(z):]
     s=s.replace("not 0<=index<len(self.grasps)","index!=1")
    if f.stem=='first_ball':s=s[:s.index('        record=dict(skill_event=')]+'        pass\n'+s[s.index('    def switch'):]
    if f.stem=='next_ball':s=s[:s.index('def large_ball')]
    s=clean(s)
   emit(dst/f.name,s)
  for f in old.glob('*.json'):
   data=json.load(open(f))
   if cut:
    if f.stem=='mesh_nominal_grasps':data={'plans':[data['plans'][1]]}
    if f.stem=='prior':data={k:v for k,v in data.items() if k in ['orientation','palm_minus_ball','open_hand','closed_hand','held_visual_center','physical_radius_prior_m']}
    if f.stem=='wrist_nominal_prior_v2':data={'camera':data['camera']}
   dump(dst/f.name,data)
if __name__=='__main__':generate()
