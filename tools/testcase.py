import sys,os,io,random,signal,struct,contextlib,time,hashlib
import cv2,numpy as np,json
from pathlib import Path
from launch import layout,build,checked,Geometry,URDF,Obs
random.seed(0);np.random.seed(0);cv2.setRNGSeed(0);cv2.setNumThreads(1)
def expired(*a):raise TimeoutError
signal.signal(signal.SIGALRM,expired)
def one():
    phase='init'
    start=time.monotonic()
    try:
        spec=layout()
        authoritative=layout()
        geom=Geometry(URDF)
        signal.alarm(30)
        p=build(spec)
        assert callable(p.step) and callable(p.prefix)
        signal.alarm(0)
        init=time.monotonic()-start
        phase='prefix'
        elapsed=[]
        for t in range(take+1):
            stream=sys.stdin.buffer
            size=struct.unpack('<I',stream.read(4))[0]
            f=io.BytesIO(stream.read(size))
            q,last=(np.frombuffer(f.read(208),'<f4').copy() for j in range(2))
            obs=Obs(q.copy(),{k:cv2.cvtColor(cv2.imdecode(np.frombuffer(f.read(struct.unpack('<I',f.read(4))[0]),np.uint8),1),cv2.COLOR_BGR2RGB) for k in ['cam_overhead','cam_stereo_left','cam_stereo_right','cam_wrist_left','cam_wrist_right']},'')
            signal.alarm(30)
            begin=time.monotonic()
            if t<take:
                if p.prefix(obs,t,last.copy()) is not None:raise TypeError
                elapsed.append(time.monotonic()-begin)
            else:
                phase='step'
                res=p.step(obs,t,last.copy())
                phase='contract_guard'
                a,i,h=checked(res,authoritative,geom,q,last)
                raw=res[0]
                return dict(status='pass',prefix=t,init_s=init,step_s=time.monotonic()-begin,prefix_peak=max(elapsed),intent=i,handoff=h,changed=bool(np.any(np.abs(a-last)>1e-6)),guard_change=bool(np.any(np.abs(a-raw)>1e-6)),issued=hashlib.sha256(a.tobytes()).hexdigest(),proposed=hashlib.sha256(raw.tobytes()).hexdigest(),deltas=(a[0]-last).tolist())
            signal.alarm(0)
    except BaseException as e:
        signal.alarm(0)
        return dict(status='rejected',phase=phase,kind=type(e).__name__ if type(e).__module__=='builtins' else 'unspecified',prefix=locals().get('t'))
with open(os.devnull,'w') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
    r=one()
signal.alarm(0)
print(json.dumps(r))
