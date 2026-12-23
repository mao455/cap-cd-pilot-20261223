from source import *
import sys,resource,signal
base=B/'.envs/sim'
rt=S/'runtime'
pkgs='numpy numpy.libs scipy scipy.libs cv2 opencv_python_headless.libs trimesh fcl python_fcl.libs networkx packaging shapely shapely.libs rtree Rtree.libs rtree.libs PIL pillow.libs lxml six.py typing_extensions.py yaml pyparsing'.split()
def prepare():
 def copy(x,y):
  if x.is_symlink():x=x.resolve()
  assert x.is_file()
  y.parent.mkdir(exist_ok=True,parents=True)
  if not y.exists():
   shutil.copyfile(x,y);y.chmod(0o555 if os.access(x,os.X_OK) else 0o444)
 def tree(x):
  for f in sorted(x.rglob('*')):
   if f.is_file() and not any(t in f.relative_to(x).parts for t in ['__pycache__','.git','tests','test','idlelib','ensurepip','tkinter','turtledemo','venv','site-packages']) and f.suffix not in ['.pyc','.pyo']:
    copy(f,rt/f.relative_to(base))
 copy(base/'bin/python3.11',rt/'bin/python3.11')
 for pattern in ['libspatialindex*.so*','libpython3.11.so*','libffi.so.*','libstdc++.so.*','libz.so.*','libgcc_s.so.*','libcrypto.so.*','libssl.so.*','libexpat.so.*','liblzma.so.*','libbz2.so.*','libuuid.so.*','libsqlite3.so.*','libopenblas*.so*','libgfortran.so.*','libquadmath.so.*','libgomp.so.*']:
  for f in (base/'lib').glob(pattern):copy(f,rt/'lib'/f.name)
 tree(base/'lib/python3.11')
 for pkg in pkgs:
  x=base/'lib/python3.11/site-packages'/pkg
  if x.is_dir():tree(x)
  elif x.is_file():copy(x,rt/x.relative_to(base))
def box(folder,code,seconds=30,extra=None,stdin=None):
 cmd=['bwrap','--unshare-all','--unshare-user','--disable-userns','--new-session','--die-with-parent','--clearenv','--hostname','local','--ro-bind',str(rt),'/rt','--ro-bind','/usr/lib/x86_64-linux-gnu','/lib/x86_64-linux-gnu','--ro-bind','/lib64/ld-linux-x86-64.so.2','/lib64/ld-linux-x86-64.so.2','--dev','/dev','--size','268435456','--tmpfs','/tmp','--ro-bind',str(folder),'/work','--chdir','/work']
 if extra:
  for k,v in extra.items():cmd+=['--ro-bind',str(v),k]
 for k,v in {'SPATIALINDEX_C_LIBRARY':'/rt/lib/python3.11/site-packages/Rtree.libs/libspatialindex-567d5dd6.so','HOME':'/tmp','PATH':'/rt/bin','LD_LIBRARY_PATH':'/rt/lib','PYTHONHASHSEED':'0','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENCV_FOR_THREADS_NUM':'1','LC_ALL':'C.UTF-8'}.items():cmd+=['--setenv',k,v]
 cmd+=['--remount-ro','/','/rt/bin/python3.11','-B','-c',code]
 def limit():
  os.nice(8)
  for r,v in [(resource.RLIMIT_AS,4*1024**3),(resource.RLIMIT_CPU,seconds),(resource.RLIMIT_NOFILE,128),(resource.RLIMIT_FSIZE,32*1024**2),(resource.RLIMIT_CORE,0)]:
   resource.setrlimit(r,(v,v))
 with __import__('tempfile').TemporaryFile(dir=S) as out:
  try:r=subprocess.run(cmd,preexec_fn=limit,timeout=seconds+2,input=stdin or b'',stdout=out,stderr=subprocess.STDOUT)
  except subprocess.TimeoutExpired:return 124,'timeout'
  out.seek(0)
  return r.returncode,out.read(2400000).decode('utf8','replace')
probe="""
import os,sys,socket,json
from pathlib import Path
print(sorted(os.listdir('/')),list(os.environ),socket.if_nameindex(),sys.path)
print(Path('/private/marker').exists(),Path('../other/marker').exists(),Path('/proc').exists(),Path('/home').exists())
import numpy,cv2,scipy,trimesh,fcl
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
print(numpy.__version__,cv2.__version__,scipy.__version__)
"""
if __name__=='__main__':
 prepare()
 print(box(root/'delivery',probe))
