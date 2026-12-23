from source import *
import struct,numpy as np
for case in ('G315','G316','G321','G324'):
 take=json.load(open('audit/binding.json'))[case]['take'][0]
 with (S/'feed'/(case+'.bin')).open('wb') as out:
  for t in range(take+1):
   with np.load(S/'feed'/case/(str(t)+'.npz'),allow_pickle=False) as d:
    b=d['q'].tobytes()+d['last'].tobytes()
    for k in sorted(n for n in d.files if n.startswith('cam_')):
     x=d[k].tobytes()
     b+=struct.pack('<I',len(x))+x
    out.write(struct.pack('<I',len(b))+b)
 print(case,take)
