from source import *
import numpy as np,h5py,cv2
data={}
for k in ('G315','G316','G321','G324'):
 folder=S/'archive'/k
 d=list(map(json.loads,open(folder/'audit/decisions.jsonl')))
 stats=[]
 with h5py.File(folder/'record.hdf5') as f:
  for p in sorted((folder/'raw_checks').glob('*.npz')):
   a=np.load(p,allow_pickle=False)
   i=int(p.stem.split('_')[-1])-1
   idx=[r['tick'] for r in d if np.array_equal(np.float32(r['q']),a['q']) and all(hashlib.sha256(a[m].tobytes()).hexdigest()==r['cameras'][m]['sha256'] for m in a if m.startswith('cam_'))]
   v=idx[0] if idx else i
   matches={}
   for m in a:
    if m=='q':continue
    j=f['cameras'][m]['rgb'][v];im=cv2.cvtColor(cv2.imdecode(j,1),cv2.COLOR_BGR2RGB)
    matches[m]=[round(float(abs(im.astype(float)-a[m]).mean()),3),int(np.max(abs(im.astype(float)-a[m])))]
   stats.append(dict(file=p.name,rows=idx,compare_tick=v,mean_and_max=matches))
 data[k]=stats
write('audit/packet_alignment.json',data)
print(data['G315'])
