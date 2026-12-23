from source import *
import numpy as np,cv2,h5py,csv,collections
cv2.setNumThreads(1)
cases=['G315','G316','G321','G324']
totals={}
for case in cases:
 folder=S/'archive'/case
 take=json.load(open('audit/binding.json'))[case]['take'][0]
 results=json.load(open(folder/'outcome.json'))
 dec=list(map(json.loads,open(folder/'audit/decisions.jsonl')))
 with h5py.File(folder/'record.hdf5','r') as f:
  cams=list(f['cameras'])
  assert np.max(abs(f['action/commanded'][:]-[a['issued'] for a in dec]))==0
  assert np.max(abs(f['robot/qpos'][:]-[a['q'] for a in dec]))==0
  z=f['objects/obj_058_golf_ball_4/pose_world'][:,2];dz=1000*(z-z[0])
  raw=json.load(open('private/cap/archive.json'))[case]['post']
  assert hashlib.sha256(z.tobytes()).hexdigest()==raw['z_sha']
  stats=[];folder2=S/'feed'/case;folder2.mkdir(parents=True,exist_ok=True)
  matches=0
  for i in range(0,815):
   a=dec[i]
   d=dict(q=np.float32(a['q']),last=np.float32(a['last_command'] if i else json.load(open(folder/'layout.json'))['initial_hold_target']),issued=np.float32(a['issued']))
   for k in cams:
    v=f['cameras'][k]['rgb'][i]
    d[k]=v
    if i in (0,5,take-1,take):
     pixels=cv2.cvtColor(cv2.imdecode(v,1),cv2.COLOR_BGR2RGB)
     matches+=int(hashlib.sha256(pixels.tobytes()).hexdigest()==a['cameras'][k]['sha256'])
   np.savez(folder2/f'{i}.npz',**d)
   if i==take and case=='G315':
    out=root/'stage/sample';out.mkdir(exist_ok=True)
    for k in cams:cv2.imwrite(str(out/(k+'.png')),cv2.imdecode(d[k],1))
    np.savez(out/'input.npz',q=d['q'],last=d['last'],tick=np.int64(i))
   if i>take and dz[i]>30 and dz[i]<80:
    ids=[j for j,n in enumerate(a['names']) if '_finger' in n]
    diff=np.array(a['q'])-a['last_command']
    stats.append([i,float(dz[i]),float(np.max(abs(diff[ids]))*1e3)])
  totals[case]=dict(take=take,terminal=results['terminal_spatial_inside'],physical=results['physical_stages'][1],max_rise_mm=float(max(dz)),jpeg_same=matches,jpeg_checked=20,band=stats,align='q and commanded identical over 1190',z534=float(dz[534]))
  print(case,take,totals[case]['max_rise_mm'],len(stats),np.percentile([r[-1] for r in stats],[0,50,100]) if stats else None,flush=True)
write('audit/samples.json',totals)
for file,cols in [('full.csv',['terminal_known','ball2_terminal','ball1_terminal','layout','ball2_held','open2_issued']),('main01/cases.csv',['group','alt','stable','held','closed','empty','unsafe'])]:
 data=list(csv.DictReader(open(S/'p4results'/file)))
 for k in cols:print(k,collections.Counter(v[k] for v in data).most_common(10))
 if 'cases' in file:
  print(collections.Counter((v['closed'],v['held'],v['stable'],v['empty']) for v in data if v['alt']=='0' and v['group'] in 'ABCD'))

