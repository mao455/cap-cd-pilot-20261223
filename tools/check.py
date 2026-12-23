from record import *
import xml.etree.ElementTree as ET
facts={}
def get(p):return json.load(open(p))
if __name__=='__main__':
 for item in sorted((S/'archive').iterdir()):
  k=item.name
  src=get(item/'loaded_policy.json')
  s=src['source']; c=get(item/'card.json')
  args=get(item/'commands.json')['server'];params=get(item/'control_parameters.json')
  target=B/'runs/lab/runs'/c['run_id']
  snap=Path(c['snapshot']); entry=Path(s['module'])
  assert args[args.index('--parameters')+1]==str(target/'control_parameters.json')
  assert args[args.index('--expected-snapshot')+1]==c['source_hash']==src['snapshot']
  assert params==s['parameters']==c['binding']['parameters']==c['parameters']==idx[k]['params']
  assert entry==snap/'research/work/golf27/B/rep1/mesh_cartesian_v2/controller.py'
  assert s['sha256']==digest(entry)==digest(S/'old/controller.py')
  hashes={}
  for f in (S/'old').iterdir():
   if f.suffix not in ('.py','.json'):continue
   assert digest(f)==digest(entry.parent/f.name),f
   hashes[f.name]=digest(f)
  for v in s['loaded_modules'].values():
   assert v['sha256']==digest(snap/v['path'])
  more={}
  for path,n in [(target/'audit/action_trace.jsonl','action_trace.jsonl'),(target/'audit/camera_trace.jsonl','camera_trace.jsonl'),(target/'audit/layout.json','layout.json'),(B/Path(idx[k]['card']).parents[1]/'records'/('golf27_'+k+'.json'),'outcome.json')]:
   more[n]=seal(path,item/n)
  assert get(item/'outcome.json')['terminal_spatial_inside']==idx[k]['terminal']
  events=[json.loads(l) for l in open(item/'policy.log') if l.startswith('{"skill_event"')]
  take=[e['tick']+1 for e in events if e.get('to')=='independent_golf']
  steps=[e['tick'] for e in events if (e.get('closure')or{}).get('probe_used')] if not any(isinstance(e.get('closure'),str) for e in events) else []
  facts[k]=dict(params=params,hashes=hashes,loaded=len(s['loaded_modules']),snapshot=c['source_hash'],argv_binding=True,terminal=idx[k]['terminal'],take=take,extra=more,probe_used=steps,box_branch=idx[k]['first_edge_trace'])
  print(k,take,steps,idx[k]['first_edge_trace'])
 for n,h in inputs.items():
  if 'G327_register.log' in n or 'G327_intent.json' in n:assert seal(B/n,S/'archive_extra'/Path(n).name)==h
 write('audit/binding.json',facts)
 write(S/'control_source.json',list(grab(B,'b2d','lib/b2d',lambda n:n=='b2d/control.py')))
 base=B/'data/dex2bench_dataset/Robots_p/ur5+wuji'
 robot=base/'urdf/Multi_UR5_wuji_with_flange.urdf'
 paths={robot}|{(robot.parent/m.get('filename')).resolve() for m in ET.parse(robot).findall('.//mesh')}
 print(len(paths))
 write(S/'robot.json',{str(path.relative_to(base)):seal(path,S/'robot'/path.relative_to(base)) for path in paths})
