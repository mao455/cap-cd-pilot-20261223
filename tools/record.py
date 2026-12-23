from source import *
idx=json.loads((S/'cap/archive.json').read_text())
inputs=json.loads((S/'cap/archive_inputs.json').read_text())
if __name__=='__main__':
 items=list(grab(B,'configs/research','protocol/configs',lambda n:n.endswith('protocol.yaml')))
 items+=list(grab(B,'b2d','lib/b2d',lambda n:n in ['b2d/lab/geometry.py','b2d/policies/custom.py','b2d/lab/golf27/audit.py','b2d/lab/golf27/strict.py','b2d/lab/golf27/geometry.py']))
 write(S/'protocol_sources.json',items)
 log={}
 for k in ['G315','G316','G321','G324',*[f'G{i}' for i in range(327,334)]]:
  v=idx[k]
  base=Path('runs/lab/runs')/v['run']
  files=[(base/name,name) for name in ['commands.json','control_parameters.json','loaded_policy.json','policy.log','audit/decisions.jsonl']]
  files.append((Path(v['card']),'card.json'))
  if 'record' in v.get('post',{}):files.append((Path(v['post']['record']),'record.hdf5'))
  for rel,name in files:
   if not (B/rel).is_file():print('missing',str(rel));continue
   src=B/rel
   dest=S/'archive'/k/name
   h=seal(src,dest)
   if str(rel) in inputs:assert inputs[str(rel)]==h,rel
   log[str(dest.relative_to(root))]=[str(rel),h,src.stat().st_size,('matched' if str(rel) in inputs else 'new hash')]
  print(k,len(files),flush=True)
 write(S/'archive_manifest.json',log)
