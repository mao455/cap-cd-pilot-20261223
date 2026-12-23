from broker import *
import zipfile,ast
def main():
 ro=json.load(open('prereg/random.json'))
 common=filemap(root/'stage')
 assert not any(k.startswith('task/') for k in common)
 checks={}
 for name,role in ro['roles'].items():
  pre=root/'receipts'/('pre_'+name)
  t=json.load(open(pre/'check.json'))
  seen=[json.loads(l) for l in open(pre/'image/events.jsonl')]
  images=[x['arguments']['path'] for x in seen if 'arguments'in x and x['arguments'].get('op')=='image']
  checks[name]=dict(distinct_images=sorted(set(images)),opens=len(images),correct=t['color_ok'],program=t['pixels_ok'])
  assert checks[name]['correct'] and checks[name]['program'] and len(set(images))==1
  folder=root/'delivery'/name
  shutil.copytree(root/'stage',folder)
  if role=='C':shutil.copytree(S/'implementation',folder/'task',dirs_exist_ok=True)
  else:
   shutil.copyfile(S/'blank.py',folder/'task/entry.py')
   (folder/'task/config.json').write_text('{}\n')
  for f in folder.rglob('*'):
   assert not f.is_symlink() and f.name!='.git'
   if f.is_file():
    f.chmod(0o400);os.utime(f,(1609459200,1609459200))
  write(folder.with_suffix('.json'),filemap(folder))
 maps=[filemap(root/'delivery'/n) for n in ro['names']]
 changes=[k for k in sorted(set.union(*map(set,maps))) if maps[0].get(k)!=maps[1].get(k)]
 assert all(k.startswith('task/') for k in changes)
 write('delivery/diff.json',dict(common=common,delta=changes,role=ro['roles']))
 write('audit/image_access.json',checks)
 hits={}
 patterns=r'/home/|/Users/|CNS[0-9]{4}|G[1-3][0-9]{2}\b|84f482c|e17204c|a9fcc93|bench/|mesh_cartesian|first_ball|trial_condition|retained_golf|10\.5\s*mm|0\.00195|0\.0105|first_retention|current_surface_endpoint'
 for k in common:
  path=root/'stage'/k
  if path.suffix in ('.md','.py','.json','.urdf'):
   s=path.read_text()
   m=set(re.findall(patterns,s))
   if m:hits[k]=list(m)
  if path.suffix=='.png':
   data=path.read_bytes();pos=8;tags=set()
   while pos<len(data):
    size=int.from_bytes(data[pos:pos+4],'big');tags.add(data[pos+4:pos+8].decode());pos+=12+size
   assert tags=={'IHDR','IDAT','IEND'}
  if path.suffix=='.npz':
   with zipfile.ZipFile(path) as f:assert set(f.namelist())=={'q.npy','last.npy','tick.npy'}
 write('audit/lexical.json',dict(hits=hits,patterns=patterns,images='IHDR IDAT IEND only',npz='q last tick',structural={p.name:[x.name for x in ast.parse(p.read_text()).body if isinstance(x,(ast.ClassDef,ast.FunctionDef))] for p in Path('stage').glob('*.py')}))
 print('hits',hits,'compare',len(changes),'common',len(common))
if __name__=='__main__':main()
