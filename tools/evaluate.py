from broker import *
import ast
def test(folder,case,trial):
 out=trial/(case+'.json')
 t0=time.monotonic()
 code=Path('tools/testcase.py').read_text()
 take=json.load(open('audit/binding.json'))[case]['take'][0]
 rc,raw=box(folder,'take='+str(take)+'\n'+code,540,stdin=(S/'feed'/(case+'.bin')).read_bytes())
 try:
  x=json.loads(raw.strip().splitlines()[-1]);assert rc==0
 except Exception:
  (trial/(case+'.txt')).write_text(raw[:5000])
  x=dict(status='timeout' if rc==124 else 'unknown')
 x.update(elapsed_s=time.monotonic()-t0,rc=rc)
 write(out,x)
 return {k:x[k] for k in ('status','phase','kind','intent','handoff','changed','guard_change') if k in x}
def unit(folder):
 failures=[]
 for f in (folder/'task').rglob('*.py'):
  try:compile(f.read_bytes(),str(f.relative_to(folder)),'exec')
  except Exception:failures.append(str(f.relative_to(folder)))
 rc,out=box(folder,"""from launch import *
s=layout()
assert np.array_equal(s.pack(s.unpack(s.initial_target)),s.initial_target)
for value in (s.upper+1,np.full_like(s.upper,np.nan)):
 try:s.pack(s.unpack(value))
 except ValueError:continue
 raise AssertionError
ctrl=build(s)
assert callable(ctrl.prefix) and callable(ctrl.step)
print('ready')
""",40)
 return dict(syntax_failures=failures,layout_and_init=rc==0 and out.strip().endswith('ready'))
def run_tests(folder,idx,trial):
 start=time.monotonic()
 temp=trial/'runtime'
 shutil.copytree(folder,temp,ignore=shutil.ignore_patterns('sample'))
 # No author access to files outside their runtime. There is no future stream after the first action.
 result=dict(round=idx,checks=unit(temp),feedback='offline_only')
 for a,case in enumerate([['G315','G316'],['G321','G324'],['G315','G321']][idx-1]):
  result['input_'+str(a+1)]=test(temp,case,trial)
 write(trial/'receipt.json',result)
 print('checks',idx,round(time.monotonic()-start,1),result,flush=True)
 return result
