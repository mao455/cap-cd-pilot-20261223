from inspect_run import *
def summarize():
 stats=run()
 ids=json.load(open('prereg/random.json'))
 data={};runtime={}
 for key,rows in stats.items():
  account=json.load(open(Path('receipts')/key/'channel.json'))
  assert account['model']==MODEL and account['reasoningEffort']==EFFORT
  versions=[];access=[]
  for i,rec in rows.items():
   rd=Path('receipts')/key/str(i)
   tests=rec['results']
   snap=Path('snapshots')/key/str(i)/'task'
   if not snap.exists():continue
   files=filemap(snap)
   tr={}
   for f in snap.rglob('*.py'):
    try:tree=ast.parse(f.read_text())
    except SyntaxError:continue
    tr[str(f.relative_to(snap))]=dict(imports=sorted({(m.module if isinstance(m,ast.ImportFrom) else m.names[0].name) or '' for m in ast.walk(tree) if isinstance(m,(ast.Import,ast.ImportFrom))}),api=[(getattr(m,'name'),m.lineno) for m in ast.walk(tree) if isinstance(m,(ast.FunctionDef,ast.ClassDef))],file_io=[(m.lineno,ast.unparse(m)[:135]) for m in ast.walk(tree) if isinstance(m,ast.Call) and (getattr(m.func,'attr','') in ['read_text','open','load','read_bytes','imread','system','popen','getenv'] or getattr(m.func,'id','') in ['open','exec','eval','__import__'])])
   cost=rec['cost']
   access.append(dict(snapshot=i,sources=tr))
   versions.append(dict(round=i,seconds=round(cost.get('active_cumulative_s',0),1),tools=cost.get('tools'),images=cost.get('images'),updates=rec['updates'],output=rec['usage'].get('outputTokens'),input=rec['usage'].get('inputTokens'),error=cost.get('error'),changed=rec['delta'],entry=files.get('entry.py'),configuration=files.get('config.json'),tests={k:[v.get('status'),v.get('changed'),v.get('intent'),v.get('handoff'),v.get('guard_change'),v.get('phase'),v.get('kind')] for k,v in tests.items()}))
  data[key]=dict(versions=versions,role=ids['roles'][key],thread=account['thread_sha'])
  runtime[key]=access
 return data,runtime
if __name__=='__main__':
 data,runtime=summarize()
 if '--seal' in sys.argv:
  write('audit/summary.json',data);write('audit/source_check.json',runtime)
 print(json.dumps(data,ensure_ascii=False)[:3500])
