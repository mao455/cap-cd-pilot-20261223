from evaluate import *
def author(name):
 folder=root/'private'/('work_'+name)
 src=root/'delivery'/name
 assert filemap(src)==json.load(open(src.with_suffix('.json')))
 shutil.copytree(src,folder)
 for f in (folder/'task').rglob('*'):
  if f.is_file():f.chmod(0o600)
 b=Broker(folder)
 p=launch()
 spent=0
 dest=root/'receipts'/name
 try:
  tid=start(p,dest,[tool])
  msg=Path('prereg/task.txt').read_text()+'\n\n'+(folder/'RESOURCES.md').read_text()
  write(dest/'delivery.json',dict(files=filemap(folder),message_sha=sha(msg.encode()),start=datetime.datetime.now().astimezone().isoformat()))
  for idx in (1,2,3):
   rd=dest/str(idx)
   s=time.monotonic()
   err=None
   try:
    turn(p,tid,rd,msg,handler=b.handle,limit=max(1,int(3600-spent)),ceiling=44000)
   except Exception as e:err=str(e)[:350]
   finally:signal.alarm(0)
   spent+=time.monotonic()-s
   saved=root/'snapshots'/name/str(idx)
   shutil.copytree(folder/'task',saved/'task')
   write(saved/'manifest.json',filemap(saved/'task'))
   print('saved',name,idx,round(spent,1),b.calls,b.images,err,flush=True)
   write(rd/'cost.json',dict(active_cumulative_s=spent,tools=b.calls,images=b.images,chars=b.writes,error=err,end=datetime.datetime.now().astimezone().isoformat()))
   if err or spent>=3600:break
   if idx<3:
    result=run_tests(folder,idx,rd)
    msg=json.dumps(dict(receipt=result,next_submission=idx+1,seconds_left=int(3600-spent),lab_left=80-b.calls,image_left=12-b.images),ensure_ascii=False)
 finally:close(p)
if __name__=='__main__':
 signal.signal(signal.SIGALRM,lambda *a:(_ for _ in ()).throw(TimeoutError('active budget')))
 lock=json.load(open('prereg/lock.json'))
 for k,v in lock['hashes'].items():assert digest(Path(k))==v,k
 compare=json.load(open('audit/parity/compare.json'))
 assert compare['max_abs_rad']<=1e-6 and not compare['diff'] and compare['lengths'][0]==compare['lengths'][1]
 for name in json.load(open('prereg/random.json'))['order']:
  author(name)
 for name in json.load(open('prereg/random.json'))['order']:
  if Path('snapshots',name,'3').exists():run_tests(S/('work_'+name),3,root/'receipts'/name/'3')
