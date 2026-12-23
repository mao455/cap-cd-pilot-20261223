from evaluate import *
from channel_fix import turn
def recover(name,idx):
 dest=root/'receipts'/name
 interrupted=dest/str(idx)
 cost=json.load(open(interrupted/'cost.json'))
 assert cost['error']=='unexpected item contextCompaction'
 v=dest/('incident'+str(idx))
 interrupted.rename(v)
 (root/'snapshots'/name/str(idx)).rename(root/'snapshots'/name/('incident'+str(idx)))
 rows=[json.loads(l) for l in (v/'events.jsonl').read_text().splitlines()]
 last=next(a['usage']['total'] for a in rows[::-1] if 'usage'in a)
 folder=S/('work_'+name);b=Broker(folder)
 b.calls=cost['tools'];b.images=cost['images'];b.writes=cost['chars']
 spent=cost['active_cumulative_s']
 remaining=44000-last['outputTokens']
 log=[]
 for x in rows:
  if 'arguments' in x:log.append(dict(tool=x['tool'],args=x['arguments']))
  if 'reply' in x:
   k=log[-1]['args']['op']
   if k in ['image','read','list']:log[-1]['return_sha']=sha(json.dumps(x['reply']).encode())
   else:log[-1]['return']=x['reply']
 packet=dict(kind='自动压缩时客户端中断，恢复同一工作区。此轮尚未提交。以下是本工作区的工具记录，文件和图像仍可读取。',round=idx,remaining_output_tokens=remaining,remaining_active_s=int(3600-spent),lab_left=80-b.calls,image_left=12-b.images,log=log)
 msg=(dest/'1'/'request.txt').read_text() if idx!=1 else (v/'request.txt').read_text()
 if idx!=1:msg+='\n'+(v/'request.txt').read_text()
 msg+='\n'+json.dumps(packet,ensure_ascii=False)
 p=launch()
 try:
  tid=start(p,dest/'restore',[tool])
  write(dest/'restore'/'input.json',dict(incident=idx,prior=last,elapsed=spent,input_sha=sha(msg.encode()),workspace=filemap(folder)))
  for i in range(idx,4):
   rd=dest/str(i);s=time.monotonic()
   err=None
   try:turn(p,tid,rd,msg,handler=b.handle,limit=max(1,int(3600-spent)),ceiling=remaining)
   except Exception as e:err=str(e)[:240]
   finally:signal.alarm(0)
   spent+=time.monotonic()-s
   saved=root/'snapshots'/name/str(i)
   shutil.copytree(folder/'task',saved/'task')
   write(saved/'manifest.json',filemap(saved/'task'))
   write(rd/'cost.json',dict(active_cumulative_s=spent,tools=b.calls,images=b.images,chars=b.writes,error=err,end=datetime.datetime.now().astimezone().isoformat()))
   print(name,'saved',i,spent,b.calls,err,flush=True)
   if err or spent>=3600:break
   if i<3:
    result=run_tests(folder,i,rd)
    msg=json.dumps(dict(receipt=result,next_submission=i+1,seconds_left=int(3600-spent),lab_left=80-b.calls,image_left=12-b.images),ensure_ascii=False)
 finally:close(p)
if __name__=='__main__':
 signal.signal(signal.SIGALRM,lambda *a:(_ for _ in ()).throw(TimeoutError('active budget')))
 roles=json.load(open('prereg/random.json'))['order']
 for name in roles:
  dest=root/'receipts'/name
  for idx in (1,2,3):
   if (dest/str(idx)/'cost.json').exists() and json.load(open(dest/str(idx)/'cost.json'))['error']=='unexpected item contextCompaction' and not (dest/'restore').exists():
    recover(name,idx);break
 for name in roles:
  rd=root/'receipts'/name/'3'
  if (rd/'cost.json').exists() and not (rd/'runtime').exists():run_tests(S/('work_'+name),3,rd)
