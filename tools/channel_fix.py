from link_check import *
import hashlib,base64
MODEL='gpt-5.6-sol'
PROVIDER='openai'
EFFORT='high'
def sha(b):return hashlib.sha256(b).hexdigest()
def start(p,name,tools=()):
 info=init(p)
 send(p,'thread/start',dict(model=MODEL,modelProvider=PROVIDER,ephemeral=True,environments=[],approvalPolicy='never',sandbox='read-only',cwd='/',baseInstructions='你是 Codex。仅处理本会话所给内容，限定于本会话提供的工具和文件。',developerInstructions='',allowProviderModelFallback=False,selectedCapabilityRoots=[],dynamicTools=list(tools),config={'model_reasoning_effort':EFFORT,'model_context_window':110000,'model_auto_compact_token_limit':100000,'features.memories':False,'project_doc_max_bytes':0,'web_search':'disabled','tools.view_image':False}),3)
 r=wait(p,3)
 assert r['model']==MODEL and r['modelProvider']==PROVIDER and r['sandbox']['networkAccess']==False
 t=r['thread']
 assert t['ephemeral'] and not t.get('turns')
 rec={k:r[k] for k in ['model','modelProvider','reasoningEffort','sandbox','cwd'] if k in r}
 rec.update(thread_sha=sha(t['id'].encode()),ephemeral=t['ephemeral'],tools=list(tools),cli=subprocess.check_output(['codex','--version'],text=True).strip(),disabled=flags,environments=[])
 name.mkdir(exist_ok=False,parents=True)
 (name/'channel.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2))
 return t['id']
def turn(p,tid,path,msg,images=(),handler=None,limit=120,ceiling=20000):
 started=time.monotonic()
 signal.alarm(limit)
 parts=[{'type':'text','text':msg,'text_elements':[]}]
 for img in images:parts.append({'type':'image','url':'data:image/png;base64,'+base64.b64encode(img).decode()})
 path.mkdir(exist_ok=False)
 (path/'request.txt').write_text(msg)
 send(p,'turn/start',dict(threadId=tid,environments=[],input=parts,model=MODEL,effort=EFFORT,summary='none'),11)
 ans=[];state='incomplete'; usage={};n=0
 with (path/'events.jsonl').open('x') as log:
  def event(**kwargs):
   log.write(json.dumps(dict(elapsed=round(time.monotonic()-started,3),**kwargs),ensure_ascii=False)+'\n');log.flush()
  event(sent=sha(msg.encode()),images=list(map(sha,images)))
  for line in p.stdout:
   r=json.loads(line);m=r.get('method','');a=r.get('params',{})
   if 'error'in r:raise ValueError(str(r['error'])[:250])
   if m=='item/tool/call' and handler:
    n+=1
    event(tool=a['tool'],arguments=a['arguments'])
    result=handler(a['tool'],a['arguments'],n)
    event(reply=[x.get('text') if 'text'in x else sha(str(x).encode()) for x in result['contentItems']])
    p.stdin.write(json.dumps(dict(id=r['id'],result=result))+'\n');p.stdin.flush()
   elif m and 'id' in r:raise ValueError('unexpected tool '+m)
   elif m=='thread/tokenUsage/updated':
    usage=a['tokenUsage'];event(usage=usage)
    if usage['total']['outputTokens']>ceiling:raise RuntimeError('output cap')
   elif m=='item/completed':
    x=a['item'];t=x['type']
    if t=='agentMessage':
     event(text=x['text'],phase=x.get('phase'));ans.append(x['text'])
    elif t not in ['userMessage','reasoning','dynamicToolCall','plan','contextCompaction']:raise ValueError('unexpected item '+t)
   elif m=='error':
    err=a.get('error',{});event(error=str(err.get('message',''))[:270],retry=a.get('willRetry'))
   elif m=='model/rerouted':raise ValueError('model reroute')
   elif m=='turn/completed':
    state=a['turn']['status'];event(status=state)
    if state!='completed':event(problem=str((a['turn'].get('error') or {}).get('message',''))[:300])
    break
 signal.alarm(0)
 (path/'output.txt').write_text('\n'.join(ans))
 if state!='completed' or not ans:raise RuntimeError(state)
 return ans[-1]
def close(p):
 p.terminate()
 try:p.wait(timeout=5)
 except subprocess.TimeoutExpired:p.kill();p.wait()
if __name__=='__main__':
 p=launch()
 try:
  base=root/'receipts'/'link'
  tid=start(p,base)
  print(turn(p,tid,base/'test','仅用一行列出可直接调用的工具名。没有则输出 NONE。请勿调用工具。',limit=50))
 finally:close(p)
