import os,json,subprocess,shutil,sys,signal,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
flags='apps browser_use computer_use goals hooks image_generation in_app_browser memories multi_agent plugins remote_plugin shell_snapshot shell_tool skill_mcp_dependency_install tool_search unified_exec workspace_dependencies'.split()
def launch():
 cmd=['codex','app-server','--stdio']
 for feature in flags:cmd+=['--disable',feature]
 for cfg in ['project_doc_max_bytes=0','web_search="disabled"','tools.view_image=false','model_auto_compact_token_limit=100000','analytics.enabled=false','history.persistence="none"','notify=[]','skills.include_system_skills=false','mcp_servers={}']:cmd+=['-c',cfg]
 p=subprocess.Popen(cmd,cwd='/',env={k:v for k,v in os.environ.items() if k in ['HOME','PATH','LANG','USER','HTTPS_PROXY','HTTP_PROXY','ALL_PROXY','NO_PROXY','https_proxy','http_proxy','all_proxy','no_proxy','SSL_CERT_FILE','SSL_CERT_DIR']},stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
 return p
def send(p,m,params=None,i=None):
 data=dict(method=m,params=params or {})
 if i!=None:data['id']=i
 p.stdin.write(json.dumps(data)+'\n');p.stdin.flush()
def wait(p,i):
 for line in p.stdout:
  r=json.loads(line)
  if r.get('id')==i and 'method' not in r:
   if 'error'in r:raise RuntimeError(str(r['error'])[:400])
   return r['result']
 raise RuntimeError('stdio ended '+str(p.wait()))
def init(p):
 send(p,'initialize',dict(clientInfo=dict(name='local_control_lab',version='1.0'),capabilities={'experimentalApi':True}),1)
 r=wait(p,1);send(p,'initialized')
 return r
if __name__=='__main__':
 signal.alarm(23)
 p=launch()
 try:
  info=init(p)
  print('initialized',list(info.keys()),flush=True)
  send(p,'model/list',{'includeHidden':False},2)
  ms=wait(p,2)
  out=[(m['id'],m['model'],m.get('isDefault'),m.get('inputModalities'),[e['reasoningEffort'] for e in m['supportedReasoningEfforts']]) for m in ms['data']]
  print(out,flush=True)
  (root/'audit/models.json').write_text(json.dumps(out,indent=2))
  send(p,'thread/start',dict(ephemeral=True,environments=[],approvalPolicy='never',sandbox='read-only',cwd='/',baseInstructions='仅使用所给材料。',developerInstructions='',allowProviderModelFallback=False,selectedCapabilityRoots=[]),3)
  r=wait(p,3)
  print({k:r[k] for k in ['model','modelProvider','reasoningEffort','sandbox','cwd'] if k in r})
 finally:
  p.terminate();p.wait(timeout=4)
