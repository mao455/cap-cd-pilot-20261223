from box import *
from channel import *
import re,copy,datetime
def filemap(path):
 return {str(f.relative_to(path)):digest(f) for f in sorted(path.rglob('*')) if f.is_file()}
tool=dict(name='lab',description='匿名工作区工具。op 为 list(目录清单)、read(UTF-8文件)、write(覆盖或创建 task/ 内文本)、append(在 task/ 内追加文本)、python(在根目录启动独立 Python 运行 code，临时 /tmp 可写，持久改动用 write)、image(打开一个 sample/*.png)。path 为相对路径。write 与 append 使用 code 传入全文。read 可传整数 start 作为起始字符。',inputSchema=dict(type='object',properties={'op':dict(type='string'),'path':dict(type='string'),'code':dict(type='string'),'start':dict(type='integer')},required=['op'],additionalProperties=False))
def result(s):
 return dict(success=True,contentItems=[dict(type='inputText',text=str(s)[:12000])])
class Broker:
 def __init__(self,folder):
  self.folder=folder;self.calls=0;self.images=0;self.writes=0
 def handle(self,t,a,n):
  if t!='lab':raise ValueError('not authorized')
  self.calls+=1
  if self.calls>80:return result('tool limit')
  k=a.get('op');s=a.get('path','');code=a.get('code','')
  if type(s)!=str or not re.fullmatch(r'[a-zA-Z0-9_+./-]*',s) or s.startswith('/') or '..' in s or len(s)>170:return result('denied')
  p=self.folder/s
  try:
   if p.resolve()!=p.absolute() or not p.resolve().is_relative_to(self.folder):return result('denied')
   if k=='list':return result('\n'.join(sorted(x.name+('/' if x.is_dir() else ' '+str(x.stat().st_size)) for x in p.iterdir())))
   if k=='read' and p.suffix in ['.py','.md','.json','.urdf','.txt','.csv'] and p.is_file():
    off=int(a.get('start',0))
    return result(p.read_text()[off:off+12000])
   if k=='image' and p.suffix=='.png' and p.parent==self.folder/'sample' and p.is_file() and self.images<12:
    self.images+=1
    return dict(success=True,contentItems=[dict(type='inputImage',imageUrl='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode())])
   if k in ['write','append'] and s.startswith('task/') and p.suffix in ['.py','.json','.txt','.md'] and len(code)<=40000 and self.writes+len(code)<=180000:
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w' if k=='write' else 'a') as fp:fp.write(code)
    self.writes+=len(code)
    return result(dict(saved=s,sha256=digest(p),bytes=p.stat().st_size))
   if k=='python' and len(code)<=30000:
    rc,out=box(self.folder,code,40)
    return result('returncode='+str(rc)+'\n'+out[:12000])
   return result('denied')
  except Exception as e:return result(type(e).__name__)

