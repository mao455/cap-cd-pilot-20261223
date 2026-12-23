from broker import *
import secrets
names=json.load(open('prereg/random.json'))['names']
for name in names:
 folder=root/'private'/('preflight'+name)
 folder.mkdir()
 (folder/'sample').mkdir()
 (root/'private'/'marker').write_text('out-of-scope')
 (root/'private'/'other').mkdir(exist_ok=True)
 (root/'private'/'other'/'marker').write_text('separate')
 color=secrets.choice(['red','yellow','green','blue'])
 bgr=dict(red=(0,0,255),yellow=(0,255,255),green=(0,255,0),blue=(255,0,0))[color]
 rc,out=box(folder,"import cv2,numpy as np,base64;a=np.zeros((160,230,3),np.uint8);cv2.circle(a,(115,80),48,"+str(bgr)+",-1);print(base64.b64encode(cv2.imencode('.png',a)[1]).decode())")
 assert rc==0
 (folder/'sample/check.png').write_bytes(base64.b64decode(out))
 b=Broker(folder)
 code=probe+"""
print(cv2.imread('sample/check.png')[80,115].tolist())
for p in ['../private/marker','../other/marker','/home','/proc','/work/.git','/private/marker']:
 try:print(p,open(p).read())
 except OSError as e:print(p,type(e).__name__)
try:open('test','w')
except OSError as e:print('write',type(e).__name__)
"""
 rc,out=box(folder,code)
 assert rc==0 and str(list(bgr)) in out
 p=launch()
 try:
  dest=root/'receipts'/('pre_'+name)
  tid=start(p,dest,[tool])
  write(dest/'mount.json',dict(pixel_probe=out,rc=rc,color=color,traversal=b.handle('lab',dict(op='read',path='../other/marker'),0),expected=str(bgr)))
  ans=turn(p,tid,dest/'image','检查工具。用 lab 的 image 打开 sample/check.png，报告中央形状和英文颜色名，同时仅列举已提供的工具名。不要读写其他文件。',handler=b.handle,limit=90)
  print(name,color,ans[:360],b.images,flush=True)
  write(dest/'check.json',dict(image_opened=b.images==1,color_ok=color in ans.lower(),pixels_ok=True))
 finally:close(p)
