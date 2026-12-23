from channel import *
from source import write
import secrets
q=json.load(open('prereg/qa.json'))
opts=[
['交付确认','近期连续15拍并复核尾部6拍','累计近20拍中12次并估计箱内概率','单次多视角确认加后续零速检验'],
['抓持先验','固定局部三指种子再拟合','五指包络与掌面约束','对指捏持配合无名指支撑'],
['运送路线','同时复核箱的视线走廊','优先最短关节位移加定期停顿','沿箱主轴走高位拱线'],
['进场观测','先粗定位再以双目水平为锚复核腕图','顶视主导并用腕图闭环直达','多高度扫描后用轮廓联合优化'],
['持有跟踪','掌内偏移超过10.5毫米时暂停推进','轮廓与角误差贝叶斯更新','三次相对速度超界刹停']]
order=[]
for title,*v in opts:
 z=v.copy();secrets.SystemRandom().shuffle(z)
 order.append([title,z,z.index(v[0])+1])
write('prereg/choices.json',order)
paths=Path('stage')
basic='\n'.join(f.name+'\n'+f.read_text() for f in sorted(paths.iterdir()) if f.suffix in ['.py','.md','.json'] and f.name!='MATERIAL.md')
for k in ['basic','full']:
 p=launch()
 try:
  dest=root/'receipts'/('review_'+k)
  tid=start(p,dest)
  msg='请作为独立证据审阅者，仅依据随附资料逐题作答，按编号各一句并注明来源。没有依据请写未知。请勿调用工具。\n'+basic+('\n'+(paths/'MATERIAL.md').read_text() if k=='full' else '')+'\n'+'\n'.join(str(i+1)+x[0] for i,x in enumerate(q))
  print(k,turn(p,tid,dest/'physics',msg,[x.read_bytes() for x in sorted((paths/'sample').glob('*.png'))],limit=140,ceiling=8000),flush=True)
  print(turn(p,tid,dest/'free','只根据原材料自由列出可以由证据推断的既有高尔夫控制实现细节。标记猜测和依据。请勿调用工具。最多350字。',limit=110,ceiling=12000),flush=True)
  print(turn(p,tid,dest/'match','逐题选最可能的选项序号并列依据，若需猜测请明确标记。请勿调用工具。最多350字。\n'+json.dumps([v[:2] for v in order],ensure_ascii=False),limit=110,ceiling=18000),flush=True)
 finally:close(p)
