from broker import *
from collections import Counter
import ast, csv
def run():
 keys=json.load(open('prereg/random.json'))
 stats={}
 for name in keys['names']:
  folder=root/'receipts'/name
  if not folder.exists():continue
  report={}
  def rec(r):
   p=folder/str(r)
   hist=p/'events.jsonl'
   if not hist.exists():return None
   rows=[json.loads(v) for v in hist.read_text().splitlines() if v.endswith('}')]
   ops=[dict(t=v['elapsed'],op=v['arguments'].get('op'),path=v['arguments'].get('path'),code=v['arguments'].get('code','')) for v in rows if 'arguments'in v]
   usage=[v['usage'] for v in rows if 'usage' in v]
   cost=json.load(open(p/'cost.json')) if (p/'cost.json').exists() else {}
   snaps=root/'snapshots'/name/str(r)
   source=json.load(open(snaps/'manifest.json')) if (snaps/'manifest.json').is_file() else {}
   baseline=json.load(open(root/'delivery'/(name+'.json')))
   prev={k[5:]:v for k,v in baseline.items() if k.startswith('task/')} if r==1 else (json.load(open(snaps.parent/str(r-1)/'manifest.json')) if (snaps.parent/str(r-1)/'manifest.json').exists() else {})
   delta=[k for k in sorted(source.keys()|prev.keys()) if source.get(k)!=prev.get(k)]
   opened=[(v['t'],v['path']) for v in ops if v['op']=='image']
   references=[(v['t'],v['code'][:140]) for v in ops if v['op']=='python' and any(key in v['code'] for key in ['sample','imread','rgb','image'])]
   results={x.stem:json.load(open(x)) for x in p.glob('G*.json')}
   for z in results.values():z.pop('deltas',None)
   last=usage[-1]['total'] if usage else {}
   return dict(counts=Counter(v['op'] for v in ops),opens=opened,pixel_code=references,delta=delta,cost=cost,usage=last,updates=len(usage),results=results,status=rows[-1].get('status') if rows else None,
     errors=[v for v in rows if 'error' in v],writes=[(v['t'],v['path']) for v in ops if v['op'] in ['append','write']])
  for r in (1,2,3):
   info=rec(r)
   if info:report[r]=info
  stats[name]=report
 return stats
if __name__=='__main__':
 stats=run()
 if '--freeze' in sys.argv:write('audit/author_activity.json',stats)
 for n,rounds in stats.items():
  print(n)
  for r,t in rounds.items():
   print(r,t['counts'],t['status'],t['usage'].get('outputTokens'),t['cost'],t['delta'][:5] if t['status'] else '',list(t['results']))

