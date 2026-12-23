from source import *
from pathlib import Path
import numpy as np,csv
rows={}
for k in ['G315','G316','G321','G324','G327','G328','G329','G330','G331','G332','G333']:
 f=S/'archive'/k
 d={v['tick']:v for v in map(json.loads,open(f/'audit/decisions.jsonl'))}
 ts={v['policy_queries']-1:v for v in map(json.loads,open(f/'action_trace.jsonl')) if v.get('policy_queries',0)>0}
 overlap=sorted(set(ts)&set(d))
 err=max(abs(np.array(ts[t]['raw_action'])-np.array(d[t]['issued'])).max() for t in overlap)
 rows[k]=dict(overlap=len(overlap),max_error=float(err),first_changed=next((t for t in overlap if d[t]['last_command'] and np.max(abs(np.asarray(d[t]['issued'])-np.asarray(d[t]['last_command'])))>1e-6),None))
 if int(k[1:])>=327:
  c=json.load(open(f/'card.json'))
  r=json.load(open(S/'archive_extra/G327_register.log'))
  intent=json.load(open(S/'archive_extra/G327_intent.json'))
  rc=next(v for v in r['cards'] if v['id']==k)
  p=json.load(open(f/'control_parameters.json'))
  rows[k]['registration']=rc['parameters']==p==r['plan']['candidates'][c['arm']]['parameters']==intent['candidates'][c['arm']]['parameters']
  assert rows[k]['registration'] and 'box_acquisition' not in p
write('audit/issued_check.json',rows)
print(rows)
