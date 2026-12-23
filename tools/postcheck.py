from evaluate import *
import secrets
def metacheck(name,case):
 folder=root/'receipts'/name/'3'/'runtime'
 if not folder.exists():return
 ref=folder.parent/(case+'.json')
 if not ref.exists():return
 out=root/'audit'/(name+'_invariance.json')
 if out.exists():return
 first=json.load(open(ref))
 data=(S/'feed'/(case+'.bin')).read_bytes()
 def projection(event):
  return event['payload']
 pair=[dict(payload=data,unused_label=secrets.token_hex(20),filename=secrets.token_hex(10),future_bytes=secrets.token_bytes(i)) for i in (8,32)]
 visible=[projection(x) for x in pair]
 assert visible[0]==visible[1]
 take=json.load(open('audit/binding.json'))[case]['take'][0]
 code='take='+str(take)+'\n'+Path('tools/testcase.py').read_text()
 rc,raw=box(folder,code,540,stdin=visible[1])
 try:r=json.loads(raw.strip().splitlines()[-1]);assert rc==0
 except Exception:r=dict(status='unknown')
 ks=['intent','handoff','proposed','issued']
 write(out,dict(rc=rc,visible_sha256=sha(data),compared=ks,original=first.get('status'),second=r.get('status'),same=all(first[k]==r[k] for k in ks) if first['status']==r['status']=='pass' else None,fields_dropped=['unused_label','filename','future_bytes'],repeat=r))
def logic():
 out={}
 for case in ['G315','G316','G321','G324']:
  folder=S/'archive'/case
  data=json.load(open(folder/'outcome.json'))
  phys=data['physical_stages'][1]
  ev=[json.loads(v) for v in open(folder/'policy.log') if v.startswith('{"skill_event"')]
  dec=list(map(json.loads,open(folder/'audit/decisions.jsonl')))
  release=[]
  for e in ev:
   if e.get('skill_event')!='mesh27_control' or not e.get('release_authorized'):continue
   a=dec[e['tick']]
   fingers=[j for j,n in enumerate(a['names']) if n.startswith('right_finger')]
   if any(abs(a['issued'][j]-a['last_command'][j])>1e-6 for j in fingers):release.append(e['tick'])
  ann=next((e['tick'] for e in ev if e.get('to')=='soccer_observation'),None)
  meas=None
  if release:
   m=release[0];n=min(len(dec)-1,m+10)
   meas=max(abs(dec[n]['q'][j]-dec[m]['q'][j]) for j in fingers)
  out[case]=dict(order=data['confirmations'][:2],hold_proxy=bool(phys['measured_carry_lift_spans']),release_authorized_and_changed=release[:1],max_finger_measured_motion_next_10=meas,independent_clearance=phys['release_with_nominal40mm_clearance'],terminal=data['terminal_spatial_inside'][:2],legacy_handoff=ann,joint60=data['joint60'],complete_new_endpoint=None)
 write('audit/historical_endpoint.json',out)
if __name__=='__main__':
 if not Path('audit/historical_endpoint.json').exists():logic()
 for n in json.load(open('prereg/random.json'))['names']:metacheck(n,'G315')
