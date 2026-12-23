from evaluate import *
n='W6b19b4'
folder=root/'receipts'/n/'1'/'runtime'
out={}
for case in ['G315','G316','G321','G324']:
 k=json.load(open('audit/binding.json'))[case]['take'][0]
 code=Path('tools/testcase.py').read_text().replace("signal.alarm(0)\n        return dict(status='rejected'", """signal.alarm(0)
        tb=e.__traceback__
        while tb.tb_next:tb=tb.tb_next
        d=tb.tb_frame.f_locals
        return dict(message=str(e),line=tb.tb_lineno,costs=d.get('costs'),ball=p.ball.tolist(),goal=p.goal.tolist(),status='rejected'""")
 rc,s=box(folder,'take='+str(k)+'\n'+code,60,stdin=(S/'feed'/(case+'.bin')).read_bytes())
 print(case,rc,s[:400])
 out[case]=json.loads(s)
write('audit/geometry_rejection.json',out)
