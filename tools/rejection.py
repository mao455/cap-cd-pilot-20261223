from evaluate import *
n='W6b19b4'
for case in ['G315','G316','G321','G324']:
 folder=root/'receipts'/n/'1'/'runtime'
 k=json.load(open('audit/binding.json'))[case]['take'][0]
 code=Path('tools/testcase.py').read_text().replace("signal.alarm(0)\n        return dict(status='rejected'", """signal.alarm(0)
        import traceback
        trace=traceback.extract_tb(e.__traceback__)
        return dict(message=str(e),frames=[(f.name,f.lineno) for f in trace],status='rejected'""")
 rc,s=box(folder,'take='+str(k)+'\n'+code,60,stdin=(S/'feed'/(case+'.bin')).read_bytes())
 print(case,rc,s[:390])
 write('audit/stopped_'+n+'/'+case+'_trace.json',json.loads(s))
