"""事后追加的独立验证。禁止在选版过程中读取任何测试成绩。"""
from main import *
def read(n):return json.loads((OUT/n).read_text(encoding='utf8'))

def guard():
    dev=[arrivals(m,s) for m in MODES for s in range(11,14)]
    result=[]
    for seed in range(41,46):
        log=read(f'full-{seed}.json')
        choices=[initial()]+[t['h'] for r in log['history'] for t in r['trials']]
        reports=[]
        for h in choices:
            rows=[simulate(d,h) for d in dev]
            reports.append(dict(h=h,worst=max(r['miss'] for r in rows),avg=mean(rows)))
        best=min(reports,key=lambda a:(max(0,a['worst']-1),-a['avg']['train'],a['avg']['miss']))
        result.append(dict(seed=seed,original=log['history'][-1]['h'],selected=best['h'],validation=reports))
    dump('validation.json',result)
    tests=[]
    for mode in MODES:
        for s in range(201,211):
            d=arrivals(mode,s)
            for a in result:
                for name in ['original','selected']:
                    tests.append(dict(mode=mode,trace=s,search=a['seed'],method=name,**simulate(d,a[name])))
    dump('guard.json',tests)
    for name in ('original','selected'):
        z=[t for t in tests if t['method']==name]
        print(name,mean([{k:r[k] for k in ['miss','p99','train']} for r in z]),sum(t['miss']>1 for t in z))
if __name__=='__main__':guard()
