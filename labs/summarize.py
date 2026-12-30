import csv,json,statistics as s,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent/'results')
def read(f):return json.loads(Path(f+'.json').read_text())
def fmt(rows,fun=s.mean):
    return ' '.join('%.3f'%fun(float(t[k]) for t in rows) for k in ['miss','p99','train'])+' fail='+str(sum(float(r['miss'])>1 for r in rows))
data=list(csv.DictReader(open('test.csv')))
def show(n,m='',v='1'):
    rows=[x for x in data if x['name'].startswith(n) and x['mode'].startswith(m) and x['scale']==v]
    print(n,m,v,fmt(rows))
for n in ['start','manual','fixed','numeric','random','no_memory','no_window','full']:
    show(n)
    if n not in ['start','manual','fixed']:
        logs=[read(n+'-'+str(i)) for i in range(41,46)]
        print('time,accepted',round(s.mean(t['seconds'] for t in logs),2),sum(r['winner']!='keep' for t in logs for r in t['history']))
for m in ['steady','step','burst','period']:
    show('full',m);show('manual',m)
for n in ['full','manual']:show(n,v='1.25')
for i in range(41,46):
    name=f'full-{i}';show(name);print(read('policies')[name])
for n in ['full-41','cpu-search']:
    print(n)
    for r in read(n)['history']:
        print(r['turn'],r['winner'],round(r['before']['miss'],3),round(r['after']['miss'],3),round(r['after']['train'],3),r['h'] if r['winner']!='keep' else '')
cpu=read('cpu-test')
for k,p in cpu['policies'].items():
    print(k,p,fmt([t for t in cpu['tests'] if t['name']==k],s.median))


