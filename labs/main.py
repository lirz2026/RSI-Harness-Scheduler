"""运行模拟、配对比较与消融。可用 python main.py --all 顺序运行两环境。"""
from harness import *
from collections import deque
from random import Random
import math,csv,sys,subprocess

H=6000
MODES=['steady','step','burst','period']
def arrivals(mode,seed):
    rng=Random(seed)
    events={}
    for t in range(H):
        p=dict(steady=.065,step=.035 if t<H//2 else .095,
               burst=.135 if t%1000<200 else .0475,
               period=.065+.045*math.sin(2*math.pi*t/1000))[mode]
        if rng.random()<p:events[t]=rng.choice((40,60,80))
    return events

def simulate(events,h):
    agent=Agent(h)
    q,lat=deque(),[]
    t=work=cooldown=paused=stops=0
    prev=False
    while t<H or q:
        if t in events:q.append([t,events[t]])
        cap,gap=agent.act(t,len(q),t-q[0][0] if q else 0,int(t in events))
        if t<H:
            paused+=cap==0
            stops+=not prev and cap==0
            prev=cap==0
        train=0
        if cooldown:cooldown-=1
        elif cap:
            train=min(cap,200-work%200)
            work+=train
            if work%200==0:cooldown=gap
        if t==H-1:rate=work/200/(H/1000)
        free=10-train
        while q and free:
            use=min(free,q[0][1])
            q[0][1]-=use
            free-=use
            if not q[0][1]:lat.append(t+1-q.popleft()[0])
        t+=1
    assert len(lat)==len(events) and lat
    return dict(n=len(lat),miss=100*sum(x>100 for x in lat)/len(lat),
        p99=sorted(lat)[math.ceil(.99*len(lat))-1],train=rate,pause=100*paused/H,stops=stops)

def run():
    dev=[arrivals(m,s) for m in MODES[:2] for s in [1,2,3]]
    test={(m,s):arrivals(m,s) for m in MODES for s in range(101,111)}
    def evaluate(h):return mean([simulate(d,h) for d in dev])
    methods=['numeric','random','no_memory','no_window','full']
    versions={'start':initial(),'fixed':dict(initial(),cap=4,rules=[]),
              'manual':dict(initial(),gap=4,rules=[['age',60,'pause']])}
    for name in methods:
        for seed in range(41,46):
            h,log=evolve(evaluate,name,seed)
            assert log['versions']==21
            versions[f'{name}-{seed}']=h
            dump(f'{name}-{seed}.json',log)
            if name=='full' and seed==41:
                dump('harness_v0.json',initial())
                for r in log['history']:dump('harness_v%d.json'%r['turn'],r['h'])
        print('finished',name,flush=True)
    dump('policies.json',versions)
    rows=[]
    for name,h in versions.items():
        for scale in ([1,1.25] if name.startswith(('full','manual')) else [1]):
            for (mode,seed),d in test.items():
                r=simulate({t:int(w*scale) for t,w in d.items()},h)
                rows.append(dict(name=name,mode=mode,seed=seed,scale=scale,**r))
    # 相同父版被选中时也保留可追踪的独立轮次。
    with (OUT/'test.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    if '--all' in sys.argv:
        for name in ['guard.py','network.py','verify.py']:
            subprocess.run([sys.executable,str(Path(__file__).with_name(name))],check=True)
if __name__=='__main__':run()

