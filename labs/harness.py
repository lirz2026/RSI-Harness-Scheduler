"""JSON 可执行调度规则，及只在开发集上运行的外层改进器。"""
import json, random, copy, statistics, time
from pathlib import Path
from collections import deque
OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)
def dump(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf8')

def initial():
    return dict(cap=6,gap=0,window=0,rules=[['queue',10,'limit']])

class Agent:
    """首条命中规则决定动作；历史窗口仅在启用时维护。"""
    def __init__(self,h):
        self.h=h
        self.history=deque()
    def act(self,t,queue,age,new):
        h=self.h
        if h['window']:
            self.history.extend([t]*new)
            while self.history and self.history[0]<=t-h['window']:
                self.history.popleft()
        if queue:
            for feature,threshold,action in h['rules']:
                v=queue if feature=='queue' else age if feature=='age' else len(self.history)
                if v>=threshold:
                    if action=='pause':return 0,0
                    if action=='limit':return min(2,h['cap']),h['gap']
                    if action=='sleep':return h['cap'],max(6,h['gap'])
                    raise ValueError(action)
        return h['cap'],h['gap']

def mean(rows):
    return {k:statistics.mean(t[k] for t in rows) for k in rows[0]}

def key(m):
    return max(0,m['miss']-1),-m['train'],m['miss']

def neighbors(h,kind):
    # 操作标签、倾向保护推理的修改、可执行的新框架
    for field,values in [('cap',range(1,10)),('gap',[0,1,2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28])]:
        for v in values:
            if v!=h[field]:
                yield field,(v<h[field])==(field=='cap'),dict(h,**{field:v})
    if kind=='numeric':return
    rules=h['rules']
    feats={r[0] for r in rules}
    for f,values in [('queue',[2,4,6,8,10,12]),('age',[15,30,45,60,75,90]),('recent',[4,6,8,10,12])]:
        if f=='recent' and kind=='no_window':continue
        if f not in feats:
            for v in values:
                for a in ['limit','pause','sleep']:
                    yield 'add_'+f,True,dict(h,rules=[[f,v,a]]+rules,window=100 if f=='recent' else h['window'])
        else:
            i=next(j for j,r in enumerate(rules) if r[0]==f)
            _,old,act=rules[i]
            yield 'remove',False,dict(h,rules=rules[:i]+rules[i+1:],window=0 if f=='recent' else h['window'])
            for v in values:
                if v!=old:
                    b=copy.deepcopy(h); b['rules'][i][1]=v
                    yield 'threshold',v<old,b
            for a in ['sleep','limit','pause']:
                if a!=act:
                    b=copy.deepcopy(h); b['rules'][i][2]=a
                    yield 'action',['sleep','limit','pause'].index(a)>['sleep','limit','pause'].index(act),b
            if f=='recent':
                for w in [50,100,150]:
                    if w!=h['window']:yield 'window',w>h['window'],dict(h,window=w)
    for i in range(len(rules)-1):
        b=copy.deepcopy(h)
        b['rules'][i:i+2]=reversed(b['rules'][i:i+2])
        yield 'order',None,b

def token(h):
    return json.dumps(h,sort_keys=True)

def evolve(evaluate,kind,seed,rounds=10):
    start=time.perf_counter()
    rng=random.Random(seed)
    h=initial()
    m=evaluate(h)
    seen={token(h)}
    weights={}
    hist=[]
    for n in range(1,rounds+1):
        risk=m['miss']>1
        pool=[a for a in neighbors(h,kind) if token(a[2]) not in seen]
        trials=[]
        while pool and len(trials)<2:
            # 先抽算子再抽该算子的实例，避免参数多的算子垄断。
            ops=sorted(set(x[0] for x in pool))
            def direction(x):
                if kind=='random' or x[1] is None:return 1
                return 3 if x[1]==risk else 0.5
            def weight(op):
                a=[direction(x) for x in pool if x[0]==op]
                return sum(a)/len(a)*(weights.get(op,1) if kind in ['full','no_window'] else 1)
            op=rng.choices(ops,[weight(o) for o in ops])[0]
            group=[x for x in pool if x[0]==op]
            item=rng.choices(group,[direction(x) for x in group])[0]
            pool.remove(item)
            child=item[2]
            seen.add(token(child))
            trials.append(dict(op=op,h=child,m=evaluate(child)))
        if not trials:break
        win=min([dict(op='keep',h=h,m=m)]+trials,key=lambda t:key(t['m']))
        for t in trials:
            if kind in ['full','no_window']:
                op=t['op']
                weights[op]=min(4,max(.25,weights.get(op,1)*(1.5 if t is win else .85)))
        hist.append(dict(turn=n,parent=h,before=m,risk=risk,trials=trials,winner=win['op'],
                         h=win['h'],after=win['m'],weights=weights.copy()))
        h,m=win['h'],win['m']
    return h,dict(kind=kind,seed=seed,seconds=time.perf_counter()-start,versions=len(seen),history=hist)
