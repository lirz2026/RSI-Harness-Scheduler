"""真实 CPU 补充实验。用 NumPy 从头训练两隐层分类器；不下载数据。"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import time, csv, json, platform
from pathlib import Path
from statistics import median
clock = time.perf_counter
out=Path(__file__).resolve().parent/'results'
out.mkdir(exist_ok=True)
rng=np.random.default_rng(2026)
# 七段数字模板。独立生成带平移和翻转噪声的 12x12 图像。
def dataset(n):
    labels=np.arange(n)%10
    images=np.zeros((n,12,12),dtype=np.float32)
    for a,y in zip(images,labels):
        for s in ['abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg'][y]:
            if s in 'adg':
                a[{'a':1,'d':10,'g':5}[s],2:10]=1
            else:
                r=1 if s in 'bf' else 5
                a[r:r+6,9 if s in 'bc' else 2]=1
        a[:]=np.roll(a,rng.integers(-1,2,2),axis=(0,1))
    noise=rng.random(images.shape)<.06
    images[noise]=1-images[noise]
    return images.reshape(n,-1),labels
X,Y=dataset(3000)
U,V=dataset(1000)
def init():
    return [(rng.normal(size=(a,b))*np.sqrt(2/a)).astype('f')
            for a,b in ((144,64),(64,32),(32,10))]
def forward(x,w):
    a=np.maximum(0,x@w[0])
    b=np.maximum(0,a@w[1])
    return a,b,b@w[2]
def train(x,y,w):
    a,b,z=forward(x,w)
    e=np.exp(z-z.max(1,keepdims=True))
    d=e/e.sum(1,keepdims=True)
    j=np.arange(len(x))
    loss=-np.log(d[j,y]+1e-12).mean()
    d[j,y]-=1
    d/=len(x)
    db=(d@w[2].T)*(b>0)
    da=(db@w[1].T)*(a>0)
    for layer,g in zip(w,(x.T@da,a.T@db,b.T@d)):
        layer-=.08*g
    return float(loss)
def accuracy(w):
    return float((forward(U,w)[2].argmax(1)==V).mean())
model=init()
curve=[(0,None,accuracy(model))]
for epoch in range(1,21):
    order=rng.permutation(len(X))
    loss=[]
    for j in order.reshape(-1,50):
        loss.append(train(X[j],Y[j],model))
    curve.append((epoch,float(np.mean(loss)),accuracy(model)))
print(np.__version__,curve[::5])
with (out/'learning.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['epoch','train_ce','test_accuracy'])
    writer.writerows(curve)

# 前台使用冻结模型，后台从同一个独立初值开始学习。单线程非抢占式串行交替。
initial_weights=init()
from harness import Agent,evolve,initial,dump
from bisect import bisect_right
def run(h,seed):
    # 以 2ms 为时限，用同一套相对等待阈值和观测窗口。
    agent=Agent(h)
    local=[a.copy() for a in initial_weights]
    r=np.random.default_rng(seed)
    due=sorted([t*.02 for t in range(10) for _ in range(16)]+r.uniform(0,.2,200).tolist())
    i=end=steps=0
    lat=[]
    start=clock()
    while True:
        t=clock()-start
        if t>=.2:break
        j=bisect_right(due,t)
        cap,gap=agent.act(t*50000,j-i,(t-due[i])*50000 if j>i else 0,j-end)
        end=j
        # 每次先执行一条已到达的前台推理，再按规则让后台训练。
        if j>i:
            forward(U[i:i+1],model)[2].argmax()
            lat.append((clock()-start-due[i])*1000)
            i+=1
        # 每个训练块最多 cap 批。批间等待，若有请求则提前结束块。
        for _ in range(cap):
            if clock()-start>=.2:break
            k=(steps%60)*50
            train(X[k:k+50],Y[k:k+50],local)
            if clock()-start>=.2:break
            steps+=1
            if gap:
                until=clock()+gap*.00002
                if i<len(due) and due[i]<=until-start:
                    while clock()<until:pass
                    break
                while clock()<until:pass
    while i<len(due):
        forward(U[i:i+1],model)[2].argmax()
        lat.append((clock()-start-due[i])*1000)
        i+=1
    assert len(lat)==360
    return dict(seed=seed,miss=100*sum(v>2 for v in lat)/360,train=steps/.2,
                p99=float(np.percentile(lat,99,method='higher')),late=sum(v>2 for v in lat))

def evaluate(h):
    rows=[run(h,s) for s in range(3)]
    return dict(**{k:median(r[k] for r in rows) for k in ('miss','p99','train')},rows=rows)

winner,log=evolve(evaluate,'full',41)
dump('cpu-search.json',log)
policies={'start':initial(),'manual':dict(initial(),gap=4,rules=[['age',60,'pause']]),'cpu':winner}
if (out/'harness_v10.json').exists():
    policies['transfer']=json.loads((out/'harness_v10.json').read_text())
test=[]
for seed in range(101,113):
    group=list(policies)
    i=seed%len(group)
    for name in group[i:]+group[:i]:
        test.append(dict(name=name,**run(policies[name],seed)))
dump('cpu-test.json',dict(python=platform.python_version(),numpy=np.__version__,policies=policies,tests=test))
print('CPU',winner)

