"""结果审计与控制逻辑测试。"""
from main import *
def read(n):return json.loads((OUT/(Path(n).stem+'.json')).read_text(encoding='utf8'))
def verify():
    for path in list(OUT.glob('*-4?.json'))+[OUT/'cpu-search.json']:
        a=read(path.stem)
        h=initial()
        seen={token(h)}
        for i,r in enumerate(a['history'],1):
            assert r['parent']==h and r['turn']==i
            if i>1:assert prev==r['before']
            pool={token(p) for _,_,p in neighbors(h,a['kind'])}
            for t in r['trials']:
                v=token(t['h'])
                assert v in pool and v not in seen
                seen.add(v)
            w=min([dict(h=h,m=r['before'])]+r['trials'],key=lambda t:key(t['m']))
            h,prev=w['h'],w['m']
            assert h==r['h'] and prev==r['after']
        assert len(seen)==a['versions']==21
    assert simulate({0:40},initial())['p99']==10
    assert simulate({H-1:40},initial())['p99']==10
    assert simulate({0:40},dict(initial(),gap=6))['train']<simulate({0:40},initial())['train']
    a=Agent(dict(initial(),rules=[['age',20,'pause'],['queue',2,'limit']]))
    assert a.act(100,3,23,3)==(0,0)
    a.h['rules'].reverse()
    assert a.act(100,3,23,0)==(2,0)
    b=Agent(dict(initial(),window=50,rules=[['recent',2,'sleep']]))
    assert b.act(0,2,0,2)==(6,6) and b.act(50,1,0,0)==(6,0)
    assert len(read('guard.json'))==400
    assert len(read('cpu-test.json')['tests'])==48
    assert all(len(x['validation'])==21 for x in read('validation.json'))
    assert len(list(csv.DictReader((OUT/'test.csv').open())))==1360
    for r in read('full-41')['history']:
        assert read('harness_v%d'%r['turn'])==r['h']
    print('OK: rule execution, deadlines, archives, candidate ancestry, matched budgets and test rows')
if __name__=='__main__':verify()


