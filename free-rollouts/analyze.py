"""Read-only with respect to locked files and raw traces. CPU only."""
import json,gzip,csv,hashlib,math,os
from pathlib import Path
from collections import Counter
import numpy as np
from metrics import endpoints,simultaneous
REC=Path('records')
RES=Path('results')
M=['MaxRL','Positive','One','BDRL8','Frozen']
S=list(range(2401,2407))
def fetch(f):
    with gzip.open(f,'rt',encoding='utf8') as r:return json.load(r)
def save(name,rows):
    RES.mkdir(exist_ok=True)
    with (RES/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def key(m,r,t):return (m,int(round(r*1e6)),int(round(t*100)))
def choice(choices,m,goal):
    c=choices[m][goal]
    return key(m,c['lr'],c['t'])
def check_lock():
    lock=Path('lock.json')
    assert hashlib.sha256(lock.read_bytes()).hexdigest()=='795327d116ff5999bdc73a2301dbc670d4ecb22e1aba37f8d6a2fb734aafb03b'
    for f,h in json.loads(lock.read_text()).items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
def collect():
    check_lock()
    choices=json.loads((REC/'choices.json').read_text())
    val={}
    costs=[]
    train=[]
    groups=[]
    for f in sorted(REC.glob('*.json.gz')):
        d=fetch(f)
        seed=d['seed']
        k=key(d['method'],d['lr'],d.get('temp',0))
        fit='temp' not in d
        a=d['trace']
        flat=[x for st in a for x in st['rows']]
        z=[u for x in flat for u in x['responses']]
        data=dict(seed=seed,phase='held' if seed in S else 'dev',stage='fit' if fit else 'eval',
                  method=k[0],lr=k[1],temp=k[2])
        use=sum(x['sampled'] for x in a)
        costs.append(dict(**data,groups=len(flat),responses=len(z),inputs=sum(x['plen'] for x in flat),
                 logical_inputs=sum(8*x['plen'] for x in flat),padded_inputs=sum(8*max(r['plen'] for r in st['rows']) for st in a),
                 outputs=use,slots=sum(x['slots'] for x in a),truncated=sum(not u['eos'] for u in z),
                 invalid=sum(u['eos'] and u['answer'] is None for u in z),seconds=d['seconds'],
                 generation=sum(x['gen'] for x in a),judge=sum(x['judge'] for x in a),
                 backward=sum(x.get('backward',0) for x in a),peak=d['peak_alloc'],reserve=d['peak_reserve']))
        if fit:
            counts=Counter(sum(u['ok'] for u in x['responses']) for x in flat)
            train.append(dict(**data,steps=len(a),slack=147456-use,groups=len(flat),
                        informative=sum(st['active'] for st in a),
                        no_step=sum(not st['active'] for st in a),
                        clips=sum(st['grad_norm']>1 for st in a),
                        displacement=sum(st['delta'] for st in a),**{f'h{i}':counts[i] for i in range(9)}))
            continue
        e=[endpoints(row) for row in flat]
        val[seed,k]={col:np.array([x[col] for x in e]) for col in e[0]}
        groups.extend(dict(**data,id=row['id'],**x) for row,x in zip(flat,e))
    assert len(val)==8*18 and len(train)==8*8
    assert len(costs)==208
    save('costs',costs)
    save('training',train)
    save('groups',groups)
    grid=sorted(k for s,k in val if s==S[0])
    cells={k:{col:np.stack([val[s,k][col] for s in S]) for col in val[S[0],k]} for k in grid}
    rows=[]
    for k,v in cells.items():
        rows.append(dict(method=k[0],lr=k[1],temp=k[2],**{n:float(x.mean()) for n,x in v.items()}))
    save('held-grid',rows)
    selected=[]
    for goal in ('p1','p8','b1024'):
        for m in M:
            k=choice(choices,m,goal)
            selected.append(dict(goal=goal,**next(r for r in rows if (r['method'],r['lr'],r['temp'])==k)))
    save('selected',selected)
    return cells,choices
def report(cells,ch):
    def get(m,g,col):return cells[choice(ch,m,g)][col]
    labels=[];deltas=[]
    for goal,m,cols in [('p8','MaxRL',[f'p{k}'for k in range(1,9)]+['b1024']),
                         ('p1','MaxRL',[f'p{k}'for k in range(1,9)]+['b1024']),
                         ('b1024','MaxRL',['b1024'])]+[('p8',m,['p8','b1024'])for m in M[2:]]:
        for col in cols:
            labels.append(dict(goal=goal,control=m,endpoint=col))
            deltas.append(100*(get('Positive',goal,col)-get(m,goal,col)))
    x=np.stack(deltas,axis=-1)
    assert x.shape==(6,144,25)
    v=simultaneous(x)
    rows=[]
    for j,d in enumerate(labels):
        dif=v['byseed'][:,j]
        omit=(dif.sum()-dif)/5
        rows.append(dict(**d,pp=v['mean'][j],low=v['low'][j],high=v['high'][j],se=v['se'][j],
               pointlow=v['point'][0,j],pointhigh=v['point'][1,j],crit=v['crit'],
               wins=int(sum(dif>0)),omitmin=omit.min(),omitmax=omit.max(),
               **{f's{s}':a for s,a in zip(S,dif)}))
    save('contrasts',rows)
    sens=[]
    for m,r,t in cells:
        if m!='Positive':continue
        a=cells[m,r,t];b=cells['MaxRL',r,t]
        sens.append(dict(lr=r,temp=t,**{k:100*(a[k]-b[k]).mean() for k in a if k in ('p1','p3','p8','b1024','plurality','strict8','trunc','short256p8')}))
    save('matched',sens)
    for j in (0,2,7,8,9,16,18,19,21,23):
        a=rows[j]
        print(a['goal'],a['control'],a['endpoint'],*(round(a[k],4) for k in ('pp','low','high','wins','omitmin','omitmax')))
if __name__=='__main__':report(*collect())
