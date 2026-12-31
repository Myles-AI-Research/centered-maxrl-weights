"""CPU checks of the actual trajectories, independently of the optimizer and reporting code."""
import csv,hashlib,itertools,json,math,random,re,gzip,sys
from pathlib import Path
from decimal import Decimal
import numpy as np
from corpus import EOS,load,inputs,judge,sha
REC=Path('records')
MS=['MaxRL','Positive','One','BDRL8','Frozen']
def records(key):
    with gzip.open(REC/(key+'.json.gz')) as f:return json.load(f)
def fitkey(s,m,a):return f'{s}-{m}-{a}'
def evkey(s,m,a,t):return fitkey(s,m,a)+f'-t{t}'
def calc(row):
    good=[int(z['ok']) for z in row['responses']]
    amounts=[sum(any(c) for c in itertools.combinations(good,k))/math.comb(8,k)for k in range(1,9)]
    successes=0
    seq=row['responses']*2
    for start in range(8):
        left=1024
        for a in seq[start:start+8]:
            left-=len(a['ids'])
            if left<0:break
            if a['ok']:
                successes+=1
                break
    return amounts+[successes/8]
def certify(partial=False):
    lock=Path('lock.json')
    assert sha(lock)=='795327d116ff5999bdc73a2301dbc670d4ecb22e1aba37f8d6a2fb734aafb03b'
    for f,h in json.loads(lock.read_text()).items():assert sha(f)==h
    tok,p,y,ids=inputs()
    d=load('train')
    # Prompt and scoring inputs remain separate.
    prior=[i for i,v in enumerate(d) if v[2]]
    prev={prior[i] for i in np.random.default_rng(2081).permutation(len(prior))[:1280]}
    idx=sum(ids.values(),[])
    assert len(idx)==len(set(idx))==1024 and not prev.intersection(idx)
    assert len({re.sub(r'[^a-z]','',d[i][0].lower()) for i in idx})==1024
    for i in idx:
        text=tok.decode(p[i],skip_special_tokens=False)
        user=text.split('<|im_start|>user\n')[1].split('<|im_end|>')[0]
        assert user==d[i][0]+'\nSolve step by step with concise calculations. Put your final numerical answer in \\boxed{} without units.'
        assert '####' not in user
    print('disjoint from prior and one another, exact question-only prompts',len(idx),flush=True)
    cases=[(r'\boxed{1,200} meters.',1200),(r'\boxed{-23.00}',-23),(r'\boxed{123} + 4',None),
           (r'\boxed{12/3}',None),(r'\boxed{1}\boxed{2}',None),('Given 12 plus 13',None),
           ('The answer is 5.0.',5),('The answer is 1,23',None),('Answer: 3+7',None),
           (r'\boxed{4} but actually 7',None),(r'\boxed{5} = 6',None)]
    for text,n in cases:
        seq=tok.encode(text).ids
        z=judge(tok,seq+[EOS[0]],n or 0)
        assert z['ok']==(n is not None) and (z['answer'] is None)==(n is None),text
        assert not judge(tok,seq,n or 0)['ok']
    scores={};counts=[0,0,0,0,0];initial={}
    for f in sorted(REC.glob('*.json.gz')):
        rec=records(f.name[:-8])
        is_fit='temp' not in rec
        seed=rec['seed'];m=rec['method'];lr=round(rec['lr']*1e6);t=round(rec.get('temp',0)*100)
        assert m in MS and (lr in (200,800) if m!='Frozen' else lr==0)
        assert seed in (1801,1802,*range(2401,2407))
        assert rec['key']==(fitkey(seed,m,lr) if is_fit else evkey(seed,m,lr,t))==f.name[:-8]
        trace=rec['trace']
        if is_fit:
            assert m!='Frozen' and 6<=len(trace)<=32
            order=ids['train'][:]
            random.Random(13945+seed).shuffle(order)
            assert sha(REC/(rec['key']+'.safetensors'))==rec['weights']
            if seed not in initial:initial[seed]=trace[0]['rows']
            assert initial[seed]==trace[0]['rows']
        else:
            order=ids['dev'][:48] if seed<2000 else ids['held'][:144]
            assert len(trace)*8==len(order) and t in (55,90)
        samples=0
        stats=[]
        for j,step in enumerate(trace):
            assert step['seed']==10000*seed+j+(0 if is_fit else 1000)
            assert step['temp']==(.8 if is_fit else t/100)
            ids0=order[8*j:8*j+8]
            assert [a['id'] for a in step['rows']]==ids0
            assert step['prefill']==sum(len(p[i]) for i in ids0)
            active=0;tokens=0
            for r in step['rows']:
                i=r['id']
                assert len(p[i])==r['plen'] and len(r['responses'])==8
                for z in r['responses']:
                    seq=z['ids'];tokens+=len(seq)
                    assert 1<=len(seq)<=384 and not set(EOS).intersection(seq[:-1])
                    assert seq[-1] in EOS or len(seq)==384
                    check=judge(tok,seq,y[i])
                    assert all(z[k]==val for k,val in check.items())
                    if z['answer'] is not None:assert (Decimal(z['answer'])==Decimal(d[i][1]))==z['ok']
                    counts[2]+=1
                    counts[3]+=len(seq)
                    counts[4]+=int(z['ok'])
                hits=sum(z['ok'] for z in r['responses'])
                active+=int(0<hits<8 and not (m=='Positive' and hits in (2,5)))
                if not is_fit:stats.append(calc(r))
            assert tokens==step['sampled']<=step['slots']<=64*384
            if is_fit:
                assert samples+64*384<=147456
                assert step['active']==active
                assert (step['grad_norm']>0)==(step['delta']>0)==bool(active)
            samples+=tokens
        if is_fit:
            assert samples<=147456 and (samples+64*384>147456 or len(trace)==32)
        else:
            scores[seed,m,lr,t]=np.array(stats)
        counts[int(not is_fit)]+=1
    print('fits, evaluations, sequences, output tokens, correct endings',counts,flush=True)
    if partial:return
    assert counts[:2]==[64,144]
    pick=json.loads((REC/'choices.json').read_text())
    grid={}
    for m in MS:
        for a in ((0,) if m=='Frozen' else (200,800)):
            for t in (55,90):
                grid[m,a,t]=np.stack([scores[s,m,a,t]for s in (1801,1802)]).mean((0,1))
        for goal,j in [('p1',0),('p8',7),('b1024',8)]:
            c=pick[m][goal]
            assert max((x for x in grid if x[0]==m),key=lambda x:grid[x][j])==(m,round(c['lr']*1e6),round(c['t']*100))
    print('independent development selection agrees')
    def arr(m,g):
        v=pick[m][g]
        return np.stack([scores[s,m,round(v['lr']*1e6),round(v['t']*100)] for s in range(2401,2407)])
    X=[];lookup=[]
    for g,m,js in [('p8','MaxRL',range(9)),('p1','MaxRL',range(9)),('b1024','MaxRL',[8])]+[('p8',m,[7,8])for m in MS[2:]]:
        z=arr('Positive',g)-arr(m,g)
        for j in js:
            X.append(z[:,:,j]*100.)
            lookup.append((g,m,('p'+str(j+1)) if j<8 else 'b1024'))
    X=np.array(X)
    center=X.mean((1,2))
    rng=np.random.default_rng(81987)
    A=rng.multinomial(6,[1/6]*6,12000)
    B=rng.multinomial(144,[1/144]*144,12000)
    vals=np.empty((12000,25))
    for i in range(0,12000,100):
        vals[i:i+100]=(A[i:i+100,:,None]*B[i:i+100,None,:]).reshape(100,-1)@X.reshape(25,-1).T/864
    dev=vals.std(0,ddof=1)
    c=np.sort(np.max(abs(vals-center)/np.where(dev>1e-14,dev,1),axis=1))[math.ceil(.95*11999)]
    rows=list(csv.DictReader(open('results/contrasts.csv',encoding='utf8')))
    assert len(rows)==25
    for j,r in enumerate(rows):
        assert (r['goal'],r['control'],r['endpoint'])==lookup[j]
        assert np.allclose([float(r[k]) for k in ('pp','low','high')],[center[j],center[j]-dev[j]*c,center[j]+dev[j]*c],rtol=0,atol=1.e-8)
    print('independent subset counts, cap and 25 simultaneous bands agree, critical value',c)
    print('primary PP, endpoints, per seed',center[7],center[7]-dev[7]*c,center[7]+dev[7]*c,X[7].mean(1))
if __name__=='__main__':certify('--partial' in sys.argv)
