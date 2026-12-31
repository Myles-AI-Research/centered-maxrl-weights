"""Post-lock diagnostics. No changes to the registered endpoints, budget or models."""
import csv, json
from collections import defaultdict
from decimal import Decimal
import numpy as np
from analyze import REC,RES,fetch,choice,save,M,S
from metrics import simultaneous
from corpus import tokenizer,load,EOS
from diagnostics import relaxed

def within(z,cap):
    vals=[]
    for i in range(8):
        used=0
        win=False
        for u in z[i:]+z[:i]:
            used+=len(u['ids'])
            if used>cap:break
            win=win or u['ok']
        vals.append((int(win),min(cap,used)))
    return np.mean(vals,axis=0)
def run():
    tok=tokenizer()
    d=load('train')
    choices=json.loads((REC/'choices.json').read_text())
    c=list(csv.DictReader(open(RES/'costs.csv')))
    groups=list(csv.DictReader(open(RES/'groups.csv')))
    X=defaultdict(list)
    for z in groups:
        if z['phase']=='held':
            k=z['method'],int(z['lr']),int(z['temp'])
            X[k].append([float(z[u]) for u in ('p1','p8','b1024','strict8','short256p8','plurality')])
    X={k:np.array(v).reshape(6,144,6) for k,v in X.items()}
    # Reweight development problem IDs and seed pairs to characterize selection instability.
    # Test scores remain fixed. These frequencies are descriptive, not a confidence procedure.
    g=defaultdict(list)
    for z in groups:
        if z['phase']=='dev':
            g[z['method'],int(z['lr']),int(z['temp'])].append(float(z['p8']))
    def validation(m):
        return np.stack([np.array(g[m,a,t]).reshape(2,48)for a in (200,800) for t in (55,90)])
    dev=np.stack([validation(m) for m in ('Positive','MaxRL')])
    rng=np.random.default_rng(10471)
    A=rng.multinomial(2,[.5,.5],8000)
    B=rng.multinomial(48,[1/48]*48,8000)
    winners=((A[:,:,None]*B[:,None,:]).reshape(8000,96)@dev.reshape(8,-1).T).reshape(8000,2,4).argmax(2)
    ret=[]
    for i,(a,t) in enumerate([(200,55),(200,90),(800,55),(800,90)]):
        ret.append(dict(lr=a,temp=t,Positive=int(sum(winners[:,0]==i)),MaxRL=int(sum(winners[:,1]==i))))
    save('dev-stability',ret)
    print('development stability',ret)
    # Matched cells, three endpoints per cell. Separate descriptive family.
    cells=[(a,t)for a in (200,800)for t in (55,90)]
    joint=np.concatenate([100*(X['Positive',a,t]-X['MaxRL',a,t])[:,:,:3] for a,t in cells],axis=2)
    band=simultaneous(joint)
    save('matched-bands',[dict(lr=a,temp=t,metric=metric,delta=band['mean'][3*i+j],low=band['low'][3*i+j],high=band['high'][3*i+j])
           for i,(a,t) in enumerate(cells) for j,metric in enumerate(('p1','p8','b1024'))])
    print('matched bands',band['low'].round(2),band['high'].round(2))
    # Costs of the complete development grid and one final fit per deployment seed.
    # All six seeds and 144 questions share a hypothetical 2.8-3.2M emitted-token allowance.
    # Extra research-only grid fits are counted separately in costs.py.
    records=[]
    for goal in ('p8','b1024'):
        for m in M:
            _,a,t=choice(choices,m,goal)
            debit=sum(int(r['outputs']) for r in c if r['method']==m and (r['phase']=='dev' or (r['stage']=='fit' and int(r['lr'])==a)))
            summaries=[]
            for seed in S:
                item=fetch(REC/f'{seed}-{m}-{a}-t{t}.json.gz')
                for b in item['trace']:
                    for row in b['rows']:
                        z=row['responses']
                        y=d[row['id']][1]
                        loose=[]
                        for u in z:
                            txt=tok.decode(u['ids'][:-1],skip_special_tokens=False) if u['eos'] else ''
                            loose.append(dict(ids=u['ids'],ok=u['ok'] or (u['eos'] and relaxed(txt)==y)))
                        summaries.append([within(z,1024)[0],within(loose,1024)[0],*(v for budget in [2800000,3000000,3200000] for v in within(z,max(0,(budget-debit)//864)))])
            arr=np.array(summaries).mean(axis=0)
            for j,budget in enumerate([2800000,3000000,3200000]):
                records.append(dict(goal=goal,method=m,debit=debit,ceiling=budget,cap=max(0,(budget-debit)//864),
                        allin=arr[2+j*2],spent=int(round(debit+864*arr[3+j*2])),fixed=arr[0],loose=arr[1]))
    save('extra-cost',records)
    for r in records:
        if r['goal']=='p8' and r['ceiling']==3000000:print(r)
if __name__=='__main__':run()
