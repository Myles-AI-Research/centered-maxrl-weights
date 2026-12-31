"""Endpoint definitions fixed before test. All lengths count the stop token when present."""
import math
from collections import Counter
from decimal import Decimal
import numpy as np
KS=(1,3,8)
def passk(h,k,n=8):
    return 1.-math.comb(n-h,k)/math.comb(n,k)
def endpoints(row):
    z=row['responses']
    assert len(z)==8
    h=sum(a['ok'] for a in z)
    scores={f'p{k}':passk(h,k) for k in range(1,9)}
    scores['none']=int(h==0)
    scores['all']=int(h==8)
    scores['tokens']=sum(len(a['ids']) for a in z)
    scores['trunc']=sum(not a['eos'] for a in z)/8
    scores['invalid']=sum(a['eos'] and a['answer'] is None for a in z)/8
    strict=sum(a['strict'] and a['ok'] for a in z)
    for k in KS:scores[f'strict{k}']=passk(strict,k)
    for cap in (128,192,256,320):
        hc=sum(a['ok'] and len(a['ids'])<=cap for a in z)
        for k in KS:scores[f'short{cap}p{k}']=passk(hc,k)
    # Candidate order is independent of scores. Charge partial last answer and do not
    # look past it. Reuse each of eight cyclic offsets as a sensitivity estimate.
    for budget in (512,1024,1536):
        for prefix in (0,row['plen']) if budget==1024 else (0,):
            cover=[];length=[];used=[]
            for i in range(8):
                spent=0
                hits=0
                n=0
                for a in z[i:]+z[:i]:
                    spent+=prefix+len(a['ids'])
                    if spent>budget:break
                    hits+=a['ok']
                    n+=1
                cover.append(hits>0)
                length.append(n)
                used.append(min(spent,budget))
            key=('io' if prefix else 'b')+str(budget)
            scores[key]=sum(cover)/8
            scores[key+'n']=sum(length)/8
            scores[key+'cost']=sum(used)/8
            scores[key+'first']=int(cover[0])
    valid=[Decimal(a['answer']) for a in z if a['answer'] is not None]
    winner=Counter(valid).most_common(1)[0][0] if valid else None
    scores['plurality']=int(any(a['ok'] and Decimal(a['answer'])==winner for a in z))
    return scores
def simultaneous(x,draws=12000,seed=81987):
    """Seed x problem x endpoint. Resample both axes once per paired draw."""
    n,m,d=x.shape
    mu=x.mean((0,1))
    rng=np.random.default_rng(seed)
    a=rng.multinomial(n,[1/n]*n,draws)/n
    b=rng.multinomial(m,[1/m]*m,draws)/m
    sims=np.empty((draws,d))
    for j in range(d):
        sims[:,j]=((a@x[:,:,j])*b).sum(1)
    se=sims.std(0,ddof=1)
    mx=np.max(np.abs(sims-mu)/np.where(se>1e-14,se,1.),axis=1)
    crit=np.quantile(mx,.95,method='higher')
    return dict(mean=mu,low=mu-crit*se,high=mu+crit*se,se=se,crit=crit,
                point=np.quantile(sims,[.025,.975],axis=0),byseed=x.mean(1))


