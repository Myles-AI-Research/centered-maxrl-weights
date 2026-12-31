"""Descriptive checks. Never used for model or scoring selection."""
import numpy as np,random,math,json,csv,re,sys,gzip
from pathlib import Path
from decimal import Decimal
from analyze import M,S,choice,save,fetch,REC
from corpus import load,tokenizer,EOS,NUM
from metrics import passk
def relaxed(text):
    boxes=re.findall(r'\\boxed\s*\{\s*(?:\\?\$)?\s*('+NUM+r')\s*\}',text)
    if boxes:return Decimal(boxes[-1].replace(',',''))
    lines=text.strip().splitlines()
    if not lines:return None
    nums=re.findall(NUM,lines[-1])
    if len(nums)==1:return Decimal(nums[0].replace(',',''))
    return None
def main():
    tok=tokenizer()
    d=load('train')
    ch=json.loads((REC/'choices.json').read_text())
    keys={m:choice(ch,m,'p8') for m in M}
    scores=[];details=[]
    for m in M:
        for seed in S:
            _,a,t=keys[m]
            trace=fetch(REC/f'{seed}-{m}-{a}-t{t}.json.gz')['trace']
            rows=[x for b in trace for x in b['rows']]
            golds=[d[r['id']][1] for r in rows]
            for i,r in enumerate(rows):
                idx=r['id']
                y=golds[i]
                vals=[]
                relaxed_n=lengthy_n=0
                for j,x in enumerate(r['responses']):
                    ids=x['ids']
                    txt=tok.decode(ids[:-1] if x['eos'] else ids,skip_special_tokens=False)
                    if x['answer'] is not None:vals.append(Decimal(x['answer']))
                    if x['eos'] and (x['ok'] or relaxed(txt)==y):relaxed_n+=1
                    if x['ok'] and len(ids)>=64:lengthy_n+=1
                off=[golds[k] for k in range(len(rows)) if i!=k]
                scores.append(dict(method=m,seed=seed,id=idx,hit=sum(x['ok']for x in r['responses']),
                                   relaxed=relaxed_n,longhit=lengthy_n,off1=sum(off.count(v) for v in vals)/8/len(off),
                                   off8=sum(g in vals for g in off)/len(off)))
    aggregates=[]
    for m in M:
        ss=[r for r in scores if r['method']==m]
        aggregates.append(dict(method=m,**{k+str(j):np.mean([s[k]/8 if j==1 else s[k]>0 for s in ss]) for k in ('hit','relaxed','longhit') for j in (1,8)},**{k:np.mean([s[k] for s in ss])for k in ('off1','off8')}))
        print(m,'Pass@1 and 8, alternative parser, at least 64 tokens, mismatched targets',np.round(
           [q for k in ('hit','relaxed','longhit') for q in (np.mean([s[k]/8 for s in ss]),np.mean([s[k]>0 for s in ss]))]+
           [np.mean([s[k] for s in ss]) for k in ['off1','off8']],5))
    save('answers',aggregates)
if __name__=='__main__':main()
