"""Question-only prompts. No worked answer goes into the model or checkpoints."""
import os, json, hashlib, re, random
from pathlib import Path
from decimal import Decimal
from collections import defaultdict
import numpy as np
from tokenizers import Tokenizer

ROOT=Path(os.environ['MAXRL_ASSETS'])
TOKEN=Path(os.environ.get('MAXRL_TOKENIZER',ROOT/'tokenizer.json'))
EOS=(151643,151645)
def sha(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def tokenizer():
    assert sha(TOKEN)=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    return Tokenizer.from_file(str(TOKEN))
def prompt(q):
    assert '<|' not in q and '####' not in q
    return ('<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+q+
            '\nSolve step by step with concise calculations. Put your final numerical answer in \\boxed{} without units.<|im_end|>\n<|im_start|>assistant\n')
def load(split):
    src=ROOT/(split+'.jsonl')
    assert sha(src)==dict(train='17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465',
                           test='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14')[split]
    data=[]
    for row in src.read_bytes().splitlines():
        d=json.loads(row)
        y=d['answer'].rsplit('#### ',1)[1]
        assert re.fullmatch(r'-?[0-9,]+',y)
        data.append((d['question'],int(y.replace(',','')),bool(re.fullmatch('[1-9][0-9]',y))))
    return data

def splitids():
    # Exclude all 1,280 train rows in the prior two-digit study and the entire official test.
    d=load('train')
    prior=[i for i,r in enumerate(d) if r[2]]
    excluded=set(np.random.default_rng(2081).permutation(prior)[:1280].tolist())
    assert len(prior)==3603 and len(excluded)==1280
    # Drop close variants even when just the numbers have changed.
    index=defaultdict(list)
    seen=[]
    def duplicate(q):
        words=re.findall('[a-z]+|#',re.sub('[0-9]+','#',q.lower()))
        grams=set(zip(words,words[1:],words[2:]))
        assert grams
        cand=set(j for g in grams for j in index[g])
        if any(len(grams & seen[j])>=.65*len(grams | seen[j]) for j in cand):return True
        for g in grams:index[g].append(len(seen))
        seen.append(grams)
        return False
    # Index the complete exclusion set, including close pairs in it.
    def block(q):
        w=re.findall('[a-z]+|#',re.sub('[0-9]+','#',q.lower()))
        grams=set(zip(w,w[1:],w[2:]))
        for g in grams:index[g].append(len(seen))
        seen.append(grams)
    for i in sorted(excluded):block(d[i][0])
    for q,_,_ in load('test'):block(q)
    ids=sorted(set(range(len(d)))-excluded)
    random.Random(9130027).shuffle(ids)
    selected=[]
    for i in ids:
        if not duplicate(d[i][0]):selected.append(i)
        if len(selected)==1024:break
    assert len(selected)==1024
    return dict(pilot=selected[:32],train=selected[32:544],dev=selected[544:672],held=selected[672:])
def inputs():
    tok=tokenizer()
    d=load('train')
    ids=splitids()
    batch={i:tok.encode(prompt(d[i][0])).ids for rows in ids.values() for i in rows}
    return tok,batch,{i:d[i][1] for i in batch},ids

NUM=r'[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?'
def strict(s):
    # Accept exactly one numerical box, only punctuation and math delimiters after it.
    s=s.strip()
    if s.count(r'\boxed')!=1:return None
    m=re.search(r'\\boxed\s*\{\s*(?:\\?\$)?\s*('+NUM+r')\s*\}',s)
    if not m:return None
    tail=s[m.end():].replace('\\]','').replace('\\)','')
    if tail.strip(' \t\r\n.$*。!'):return None
    return str(Decimal(m[1].replace(',','')))
def parse(s):
    # A unique scalar box may occur inside a final sentence with units.
    # Avoid inferring an answer from the last operand or an intermediate line.
    s=s.strip()
    if r'\boxed' in s:
        if s.count(r'\boxed')!=1:return None
        m=re.search(r'\\boxed\s*\{\s*(?:\\?\$)?\s*('+NUM+r')\s*\}',s)
        if not m:return None
        tail=s[m.end():].replace('\\]','').replace('\\)','').strip(' \t\r\n.$*。!')
        if len(tail)>120 or '\n' in tail or re.search(r'[=+\-*/^]|\\(?:times|div|frac)|\b(?:instead|however|incorrect|wrong|but)\b',tail,re.I):return None
    else:
        m=re.search(r'\b(?:the\s+)?(?:final\s+)?answer(?:\s+is|:)\s*\$?('+NUM+r')\.?$',s,re.I)
        if not m:return None
    return str(Decimal(m[1].replace(',','')))
def judge(tok,ids,y):
    end=ids[-1] in EOS
    body=ids[:-1] if end else ids
    s=tok.decode(body,skip_special_tokens=False)
    ans=parse(s) if end and max(body,default=0)<151643 else None
    return dict(eos=end,answer=ans,ok=bool(ans is not None and Decimal(ans)==y),strict=bool(ans is not None and strict(s)==ans))

if __name__=='__main__':
    tok,p,y,split=inputs()
    for name,ii in split.items():
        print(name,len(ii),np.percentile([len(p[i]) for i in ii],[0,50,95,100]),
              hashlib.sha256(json.dumps(ii).encode()).hexdigest())
    for s,e in [(r'\boxed{1,000.00}','1000.00'),(r'\boxed{12 apples}',None),(r'\boxed{1,00}',None),
                 (r'\boxed{1} \boxed{2}',None),('x 2',None),(r'\boxed{5+2}',None),(r'\[\boxed{-2}\].','-2')]:
        assert parse(s)==e

