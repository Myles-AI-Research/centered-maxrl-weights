"""One local GPU, one process. Resume at a completed fit or evaluation. See PROTOCOL.md."""
from pathlib import Path
import time,os,gzip,json,random,itertools,sys,datetime,subprocess
from safetensors.torch import save_file,load_file
from engine import *
from corpus import inputs,sha
from metrics import endpoints

OUT=Path('records')
METHODS=list(TABLE)
BATCH=64
CAP=384
BUDGET=147456
LRS=(.0002,.0008)
TEMPS=(.55,.9)
DEV_SEEDS=(1801,1802)
TEST_SEEDS=(2401,2402,2403,2404,2405,2406)
NDEV=48
NTEST=144
FILES=('engine.py','corpus.py','metrics.py','run.py','PROTOCOL.md')
def signature():return {f:sha(f) for f in FILES}
def tag(seed,m,lr,t=None):
    base=f'{seed}-{m}-{round(lr*1e6)}'
    if t is None:return base
    return base+f'-t{round(t*100)}'
def note(*args):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
def read(key):
    with gzip.open(OUT/(key+'.json.gz'),'rt',encoding='utf8') as f:return json.load(f)
def atomic(path,raw):
    assert not path.exists()
    tmp=path.with_name(path.name+'.partial')
    if tmp.exists():tmp.rename(tmp.with_name(tmp.name+str(time.time_ns())+'.interrupted'))
    with tmp.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)
def save(key,payload):
    raw=json.dumps(payload,separators=(',',':'),allow_nan=False).encode()
    atomic(OUT/(key+'.json.gz'),gzip.compress(raw,compresslevel=3,mtime=0))
def readparams(policy,w):
    with torch.no_grad():
        for i,p in enumerate(policy.params):p.copy_(w[str(i)])
def monitor():
    result=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
    return result.stdout.strip()
def yield_gpu():
    if Path('YIELD').exists():return True
    q=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
    if q.returncode:return True
    pids={int(s) for s in q.stdout.split() if s.isdigit()}
    if pids-{os.getpid()}:
        note('yield for other GPU job')
        return True
    return False
def start(policy,seed,m,lr):
    policy.reset(seed)
    if m=='Frozen':return
    key=tag(seed,m,lr)
    path=OUT/(key+'.safetensors')
    if (OUT/(key+'.json.gz')).exists():
        assert sha(path)==read(key)['weights']
        readparams(policy,load_file(str(path)))
        return
    if path.exists():path.rename(path.with_name(path.name+str(time.time_ns())+'.interrupted'))
    idx=data[-1]['train'].copy()
    random.Random(13945+seed).shuffle(idx)
    opt=torch.optim.AdamW(policy.params,lr=lr,weight_decay=0.,foreach=False)
    start=sync()
    trace=[]
    spent=0
    g=BATCH//8
    note('training',key)
    for j in range(32):
        if spent+BATCH*CAP>BUDGET:break
        rows=idx[g*j:g*(j+1)]
        step=group(policy,data,rows,TTRAIN,seed*10000+j)
        trainstep(policy,data,step,m,opt)
        spent+=step['sampled']
        trace.append(step)
    assert spent<=BUDGET
    elapsed=sync()-start
    save_file({str(i):p.detach().cpu() for i,p in enumerate(policy.params)},str(path))
    save(key,dict(key=key,seed=seed,method=m,lr=lr,weights=sha(path),trace=trace,seconds=elapsed,device=monitor(),**mem()))
    note('fit',key,len(trace),'batches',spent,'tokens',round(elapsed,1),'s',mem())
def evaluate(policy,seed,m,lr,t):
    key=tag(seed,m,lr,t)
    if (OUT/(key+'.json.gz')).exists():return
    hold=seed in TEST_SEEDS
    idx=data[-1]['held'][:NTEST] if hold else data[-1]['dev'][:NDEV]
    step=BATCH//8
    assert len(idx)%step==0
    start=sync()
    trace=[]
    for j in range(0,len(idx),step):
        trace.append(group(policy,data,idx[j:j+step],t,seed*10000+1000+j//step))
    elapsed=sync()-start
    save(key,dict(key=key,seed=seed,method=m,lr=lr,temp=t,trace=trace,seconds=elapsed,device=monitor(),**mem()))
    note('scored',key,'seconds',round(elapsed,1))
def selection():
    r={}
    for m in METHODS+['Frozen']:
        cells=[]
        for lr in LRS if m!='Frozen' else (0.,):
            for t in TEMPS:
                allrows=[endpoints(row) for seed in DEV_SEEDS for st in read(tag(seed,m,lr,t))['trace'] for row in st['rows']]
                cells.append(dict(lr=lr,t=t,**{k:sum(x[k] for x in allrows)/len(allrows) for k in ('p1','p8','b1024')}))
        r[m]=dict(grid=cells,**{k:max(cells,key=lambda x:x[k]) for k in ('p1','p8','b1024')})
    return r
def configs(seed):
    order=list(itertools.product(METHODS,LRS))+[('Frozen',0.)]
    random.Random(94+seed).shuffle(order)
    return order
def main():
    global data
    sig=signature()
    assert sig==json.loads(Path('lock.json').read_text())
    OUT.mkdir(exist_ok=True)
    data=inputs()
    if yield_gpu():return
    p=Policy(b=BATCH,cap=CAP)
    p.capture()
    note('ready',torch.__version__,DT,torch.cuda.get_device_name(),mem())
    for phase,seeds in [('dev',DEV_SEEDS),('held',TEST_SEEDS)]:
        if phase=='held':
            choices=selection()
            path=OUT/'choices.json'
            if not path.exists():atomic(path,json.dumps(choices,indent=2).encode())
            assert choices==json.loads(path.read_text())
            note('choices locked',sha(path))
            if '--dev' in sys.argv:return
        for seed in seeds:
            for m,lr in configs(seed):
                if all((OUT/(tag(seed,m,lr,t)+'.json.gz')).exists() for t in TEMPS):continue
                if yield_gpu():return
                assert signature()==sig
                start(p,seed,m,lr)
                for t in TEMPS:
                    if yield_gpu():return
                    evaluate(p,seed,m,lr,t)
            note('finished seed',seed)
    note('finished all')
if __name__=='__main__':main()


