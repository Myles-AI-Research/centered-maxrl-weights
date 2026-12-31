"""Independent loss construction and checkpoint replay on the same device after the grid."""
import os,math,torch
from engine import Policy,weights,TTRAIN,group,sync,mem
from run import read,readparams,load_file,OUT,inputs,yield_gpu
from itertools import product

def reference(m,row):
    # Independent ascent coefficients using sample mean and centered rewards.
    r=[float(x['ok']) for x in row['responses']]
    h=int(sum(r))
    p=sum(r)/len(r)
    if m=='BDRL8':c=8*(1-p)**7
    elif not p:c=0.
    else:
        a=1
        if m=='One' and h==1:a=1.89
        if m=='Positive':a=[0,2.510669750376249,0,0.371304192144567,2.603382059240500,0,1.149599478077632,1.045190043176023,0][h]
        c=a/p
    return [(v-p)*c/len(r) for v in r]
def checks():
    methods=('MaxRL','Positive','One','BDRL8')
    for r in product((0,1),repeat=8):
        for m in methods:
            independent=reference(m,dict(responses=[dict(ok=x) for x in r]))
            assert max(abs(a-b) for a,b in zip(independent,weights(m,r)))<1.e-14
            assert abs(sum(independent))<1.e-14
    assert not yield_gpu()
    data=inputs()
    model=Policy(b=64,cap=384,verify=True)
    model.capture()
    model.reset(2401)
    raw=read('2401-MaxRL-200')['trace'][0]
    q=[r['id'] for r in raw['rows']]
    got=group(model,data,q,.8,24010000)
    assert got['rows']==raw['rows']
    print('all 1024 coefficient comparisons passed, 64 training responses replayed',flush=True)
    # Find group gradients using standard log_softmax autograd on actual sequence targets.
    # Use unit weights first and combine group gradients for the four rules outside trainstep.
    base=[]
    for i,row in enumerate(raw['rows']):
        wt=reference('MaxRL',row)
        if not any(wt):
            base.append(torch.zeros_like(model.vec()))
            continue
        for p in model.params:p.grad=None
        model.grad(data[1][row['id']],[x['ids'] for x in row['responses']],[a/8 for a in wt],TTRAIN,ref=True)
        base.append(model.gradvec())
    for method in methods:
        grad=torch.zeros_like(base[0])
        for g,r in zip(base,raw['rows']):
            w0=reference('MaxRL',r)
            if any(w0):grad+=g*(reference(method,r)[0]/w0[0])
        n=grad.norm().item()
        saved=read('2401-'+method+'-200')['trace'][0]
        assert saved['rows']==got['rows']
        # First-step AdamW without decay at t=1.
        clipped=grad*min(1.,1./(1.e-6+n))
        size=(.0002*clipped/(clipped.abs()+1.e-8)).norm().item()
        print(method,'gradient norms ref/stored',n,saved['grad_norm'],'displacement ref/stored',size,saved['delta'],flush=True)
        assert abs(n-saved['grad_norm'])<.035*max(.00001,n)
        assert abs(size-saved['delta'])<.01*max(.00001,size)
    for m,lr,t in [('Positive',200,55),('MaxRL',200,90),('Frozen',0,55)]:
        model.reset(2401)
        name=f'2401-{m}-{lr}'
        if lr:readparams(model,load_file(str(OUT/(name+'.safetensors'))))
        row=read(name+f'-t{t}')['trace'][0]
        got=group(model,data,[x['id']for x in row['rows']],row['temp'],row['seed'])
        same=sum(q['ids']==r['ids'] for a,b in zip(got['rows'],row['rows']) for q,r in zip(a['responses'],b['responses']))
        print(name,'test response replay',same,'of 64',flush=True)
        assert got['rows']==row['rows']
    print('PASS',mem())
if __name__=='__main__':checks()
