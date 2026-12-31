"""Packed Qwen2.5-1.5B-Instruct. Current policy, no sampling filters or examples."""
import math,time,os,json
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from corpus import ROOT,EOS,sha,judge
D='cuda'
DT=torch.bfloat16
H=1536
KV=256
HEAD=128
R=8
START=24
N=8
TTRAIN=.8
TABLE={
 'MaxRL':[1.]*7,
 'Positive':[2.510669750376249,0.,0.371304192144567,2.603382059240500,0.,1.149599478077632,1.045190043176023],
 'One':[1.89]+[1.]*6,
 'BDRL8':[k*(1-k/8)**7 for k in range(1,8)]}
def weights(method,hits):
    assert len(hits)==8
    k=sum(hits)
    if k in (0,8):return [0.]*8
    return [TABLE[method][k-1]*(x/k-1/8) for x in hits]

def gpu(x,dt=torch.long):
    return torch.as_tensor(x,dtype=dt,device=D)
def norm(x,w):
    y=x.float()
    return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1.e-6)).to(DT)*w
def rope(x,c,s):
    a,b=x.chunk(2,dim=-1)
    return x*c+torch.cat((-b,a),-1)*s
def sync():
    torch.cuda.synchronize()
    return time.perf_counter()
def mem():
    return dict(peak_alloc=round(torch.cuda.max_memory_allocated()/2**20,2),
                peak_reserve=round(torch.cuda.max_memory_reserved()/2**20,2))

class Policy:
    def __init__(self,b=48,cap=256,verify=False):
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('highest')
        torch.manual_seed(42)
        assert b%N==0
        self.b=b
        self.cap=cap
        self.limit=224+cap
        path=ROOT/'model.safetensors'
        assert sha(path)=='dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
        assert sha(ROOT/'config.json')=='98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670'
        state=load_file(str(path))
        if verify:
            from transformers import Qwen2Config,Qwen2Model
            cfg=Qwen2Config.from_json_file(str(ROOT/'config.json'))
            cfg._attn_implementation='sdpa'
            with torch.device('meta'): model=Qwen2Model(cfg)
            model.rotary_emb=type(model.rotary_emb)(cfg,device='cpu')
            model.load_state_dict({k[6:]:v for k,v in state.items() if k.startswith('model.')},strict=True,assign=True)
            model.eval().requires_grad_(False).to(D)
            test=gpu([[151644,872,198,14990,151645,198,151644,77091,198,12,144,519,868,234,410,44]])
            ref=F.linear(model(test,use_cache=False).last_hidden_state,model.embed_tokens.weight).float()
            del model
            torch.cuda.empty_cache()
        self.embed=state['model.embed_tokens.weight'].to(D)
        self.last=state['model.norm.weight'].to(D)
        self.blocks=[]
        self.params=[]
        for j in range(28):
            def w(k):return state[f'model.layers.{j}.'+k]
            def join(prefix,names,kind):
                return torch.cat([w(prefix+'.'+k+'_proj.'+kind) for k in names]).to(D)
            self.blocks.append((w('input_layernorm.weight').to(D),join('self_attn','qkv','weight'),
                join('self_attn','qkv','bias'),w('self_attn.o_proj.weight').to(D),
                w('post_attention_layernorm.weight').to(D),join('mlp',['gate','up'],'weight'),
                w('mlp.down_proj.weight').to(D)))
            if j>=START:
                for n in (H,KV):
                    self.params.extend([torch.nn.Parameter(torch.empty((R,H),device=D)),
                                        torch.nn.Parameter(torch.empty((n,R),device=D))])
        del state
        self.reset(11)
        freq=1./(1000000**(torch.arange(0,128,2,dtype=torch.float32)/128))
        ph=torch.outer(torch.arange(self.limit),freq).repeat(1,2).to(D)
        self.cos,self.sin=ph.cos().to(DT),ph.sin().to(DT)
        if verify:
            with torch.no_grad():
                out=F.linear(self.forward(test),self.embed).float()
                print('HF comparison', (out-ref).abs().max().item(),
                      ((out.softmax(-1)-ref.softmax(-1)).abs().sum(-1)/2).max().item(),flush=True)
                assert (out.softmax(-1)-ref.softmax(-1)).abs().sum(-1).max()<.18
        self.cache=torch.zeros((28,2,b,2,self.limit,128),device=D,dtype=DT)
        self.ix=torch.arange(self.limit,device=D)
        self.next=torch.zeros((b,),device=D,dtype=torch.long)
        self.lens=torch.full_like(self.next,80)
        self.step=gpu([0])
        self.tau=gpu([.8],torch.float32)
        self.graph=None
        self.bad=gpu([False],torch.bool)
    @torch.no_grad()
    def reset(self,seed):
        torch.manual_seed(seed)
        for i,u in enumerate(self.params):
            u.normal_(std=1/math.sqrt(H)) if i%2==0 else u.zero_()
    def forward(self,tokens,mode='full'):
        b,l=tokens.shape
        x=F.embedding(tokens,self.embed)
        if mode=='step':
            pos=self.lens+self.step
            c=self.cos.index_select(0,pos)[:,None,None,:]
            s=self.sin.index_select(0,pos)[:,None,None,:]
            mask=(self.ix[None,:]>pos[:,None])[:,None,None,:]
            rows=torch.arange(b,device=D)
        else:
            c=self.cos[:l][None,None,:,:]
            s=self.sin[:l][None,None,:,:]
        for j,(w0,qkv,bias,out,w1,gu,down) in enumerate(self.blocks):
            z=norm(x,w0)
            if mode=='step':
                q,k,v=F.linear(z,qkv,bias).split([H,KV,KV],-1)
            else:
                q,k,v=[F.linear(z,w,b0) for w,b0 in zip(qkv.split([H,KV,KV]),bias.split([H,KV,KV]))]
            if j>=START:
                off=(j-START)*4
                aq,bq,av,bv=self.params[off:off+4]
                q=q+F.linear(F.linear(z.float(),aq),bq).to(DT)
                v=v+F.linear(F.linear(z.float(),av),bv).to(DT)
            q=rope(q.view(b,l,12,128).transpose(1,2),c,s)
            k=rope(k.view(b,l,2,128).transpose(1,2),c,s)
            v=v.view(b,l,2,128).transpose(1,2)
            if mode=='step':
                ck,cv=self.cache[j]
                ck[rows,:,pos,:]=k[:,:,0,:]
                cv[rows,:,pos,:]=v[:,:,0,:]
                t=F.scaled_dot_product_attention(q.reshape(b,2,6,128),ck,cv,attn_mask=~mask).reshape(b,1,H)
            else:
                if mode=='prompt':
                    self.cache[j,0,:,:,:l].copy_(k.repeat_interleave(N,0))
                    self.cache[j,1,:,:,:l].copy_(v.repeat_interleave(N,0))
                t=F.scaled_dot_product_attention(q.contiguous(),k.contiguous(),v.contiguous(),is_causal=True,enable_gqa=True,scale=128**-.5)
                t=t.transpose(1,2).reshape(b,l,H)
            x=x+F.linear(t,out)
            z=norm(x,w1)
            if mode=='step':
                g,u=F.linear(z,gu).chunk(2,-1)
            else:
                g,u=[F.linear(z,w) for w in gu.chunk(2)]
            x=x+F.linear(F.silu(g)*u,down)
        return norm(x,self.last)

    def pick(self,h):
        logits=F.linear(h,self.embed).float()/self.tau
        # Exponential race equivalent to categorical sampling, including all vocabulary entries.
        prob=logits.softmax(-1)
        self.bad.logical_or_(~torch.isfinite(prob[:,0]).all())
        return (prob/torch.empty_like(prob).exponential_()).argmax(-1)
    def decode(self):
        h=self.forward(self.next[:,None],'step')
        self.next.copy_(self.pick(h[:,0]))
        self.step.add_(1)
    @torch.no_grad()
    def capture(self):
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):self.decode()
        torch.cuda.current_stream().wait_stream(side)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph): self.decode()
        sync()
    @torch.no_grad()
    def sample(self,prompts,temp,seed):
        assert len(prompts)==self.b//8 and self.graph is not None
        width=max(map(len,prompts))
        assert width<=224 and temp>0
        torch.manual_seed(seed)
        self.step.zero_()
        self.bad.zero_()
        self.tau.fill_(temp)
        sizes=gpu(list(map(len,prompts)))
        self.lens.copy_(sizes.repeat_interleave(N))
        p=gpu([x+[0]*(width-len(x)) for x in prompts])
        h=self.forward(p,'prompt')[torch.arange(len(prompts),device=D),sizes-1]
        self.next.copy_(self.pick(h.repeat_interleave(N,0)))
        ids=torch.empty((self.cap,self.b),dtype=torch.long,device=D)
        ids[0].copy_(self.next)
        used=self.cap
        for i in range(1,self.cap):
            self.graph.replay()
            ids[i].copy_(self.next)
            if i%32==31 and ((ids[:i+1]==EOS[0])|(ids[:i+1]==EOS[1])).any(0).all().item():
                used=i+1
                break
        raw=ids[:used].T.tolist()
        assert not self.bad.item(), 'nonfinite on-policy logits'
        result=[]
        for seq in raw:
            n=next((i+1 for i,t in enumerate(seq) if t in EOS),len(seq))
            result.append(seq[:n])
        return result,used


    def grad(self,p,seqs,ws,temp,ref=False):
        # One complete group. Denominator (number of prompts) is already in ws.
        if not any(ws):return 0.
        total=0.
        for i in range(0,8,2):
            pair=seqs[i:i+2]
            L=max(map(len,pair))
            t=gpu([p+s+[0]*(L-len(s)) for s in pair])
            h=self.forward(t[:,:-1])[:,len(p)-1:,:]
            idx=torch.arange(L,device=D)[None,:]<gpu(list(map(len,pair)))[:,None]
            target=t[:,len(p):][idx]
            co=gpu(ws[i:i+2],torch.float32)[:,None].expand(-1,L)[idx]
            z=h[idx]
            if ref:
                losses=[]
                for a,b in enumerate(z.split(96)):
                    logits=F.linear(b,self.embed).float()/temp
                    losses.append(F.cross_entropy(logits,target[96*a:96*(a+1)],reduction='none').dot(co[96*a:96*(a+1)]))
                val=torch.stack(losses).sum()
                total+=val.detach().item()
                val.backward()
            else:
                # Exact chain rule while keeping vocab activations bounded.
                grads=[]
                with torch.no_grad():
                    for a,b in enumerate(z.split(192)):
                        logits=F.linear(b,self.embed).float()/temp
                        prob=logits.softmax(-1)
                        ix=torch.arange(len(b),device=D)
                        prob[ix,target[a*192:(a+1)*192]]-=1.
                        prob.mul_(co[a*192:(a+1)*192,None]/temp)
                        grads.append(prob.to(DT)@self.embed)
                z.backward(torch.cat(grads))
        return total

    def vec(self):
        return torch.cat([p.detach().flatten() for p in self.params])
    def gradvec(self):
        return torch.cat([p.grad.flatten() for p in self.params])

def group(policy,data,indices,temp,seed):
    tok,p,y,_=data
    start=sync()
    seqs,used=policy.sample([p[i] for i in indices],temp,seed)
    gen=sync()
    rows=[]
    for j,i in enumerate(indices):
        out=[dict(ids=s,**judge(tok,s,y[i])) for s in seqs[8*j:8*(j+1)]]
        rows.append(dict(id=i,plen=len(p[i]),responses=out))
    done=time.perf_counter()
    return dict(seed=seed,temp=temp,rows=rows,prefill=sum(len(p[i]) for i in indices),
                sampled=sum(map(len,seqs)),slots=used*policy.b,gen=gen-start,judge=done-gen)

def trainstep(policy,data,grp,method,opt,verify=False):
    start=sync()
    rows=grp['rows']
    active=0
    opt.zero_grad(set_to_none=True)
    before=policy.vec()
    for row in rows:
        out=row['responses']
        wt=weights(method,[int(z['ok']) for z in out])
        if any(wt):
            active+=1
            p=data[1][row['id']]
            args=p,[z['ids'] for z in out],[w/len(rows) for w in wt],grp['temp']
            if verify and active==1:
                policy.grad(*args,ref=True)
                g=policy.gradvec()
                opt.zero_grad(set_to_none=True)
                policy.grad(*args)
                gg=policy.gradvec()
                cosine=F.cosine_similarity(g,gg,dim=0).item()
                rel=((g-gg).norm()/g.norm()).item()
                print('reference vs chunked gradient',cosine,rel,flush=True)
                assert cosine>.999 and rel<.025
            else:
                policy.grad(*args)
    norm=0.
    if active:
        norm=torch.nn.utils.clip_grad_norm_(policy.params,1.,error_if_nonfinite=True).item()
        opt.step()
    delta=(before-policy.vec()).norm().item()
    assert math.isfinite(delta)
    grp.update(active=active,grad_norm=norm,delta=delta,backward=sync()-start,**mem())



