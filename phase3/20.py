"""Two-state predictive integral and matrix-free Fisher projections.
One parameter set. All old training scans are released before new-site training.
"""
from pathlib import Path
from importlib import import_module
import copy, math, sys
import torch
import torch.nn.functional as F

here=Path(__file__).resolve().parent
parent=here.parent
phase2=parent/'phase2' if (parent/'phase2').is_dir() else parent/'100'
sys.path[:0]=[str(parent),str(phase2)]
import base as b
p=import_module('next')
prev=import_module('12')
keys=('fixed','conditional','marginal')
rank=32

class Layer(torch.nn.Module):
    def __init__(self,layer,old):
        super().__init__()
        self.weight=layer.weight
        self.bias=layer.bias
        self.eps=layer.eps
        m,v=prev.pool(old.running_mean,old.running_var,layer.running_mean,layer.running_var)
        self.register_buffer('mu',m.detach().clone())
        self.register_buffer('sd',v.detach().clamp_min(1.e-8).sqrt())
        self.k=32.

    def stats(self,x):
        v,m=torch.var_mean(x,dim=(0,2,3),unbiased=False)
        return (m-self.mu)/self.sd, v/self.sd.square()

    def forward(self,x):
        d,r=self.stats(x)
        u,v,_=prev.update_component(d,r,self.k)
        gain=self.weight*torch.rsqrt(v*self.sd.square()+self.eps)
        offset=self.bias-gain*(self.mu+self.sd*u)
        return torch.addcmul(offset[None,:,None,None],x,gain[None,:,None,None])

def logit(net,x):
    z=net(x)
    return z[:,1]-z[:,0]

def build(net,source):
    model=copy.deepcopy(net).eval()
    peer=dict(source.named_modules())
    n=0
    for name,layer in list(model.named_modules()):
        if isinstance(layer,torch.nn.BatchNorm2d):
            pre,_,key=name.rpartition('.')
            setattr(model.get_submodule(pre),key,Layer(layer,peer[name]))
            n+=1
    assert n==13 and list(dict(model.named_parameters()))==list(dict(net.named_parameters()))
    return model

def gate(model,x):
    d,r=model.bn1.stats(model.conv1(x))
    return (prev.update_component(d,r,2.)[2]-prev.update_component(d,r,32.)[2]).mean()

def component(model,x,k):
    for layer in model.modules():
        if isinstance(layer,Layer):
            layer.k=k
    return logit(model,x)

def integrate(a,c,g,coefficients=False):
    # a, c are stable/drift log odds. g is shared across pixels of this volume.
    l0,l1=F.logsigmoid(-g),F.logsigmoid(g)
    ya,na=F.logsigmoid(a),F.logsigmoid(-a)
    yc,nc=F.logsigmoid(c),F.logsigmoid(-c)
    y=torch.logaddexp(l0+ya,l1+yc)
    n=torch.logaddexp(l0+na,l1+nc)
    if not coefficients:
        return y-n
    # Partial derivatives of marginal log odds with respect to a, c, g.
    da=(l0+ya+na-y-n).exp()
    dc=(l1+yc+nc-y-n).exp()
    dg=(l1+yc-y).exp()-(l1+nc-n).exp()
    return y-n,da,dc,dg

def predict(model,x):
    g=gate(model,x)
    return integrate(component(model,x,32.),component(model,x,2.),g)

def rootvar(f):
    return (.5*(F.logsigmoid(f)+F.logsigmoid(-f))).exp()

def vecgrad(f,ps,cot,keep=False):
    return p.vector(torch.autograd.grad(f,ps,grad_outputs=cot,retain_graph=keep))

def checks():
    # Test all paths, including dependence of the posterior weight on the stem.
    torch.manual_seed(8271)
    net=b.model().double().eval()
    model=build(net,net)
    ps=list(model.parameters())
    x=torch.randn(3,1,32,32,device=b.device,dtype=torch.float64)*1.3+.3
    s=torch.randn_like(x[:,0])
    a,c,g=component(model,x,32.),component(model,x,2.),gate(model,x)
    f=integrate(a,c,g)
    with torch.no_grad():
        mix,da,dc,dg=integrate(a,c,g,True)
        torch.testing.assert_close(mix,integrate(c,a,-g))
        torch.testing.assert_close(mix.sigmoid(),torch.lerp(a.sigmoid(),c.sigmoid(),g.sigmoid()))
        v=rootvar(mix)*s
        assert float((v*dg).sum().abs())>1e-12
    ref=vecgrad(f,ps,v,True)
    off=vecgrad(a,ps,v*da)+vecgrad(c,ps,v*dc)
    dgvec=vecgrad(g,[model.conv1.weight],(v*dg).sum())
    assert ps[0] is model.conv1.weight and float(dgvec.norm())>0
    off[:dgvec.numel()]+=dgvec
    err=float((off-ref).norm()/ref.norm())
    assert err<2.e-8,err
    b.log('mixture VJP check passed',err)
    return err

def chunks(n):
    return [slice(j,min(n,j+4)) for j in range(0,n,4)]

def unsigned(x,rng):
    return torch.randint(0,2,x.shape,device=x.device,generator=rng,dtype=torch.int32)*2-1

def add_scan(rows,model,original,x,base,total,rng,extra):
    # Only one full-volume backward graph lives at once.
    ps=list(model.parameters())
    assert ps[0] is model.conv1.weight
    slices=chunks(len(x))
    g=gate(model,x)
    gg=vecgrad(g,ps[:1],torch.ones_like(g))
    with torch.no_grad():
        a=component(model,x,32.)
        c=component(model,x,2.)
        h,da,dc,dg=integrate(a,c,g,True)
        signals=unsigned(h,rng)
        other=unsigned(h,extra)
        v=signals*rootvar(h)/math.sqrt(total)
        t0=signals*rootvar(a)*((-g).sigmoid()/total).sqrt()
        t1=other*rootvar(c)*(g.sigmoid()/total).sqrt()
        gate_sums=torch.stack([(dg[ix]*v[ix]).sum() for ix in slices])
        block=rows['marginal'][base:base+len(slices)]
        block[:,:gg.numel()]=gate_sums[:,None]*gg
        detail=torch.stack((g.sigmoid(),(a.sigmoid()-c.sigmoid()).abs().mean(),
                            (gate_sums.square().sum()*gg.square().sum())))
    for k,d,t in [(32.,da,t0),(2.,dc,t1)]:
        f=component(model,x,k)
        for j,ix in enumerate(slices):
            y=f[ix]
            rows['marginal'][base+j].add_(vecgrad(y,ps,v[ix]*d[ix],True))
            rows['conditional'][base+j].add_(vecgrad(y,ps,t[ix],j+1<len(slices)))
        del f,y
    # Frozen BN is slice-separable. It has the identical output-coordinate probes.
    for j,ix in enumerate(slices):
        f=logit(original,x[ix])
        rows['fixed'][base+j].copy_(vecgrad(f,list(original.parameters()),
                                   signals[ix]*rootvar(f.detach())/math.sqrt(total)))
    return detail

@torch.no_grad()
def factor(V):
    W=V.double()
    gram=W@W.T
    d,Q=torch.linalg.eigh(gram)
    vals=d.flip(0)[:rank]
    assert torch.isfinite(d).all().item() and float(vals[-1])>0
    U=((Q.flip(1)[:,:rank].T@W)/vals[:,None].sqrt()).float().contiguous()
    err=float((U@U.T-torch.eye(rank,device=U.device)).abs().max())
    assert err<2.e-3
    return (U,vals.float()),dict(trace=float(d.sum()),kept=float(vals.sum()),
                                fraction=float(vals.sum()/d.sum()),ortho_error=err)

def compute(net,seed):
    rng=torch.Generator(device=b.device).manual_seed(7919+seed)
    extra=torch.Generator(device=b.device).manual_seed(40699+seed)
    model=build(net,net)
    x,_,ends=b.load(0,'train')
    blocks=list(zip([0]+ends[:-1],ends))
    probes=sum(len(chunks(j-i)) for i,j in blocks)
    assert probes==78 and max(j-i for i,j in blocks)<=47
    rows={k:torch.zeros(probes,sum(u.numel() for u in net.parameters()),device=b.device) for k in keys}
    base=0
    notes=[]
    for n,(i,j) in enumerate(blocks):
        notes.append(add_scan(rows,model,net,x[i:j],base,x.numel(),rng,extra))
        base+=len(chunks(j-i))
        torch.cuda.synchronize()
        b.log('projections',seed,n+1,round(torch.cuda.max_memory_allocated()/1e6))
    assert base==probes
    del model,x
    w,d,g=torch.stack(notes).T
    info=dict(probes=probes,rank=rank,avg_gate=float(w.mean()),avg_abs_conditional_gap=float(d.mean()),
              squared_gate_term=float(g.sum()))
    factors={}
    for k in keys:
        factors[k],info[k]=factor(rows.pop(k))
    M,z=factors['marginal']
    for k in keys[:2]:
        info[k]['overlap_with_marginal']=float((factors[k][0]@M.T).square().sum()/rank)
    tr=float((M.square().T@z).sum())
    assert abs(tr/info['marginal']['kept']-1)<1.e-4
    info['marginal']['diagonal_trace']=tr
    return factors,info
