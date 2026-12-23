"""Second-stage comparison. Requires the fixed first checkpoint from base.py."""
from base import *
from torch.nn.utils import parameters_to_vector
import gc

rank=32
ridge=1e-5

def vector(seq):
    return torch.cat([p.detach().reshape(-1) for p in seq])

def sketch(net,x):
    # The logits difference is the natural parameter of the binary likelihood.
    # Each old slice is used once before moving to the next task.
    net.eval()
    ps=list(net.parameters())
    rng=torch.Generator(device=device).manual_seed(7919+seed)
    perm=torch.randperm(len(x),generator=rng,device=device)
    num=(len(x)+3)//4
    V=torch.empty(num,sum(p.numel() for p in ps), device=device)
    for j,ix in enumerate(perm.split(4)):
        logits=net(x[ix])
        f=logits[:,1]-logits[:,0]
        p=f.detach().sigmoid()
        signs=torch.randint(0,2,f.shape,device=device,generator=rng,dtype=torch.int32)*2-1
        v=signs*((p*(1-p))/x.numel()).sqrt()
        V[j]=vector(torch.autograd.grad(f,ps,grad_outputs=v))
    # Rows are Rademacher VJPs. Before truncation V.T @ V is unbiased
    # for the mean conditional pixel Fisher on the given input set.
    with torch.no_grad():
        W=V.double()
        gram=W@W.T
        d,Q=torch.linalg.eigh(gram)
        assert d[-rank]>0
        vals=d.flip(0)[:rank]
        basis=((Q.flip(1)[:,:rank].T@W)/vals[:,None].sqrt()).float().contiguous()
        err=float((basis@basis.T-torch.eye(rank,device=device)).abs().max())
        assert err<0.002,err
        info={'probes':num,'rank':rank,'trace':float(gram.trace()),
              'kept_trace':float(vals.sum()),'top':float(vals[0]),'retained_min':float(vals[-1]),
              'trace_fraction':float(vals.sum()/d.sum()),'orthogonality_error':err}
    return basis,vals.float(),info

def regularizer(m,Q,s,d,kind):
    # Work with a single flattened displacement, including all affine BN weights.
    # Running statistics remain buffers and follow the same update in all arms.
    @torch.no_grad()
    def update(net,lr):
        par=list(net.parameters())
        delta=vector(par)-m
        a=1+lr*ridge
        if kind==1:
            delta.div_(a+lr*d)
        else:
            delta.addmv_(Q.T,(Q@delta)*((lr*s)/(a+lr*s)),alpha=-1)
            delta.div_(a)
        delta.add_(m)
        slices=delta.split([p.numel() for p in par])
        torch._foreach_copy_(par,[v.view(p.shape) for v,p in zip(slices,par)])
    return update

def main():
    init()
    old=restore('10.pt')
    m=vector(old.parameters())
    Q,s,info=sketch(old,load(0,'train')[0])
    d=(Q.square().T@s).contiguous()
    info['diagonal_trace']=float(d.sum())
    assert abs(info['diagonal_trace']/info['kept_trace']-1)<1e-4
    del old
    gc.collect()
    torch.cuda.empty_cache()
    log('sketch',info)
    guard()
    torch.save({'Q':Q,'s':s,'ridge':ridge},'11.pt')
    train_hk=load(1,'train')
    out={'sketch':info,'seed':seed,'diagnostics':{}}
    for j,name in enumerate(['Sequential','Diagonal','Structured']):
        net=restore('10.pt')
        assert torch.equal(vector(net.parameters()),m)
        upd=regularizer(m,Q,s,d,j) if j else None
        train(net,1,train_hk,upd,tag=str(j+1))
        save(net,str(20+j)+'.pt')
        delta=vector(net.parameters())-m
        out['diagnostics'][name]={'move':delta.norm().item(),
           'quad_full':float(.5*(s@(Q@delta).square())),
           'quad_diagonal':float(.5*(d@delta.square())),
           'ridge_term':float(.5*ridge*delta.square().sum())}
        log('end',j+1,out['diagnostics'][name])
        del net
        write('progress.json',out)
    del train_hk
    # The paired comparison is locked before looking at any test outcome.
    for split in ('val','test'):
        data=[load(i,split) for i in (0,1)]
        table={}
        for key,idx in zip(['BIDMC_source','Sequential','Diagonal','Structured'],[10,20,21,22]):
            net=restore(str(idx)+'.pt')
            a,b=[score(net,t) for t in data]
            table[key]={'BIDMC':a,'HK':b,'mean':(a+b)/2}
            log(split,key,table[key])
            del net
        out[split]=table
        del data
    out['peak_MB']=round(torch.cuda.max_memory_allocated()/1e6)
    write('results.json',out)
    log('complete',guard())
if __name__=='__main__':
    main()
