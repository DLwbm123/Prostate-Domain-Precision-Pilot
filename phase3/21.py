"""Train the paired arms and then evaluate frozen checkpoints."""
from importlib import import_module
from pathlib import Path
import json, os, gc
import torch
m=import_module('20')
b,p=m.b,m.p
here=m.here
names=['fixed','conditional','marginal_diag','marginal']
cases=(1,2,3)
def source(seed):
    return m.parent if seed==1 else m.phase2/str(seed)

def guard():
    size=sum(z.stat().st_size for z in here.rglob('*') if z.is_file())
    assert size<6_000_000_000
    return size

def prepare(s):
    b.seed=p.seed=s
    b.init()
    net=b.restore(str(source(s)/'10.pt'))
    f='30.pt'
    if not Path(f).is_file():
        factors,info=m.compute(net,s)
        b.log('geometry',s,info)
        assert guard()<4_700_000_000
        torch.save({'factors':factors,'info':info},f+'.part')
        os.replace(f+'.part',f)
    else:
        obj=torch.load(f,weights_only=True,map_location=b.device)
        factors,info=obj['factors'],obj['info']
    b.write('geometry.json',info)
    center=p.vector(net.parameters())
    return factors,center

def one(s):
    root=here/str(s)
    root.mkdir(exist_ok=True)
    os.chdir(root)
    factors,center=prepare(s)
    gc.collect()
    torch.cuda.empty_cache()
    data=b.load(1,'train')
    M,z=factors['marginal']
    diag=M.square().T@z
    diagnostics={}
    for i,key in enumerate(names):
        name=str(40+i)+'.pt'
        if not Path(name).is_file():
            net=b.restore(str(source(s)/'10.pt'))
            assert torch.equal(center,p.vector(net.parameters()))
            U,vals=factors['marginal' if i==2 else key]
            step=p.regularizer(center,U,vals,diag,1 if i==2 else 2)
            b.train(net,1,data,step,tag=str(10*s+i))
            b.save(net,name)
            del step
        else:
            net=b.restore(name)
        delta=p.vector(net.parameters())-center
        costs={key2:float(.5*(a@((Q@delta).square()))) for key2,(Q,a) in factors.items()}
        diagnostics[key]={'move':float(delta.norm()),'quadratics':costs}
        b.write('changes.json',diagnostics)
        b.log('arm complete',s,i,guard())
        del net
    os.chdir(here)

if __name__=='__main__':
    os.chdir(here)
    b.guard=p.guard=guard
    b.init()
    torch.cuda.set_per_process_memory_fraction(0.66,device=0)
    error=m.checks()
    for s in cases:
        one(s)
    b.write('trained.json',dict(seeds=list(cases),vjp_error=error))
    gc.collect()
    torch.cuda.empty_cache()
    import_module('22').main(error)
    b.log('finished',guard())
