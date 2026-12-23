"""Stage-specific training, using the first pilot's exact network, schedules and curvature."""
from pathlib import Path
import sys, os
from importlib import import_module
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import base as b
p=import_module('next')

def check_space():
    size=sum(z.stat().st_size for z in here.rglob('*') if z.is_file())
    assert size<4_000_000_000
    return size

def train_one(s):
    b.seed=p.seed=s
    b.guard=p.guard=check_space
    b.init()
    root=here/str(s)
    root.mkdir(exist_ok=True)
    os.chdir(root)
    if not Path('10.pt').exists():
        net=b.model()
        b.train(net,0,b.load(0,'train'),tag=str(s)+'0')
        b.save(net,'10.pt')
        del net
    net=b.restore('10.pt')
    center=p.vector(net.parameters())
    Q,vals,info=p.sketch(net,b.load(0,'train')[0])
    diag=Q.square().T@vals
    info['diag_trace']=float(diag.sum())
    assert abs(info['diag_trace']/info['kept_trace']-1)<1e-4
    del net
    b.log(s,info,check_space())
    data=b.load(1,'train')
    for j in range(3):
        path=str(20+j)+'.pt'
        if Path(path).exists():
            continue
        net=b.restore('10.pt')
        assert torch.equal(p.vector(net.parameters()),center)
        update=p.regularizer(center,Q,vals,diag,j) if j else None
        b.train(net,1,data,update,tag=str(s)+str(j+1))
        b.save(net,path)
        delta=p.vector(net.parameters())-center
        info[str(j)]={'move':float(delta.norm()),'penalty':float(.5*(vals@(Q@delta).square()))}
        b.write('summary.json',info)
        del net,update
    b.log('seed done',s,check_space())
    os.chdir(here)

if __name__=='__main__':
    for s in (2,3):
        train_one(s)
    b.write('done.json',{'complete':True})
