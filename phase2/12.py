"""Phase 2. Frozen-weight scan-specific normalization without a site identifier.
Run from the phase2 directory next to the original pilot files (one level up).
The model sees one scan, no other scans and no site metadata. Public outputs are site means.
"""
from pathlib import Path
import os, sys, math, copy
import torch
from torch.nn import functional as F
import numpy as np
import h5py
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import base as b
rules=('current','source','pooled','volume','fixed','adaptive')
arms={'before':10,'Sequential':20,'Diagonal':21,'Structured':22}
n_eff=8.

def pool(u,v,a,b):
    # Equal mixture of raw first and second moments.
    return .5*(u+a), .5*(v+b)+.25*(u-a).square()

def update_component(delta,scale,k,n=n_eff):
    # delta = standardized mean, scale = standardized population variance.
    # Use a fractional Gaussian likelihood of total mass n.
    ap=1.+k/2.
    bp=k/2.
    an=ap+n/2.
    bn=bp+.5*(n*scale+(k*n/(k+n))*delta.square())
    log_marg=.5*math.log(k/(k+n))+math.lgamma(an)-math.lgamma(ap)+ap*math.log(bp)-an*bn.log()
    return (n/(k+n))*delta, bn/(an-1), log_marg

def shrink(mu0,var0,m,v,mode):
    std=var0.clamp_min(1.e-8).sqrt()
    delta=(m-mu0)/std
    scale=v/std.square()
    if mode=='fixed':
        mu,var,_=update_component(delta,scale,8.)
        w=None
    elif mode=='adaptive':
        u1,v1,s1=update_component(delta,scale,2.)
        u2,v2,s2=update_component(delta,scale,32.)
        w=torch.sigmoid(s1-s2)
        mu=torch.lerp(u2,u1,w)
        var=torch.lerp(v2,v1,w)
    else:
        raise ValueError
    # Use E[conditional variance], not the posterior predictive variance.
    return mu0+std*mu,std.square()*var,w

class ScanNorm(torch.nn.Module):
    def __init__(self,layer,src,mode):
        super().__init__()
        self.mode=mode
        self.eps=layer.eps
        self.weight=layer.weight
        self.bias=layer.bias
        sm,sv=src.running_mean,src.running_var
        cm,cv=layer.running_mean,layer.running_var
        pm,pv=pool(sm,sv,cm,cv)
        if mode=='source': pm,pv=sm,sv
        if mode=='current': pm,pv=cm,cv
        # Deployment needs only one fixed pair of moments per channel.
        self.register_buffer('m0',pm.detach().clone())
        self.register_buffer('v0',pv.detach().clone())
        self.avg_shift=None

    def forward(self,x):
        if self.mode in ('current','source','pooled'):
            m,v=self.m0,self.v0
        else:
            # All slices of one volume, with upstream layers already transformed.
            v,m=torch.var_mean(x,dim=(0,2,3),unbiased=False)
            if self.mode!='volume':
                m,v,w=shrink(self.m0,self.v0,m,v,self.mode)
                if w is not None:
                    self.avg_shift=w.mean().detach()
        return F.batch_norm(x,m,v,self.weight,self.bias,training=False,momentum=0.,eps=self.eps)

def build(current,source,mode):
    assert mode in rules
    net=copy.deepcopy(current)
    src=dict(source.named_modules())
    count=0
    for name,layer in list(net.named_modules()):
        if isinstance(layer,torch.nn.BatchNorm2d):
            parent,_,tail=name.rpartition('.')
            setattr(net.get_submodule(parent),tail,ScanNorm(layer,src[name],mode))
            count+=1
    assert count==13
    return net.eval()

def read(path,split):
    with h5py.File(path,'r') as h:
        x=h[split+'_images'][:]
        y=h[split+'_labels'][:]
        ends=h['patient_info_'+split][:].astype(int)+1
    assert x.shape==y.shape and x.shape[:2]==(256,256)
    assert len(ends)>0 and ends[-1]==x.shape[-1] and min(np.diff([0,*ends]))>0
    assert np.isfinite(x).all() and np.isfinite(y).all() and y.min()>=0 and y.max()<=1
    return (torch.tensor(x.transpose(2,0,1).copy(),device=b.device,dtype=torch.float32)[:,None],
            torch.tensor(y.transpose(2,0,1).copy(),device=b.device,dtype=torch.long),ends.tolist())

@torch.no_grad()
def score(net,data,dynamic):
    x,y,ends=data
    dice=[]
    shift=[]
    if not dynamic:
        # Identical batch layout to the pilot. All statistics are fixed.
        pred=torch.cat([net(chunk).argmax(1) for chunk in x.split(8)])
    for i,j in zip([0]+ends[:-1],ends):
        if dynamic:
            z=net(x[i:j]).argmax(1)
            weights=[a.avg_shift for a in net.modules() if isinstance(a,ScanNorm) and a.avg_shift is not None]
            if weights: shift.append(torch.stack(weights).mean())
        else:
            z=pred[i:j]
        gt=y[i:j]
        dice.append(200.*(gt*z).sum().double()/(gt+z).sum())
    d=torch.stack(dice)
    assert bool(torch.isfinite(d).all()) and float(d.max())<=100
    result={'Dice':float(d.mean())}
    if shift:
        result['mean_drift_mass']=float(torch.stack(shift).mean())
    return result

def input_checks():
    # These checks cover normalization and are independent of patient labels.
    torch.manual_seed(313)
    a,b0,c,d=[torch.randn(11,dtype=torch.float64) for _ in range(4)]
    b0=b0.abs()+.1
    d=d.abs()+.1
    m,v=pool(a,b0,c,d)
    m1,v1,_=shrink(a,b0,c,d,'fixed')
    torch.testing.assert_close(m,m1)
    torch.testing.assert_close(v,v1)
    m2,v2,w=shrink(a,b0,a,b0,'adaptive')
    torch.testing.assert_close(m2,a)
    torch.testing.assert_close(v2,b0)
    assert torch.all(shrink(a,b0,a+10.*b0.sqrt(),b0,'adaptive')[2]>w)
    with torch.no_grad():
        # For a single case, the unshrunk volume rule must reduce to batch statistics.
        net=b.model().eval()
        inp=torch.randn(5,1,256,256,device=b.device)
        original=net(inp)
        torch.testing.assert_close(build(net,net,'current')(inp),original)
        percase=build(net,net,'adaptive')
        y=percase(inp)
        percase(inp*1.2+0.1)
        torch.testing.assert_close(y,percase(inp))
        ex=torch.randn(4,6,20,20,device=b.device)
        layer=torch.nn.BatchNorm2d(6).to(b.device).eval()
        ref=F.batch_norm(ex,None,None,layer.weight,layer.bias,training=True,eps=layer.eps)
        torch.testing.assert_close(ScanNorm(layer,layer,'volume')(ex),ref,atol=2.e-6,rtol=2.e-5)
    b.log('normalization invariants passed')

def work(s):
    checkpoints=here.parent if s==1 else here/str(s)
    restore=lambda idx:b.restore(str(checkpoints/(str(idx)+'.pt')))
    src=restore(10)
    sets={f'{split}_{name}':b.load(i,split) for split in ['val','test'] for i,name in enumerate(b.names)}
    if (b.root/'ISBI.h5').exists():
        sets['unseen_ISBI_val']=read(b.root/'ISBI.h5','val')
        assert len(sets['unseen_ISBI_val'][2])==4
    out={'seed':s,'sites':{k:len(d[2]) for k,d in sets.items()},'arms':{}}
    for name,i in arms.items():
        current=restore(i)
        records={}
        for mode in rules:
            if name=='before' and mode in ['source','pooled']:
                records[mode]=records['current']
                continue
            net=build(current,src,mode)
            records[mode]={k:score(net,d,mode in ('volume','adaptive','fixed')) for k,d in sets.items()}
            del net
        out['arms'][name]=records
        b.log(s,name,'complete','peakMB',round(torch.cuda.max_memory_allocated()/1e6),b.guard())
    b.write(str(here/('aggregate'+str(s)+'.json')),out)
    b.log('saved',s)
if __name__=='__main__':
    b.init()
    input_checks()
    order=[1,2,3] if len(sys.argv)==1 else [int(x) for x in sys.argv[1:]]
    for s in order:
        if not (here/('aggregate'+str(s)+'.json')).exists():
            work(s)
    b.log('complete')
