"""Two-centre shared-network pilot. Run from a private working directory.
Set DATA_ROOT and BACKBONE_FILE to the existing benchmark data and backbone.
"""
import os, sys, json, time, math, importlib.util
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as fn
from torch.nn.utils import parameters_to_vector as flatten

device='cuda:0'
seed=1
names=['BIDMC','HK']
root=Path(os.environ['DATA_ROOT'])
spec=importlib.util.spec_from_file_location('backbone', os.environ['BACKBONE_FILE'])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tic=time.monotonic()
def log(*a):
    print(f"{time.monotonic()-tic:.1f}", *a,flush=True)
def guard():
    n=sum(p.stat().st_size for p in Path('.').rglob('*') if p.is_file())
    assert n<4_000_000_000, 'storage limit'
    return n
def write(name,obj):
    tmp=Path(name+'.part')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(name)
def init():
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['CUDA_VISIBLE_DEVICES'].lower().removeprefix('gpu-')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.manual_seed(seed)
    log('device',torch.cuda.get_device_name(0),'versions',torch.__version__,np.__version__,h5py.__version__)
def model():
    net=module.resunet32(size='mid').to(device,memory_format=torch.channels_last)
    assert 2_850_000 < sum(p.numel() for p in net.parameters()) < 3_000_000
    return net
def load(site, split):
    with h5py.File(root/(names[site]+'.h5'),'r') as src:
        x=src[split+'_images'][:]
        y=src[split+'_labels'][:]
        end=(src['patient_info_'+split][:]+1).tolist()
    n={'train':[301,168],'val':[94,48],'test':[126,72]}[split][site]
    assert x.shape==y.shape==(256,256,n) and n==end[-1]
    assert np.isfinite(x).all() and np.isfinite(y).all() and 0<=y.min()<=y.max()<=1
    assert len(end)=={'train':7,'val':2,'test':3}[split] and np.min(np.diff([0]+end))>0
    return (torch.tensor(x.transpose(2,0,1).copy(),device=device,dtype=torch.float32)[:,None],
            torch.tensor(y.transpose(2,0,1).copy(),device=device,dtype=torch.long),end)
@torch.no_grad()
def score(net,data):
    x,y,end=data
    net.eval()
    z=torch.cat([net(t).argmax(1) for t in x.split(8)])
    a=(z*y).sum((1,2)).cpu().numpy()
    b=(z+y).sum((1,2)).cpu().numpy()
    ds=[2*float(a[i:j].sum())/float(b[i:j].sum()) for i,j in zip([0]+end[:-1],end)]
    return 100*sum(ds)/len(ds)
def train(net,site,data,update=None,tag='0'):
    x,y,_=data
    rng=torch.Generator().manual_seed(seed+site*1000)
    opt=torch.optim.SGD(net.parameters(),lr=0.008,foreach=True)
    net.train()
    for ep in range(150):
        lr=0.008 if ep<80 else 0.004
        opt.param_groups[0]['lr']=lr
        perm=torch.randperm(len(x),generator=rng).to(device)
        total=0.
        for ix in perm.split(8):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=fn.cross_entropy(net(x[ix]),y[ix])
            loss.backward()
            opt.step()
            if update is not None:
                update(net,lr)
            total=total+loss.detach()*len(ix)
        if ep==0 or (ep+1)%25==0:
            val=total.item()/len(x)
            assert math.isfinite(val)
            log(tag,ep+1,round(val,7),'peak_MB',int(torch.cuda.max_memory_allocated()/1e6),'disk_bytes',guard())
    torch.cuda.synchronize()
    return net
def save(net,n):
    guard()
    torch.save(net.state_dict(),n+'.part')
    os.replace(n+'.part',n)
def restore(n):
    net=model()
    net.load_state_dict(torch.load(n,map_location=device,weights_only=True))
    return net.eval()
if __name__=='__main__':
    init()
    net=model()
    log('D',sum(p.numel() for p in net.parameters()))
    train(net,0,load(0,'train'))
    save(net,'10.pt')
    log('first center complete',guard())
