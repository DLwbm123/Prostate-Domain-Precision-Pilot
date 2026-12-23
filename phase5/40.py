"""Paired repeat projections and two-draw Fisher pooling. No test scoring."""
from importlib import import_module
from pathlib import Path
import gc, math, os, sys, json
from statistics import mean
import torch

here=Path(__file__).resolve().parent
prev=here.parent/'phase3'
if not prev.is_dir():
    prev=here.parent/'200'
sys.path.insert(0,str(prev))
t=import_module('21')
e=import_module('22')
m,b,p=t.m,t.b,t.p
types=('fixed','marginal')
draws=('A','B','AB')
seeds=(1,2,3)
arms=[(d,k) for d in draws[1:] for k in types]

def guard():
    used=sum(f.stat().st_size for f in here.rglob('*') if f.is_file())
    assert used<6_000_000_000
    return used

def overlap(x,y):
    return float((x[0]@y[0].T).square().sum()/m.rank)

def project(s,net):
    x,_,ends=b.load(0,'train')
    blocks=list(zip([0]+ends[:-1],ends))
    n=sum(len(m.chunks(j-i)) for i,j in blocks)
    assert n==78 and max(j-i for i,j in blocks)<=47
    model=m.build(net,net)
    width=sum(z.numel() for z in net.parameters())
    raw={k:torch.zeros(2*n,width,device=b.device) for k in types}
    for index,seed in enumerate((7919+s,97920+s)):
        rng=torch.Generator(device=b.device).manual_seed(seed)
        extra=torch.Generator(device=b.device).manual_seed(40699+s+90001*index)
        rows={k:arr[index*n:(index+1)*n] for k,arr in raw.items()}
        rows['conditional']=torch.zeros(n,width,device=b.device)
        count=0
        for h,(i,j) in enumerate(blocks):
            m.add_scan(rows,model,net,x[i:j],count,x.numel(),rng,extra)
            count+=len(m.chunks(j-i))
            torch.cuda.synchronize()
            b.log('projected',s,index,h+1,round(torch.cuda.max_memory_allocated()/1e6))
        assert count==n
        del rows
    del model,x
    saved=torch.load(prev/str(s)/'30.pt',weights_only=True,map_location=b.device)
    factors={d:{} for d in draws}
    stats={'overlap':{},'geometry':{}}
    for k in types:
        mat=raw.pop(k)
        summary={}
        for d,V in zip(draws,(mat[:n],mat[n:],mat/math.sqrt(2))):
            factors[d][k],summary[d]=m.factor(V)
        del V,mat
        ov=overlap(factors['A'][k],saved['factors'][k])
        assert ov>.999 and abs(summary['A']['trace']/saved['info'][k]['trace']-1)<1.e-4
        assert abs(2*summary['AB']['trace']/(summary['A']['trace']+summary['B']['trace'])-1)<1.e-5
        stats['geometry'][k]=summary
        stats['overlap'][k+'_reference']=ov
        stats['overlap'][k+'_repeat']=overlap(factors['A'][k],factors['B'][k])
    for d in draws:
        stats['overlap']['between_'+d]=overlap(factors[d]['fixed'],factors[d]['marginal'])
    del factors['A']
    return dict(info=stats,factors=factors)

def train(s):
    b.seed=p.seed=s
    b.init()
    root=here/str(s)
    root.mkdir(exist_ok=True)
    src=t.source(s)/'10.pt'
    net=b.restore(str(src))
    center=p.vector(net.parameters())
    path=str(root/'60.pt')
    if not Path(path).exists():
        obj=project(s,net)
        assert guard()<4_400_000_000
        torch.save(obj,path+'.part')
        os.replace(path+'.part',path)
    else:
        obj=torch.load(path,weights_only=True,map_location=b.device)
    b.write(str(root/'geometry.json'),obj['info'])
    del net
    gc.collect()
    torch.cuda.empty_cache()
    data=b.load(1,'train')
    for j,(draw,key) in enumerate(arms):
        f=str(root/f'{70+j}.pt')
        if Path(f).exists():continue
        net=b.restore(str(src))
        assert torch.equal(p.vector(net.parameters()),center)
        Q,v=obj['factors'][draw][key]
        step=p.regularizer(center,Q,v,None,2)
        b.train(net,1,data,step,tag=str(s*10+j))
        b.save(net,f)
        b.log('complete',s,j,guard())
        del step,net

@torch.no_grad()
def evaluate():
    val={name:b.load(i,'val') for i,name in enumerate(b.names)}
    assert all(len(data[2])==2 for data in val.values())
    out={}
    for s in seeds:
        root=here/str(s)
        original=json.loads((prev/'outcomes.json').read_text())['seeds'][str(s)]['arms']
        src=b.restore(str(t.source(s)/'10.pt'))
        stats=json.loads((root/'geometry.json').read_text())
        cells={d:{} for d in draws}
        for d in draws:
            for k in types:
                if d=='A':
                    path=prev/str(s)/('40.pt' if k=='fixed' else '43.pt')
                else:
                    path=root/f'{70+arms.index((d,k))}.pt'
                model=m.build(b.restore(str(path)),src)
                r={n:e.score(model,z) for n,z in val.items()}
                if d=='A':
                    for n in b.names:
                        assert abs(r[n]-original[k]['integrated']['val_'+n])<1.e-5
                r['two_site']=mean(r.values())
                r['old_change']=r['BIDMC']-original['before']['integrated']['val_BIDMC']
                r['new_gain']=r['HK']-original['before']['integrated']['val_HK']
                cells[d][k]=r
                del model
        out[str(s)]={'statistics':stats,'validation':cells}
        b.log('checked',s,guard())
    return out

if __name__=='__main__':
    os.chdir(here)
    b.guard=p.guard=guard
    b.init()
    torch.cuda.set_per_process_memory_fraction(.66,device=0)
    for s in seeds:train(s)
    gc.collect()
    torch.cuda.empty_cache()
    b.write('validation.json',evaluate())
    b.log('finished',guard())
