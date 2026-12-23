"""Factorial check of a retained predictive precision. Validation only."""
from importlib import import_module
from pathlib import Path
import json, sys, os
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
keys={'F':'fixed','M':'marginal'}
seeds=(1,2,3)
cells=('FF','FM','MF','MM')

def guard():
    size=sum(f.stat().st_size for f in here.rglob('*') if f.is_file())
    assert size<1_000_000_000
    return size

def paths(seed):
    saved=prev/str(seed)
    work=here/str(seed)
    return dict(FF=saved/'40.pt',MM=saved/'43.pt',FM=work/'50.pt',MF=work/'51.pt')

def train(seed):
    b.seed=p.seed=seed
    b.init()
    root=here/str(seed)
    root.mkdir(exist_ok=True)
    src=t.source(seed)/'10.pt'
    center=p.vector(b.restore(str(src)).parameters())
    weights=torch.load(prev/str(seed)/'30.pt',map_location=b.device,weights_only=True)
    factors=weights['factors']
    for origin in keys.values():
        Q,lam=factors[origin]
        assert Q.shape==(32,center.numel()) and lam.shape==(32,)
        assert torch.isfinite(lam).all() and (lam[:-1]>=lam[1:]).all() and lam[-1]>0
        assert float((Q@Q.T-torch.eye(32,device=b.device)).abs().max())<2e-3
        assert abs(float(lam.sum())/weights['info'][origin]['kept']-1)<1e-4
    data=b.load(1,'train')
    for j,code in enumerate(('FM','MF')):
        out=paths(seed)[code]
        if out.is_file():
            continue
        Q=factors[keys[code[0]]][0]
        lam=factors[keys[code[1]]][1]
        model=b.restore(str(src))
        assert torch.equal(center,p.vector(model.parameters()))
        step=p.regularizer(center,Q,lam,None,2)
        b.train(model,1,data,step,tag=str(seed*10+j))
        b.save(model,str(out))
        b.log('complete',seed,j,guard())
        del model,step

@torch.no_grad()
def evaluate():
    data={name:b.load(i,'val') for i,name in enumerate(b.names)}
    assert all(len(entry[2])==2 for entry in data.values())
    out={}
    for seed in seeds:
        # Only query validation fields from the archived site summaries.
        ref=json.loads((prev/'outcomes.json').read_text())['seeds'][str(seed)]['arms']
        initial=b.restore(str(t.source(seed)/'10.pt'))
        old={name:ref['before']['integrated']['val_'+name] for name in b.names}
        rows={}
        for code,path in paths(seed).items():
            net=m.build(b.restore(str(path)),initial)
            vals={key:e.score(net,d) for key,d in data.items()}
            if code in ('FF','MM'):
                for key,d in vals.items():
                    assert abs(d-ref[keys[code[0]]]['integrated']['val_'+key])<1.e-5
            vals['two_site']=mean(vals.values())
            vals['old_change']=vals['BIDMC']-old['BIDMC']
            vals['new_gain']=vals['HK']-old['HK']
            rows[code]=vals
            del net
        out[str(seed)]=rows
        b.log('references verified',seed,guard())
    return out

def analyze(raw):
    diff={}
    for name,(a,c) in {'basis_F':('MF','FF'),'basis_M':('MM','FM'),
                       'spectrum_F':('FM','FF'),'spectrum_M':('MM','MF'),
                       'total':('MM','FF')}.items():
        diff[name]={k:[raw[str(i)][a][k]-raw[str(i)][c][k] for i in seeds] for k in ('BIDMC','HK','two_site')}
    for name in ('basis','spectrum'):
        diff[name]={k:[(x+y)/2 for x,y in zip(diff[name+'_F'][k],diff[name+'_M'][k])] for k in diff['total']}
    diff['interaction']={k:[x-y for x,y in zip(diff['basis_M'][k],diff['basis_F'][k])] for k in diff['total']}
    for k in diff['total']:
        assert all(abs(x+y-z)<1e-8 for x,y,z in zip(diff['basis'][k],diff['spectrum'][k],diff['total'][k]))
    def support(d):
        return mean(d['BIDMC'])>0 and mean(d['two_site'])>0 and mean(d['HK'])>=-1 and sum(v>0 for v in d['two_site'])>=2
    passes={k:all(support(diff[k+'_'+i]) for i in ('F','M')) for k in ('basis','spectrum')}
    return dict(validation=raw,deltas=diff,passes=passes)

if __name__=='__main__':
    os.chdir(here)
    b.guard=p.guard=guard
    b.init()
    torch.cuda.set_per_process_memory_fraction(.35,device=0)
    for seed in seeds:
        train(seed)
    torch.cuda.empty_cache()
    b.write('comparison.json',analyze(evaluate()))
    b.log('finished',guard())
