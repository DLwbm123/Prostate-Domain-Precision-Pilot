"""Validation-only, frozen final structured weights. Run in the control subdirectory."""
from pathlib import Path
from importlib import import_module
import json, sys, os
from statistics import mean
import torch

here=Path(__file__).resolve().parent
phase=here.parent
sys.path.insert(0,str(phase))
p=import_module('12')
b=p.b
original=p.shrink

def controlled(rule):
    if rule in ('fixed','adaptive'):
        return original
    assert rule in ('half','layer')
    def local(mu0,var0,m,v,mode):
        assert mode=='adaptive'
        sd=var0.clamp_min(1.e-8).sqrt()
        d,r=(m-mu0)/sd,v/sd.square()
        u1,v1,s1=p.update_component(d,r,2.)
        u2,v2,s2=p.update_component(d,r,32.)
        w=torch.sigmoid(s1-s2)
        w=(w.mean() if rule=='layer' else w.new_tensor(.5))
        return (mu0+sd*torch.lerp(u2,u1,w),sd.square()*torch.lerp(v2,v1,w),w)
    return local

def guard():
    assert sum(x.stat().st_size for x in here.rglob('*') if x.is_file())<50_000_000

@torch.no_grad()
def main():
    os.chdir(here)
    guard()
    b.init()
    data={site:b.load(i,'val') for i,site in enumerate(b.names)}
    assert all(len(z[2])==2 for z in data.values())
    out={}
    try:
        for seed in (1,2,3):
            root=phase.parent if seed==1 else phase/str(seed)
            source=b.restore(str(root/'10.pt'))
            final=b.restore(str(root/'22.pt'))
            original_metrics=json.loads((phase/f'aggregate{seed}.json').read_text())['arms']['Structured']
            result={}
            for rule in ('fixed','half','layer','adaptive'):
                p.shrink=controlled(rule)
                net=p.build(final,source,'fixed' if rule=='fixed' else 'adaptive')
                vals={site:p.score(net,case,True)['Dice'] for site,case in data.items()}
                if rule in ('fixed','adaptive'):
                    for site,dice in vals.items():
                        diff=abs(dice-original_metrics[rule]['val_'+site]['Dice'])
                        assert diff<1.e-5,(seed,site,rule,diff)
                vals['mean']=mean(vals.values())
                result[rule]=vals
                del net
            out[str(seed)]=result
            guard()
            b.log(seed,'matched',round(torch.cuda.max_memory_allocated()/1e6))
            del source,final
    finally:
        p.shrink=original
    b.write('control.json',out)
    b.log('complete')

if __name__=='__main__':
    main()
