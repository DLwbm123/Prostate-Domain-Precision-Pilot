"""Aggregate scores after training. No checkpoint or parameter selection."""
from importlib import import_module
import json, os
import torch
t=import_module('21')
m,b=t.m,t.b

@torch.no_grad()
def score(model,data):
    x,y,ends=data
    dice=[]
    for i,j in zip([0]+ends[:-1],ends):
        h=m.predict(model,x[i:j])
        assert torch.isfinite(h).all().item()
        z=(h>0).long()
        gt=y[i:j]
        dice.append(200.*(z*gt).sum().double()/(gt+z).sum())
    out=float(torch.stack(dice).mean())
    assert 0<=out<=100
    return out

def read(name):
    return json.loads(name.read_text())

def main(error):
    os.chdir(m.here)
    assert (m.here/'trained.json').is_file()
    data={split+'_'+site:b.load(i,split) for split in ('val','test') for i,site in enumerate(b.names)}
    data['unseen_ISBI_val']=m.prev.read(b.root/'ISBI.h5','val')
    counts={k:len(v[2]) for k,v in data.items()}
    assert counts['unseen_ISBI_val']==4
    result={'counts':counts,'check_error':error,'seeds':{}}
    for s in t.cases:
        root=m.here/str(s)
        src=t.source(s)
        start=b.restore(str(src/'10.pt'))
        files={'before':src/'10.pt','Sequential':src/'20.pt','Structured':src/'22.pt'}
        files.update({key:root/(str(40+i)+'.pt') for i,key in enumerate(t.names)})
        old_result=read(m.phase2/f'aggregate{s}.json')
        out={'geometry':read(root/'geometry.json'),'updates':read(root/'changes.json'),'arms':{}}
        for i,(key,path) in enumerate(files.items()):
            net=b.restore(str(path))
            adaptive=m.prev.build(net,start,'adaptive')
            a={k:m.prev.score(adaptive,v,True)['Dice'] for k,v in data.items()}
            if key in ('before','Sequential','Structured'):
                for k,num in a.items():
                    assert abs(num-old_result['arms'][key]['adaptive'][k]['Dice'])<1.e-5,(s,key,k)
            del adaptive
            model=m.build(net,start)
            mix={k:score(model,v) for k,v in data.items()}
            out['arms'][key]={'adaptive':a,'integrated':mix}
            b.log('evaluated',s,i,t.guard())
            del model,net
        result['seeds'][str(s)]=out
        b.write(str(50+s)+'.json',out)
        del start
    b.write('outcomes.json',result)
    b.log('all controls passed',t.guard())

if __name__=='__main__':
    b.init()
    torch.cuda.set_per_process_memory_fraction(0.66,device=0)
    main(read(m.here/'trained.json')['vjp_error'])
