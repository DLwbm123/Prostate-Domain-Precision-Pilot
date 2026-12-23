"""Post-hoc validation-only intervention on frozen networks. No fitting or selection."""
from base import *

@torch.no_grad()
def main():
    init()
    data=[load(i,'val') for i in (0,1)]
    A=restore('10.pt')
    names=['Sequential','Diagonal','Structured']
    def combine(learned,stats):
        net=model()
        net.load_state_dict(learned.state_dict())
        src=dict(stats.named_buffers())
        counts=0
        for n,p in net.named_buffers():
            assert n.endswith(('running_mean','running_var','num_batches_tracked'))
            p.copy_(src[n])
            counts+=int(n.endswith('running_mean'))
        assert counts==13
        return [score(net,v) for v in data]
    rows={}
    for j,key in enumerate(names):
        B=restore(str(20+j)+'.pt')
        row={'old_weights_old_buffers':combine(A,A),
             'old_weights_new_buffers':combine(A,B),
             'new_weights_old_buffers':combine(B,A),
             'new_weights_new_buffers':combine(B,B)}
        rows[key]=row
        log(key,row)
    write('buffers.json',rows)
    log('finished',guard())
if __name__=='__main__':
    main()
