"""Verify the paired factorial contrasts and export validation-only summaries."""
from pathlib import Path
from statistics import mean
import csv,json,math

here=Path(__file__).resolve().parent
seed_ids=('1','2','3')
columns=['BIDMC','HK','two_site','old_change','new_gain']
cells=['FF','FM','MF','MM']
contrast={
    'basis_F':[-1,0,1,0], 'basis_M':[0,-1,0,1],
    'spectrum_F':[-1,1,0,0], 'spectrum_M':[0,0,-1,1],
    'basis':[-.5,-.5,.5,.5], 'spectrum':[-.5,.5,-.5,.5],
    'interaction':[1,-1,-1,1], 'total':[-1,0,0,1]
}
def check(a,b,tol=1.e-8):
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<tol,(a,b)
def verify():
    dat=json.loads((here/'comparison.json').read_text())
    old=here.parent/'phase3'
    if not old.is_dir():old=here.parent/'103'
    ref=json.loads((old/'outcomes.json').read_text())
    assert ref['counts']['val_BIDMC']==ref['counts']['val_HK']==2
    r=dat['validation']
    assert set(r)==set(seed_ids)
    export=[]
    for s in seed_ids:
        src=ref['seeds'][s]['arms']
        assert set(r[s])==set(cells)
        for c in cells:
            v=r[s][c]
            assert set(v)==set(columns)
            check(v['two_site'],(v['BIDMC']+v['HK'])/2)
            for site,m in [('BIDMC','old_change'),('HK','new_gain')]:
                assert 0<=v[site]<=100
                check(v[site]-v[m],src['before']['integrated']['val_'+site])
                if c in ('FF','MM'):
                    oldname='fixed' if c=='FF' else 'marginal'
                    check(v[site],src[oldname]['integrated']['val_'+site],1.e-5)
            export.append({'seed':s,'cell':c,**v})
    deltas={}
    for name,weights in contrast.items():
        deltas[name]={}
        for k in columns[:3]:
            d=[sum(w*r[s][c][k] for w,c in zip(weights,cells)) for s in seed_ids]
            a=dat['deltas'][name][k]
            assert len(a)==len(d)
            for x,y in zip(d,a):check(x,y)
            deltas[name][k]=dict(mean=mean(d),by_seed=d,positive=sum(x>0 for x in d))
    for metric in columns[:3]:
        for j in range(3):
            get=lambda k:deltas[k][metric]['by_seed'][j]
            check(get('basis')+get('spectrum'),get('total'))
            check(get('basis_M')-get('basis_F'),get('interaction'))
            check(get('spectrum_M')-get('spectrum_F'),get('interaction'))
    def ok(d):
        return d['BIDMC']['mean']>0 and d['HK']['mean']>=-1 and d['two_site']['mean']>0 and d['two_site']['positive']>=2
    level={k:ok(deltas[k]) for k in ['basis_F','basis_M','spectrum_F','spectrum_M']}
    passes={t:level[t+'_F'] and level[t+'_M'] for t in ('basis','spectrum')}
    assert passes==dat['passes']
    cellmeans={c:{k:mean(r[x][c][k] for x in seed_ids) for k in columns} for c in cells}
    return export,dict(means=cellmeans,differences=deltas,simple_pass=level,passes=passes)
if __name__=='__main__':
    rows,stats=verify()
    with (here/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['seed','cell']+columns)
        w.writeheader()
        w.writerows(rows)
    (here/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print('12 validation results and 72 paired contrasts verified',stats['passes'])
