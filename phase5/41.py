"""Recompute prespecified validation contrasts from aggregate public files only."""
import csv, json, math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
prev=here.parent/'phase3'
if not prev.is_dir():prev=here.parent/'103'
seeds=('1','2','3')
draws=('A','B','AB')
methods=('fixed','marginal')
cols=('BIDMC','HK','two_site','old_change','new_gain')

def verify(raw,ref):
    assert set(raw)==set(seeds)
    assert ref['counts']['val_BIDMC']==ref['counts']['val_HK']==2
    rows=[]
    for seed in seeds:
        obj=raw[seed]
        hist=ref['seeds'][seed]
        start=hist['arms']['before']['integrated']
        assert set(obj['validation'])==set(draws)
        ov=obj['statistics']['overlap']
        assert all(0<=x<=1.00001 for x in ov.values())
        for k in methods:
            assert ov[k+'_reference']>.999
            geom=obj['statistics']['geometry'][k]
            assert abs(geom['A']['trace']/hist['geometry'][k]['trace']-1)<1.e-4
            assert abs(2*geom['AB']['trace']/(geom['A']['trace']+geom['B']['trace'])-1)<1.e-5
            for d in draws:
                spec=geom[d]
                assert spec['ortho_error']<.002 and 0<spec['kept']<=spec['trace']
                assert abs(spec['kept']/spec['trace']-spec['fraction'])<1.e-6
                vals=obj['validation'][d][k]
                assert set(vals)==set(cols) and all(math.isfinite(x) for x in vals.values())
                for site,delta in [('BIDMC','old_change'),('HK','new_gain')]:
                    assert 0<=vals[site]<=100
                    assert abs(vals[site]-start['val_'+site]-vals[delta])<1.e-7
                    if d=='A':
                        assert abs(vals[site]-hist['arms'][k]['integrated']['val_'+site])<1.e-5
                assert abs(vals['two_site']-(vals['BIDMC']+vals['HK'])/2)<1.e-7
                rows.append(dict(seed=seed,draw=d,method=k,**vals,**spec))
    assert len(rows)==18
    return rows

def summary(raw):
    def get(seed,d,k,c):
        return raw[seed]['validation'][d][k][c]
    def describe(v):
        return {'by_seed':v,'mean':mean(v),'mean_abs':mean(map(abs,v)),'n_positive':sum(x>0 for x in v)}
    def contrasts(fn):
        return {c:describe([fn(s,c) for s in seeds]) for c in cols}
    def passed(delta):
        return (delta['BIDMC']['mean']>0 and delta['two_site']['mean']>0 and
                delta['two_site']['n_positive']>=2 and delta['HK']['mean']>=-1.)
    cells={d:{k:{c:mean(get(s,d,k,c) for s in seeds) for c in cols}
                 for k in methods} for d in draws}
    between={d:contrasts(lambda s,c:get(s,d,'marginal',c)-get(s,d,'fixed',c)) for d in draws}
    repeat={k:contrasts(lambda s,c:get(s,'B',k,c)-get(s,'A',k,c)) for k in methods}
    pooled={k:contrasts(lambda s,c:get(s,'AB',k,c)-(get(s,'A',k,c)+get(s,'B',k,c))/2) for k in methods}
    overlaps={key:describe([raw[s]['statistics']['overlap'][key] for s in seeds])
              for key in raw['1']['statistics']['overlap']}
    traces={k:{d:{c:mean(raw[s]['statistics']['geometry'][k][d][c] for s in seeds)
                  for c in ('trace','kept','fraction')} for d in draws} for k in methods}
    protocol={'by_draw':{d:passed(between[d]) for d in draws},
              'consistent_marginal_protection':all(passed(between[d]) for d in draws),
              'marginal_pooling':passed(pooled['marginal'])}
    return dict(cell_means=cells,marginal_minus_fixed=between,B_minus_A=repeat,
                pooled_minus_individual_mean=pooled,overlaps=overlaps,geometry=traces,
                mean_abs_pair_gap_A_B=mean(between[d]['two_site']['mean_abs'] for d in ('A','B')),
                mean_abs_draw_shift=mean(repeat[k]['two_site']['mean_abs'] for k in methods),
                criteria=protocol)

if __name__=='__main__':
    raw=json.loads((here/'validation.json').read_text())
    rows=verify(raw,json.loads((prev/'outcomes.json').read_text()))
    stats=summary(raw)
    with (here/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (here/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print('Verified',len(rows),'cells and source validation anchors')
    print(stats['criteria'])
    print('Absolute differences for method and draw',stats['mean_abs_pair_gap_A_B'],stats['mean_abs_draw_shift'])
    print('Marginal pooling by seed',stats['pooled_minus_individual_mean']['marginal']['two_site'])
