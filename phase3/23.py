"""Summarize paired endpoint results. Pure Python, no patient data required."""
import json, csv, math
from pathlib import Path
from statistics import mean, stdev

folder=Path(__file__).resolve().parent
arms=['before','Sequential','Structured','fixed','conditional','marginal_diag','marginal']
modes=['integrated','adaptive']
splits=['test','val']

def summarize(obj):
    assert obj['check_error']<2.e-8
    assert obj['counts']=={'test_BIDMC':3,'test_HK':3,'val_BIDMC':2,'val_HK':2,'unseen_ISBI_val':4}
    assert set(obj['seeds'])=={'1','2','3'}
    table=[]
    for seed in ('1','2','3'):
        experiment=obj['seeds'][seed]
        geom=experiment['geometry']
        assert geom['probes']==78 and geom['rank']==32
        for key in ('fixed','conditional','marginal'):
            g=geom[key]
            assert 0<g['fraction']<=1 and g['ortho_error']<2.e-3
        assert abs(geom['marginal']['diagonal_trace']/geom['marginal']['kept']-1)<1.e-4
        assert set(experiment['updates'])==set(arms[-4:])
        for update in experiment['updates'].values():
            assert math.isfinite(update['move']) and update['move']>0
            assert all(math.isfinite(v) and v>=0 for v in update['quadratics'].values())
        records=experiment['arms']
        assert set(records)==set(arms)
        for mode in modes:
            ref=records['before'][mode]
            for arm in arms:
                z=records[arm][mode]
                assert set(z)==set(obj['counts']) and all(0<=v<=100 for v in z.values())
                for split in splits:
                    ka,kb=split+'_BIDMC',split+'_HK'
                    a,c=z[ka],z[kb]
                    table.append(dict(seed=seed,split=split,rule=mode,precision=arm,
                                     BIDMC=a,HK=c,two_site=(a+c)/2,old_change=a-ref[ka],
                                     new_gain=c-ref[kb],unseen_ISBI_val=z['unseen_ISBI_val']))
    assert len(table)==84
    summary={}
    for mode in modes:
        for split in splits:
            data={arm:[r for r in table if r['rule']==mode and r['split']==split and r['precision']==arm]
                  for arm in arms}
            group={}
            for arm in arms:
                vals=data[arm]
                assert [x['seed'] for x in vals]==['1','2','3']
                stats={}
                for k in list(table[0])[4:]:
                    v=[r[k] for r in vals]
                    d=[a[k]-c[k] for a,c in zip(data['marginal'],vals)]
                    stats[k]={'mean':mean(v),'sd':stdev(v),'marginal_minus_this':mean(d),'paired_deltas':d}
                if arm in ('fixed','conditional','marginal_diag'):
                    stats['passes']=(stats['BIDMC']['marginal_minus_this']>0 and
                                     stats['HK']['marginal_minus_this']>=-1 and
                                     stats['two_site']['marginal_minus_this']>0 and
                                     sum(v>0 for v in stats['two_site']['paired_deltas'])>=2)
                group[arm]=stats
            summary[mode+'_'+split]=group
    g=summary['integrated_test']
    summary['primary_pass']=g['fixed']['passes'] and g['conditional']['passes']
    summary['correlation_pass']=g['marginal_diag']['passes']
    return table,summary

if __name__=='__main__':
    rows,summary=summarize(json.loads((folder/'outcomes.json').read_text()))
    with (folder/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for arm,v in summary['integrated_test'].items():
        print(arm,{k:round(r['mean'],3) for k,r in v.items() if isinstance(r,dict)})
        if 'passes' in v:
            print('paired mean changes',v['two_site']['paired_deltas'],'passes',v['passes'])
    print('primary',summary['primary_pass'],'correlation',summary['correlation_pass'])
