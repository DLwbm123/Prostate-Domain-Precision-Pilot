"""Verify site-level controls and summarize paired seed differences. Standard library only."""
from pathlib import Path
from statistics import mean,stdev
import csv,json,math
base=Path(__file__).resolve().parent
methods=['Sequential','Diagonal','Structured']
modes=['current','source','pooled','volume','fixed','adaptive']
name={'current':'Current BN','source':'Source BN','pooled':'Pooled BN','volume':'Volume','fixed':'Fixed shrinkage','adaptive':'Adaptive shrinkage'}
zh={'current':'当前 BN','source':'首站 BN','pooled':'静态池化','volume':'仅当前患者','fixed':'等权收缩','adaptive':'自适应收缩'}
wzh={'Sequential':'顺序微调','Diagonal':'对角精度','Structured':'结构化精度','before':'第一阶段'}
metrics=['BIDMC','HK','mean','BIDMC_source','BIDMC_change','HK_before','HK_gain','ISBI_val','shift_BIDMC','shift_HK']
runs=[json.loads((base/f'aggregate{s}.json').read_text()) for s in (1,2,3)]
sites={'val_BIDMC':2,'val_HK':2,'test_BIDMC':3,'test_HK':3,'unseen_ISBI_val':4}

def prepare():
    rows=[]
    for s,run in enumerate(runs,1):
        assert s==run['seed'] and run['sites']==sites
        arms=run['arms']
        for arm in methods+['before']:
            for mode in modes:
                rec=arms[arm][mode]
                assert set(rec)==set(sites)
                assert all(0<=rec[key]['Dice']<=100 for key in sites)
                assert all(0<=rec[key].get('mean_drift_mass',0)<=1 for key in sites)
        for arm in methods:
            for mode in modes:
                current=arms[arm][mode]
                before=arms['before'][mode]
                for split in ['test','val']:
                    l,r=split+'_BIDMC',split+'_HK'
                    a,b=current[l]['Dice'],current[r]['Dice']
                    a0,b0=before[l]['Dice'],before[r]['Dice']
                    marked=[a,b,(a+b)/2,a0,a-a0,b0,b-b0,current['unseen_ISBI_val']['Dice'],
                            current[l].get('mean_drift_mass'),current[r].get('mean_drift_mass')]
                    rows.append({'seed':s,'split':split,'arm':arm,'normalization':mode,**dict(zip(metrics,marked))})
    # Reference checks do not use any outcome to select a method.
    original=base.parent/'results.json'
    if original.exists():
        source=json.loads(original.read_text())
        for split in ['test','val']:
            for arm in methods+['before']:
                for site in ['BIDMC','HK']:
                    expected=source[split][arm if arm!='before' else 'BIDMC_source'][site]
                    got=runs[0]['arms'][arm]['current'][split+'_'+site]['Dice']
                    assert abs(got-expected)<1.e-5,(arm,site,expected,got)
    return rows

rows=prepare()

def group(arm,mode,split='test'):
    r=[x for x in rows if x['arm']==arm and x['normalization']==mode and x['split']==split]
    assert [x['seed'] for x in r]==[1,2,3]
    return r

def avg(arm,mode,split='test'):
    r=group(arm,mode,split)
    return {key:mean(z[key] for z in r) for key in metrics if r[0][key] is not None}

def paired(other='current',arm='Structured',same_mode=False,split='test'):
    cur=group('Structured','adaptive',split)
    ref=group(arm,'adaptive' if same_mode else other,split)
    return [{key:a[key]-b[key] for key in metrics[:8]} for a,b in zip(cur,ref)]

def expose():
    with (base/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    compact={}
    for split in ['test','val']:
        compact[split]={}
        for arm in methods:
            compact[split][arm]={}
            for mode in modes:
                sm=avg(arm,mode,split)
                sd={k:stdev(z[k] for z in group(arm,mode,split)) for k in sm}
                compact[split][arm][mode]={'mean':sm,'seed_sd':sd}
    comp={}
    for mode,arm in [(mode,'Structured') for mode in modes if mode!='adaptive']+[('adaptive','Sequential'),('adaptive','Diagonal')]:
        diff=paired(mode,arm)
        k=arm+'_'+mode
        comp[k]={metric:{'mean':mean(x[metric] for x in diff),'by_seed':[x[metric] for x in diff]}
                   for metric in ('BIDMC','HK','mean','ISBI_val')}
    a=comp['Structured_current']
    b=comp['Structured_pooled']
    tests={'BIDMC_better_than_pooled_and_current':min(a['BIDMC']['mean'],b['BIDMC']['mean'])>0,
           'HK_within_one_of_current':a['HK']['mean']>=-1,
           'adaptive_mean_above_fixed_and_volume':min(comp['Structured_'+k]['mean']['mean'] for k in ['volume','fixed'])>0}
    compact.update({'structured_adaptive_minus':comp,'criteria':tests})
    (base/'summary.json').write_text(json.dumps(compact,indent=2,allow_nan=False)+'\n')
    for arm in methods:
        for mode in modes:
            print(arm,mode,*(round(v,3) for v in avg(arm,mode).values()))
    print('criteria',tests)
    for k,v in comp.items():print(k, {j:[round(a,3) for a in r['by_seed']] for j,r in v.items()})

if __name__=='__main__':
    expose()
