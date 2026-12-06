import json
from pathlib import Path
from collections import Counter
from data import ShapeNetPart, NAMES

def main():
    root=Path('data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
    datasets={s:ShapeNetPart(root,s) for s in ['train','val','test']}
    sets={s:{str(p) for p,c in ds.items} for s,ds in datasets.items()}
    for s,ds in datasets.items():
        assert len(sets[s])==len(ds),f'Duplicate shapes in {s}'
        assert all(p.exists() for p,c in ds.items),f'Missing data files in {s}'
        assert len({c for p,c in ds.items})==16,f'Incomplete category coverage in {s}'
    assert not sets['train']&sets['val']
    assert not sets['train']&sets['test']
    assert not sets['val']&sets['test']
    result={s:{'instances':len(ds),'categories':dict(Counter(NAMES[c] for p,c in ds.items))} for s,ds in datasets.items()}
    raw={s:{'/'.join(p.replace('\\','/').split('/')[-2:]) for p in json.loads((root/'train_test_split'/f'shuffled_{s}_file_list.json').read_text())} for s in datasets}
    result['source_overlap']={a+'_'+b:len(raw[a]&raw[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
    result['policy']='Keep test unchanged; remove test from val; remove val and test from train.'
    # Validate every raw shape's dimensions, finite values and category/part consistency.
    for s,ds in datasets.items():
        for i in range(len(ds)): ds[i]
        ds.cache.clear()
    Path('data/audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
