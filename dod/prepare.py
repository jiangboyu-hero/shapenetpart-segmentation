"""Cache the exact course normalization, split IDs, and unaugmented source rows."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from data import ShapeNetPart


def pack(split, points, seed, out, limit=0, root=None):
    ds = ShapeNetPart(root, split, points, True, seed, limit=limit, cache=False)
    if not limit:
        assert len(ds) == {'val':1867,'test':2874}[split]
    name = f'{split}_{points}_{seed}'
    target = out / (name + '.npz')
    x = np.empty((len(ds), 6, points), dtype='<f4')
    y = np.empty((len(ds), points), dtype='u1')
    ids, categories = [], []
    for i,(path,c) in enumerate(ds.items):
        x[i], label, y[i] = ds[i]
        assert label == c
        ids.append(path.parent.name+'/'+path.stem)
        categories.append(c)
    assert len(ids) == len(set(ids))
    with target.open('xb') as stream:
        np.savez_compressed(stream, x=x, y=y, categories=np.array(categories, dtype='<i8'),
                            ids=np.array(ids), split=split, points=points, seed=seed)
    print(name, len(ids), target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)


def prepare(out,root,limit=0):
    out.mkdir(exist_ok=True,parents=True)
    ds=ShapeNetPart(root,'train',1024,True,42,limit=limit,cache=True)
    assert limit or len(ds)==12105
    ids=[]; features=[]; labels=[]; classes=[]; sizes=[]
    for i,(p,c) in enumerate(ds.items):
        ds[i]
        x,y=ds.cache.pop(i)
        ids.append(p.parent.name+'/'+p.stem)
        classes.append(c); sizes.append(len(y))
        features.append(x.copy()); labels.append(y.astype('u1'))
    for split in ('val','test'):
        heldout=ShapeNetPart(root,split,1024,True,42,cache=False)
        assert set(ids).isdisjoint({p.parent.name+'/'+p.stem for p,c in heldout.items})
    assert len(set(ids))==len(ids)
    print('train',len(ids),sum(sizes),min(sizes),max(sizes),flush=True)
    f=out/'train.npz'
    with f.open('xb') as file:
        np.savez_compressed(file,x=np.concatenate(features),y=np.concatenate(labels),sizes=sizes,ids=ids,categories=classes)
    print(f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    prepare(args.out,args.root)
    pack('val',1024,42,args.out,root=args.root)
