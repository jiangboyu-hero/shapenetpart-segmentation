"""ShapeNetPart official splits; XYZ normalization and aligned point sampling."""
import json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset

PARTS = {'Airplane': list(range(4)), 'Bag': [4,5], 'Cap': [6,7], 'Car': [8,9,10,11], 'Chair': [12,13,14,15], 'Earphone': [16,17,18], 'Guitar': [19,20,21], 'Knife': [22,23], 'Lamp': [24,25,26,27], 'Laptop': [28,29], 'Motorbike': [30,31,32,33,34,35], 'Mug': [36,37], 'Pistol': [38,39,40], 'Rocket': [41,42,43], 'Skateboard': [44,45,46], 'Table': [47,48,49]}
NAMES = list(PARTS)

def normalize(xyz):
    xyz = xyz - xyz.mean(0, keepdims=True)
    return xyz / max(float(np.linalg.norm(xyz, axis=1).max()), 1e-8)

class ShapeNetPart(Dataset):
    def __init__(self, root, split='train', points=1024, normals=False, seed=42, limit=0, cache=True):
        if points < 1:
            raise ValueError('Point count must be positive')
        self.root, self.split, self.points, self.normals, self.seed = Path(root), split, points, normals, seed
        mapping = dict(line.split() for line in (self.root/'synsetoffset2category.txt').read_text().splitlines() if line.strip())
        reverse = {v:k for k,v in mapping.items()}
        self.items = []
        # The supplied archive has cross-split duplicate shape IDs. Preserve the
        # complete test split; remove test IDs from val and val/test IDs from train.
        excluded = set()
        for held_out in ({'train':['val','test'], 'trainval':['test'], 'val':['test'], 'test':[]}[split]):
            held_paths = json.loads((self.root/'train_test_split'/f'shuffled_{held_out}_file_list.json').read_text())
            excluded.update('/'.join(p.replace('\\','/').split('/')[-2:]) for p in held_paths)
        seen = set()
        for s in (['train', 'val'] if split == 'trainval' else [split]):
            paths = json.loads((self.root/'train_test_split'/f'shuffled_{s}_file_list.json').read_text())
            for item in paths:
                synset, name = item.replace('\\','/').split('/')[-2:]
                key = synset+'/'+name
                if key in excluded or key in seen: continue
                seen.add(key)
                self.items.append((self.root/synset/(name+'.txt'), NAMES.index(reverse[synset])))
        if limit: self.items = self.items[:limit]
        if not self.items: raise ValueError('Empty dataset')
        self.cache = {} if cache else None

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        path, category = self.items[i]
        if self.cache is not None and i in self.cache:
            x, y = self.cache[i]
        else:
            raw = np.loadtxt(path, dtype=np.float32, ndmin=2)
            if raw.shape[1] != 7 or not len(raw) or not np.isfinite(raw).all():
                raise ValueError(f'Expected finite N x 7 data: {path}')
            labels = raw[:,6].astype(np.int64)
            if not np.isin(raw[:,6], PARTS[NAMES[category]]).all():
                raise ValueError(f'Invalid part labels for {NAMES[category]}: {path}')
            raw[:,:3] = normalize(raw[:,:3])
            raw[:,3:6] /= np.maximum(np.linalg.norm(raw[:,3:6], axis=1, keepdims=True), 1e-8)
            x, y = raw[:,:6], labels
            if self.cache is not None:
                self.cache[i] = (x, y)
        train = self.split in ('train','trainval')
        rng = np.random if train else np.random.default_rng(self.seed+i)
        idx = rng.choice(len(x), self.points, replace=len(x)<self.points)
        x,y = x[idx].copy(), y[idx].copy()
        if train:
            # Small rotation preserves the canonical orientation; normals rotate identically.
            angle = rng.uniform(-0.15, 0.15)
            c,s = np.cos(angle), np.sin(angle)
            rot = np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float32)
            x[:,:3] = (x[:,:3] @ rot) * rng.uniform(.9,1.1)
            x[:,3:6] = x[:,3:6] @ rot
            x[:,:3] += np.clip(rng.normal(0,.005,x[:,:3].shape),-.02,.02)
        return x[:,:6 if self.normals else 3].T.copy(), category, y
