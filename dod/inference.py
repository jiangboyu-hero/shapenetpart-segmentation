"""Label-free 1024-point inference for the locked DOD application bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
from data import NAMES, normalize
from metrics import VALID_PARTS
from model import LocalGeometryPartNet
from .dela import DeLA


class Predictor(torch.nn.Module):
    def __init__(self,method='DOD',folder=HERE):
        super().__init__()
        self.names=['D42','O7','D2026'] if method=='DOD' else [method]
        if method not in ('DOD','D42','D2026','O7'):
            raise ValueError(method)
        meta=json.loads((folder/'model.json').read_text())
        self.members=torch.nn.ModuleList()
        for k in self.names:
            weights=folder.parent/meta['members'][k]['file']
            with weights.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=meta['members'][k]['sha256']:
                    raise ValueError(f'Invalid weight digest for {k}')
            net=DeLA() if k.startswith('D') else LocalGeometryPartNet(normals=True)
            state=torch.load(weights,map_location='cpu',weights_only=True)
            net.load_state_dict(state['model'] if k=='O7' else state)
            self.members.append(net)
        self.eval()

    @torch.inference_mode()
    def forward(self,x,c):
        if x.ndim!=3 or tuple(x.shape[1:])!=(6,1024) or tuple(c.shape)!=(len(x),):
            raise ValueError('Expected tensor x [B,6,1024] and category c [B]')
        if not len(x) or not x.isfinite().all() or c.min()<0 or c.max()>=16:
            raise ValueError('Invalid batch or category')
        pts=x.transpose(1,2).contiguous()
        outputs=[]
        for name,m in zip(self.names,self.members):
            z=m(pts,c).transpose(1,2).contiguous() if name[0]=='D' else m(x,c)
            outputs.append(z)
        if len(outputs)==1:
            return outputs[0].argmax(1)
        probs=torch.stack([z.log_softmax(1) for z in outputs])
        return (torch.logsumexp(probs,0)-np.log(len(outputs))).argmax(1)


def read(path,category,seed):
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as f:
            x,c=f['x'],f['categories']
            if c.dtype.kind not in 'iu' or c.shape!=(len(x),):
                raise ValueError('categories must contain one integer per shape')
            extra={'ids':f['ids']} if 'ids' in f else {}
        return x,c,extra
    if not category:
        raise ValueError('Supply --category for a text file')
    raw=np.loadtxt(path,dtype=np.float32,ndmin=2)
    if not len(raw) or raw.shape[1]<6 or not np.isfinite(raw[:,:6]).all():
        raise ValueError('Expected finite XYZ, normals columns')
    raw=raw[:,:6].copy()
    raw[:,:3]=normalize(raw[:,:3])
    raw[:,3:]/=np.maximum(np.linalg.norm(raw[:,3:],axis=1,keepdims=True),1e-8)
    idx=np.random.default_rng(seed).choice(len(raw),1024,replace=len(raw)<1024)
    return raw[idx].T[None],np.array([NAMES.index(category)]),dict(row_index=idx[None])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--category',choices=NAMES)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--method',choices=('DOD','D42','D2026','O7'),default='DOD')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=p.parse_args()
    if args.batch<1 or args.out.exists():
        raise ValueError('Choose a positive batch and a new output file')
    torch.set_num_threads(3)
    if args.device=='cuda':
        if torch.cuda.get_device_capability()<(8,9):
            raise RuntimeError('CUDA kernels require sm_89 or newer. Use --device cpu.')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.32)
    x,c,extra=read(args.source,args.category,args.seed)
    x=torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
    c=torch.as_tensor(c,dtype=torch.long)
    model=Predictor(args.method).to(args.device)
    preds=[model(a.to(args.device),b.to(args.device)).cpu().byte().numpy()
           for a,b in zip(x.split(args.batch),c.split(args.batch))]
    labels=np.concatenate(preds)
    assert VALID_PARTS[c.numpy()[:,None],labels].all()
    with args.out.open('xb') as f:
        np.savez_compressed(f,predictions=labels,categories=c.numpy(),method=args.method,**extra)
    print(args.method,labels.shape)


if __name__=='__main__':
    main()
