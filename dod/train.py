"""Reproduce the 1024-point DeLA training recipe on a single RTX 4090."""
import hashlib
import subprocess
import argparse
import json
import math
import os
from pathlib import Path
import time
import torch
from torch.nn import functional as F
import numpy as np

from .dela import DeLA


def guard():
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                  '--format=csv,noheader,nounits'],text=True)
    other={int(p) for p in lines.split()}-{os.getpid()}
    if other:
        raise SystemExit('Yielding to another GPU process')


def setup():
    guard()
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    print(os.getpid(),torch.__version__,torch.cuda.get_device_name(),flush=True)


def sha(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


class TrainRows:
    def __init__(self,cache):
        with np.load(cache,allow_pickle=False) as d:
            self.ids=d['ids']
            self.x=torch.as_tensor(d['x'],device='cuda')
            self.y=torch.as_tensor(d['y'],device='cuda')
            self.c=torch.as_tensor(d['categories'],device='cuda')
            self.sizes=torch.as_tensor(d['sizes'],device='cuda')
        self.start=self.sizes.cumsum(0)-self.sizes
        self.columns=torch.arange(int(self.sizes.max()),device='cuda')
        assert len(self.ids)==len(set(self.ids))==12105
        assert self.x.shape==(int(self.sizes.sum()),6)
        assert len(self.x)==len(self.y)

    @torch.no_grad()
    def sample(self,rows):
        b=rows.numel()
        lengths=self.sizes[rows,None]
        ranks=torch.rand((b,self.columns.numel()),device='cuda')
        ranks.masked_fill_(self.columns[None]>=lengths,2.)
        ids=ranks.topk(1024,largest=False,sorted=True).indices
        replacement=(torch.rand((b,1024),device='cuda')*lengths).long()
        idx=torch.where(lengths<1024,replacement,ids)+self.start[rows,None]
        data=self.x[idx]
        scale=torch.empty((b,1,3),device='cuda').uniform_(.8,1.2)
        jitter=torch.randn((b,1024,3),device='cuda').mul_(.001).clamp_(-.005,.005)
        p=data[:,:,:3]*scale+jitter
        normal=F.normalize(data[:,:,3:]/scale,dim=-1)
        normal*=torch.rand((b,1,1),device='cuda')>=.2
        return torch.cat([p,normal],-1),self.c[rows],self.y[idx].long()


def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)


@torch.inference_mode()
def validate(model,val):
    model.eval()
    x,c,y=val
    pred=torch.cat([model(a,b).argmax(-1) for a,b in zip(x.split(48),c.split(48))])
    # One row per object, including empty-union parts.
    offsets=torch.arange(len(y),device=y.device)[:,None]*50
    def counts(ids,weights):
        return torch.zeros((len(y)*50,),device=y.device).scatter_add_(
            0,(ids+offsets).flatten(),weights.flatten()).view(-1,50)
    ones=torch.ones_like(y,dtype=torch.float32)
    inter=counts(y,(y==pred).float())
    union=counts(pred,ones)+counts(y,ones)-inter
    iou=torch.where(union==0,1.,inter.double()/union.clamp_min(1))
    legal=model.mask[c]
    shape=(iou*legal).sum(1)/legal.sum(1)
    per=torch.zeros(16,device=y.device,dtype=torch.float64).scatter_add_(0,c,shape)
    n=torch.zeros_like(per).scatter_add_(0,c,torch.ones_like(shape))
    return torch.stack([shape.mean(),(per/n).mean(),(pred==y).float().mean()]).cpu().tolist()


def rate(step,total,warm):
    if step<warm:
        return .0001+.0019*step/warm
    return 2e-7+(.002-2e-7)*.5*(1.+math.cos(math.pi*step/total))


def loss_parts(net,z,y,step,total):
    ce=F.cross_entropy(z.flatten(0,1),y.flatten(),label_smoothing=.2)
    aux=net.aux_loss
    lam=.25*.003**(step/total)
    return ce+lam*aux,ce,aux


def run(train,val,seed,args,meta):
    guard()
    out=args.out/'D'/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    batch=32
    n=min(args.limit or len(train.ids),len(train.ids))
    assert n%batch!=1, 'shape class BN requires a batch with more than one object'
    batches=math.ceil(n/batch)
    total=batches*args.epochs
    warm=min(10,args.epochs//3)*batches
    cfg=dict(meta,seed=seed,epochs=args.epochs,n=n,batch=batch,family='D',warm_steps=warm)
    torch.manual_seed(seed)
    model=DeLA().cuda()
    groups=[dict(params=[p for p in model.parameters() if p.ndim==1],weight_decay=0.),
            dict(params=[p for p in model.parameters() if p.ndim!=1],weight_decay=.05)]
    opt=torch.optim.AdamW(groups,lr=.002,fused=True)
    history=[]
    best=-1.
    if (out/'last.pt').exists():
        if not args.resume:
            raise FileExistsError(out)
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        assert cfg==ck['config']
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        history=ck['history']
        best=ck['best']
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['gpu'])
        del ck
    if len(history)==args.epochs:
        assert (out/'best.pt').exists()
        print('already done',seed,flush=True)
        return
    (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('start D',seed,n,batches,'after',len(history),'epochs',flush=True)
    for epoch in range(len(history),args.epochs):
        guard()
        start=time.monotonic()
        model.train()
        running=torch.zeros(3,device='cuda')
        for j,rows in enumerate(torch.randperm(n,device='cuda').split(batch)):
            if j and j%64==0:
                guard()
            step=epoch*batches+j
            lr=rate(step,total,warm)
            for g in opt.param_groups:
                g['lr']=lr
            x,c,y=train.sample(rows)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=model(x,c,masked=False)
            losses=loss_parts(model,z,y,step,total)
            losses[0].backward()
            opt.step()
            running+=torch.stack(losses).detach()*len(rows)
        guard()
        instance,macro,accuracy=validate(model,val)
        value,ce,aux=(running/n).tolist()
        assert all(map(math.isfinite,[value,ce,aux,instance,macro,accuracy]))
        rec=dict(epoch=epoch+1,loss=value,ce=ce,aux=aux,lr=lr,instance=instance,
                 macro=macro,accuracy=accuracy,seconds=round(time.monotonic()-start,3))
        history.append(rec)
        data=dict(model=model.state_dict(),epoch=epoch+1,config=cfg)
        if instance>best:
            best=instance
            save(dict(data,val=rec),out/'best.pt')
        save(dict(data,best=best,opt=opt.state_dict(),history=history,cpu=torch.get_rng_state(),
                  gpu=torch.cuda.get_rng_state()),out/'last.pt')
        tmp=out/'history.tmp'
        tmp.write_text(json.dumps(history,indent=1)+'\n')
        os.replace(tmp,out/'history.json')
        print(f"{seed} epoch {epoch+1} loss={value:.6f} ce={ce:.4f} aux={aux:.3f} val={100*instance:.3f}/{100*macro:.3f} best={100*best:.3f} sec={rec['seconds']}",flush=True)
    print('complete D',seed,sha(out/'best.pt'),torch.cuda.max_memory_allocated()/2**20,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('inputs'))
    p.add_argument('--seeds',nargs='+',type=int,default=[42,7,2026])
    p.add_argument('--epochs',type=int,default=120)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    setup()
    fp=a.inputs/'train.npz'
    vp=a.inputs/'val_1024_42.npz'
    # Compare actual array contents, independent of compression library / zip header.
    from .verify import verify_inputs
    verify_inputs(fp, vp)
    train=TrainRows(fp)
    with np.load(vp,allow_pickle=False) as z:
        assert not set(train.ids).intersection(z['ids']) and len(z['ids'])==1867
        val=(torch.as_tensor(z['x'],device='cuda').transpose(1,2).contiguous(),
             torch.as_tensor(z['categories'],device='cuda'),torch.as_tensor(z['y'],device='cuda').long())
    meta=dict(owner='xiaojiazhou',device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              numpy=np.__version__,train_sha=sha(fp),val_sha=sha(vp))
    for seed in a.seeds:
        run(train,val,seed,a,meta)


if __name__=='__main__':
    main()
