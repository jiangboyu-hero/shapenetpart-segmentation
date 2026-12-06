import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import ShapeNetPart
from model import build_model
from metrics import Metrics
from checkpoint import load_checkpoint

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def run_epoch(model,loader,device,optimizer=None):
    model.train(optimizer is not None); metrics=Metrics(); loss_sum=0.; count=0
    with torch.enable_grad() if optimizer is not None else torch.inference_mode():
        for x,c,y in loader:
            x = x.to(device)
            if optimizer is not None: optimizer.zero_grad(set_to_none=True)
            logits=model(x,c.to(device)); loss=torch.nn.functional.cross_entropy(logits,y.to(device))
            if optimizer is not None:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),10.); optimizer.step()
            metrics.update(logits.detach().argmax(1).cpu().numpy(),y.numpy(),c.numpy())
            loss_sum+=loss.item()*len(x); count+=len(x)
    return dict(metrics.result(),loss=loss_sum/count)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
    p.add_argument('--out',default='runs/conditioned_normals'); p.add_argument('--variant',choices=['baseline','conditioned','local_geometry'],default='conditioned')
    p.add_argument('--normals',action='store_true'); p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--points',type=int,default=1024); p.add_argument('--batch-size',type=int,default=24)
    p.add_argument('--lr',type=float,default=.001); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--eval-seed',type=int,default=None,help='Fixed validation/test sampling seed, independent of training seed')
    p.add_argument('--init-checkpoint',help='Initialize model weights only; optimizer and schedule start fresh')
    p.add_argument('--workers',type=int,default=0); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume',action='store_true'); a=p.parse_args()
    if a.eval_seed is None: a.eval_seed=a.seed
    seed_all(a.seed); torch.set_num_threads(4)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'history.jsonl').exists() and not a.resume: raise ValueError('Output already contains a run; use --resume or new --out')
    train=ShapeNetPart(a.data,'train',a.points,a.normals,a.seed,a.limit)
    val=ShapeNetPart(a.data,'val',a.points,a.normals,a.eval_seed,a.limit)
    tl=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=a.workers)
    vl=DataLoader(val,batch_size=a.batch_size,num_workers=a.workers)
    model=build_model(a.normals,a.variant).to(a.device)
    if a.init_checkpoint and not a.resume:
        initial=load_checkpoint(a.init_checkpoint)
        if any(initial['config'][k]!=vars(a)[k] for k in ['variant','normals']):
            raise ValueError('Initialization requires matching model variant and normal input')
        model.load_state_dict(initial['model'],strict=True)
        print(json.dumps({'initialized_from':a.init_checkpoint,'source_epoch':initial['epoch']+1,'optimizer_reset':True}),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=1e-5)
    start=0; best=-1.
    if a.resume:
        ck=load_checkpoint(out/'last.pt')
        for key in ['variant','normals','points','seed','limit','epochs']:
            if ck['config'][key]!=vars(a)[key]: raise ValueError(f'Resume configuration mismatch: {key}')
        if ck['config'].get('eval_seed',ck['config']['seed'])!=a.eval_seed: raise ValueError('Resume evaluation seed mismatch')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        start=ck['epoch']+1; best=ck['best']; random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng']); torch.set_rng_state(ck['torch_rng'].cpu())
        if torch.cuda.is_available() and ck['cuda_rng'] is not None: torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])
    (out/'config.json').write_text(json.dumps(vars(a),indent=2),encoding='utf-8')
    print(json.dumps({'device':a.device,'torch':torch.__version__,'train':len(train),'val':len(val),'parameters':sum(p.numel() for p in model.parameters())}),flush=True)
    for epoch in range(start,a.epochs):
        begin=time.monotonic(); tr=run_epoch(model,tl,a.device,opt); va=run_epoch(model,vl,a.device); scheduler.step()
        row={'epoch':epoch+1,'seconds':time.monotonic()-begin,'train':tr,'val':va}
        with (out/'history.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
        improved=va['instance_miou']>best; best=max(best,va['instance_miou'])
        ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'best':best,'config':vars(a),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        torch.save(ck,out/'last.pt')
        if improved:
            torch.save({key: ck[key] for key in ('model', 'epoch', 'config', 'best')}, out/'best.pt')
        print(f"Epoch {epoch+1}/{a.epochs} loss={tr['loss']:.4f} val_instance_mIoU={va['instance_miou']:.4f} val_class_mIoU={va['class_miou']:.4f} seconds={row['seconds']:.1f}",flush=True)

if __name__=='__main__': main()
