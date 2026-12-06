"""Matched 2x2 ablation, sequential GPU jobs, fail immediately on errors."""
import argparse, subprocess, sys, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=80); p.add_argument('--points',type=int,default=1024); p.add_argument('--batch-size',type=int,default=24); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    results=[]
    for variant,normals in [('baseline',False),('baseline',True),('conditioned',False),('conditioned',True)]:
        name=variant+('_normals' if normals else '_xyz'); out=Path('runs')/name
        cmd=[sys.executable,'-u','train.py','--variant',variant,'--out',str(out),'--epochs',str(a.epochs),'--points',str(a.points),'--batch-size',str(a.batch_size)]
        if normals: cmd+=['--normals']
        if a.resume and (out/'last.pt').exists(): cmd+=['--resume']
        subprocess.run(cmd,check=True)
        subprocess.run([sys.executable,'-u','evaluate.py','--checkpoint',str(out/'best.pt'),'--visualize'],check=True)
        metrics=json.loads((out/'test/metrics.json').read_text())
        results.append(dict(experiment=name,**metrics))
        Path('runs/comparison.json').write_text(json.dumps(results,indent=2))
    subprocess.run([sys.executable,'report.py'],check=True)

if __name__=='__main__': main()
