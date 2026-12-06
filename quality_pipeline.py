"""Fixed high-resolution fine-tune plus paired three-seed evaluation."""
import datetime, json, subprocess, sys, traceback
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
JOBS=[
    ('local_geometry_2048_finetune','local_geometry',42,2048,12,40,.0002,'runs/local_geometry_normals/best.pt'),
    ('conditioned_normals_seed7','conditioned',7,1024,24,80,.001,None),
    ('local_geometry_normals_seed7','local_geometry',7,1024,24,80,.001,None),
    ('conditioned_normals_seed2026','conditioned',2026,1024,24,80,.001,None),
    ('local_geometry_normals_seed2026','local_geometry',2026,1024,24,80,.001,None),
]

def status(stage,**extra):
    value={'stage':stage,'updated_at':datetime.datetime.now().isoformat(timespec='seconds'),**extra}
    tmp=ROOT/'quality_status.tmp'; tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(ROOT/'quality_status.json'); print(json.dumps(value,ensure_ascii=False),flush=True)

def evaluate(checkpoint,out,points=None,split='test',visualize=False):
    target=ROOT/out/'metrics.json'
    if target.exists():
        r=json.loads(target.read_text())
        if r.get('split')==split and r.get('class_count')==16 and (points is None or r.get('points')==points):
            if not visualize or all(len(list(target.parent.glob('*.'+e)))==16 for e in ['png','html','npz']): return r
    cmd=[sys.executable,'-u','evaluate.py','--checkpoint',checkpoint,'--out',out,'--split',split,'--eval-seed','42']
    if points is not None: cmd+=['--points',str(points)]
    if visualize: cmd+=['--visualize']
    subprocess.run(cmd,cwd=ROOT,check=True)
    return json.loads(target.read_text())

def build_report():
    groups={}
    for prefix in ['conditioned_normals','local_geometry_normals']:
        rows=[]
        for seed in [42,7,2026]:
            name=prefix if seed==42 else f'{prefix}_seed{seed}'
            r=json.loads((ROOT/'runs'/name/'test/metrics.json').read_text())
            cfg=json.loads((ROOT/'runs'/name/'config.json').read_text())
            assert cfg['seed']==seed and cfg.get('eval_seed',seed)==42 and cfg['points']==1024
            assert r['class_count']==16 and r['instance_count']==2874
            rows.append({'seed':seed,'name':name,'instance_miou':r['instance_miou'],'class_miou':r['class_miou']})
        groups[prefix]={'runs':rows}
        for key in ['instance_miou','class_miou']:
            values=[r[key] for r in rows]
            groups[prefix][key]={'mean':float(np.mean(values)),'sample_std':float(np.std(values,ddof=1))}
    high={k:json.loads((ROOT/'runs/quality_comparison'/k/'metrics.json').read_text()) for k in ['parent_val2048','candidate_val2048','parent_test2048','candidate_test1024']}
    high['candidate_test2048']=json.loads((ROOT/'runs/local_geometry_2048_finetune/test/metrics.json').read_text())
    high['recommended_by_val2048']='local_geometry_2048_finetune' if high['candidate_val2048']['instance_miou']>high['parent_val2048']['instance_miou'] else 'local_geometry_normals'
    paired=[{'seed':a['seed'],**{key+'_delta_pp':100*(b[key]-a[key]) for key in ['instance_miou','class_miou']}} for a,b in zip(groups['conditioned_normals']['runs'],groups['local_geometry_normals']['runs'])]
    result={'multi_seed':groups,'paired_deltas':paired,'high_resolution':high,'protocol':'1024-point three-seed results use eval_seed42; high-resolution comparison uses equal 2048-point eval; seed42 high-resolution model receives 40 extra fine-tuning epochs.'}
    (ROOT/'quality_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# 第三阶段：稳定性与高点数优化报告','','## 固定实验协议','','完整预定计划见 QUALITY_PLAN.md。数据为去重后的12105/1867/2874；所有候选权重按验证集Instance mIoU选择。此前测试集已被观察，本轮属于探索性研究。','','## 三随机种子：1024点','','每组包含seed=42、7、2026，均从头训练80轮。验证和测试采样独立固定为42，排除点采样不同造成的对照混淆。标准差为样本标准差（ddof=1），不能据三个种子宣称统计显著。','','|模型|Instance mIoU 均值±标准差|Class mIoU 均值±标准差|','|---|---:|---:|']
    for name,g in groups.items():
        a,b=g['instance_miou'],g['class_miou']; lines.append(f"|{name}|{100*a['mean']:.2f}% ± {100*a['sample_std']:.2f}百分点|{100*b['mean']:.2f}% ± {100*b['sample_std']:.2f}百分点|")
    lines+=['','|种子|原完整模型 Instance|局部模型 Instance|原完整模型 Class|局部模型 Class|','|---|---:|---:|---:|---:|']
    for a,b in zip(groups['conditioned_normals']['runs'],groups['local_geometry_normals']['runs']): lines.append(f"|{a['seed']}|{a['instance_miou']:.2%}|{b['instance_miou']:.2%}|{a['class_miou']:.2%}|{b['class_miou']:.2%}|")
    lines+=['','## 2048点微调','','从seed42局部模型最佳权重开始额外训练40轮，batch=12，lr=0.0002，优化器重置；不是仅点数的单因素实验。模型仍使用8/24近邻。原模型与微调模型在完全相同2048点验证和测试上比较。','','|模型（2048点评估）|验证Instance|测试Instance|测试Class|','|---|---:|---:|---:|']
    for title,v,t in [('原局部模型','parent_val2048','parent_test2048'),('额外微调模型','candidate_val2048','candidate_test2048')]: lines.append(f"|{title}|{high[v]['instance_miou']:.2%}|{high[t]['instance_miou']:.2%}|{high[t]['class_miou']:.2%}|")
    lines+=['',f"按相同2048点验证协议推荐：{high['recommended_by_val2048']}。",'',f"微调模型在1024点测试的补充结果：Instance {high['candidate_test1024']['instance_miou']:.2%}，Class {high['candidate_test1024']['class_miou']:.2%}。该模型经过额外训练，不属于前面的三种子从头训练统计。",'','## 局限与成本','','更高点数、更多训练轮次和较小batch都会改变结果，不能把全部收益归因于单个因素。不因某一次最高测试成绩替换三种子均值；若微调退步，应保留并分析。计算成本可从各history.jsonl中累加seconds，但这包含逐轮验证与首次缓存，不是纯推理延迟。最终作业应同时提交代码、权重、各组配置、学习曲线、完整逐类IoU与结果可视化。','']
    (ROOT/'质量提升实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    return result

def main():
    try:
        for i,(name,variant,seed,points,batch,epochs,lr,initial) in enumerate(JOBS,1):
            status('training',experiment=name,job=i,total_jobs=len(JOBS),epochs=epochs)
            cmd=[sys.executable,'-u','train.py','--variant',variant,'--normals','--seed',str(seed),'--eval-seed','42','--points',str(points),'--batch-size',str(batch),'--epochs',str(epochs),'--lr',str(lr),'--out','runs/'+name]
            if initial: cmd+=['--init-checkpoint',initial]
            if (ROOT/'runs'/name/'last.pt').exists(): cmd+=['--resume']
            subprocess.run(cmd,cwd=ROOT,check=True)
            status('evaluating',experiment=name,job=i,total_jobs=len(JOBS))
            checkpoint='runs/'+name+'/best.pt'
            if i==1:
                evaluate('runs/local_geometry_normals/best.pt','runs/quality_comparison/parent_val2048',2048,'val')
                evaluate(checkpoint,'runs/quality_comparison/candidate_val2048',2048,'val')
                # Candidate selection uses validation only; test is reported afterwards.
                evaluate('runs/local_geometry_normals/best.pt','runs/quality_comparison/parent_test2048',2048)
                evaluate(checkpoint,'runs/quality_comparison/candidate_test1024',1024)
            evaluate(checkpoint,'runs/'+name+'/test',visualize=i==1)
        subprocess.run([sys.executable,'report.py'],cwd=ROOT,check=True)
        result=build_report()
        status('complete',summary_file='quality_summary.json',recommended_by_val2048=result['high_resolution']['recommended_by_val2048'])
    except Exception as error:
        status('failed',error=str(error)); traceback.print_exc(); raise

if __name__=='__main__': main()
