"""Predeclared local-geometry experiment; no test-guided search loop."""
import datetime, json, subprocess, sys, traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/local_geometry_normals'

def status(stage,**extra):
    payload={'stage':stage,'updated_at':datetime.datetime.now().isoformat(timespec='seconds'),**extra}
    temp=ROOT/'optimization_status.tmp'
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(ROOT/'optimization_status.json'); print(json.dumps(payload,ensure_ascii=False),flush=True)

def main():
    try:
        status('training',experiment='local_geometry_normals',epochs=80)
        cmd=[sys.executable,'-u','train.py','--variant','local_geometry','--normals','--epochs','80','--out','runs/local_geometry_normals']
        if (OUT/'last.pt').exists(): cmd+=['--resume']
        subprocess.run(cmd,cwd=ROOT,check=True)
        status('evaluating',message='Evaluate the predeclared candidate on the unchanged full test set')
        subprocess.run([sys.executable,'-u','evaluate.py','--checkpoint','runs/local_geometry_normals/best.pt','--visualize'],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'report.py'],cwd=ROOT,check=True)
        previous=json.loads((ROOT/'runs/conditioned_normals/test/metrics.json').read_text())
        current=json.loads((OUT/'test/metrics.json').read_text())
        old_history=[json.loads(s) for s in (ROOT/'runs/conditioned_normals/history.jsonl').read_text().splitlines()]
        new_history=[json.loads(s) for s in (OUT/'history.jsonl').read_text().splitlines()]
        old_val=max(h['val']['instance_miou'] for h in old_history)
        new_val=max(h['val']['instance_miou'] for h in new_history)
        comparison={'reference':'conditioned_normals','candidate':'local_geometry_normals','reference_test':previous,'candidate_test':current,'reference_best_val_instance_miou':old_val,'candidate_best_val_instance_miou':new_val,'recommended_by_validation':'local_geometry_normals' if new_val>old_val else 'conditioned_normals','instance_miou_delta_pp':100*(current['instance_miou']-previous['instance_miou']),'class_miou_delta_pp':100*(current['class_miou']-previous['class_miou'])}
        (ROOT/'optimization_comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
        lines=['# 第二阶段：局部几何模型优化结果','','本次固定训练一个候选模型，没有按测试集结果循环调整参数。完整设置见 OPTIMIZATION.md。','','|模型|最佳验证 Instance mIoU|测试 Instance mIoU|测试 Class mIoU|','|---|---:|---:|---:|',f"|原完整模型|{old_val:.2%}|{previous['instance_miou']:.2%}|{previous['class_miou']:.2%}|",f"|局部几何模型|{new_val:.2%}|{current['instance_miou']:.2%}|{current['class_miou']:.2%}|",'',f"测试 Instance mIoU 变化 {comparison['instance_miou_delta_pp']:+.2f} 个百分点；Class mIoU 变化 {comparison['class_miou_delta_pp']:+.2f} 个百分点。",'',f"仅按验证集选择的推荐模型：{comparison['recommended_by_validation']}。两个测试指标分别报告，不能用其中一个代替另一个。",'','## 成本与局限','',f"原模型训练日志累计 {sum(h['seconds'] for h in old_history):.1f} 秒；局部模型 {sum(h['seconds'] for h in new_history):.1f} 秒，包含训练和逐轮验证，受系统负载与首次缓存影响。",'','仍为单随机种子，结果属于探索性优化，不能据此宣称统计显著。原测试集已在第一阶段观察过；这里沿用同一清洗划分，未移动样本或增加投票。静态 kNN 对局部关系进行了补充，但也增加计算开销。','','## 逐类别测试对比','','|类别|原完整模型|局部几何模型|变化（百分点）|','|---|---:|---:|---:|']
        for name,old in previous['per_class_iou'].items():
            new=current['per_class_iou'][name]; lines.append(f'|{name}|{old:.2%}|{new:.2%}|{100*(new-old):+.2f}|')
        lines+=['','![局部几何训练曲线](runs/local_geometry_normals/learning_curves.png)','','![椅子分割](runs/local_geometry_normals/test/Chair.png)','','参考 EdgeConv：https://arxiv.org/abs/1801.07829。本模型使用静态 XYZ 邻域，并非原 DGCNN 的完整复现。','']
        (ROOT/'优化结果.md').write_text('\n'.join(lines),encoding='utf-8')
        status('complete',comparison=comparison)
    except Exception as e:
        status('failed',error=str(e)); traceback.print_exc(); raise

if __name__=='__main__': main()
