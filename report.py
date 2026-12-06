import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    lines=['# 作业六：三维点云物体部件分割实验结果','','数值来自实际运行的测试集评估文件；模型按验证集 Instance mIoU 选择。','', '数据协议：给定归档的清单有跨集合重复（train/val=9、train/test=23、val/test=3）。保留完整测试集，从验证集排除测试物体、从训练集排除验证及测试物体；与未清洗的划分协议不能完全等同。详细数量见 data/audit.json。','','|实验|测试物体数|类别数|Instance mIoU|Class mIoU|Accuracy|','|---|---:|---:|---:|---:|---:|']
    for folder in sorted(Path('runs').glob('*')):
        if not folder.is_dir(): continue
        metric=folder/'test/metrics.json'
        if metric.exists():
            r=json.loads(metric.read_text()); lines.append(f"|{folder.name}|{r['instance_count']}|{r['class_count']}|{r['instance_miou']:.2%}|{r['class_miou']:.2%}|{r['accuracy']:.2%}|")
        history=folder/'history.jsonl'
        if history.exists():
            rows=[json.loads(s) for s in history.read_text().splitlines()]
            fig,axs=plt.subplots(1,2,figsize=(11,4))
            for split in ['train','val']:
                axs[0].plot([r['epoch'] for r in rows],[r[split]['loss'] for r in rows],label=split)
                axs[1].plot([r['epoch'] for r in rows],[r[split]['instance_miou'] for r in rows],label=split)
            axs[0].set_title('Cross entropy'); axs[1].set_title('Instance mIoU')
            for ax in axs: ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=.3)
            fig.tight_layout(); fig.savefig(folder/'learning_curves.png',dpi=160); plt.close(fig)
    lines+=['','## 解释与限制','','比较 baseline_xyz 与 baseline_normals 可考察法向量作用；比较 baseline_xyz 与 conditioned_xyz 可考察条件调制和双池化的组合效果；完整 2×2 对照检查两者是否互补。当前设计不能单独归因于 FiLM 或平均池化，进一步研究应分别关闭二者。','','一次随机种子的结果不能证明稳定优势，建议多种子重复。较少轮数的试运行只用于验证流程，不作为最终收敛结论。部件边界、稀疏点、细长结构是主要误差分析对象。']
    Path('实验结果.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__': main()
