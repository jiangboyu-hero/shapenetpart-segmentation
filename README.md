# ShapeNetPart 三维点云部件分割 · DOD 1024

[实验报告与消融](dod/README.md) · [汇报用图](dod/results/comparison.png) · [模型权重清单](dod/model.json) · [原版项目说明](README-baseline.md)

输入物体类别和 1,024 个带法向量的点，预测每个点所属的部件。DOD 保留原版局部几何模型 O7，加入从头训练的 D42 和 D2026 两个 DeLA 模型。三个模型共享输入，逐点等权平均预测概率。

## 测试结果

统一使用 ShapeNetPart 的 2,874 件测试物体，覆盖 16 类。两组模型使用完全相同的采样点，均未使用测试时增强。

| 指标 | 原版 OOO | DOD | 提升（百分点） |
|---|---:|---:|---:|
| Instance mIoU | 86.275% | **87.313%** | +1.038 |
| Class mIoU | 83.306% | **85.159%** | +1.853 |
| 点准确率 | 94.674% | **95.030%** | +0.356 |
| 部件边界点准确率 | 76.425% | **78.397%** | +1.972 |

DOD 在 16 类中有 15 类的平均 IoU 提高。全部测试点净减少 10,485 个错误，其中 8,303 个来自部件边界。

![逐类别提升、置信区间与边界误差分析](dod/results/comparison.png)

## 快速复核

使用 Python 3.12 或 3.13。以下命令用随仓库提供的[逐物体统计](dod/results/objects.csv)复算结果，无需显卡或下载数据集。

```bash
git clone --branch xiaojiazhou/dod-1024 --single-branch https://github.com/jiangboyu-hero/shapenetpart-segmentation.git shapenetpart-dod
cd shapenetpart-dod
python -m pip install numpy==2.3.1
python -m dod.compare
```

## 运行模型

三个权重已随分支提供。用自己的椅子点云替换 `chair.txt`，每行前六列依次为 XYZ 和法向量。输出文件包含采样点的原始行号与预测部件编号。

```bash
python -m pip install torch==2.9.1
python -m dod.inference chair.txt chair-pred.npz --category Chair
```

[完整测试集评测和从头训练步骤](dod/README.md#复现步骤) · [DeLA 原始实现](https://github.com/Matrix-ASC/DeLA) · [许可说明](dod/DeLA-LICENSE.txt)
