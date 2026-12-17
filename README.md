# ShapeNetPart 部件分割 · 任意旋转下的 1,024 点预测

[实验报告与消融](rotation/README.md) · [逐类结果图](rotation/results/categories.png) · [完整指标](rotation/results/metrics.json) · [DOD 稳定版](https://github.com/jiangboyu-hero/shapenetpart-segmentation/tree/xiaojiazhou/dod-1024) · [初版说明](README-baseline.md)

同一把椅子旋转之后，椅背仍应被识别为椅背。这里让模型同时利用物体自身的几何主轴和训练集里的常见朝向，再由点云本身决定两路预测的权重。输入为点坐标、已知物体类别和可选法向量，输出为每个点的部件编号。推理时无需提供旋转角度或指定模式。

## 测试结果

2,874 件测试物体，16 类，50 个部件编号。两种方法在每个条件下使用完全相同的点和输入通道。表中指标均为百分数。

| 输入 | 方法 | Instance mIoU | Class mIoU | 点准确率 |
|---|---|---:|---:|---:|
| 原始姿态，XYZ + 法向 | DOD 稳定版 | 87.313 | 85.159 | 95.030 |
| 原始姿态，XYZ + 法向 | **自动融合** | **87.403** | **85.264** | **95.041** |
| 随机 SO(3)，仅 XYZ | DOD 稳定版 | 37.911 | 38.480 | 55.601 |
| 随机 SO(3)，仅 XYZ | **自动融合** | **85.627** | **82.114** | **93.767** |

随机旋转取三次独立抽样的均值。自动融合在原始姿态上保持相近精度，旋转后 Class mIoU 比 DOD 高 **43.634 个百分点**。另在相同旋转下保留并同步旋转法向量，自动融合的 Class mIoU 为 **82.104%**，DOD 为 **40.051%**（种子 42）。多视图推理增加了计算量。

![16 类物体旋转后的 IoU，橙点为 DOD，绿点为自动融合，竖线为自动融合在原始姿态下的结果](rotation/results/categories.png)

## 快速复核

Python 3.12 或 3.13。在仓库根目录运行，复算指标和配对置信区间只需要 NumPy。

```bash
git clone --branch xiaojiazhou/rotation-1024 --single-branch https://github.com/jiangboyu-hero/shapenetpart-segmentation.git shapenetpart-rotation
cd shapenetpart-rotation
python -m pip install numpy==2.3.1
python -m rotation.report
```

## 预测自己的点云

模型权重随分支提供。将 `chair.txt` 换成自己的椅子点云，每行三列 XYZ 或六列 XYZ 与法向量，空白分隔。类别名称见 [data.py](data.py)。

```bash
python -m pip install torch==2.9.1
python -m rotation.inference chair.txt runs/chair-pred.npz --category Chair
python -m unittest discover -v
```

输出 `predictions` 是 1,024 个采样点的预测，`row_index` 给出它们在输入文件中从零开始的行号。完整数据评测、训练环境和消融定义见[实验报告](rotation/README.md)。

[稳定版训练与对照](dod/README.md) · [DeLA 源码](https://github.com/Matrix-ASC/DeLA) · [许可说明](dod/DeLA-LICENSE.txt)
