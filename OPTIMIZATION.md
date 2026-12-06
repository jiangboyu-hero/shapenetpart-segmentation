# 第二阶段：局部几何建模

## 固定实验计划

在第一阶段完整模型上增加基于 XYZ 的静态近邻几何分支：排除自身后取 24 个近邻，用共享边 MLP 编码中心特征、邻点相对特征和距离；分别对最近 8 个与全部 24 个邻点最大池化，通过残差连接融合到 128 维逐点特征。类别 FiLM、全局双池化及合法部件掩码保持一致。残差 BN 缩放初始为 0。

本结构借鉴 EdgeConv 的局部边特征思想，不是动态特征图 DGCNN 的复现。参考：https://arxiv.org/abs/1801.07829 。静态几何图减少了逐层重新构图的成本，同时补充原模型缺失的近邻信息。

主实验从头训练，使用 XYZ+normal，80 轮、1024 点、batch=24、seed=42、AdamW 与原相同。数据仍为去重后的 12105/1867/2874，数据增强、损失、固定验证采样均不改变。输出目录 runs/local_geometry_normals。对照为已完成的 runs/conditioned_normals。

候选 checkpoint 仅按验证集 Instance mIoU 选择。完成预定训练后才评估完整测试集，保留并如实报告结果，无论是否提升。第一阶段已经观察过测试结果，因此第二阶段属于已知基准上的探索性优化；不声称全新盲测，也不以测试结果决定继续搜索参数。

先验证非零局部分支的置换等变性、真实梯度、初始化残差与 GPU 速度。没有法向量的结构可运行，用于后续明确授权的消融实验。近邻等距离的截止边界存在选择歧义，随机连续点的置换等变测试不等于证明所有并列距离情况下严格等变。

```powershell
.\.venv\Scripts\python.exe train.py --variant local_geometry --normals --epochs 80 --out runs/local_geometry_normals
.\.venv\Scripts\python.exe evaluate.py --checkpoint runs/local_geometry_normals/best.pt --visualize
```
