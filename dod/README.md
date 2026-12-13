# ShapeNetPart 部件分割实验报告｜1024 点 DOD 稳定版

xiaojiazhou · 计算机视觉课程项目 · 2026 年 12 月 14 日

**主要结论**　在同一批 2,874 件物体、每件完全相同的 1,024 个点上，保留组员的一个局部几何模型，将另外两个成员换成从头训练的 DeLA，Instance mIoU 从 **86.275% 提高到 87.313%**，Class mIoU 从 **83.306% 提高到 85.159%**。三个 DeLA 单模型也各自超过了原三模型集成。净减少的错误中，约四分之三集中在部件交界附近。

[课堂汇报用图](results/comparison.png) · [逐物体统计](results/objects.csv) · [消融明细](results/ablation.csv) · [选型记录](results/frozen.json) · [复现步骤](#复现步骤)

## 统一评测结果

OOO 是组员原仓库三个 LocalGeometryPartNet 的集成。DOD 按训练种子 42、7、2026 的顺序，分别使用 DeLA、原版 LocalGeometryPartNet、DeLA。两组都用三个成员、同样的输入和同样的融合方式。

| 指标 | 组员原版 OOO | 稳定版 DOD | 变化 |
|---|---:|---:|---:|
| Instance mIoU | 86.275% | **87.313%** | +1.038 个百分点 |
| Class mIoU | 83.306% | **85.159%** | +1.853 个百分点 |
| 点准确率 | 94.674% | **95.030%** | +0.356 个百分点 |
| 部件边界点准确率 | 76.425% | **78.397%** | +1.972 个百分点 |
| 小部件点准确率 | 72.526% | **73.083%** | +0.557 个百分点 |
| 错误点数 | 156,755 | **146,270** | 减少 10,485 个，约 6.69% |

![DOD 与 OOO 的配对比较，展示两项 mIoU 的提升区间、错误减少的区域分布和 16 类变化](results/comparison.png)

**改善集中在哪里？** 2,942,976 个测试点中，420,957 个属于边界区域，约占 14.3%。这里的错误从 99,242 降到 90,939，净减少 8,303 个，占全部净减少量的 79.2%。内部错点也减少了 2,182 个。小部件共 15,076 个点，少错 84 个。这些点可以同时处在边界上，不能把两组收益相加。

**为什么 Class 提升更大？** Instance 给每件物体同等权重，Class 给每个类别同等权重。例如，848 件桌子的平均 IoU 提高了 0.519 个百分点，14 个包提高了 7.043 个百分点。按类平均时，包的提升与桌子的提升权重相同。小样本类别波动较大，不能仅凭包这一类推断普遍效果。滑板是唯一下降的类别，31 件样本平均下降 0.131 个百分点。

**逐个物体看，结果有多稳？** 按每件物体的部件平均 IoU 比较，DOD 在 1,918 件上提高，156 件持平，800 件下降。按类别分层，对同一物体的两组结果配对重采样 5,000 次，每类样本量不变，随机种子 42。提升的 95% 百分位区间分别为 **[+0.807, +1.272]** 和 **[+1.204, +2.555]** 个百分点。这两个区间固定了权重和输入采样，只反映测试物体组成的不确定性。课程测试集在项目迭代中已多次使用，仍需独立数据验证泛化能力。

## 方法与消融

原版 O 使用带法向量的局部几何网络。D 参考 [DeLA 论文](https://arxiv.org/abs/2308.16532)与[作者代码](https://github.com/Matrix-ASC/DeLA/tree/0f427c36/ShapeNetPart)，在每个尺度先编码相邻点的相对位置，再在同一邻域内传播特征。保留原始点的顺序，逐级选取 512、192、64 个中心点，把各层特征映射回 1,024 点后相加。训练时还要求网络根据邻点特征差预测相对位移，帮助保留几何信息。见[网络实现](dela.py)及 [MIT 许可](DeLA-LICENSE.txt)。

三次 D 训练都从随机初始化开始，使用同一课程数据。每次训练 120 轮，批量 32，AdamW，峰值学习率 0.002，预热 10 轮后余弦衰减。增强包括逐轴缩放、坐标微扰、同步修正法向量和以 20% 的概率整件遮去法向量。损失为标签平滑 0.2 的交叉熵与逐步减弱的位移回归损失之和。每次只按验证集 Instance mIoU 选轮。

| 方案 | Instance mIoU (%) | Class mIoU (%) | 点准确率 (%) |
|---|---:|---:|---:|
| 原版 O，单模型三次均值 | 85.580 ± 0.055 | 82.392 ± 0.439 | 94.412 |
| PointNeXt-S，单模型三次均值 | 85.293 ± 0.093 | 82.111 ± 0.356 | 94.215 |
| PointNeXt-S 加全分辨率几何残差 | 85.458 ± 0.091 | 82.022 ± 0.205 | 94.261 |
| DeLA，单模型三次均值 | **86.795 ± 0.038** | **84.468 ± 0.138** | **94.777** |
| 原版 OOO | 86.275 | 83.306 | 94.674 |
| 中间版本 POO，PointNeXt-S 与两个原版成员 | 86.453 | 83.526 | 94.750 |
| 纯 DeLA 三模型 DDD | 87.297 | 84.924 | 94.975 |
| **最终 DOD** | **87.313** | **85.159** | **95.030** |

± 为三个训练种子的样本标准差。单模型均值是分别评分后平均，集成则对每个点的类别概率平均后评分。表中结果来自同一组测试输入。[原始表](results/ablation.csv)中的 P、G、C 分别代表 PointNeXt-S、加几何残差、同参数量的中心点对照。

| 单个 DeLA | 最佳轮次 | 测试 Instance mIoU | 测试 Class mIoU |
|---|---:|---:|---:|
| [D42](results/D42_history.json) | 83 | 86.782% | 84.558% |
| [D7](results/D7_history.json) | 81 | 86.838% | 84.537% |
| [D2026](results/D2026_history.json) | 76 | 86.765% | 84.309% |

**选型依据。** 全分辨率几何残差小幅改善了 PointNeXt-S 的 Instance，Class 未同步改善。三个 D 单模型的两项 mIoU 均超过 OOO 和 POO。混合方案在验证集上先比较 14 种组合内共 54 个排列的组内平均表现，再从胜出组合中按 Instance 优先、Class 次之选出 D42、O7、D2026。验证集两项 mIoU 为 89.121% 和 84.815%。[冻结记录](results/frozen.json)中 family 表示不分顺序的组合，picked 表示最终顺序。主测试后保留该选择。

**可以归因到哪一步？** DOD 与 DDD 的差值仅为 +0.017 和 +0.235 个百分点，[配对区间](results/paired.csv)均跨过零。因此证据支持 DeLA 整套方案比原基线更强，尚不足以证明混合架构必然优于纯 DeLA。训练策略、网络容量和架构都发生了变化，边界改善也不能单独归因于某个模块。

**计算代价。** OOO 约 169 万参数，DOD 约 1,573 万，增至约 9.32 倍。RTX 4090 上每批 8 件、FP32、输入已在显存，测得 DOD 前向中位耗时 8.73 ms，DDD 为 10.98 ms，D42 为 3.66 ms。计时含建图、融合与取最大值，未计入读盘。原 OOO 没有同场计时。若只部署单模型，可直接选 D42。[计时记录](results/timing.json)中 picked 指 DOD。

## 评测协议

- 沿用[原仓库数据读取](../data.py)。按物体 ID 去重，优先保留测试、再保留验证，训练 / 验证 / 测试分别为 12,105 / 1,867 / 2,874 件。未用外部训练集或预训练权重。
- 每件物体先整体中心化、缩放到单位球，法向量归一化。测试按固定清单顺序以 42 加物体下标为种子取 1,024 点，点数不足才有放回。所有成员共用 XYZ、法向量和已知物体类别。只在合法部件中预测，无测试时增强或后处理。
- 按[原仓库指标](../metrics.py)逐件计算所属类别的合法部件 IoU，再取平均。某部件预测和真值均为空时计 1。点准确率为所有测试点中预测正确的比例。
- 边界点指 XYZ 空间中最近的 8 个其他采样点里，至少一个真值部件与中心点不同。小部件指在当前物体中占比不超过 5% 的真值部件，即至多 51 点。两者都是诊断指标，仅在预测结束后使用真值。
- 基线来自[组员原项目](https://github.com/jiangboyu-hero/shapenetpart-segmentation/tree/a854c168d9f3231a759f65a2983e0d2c2cba018e)。原仓库中的 2,048 点单模型图集采用另一种输入设置，课堂展示时请区分。

## 复现步骤

所有命令从**本分支仓库根目录**运行。建议 Python 3.12 或 3.13。只核对主表时，无需 PyTorch、数据集或显卡。

```bash
python -m pip install numpy==2.3.1
python -m dod.compare
```

[objects.csv](results/objects.csv) 每行对应同一物体的两组结果，包含类别编号、IoU、各区域点数及正确点数，不包含点云、物体标识或逐点真值。可用 `python -m dod.figure` 重绘报告图，需安装 Matplotlib 与中文字体。

### 本地推理与完整评测

CPU 核验使用 PyTorch 2.9.1。模型默认从[权重清单](model.json)读取两个精简 D 权重和[原版 O7](../experiments/local_geometry_normals_seed7/best.pt)，加载前校验 SHA-256。无需另行下载模型。

```bash
python -m pip install torch==2.9.1
python -m unittest discover -v
python download_data.py
python -m dod.compare --data data/shapenetcore_partanno_segmentation_benchmark_v0_normal --out cpu-results.csv
```

已有数据时可略过下载，直接指定含 `synsetoffset2category.txt` 的目录。完整评测会让 OOO 与 DOD 在同一批输入上分别推理。输出路径须为新文件。报告主表使用原 4090 记录。分支 CPU 全量推理与稳定推理包逐点一致，与 GPU 记录相差 7 个标签，涉及 5 件物体，三项主指标差值均小于 0.001 个百分点。[跨设备核验](results/deployment.json)

对齐 ShapeNetPart 坐标系的单个文本文件，每行至少六列，依次为 XYZ 与法向量。下例使用椅子类别。输出保留原始行号和对应的部件编号。单文件默认种子 42，与完整测试清单中各物体的种子可能不同。

```bash
python -m dod.inference chair.txt chair-pred.npz --category Chair
python -m dod.inference chair.txt chair-fast.npz --category Chair --method D42
```

### 从头重训 DeLA

训练使用 Python 3.12、PyTorch 2.10.0+cu128、NumPy 2.3.1、CUDA 12.8 的 NVRTC 和 cuda-bindings。训练脚本针对空闲单卡 RTX 4090，有显存上限及其他计算进程检查。运行前按所在机器的调度要求分配资源。

```bash
python -m dod.prepare --root data/shapenetcore_partanno_segmentation_benchmark_v0_normal --out runs/dod-inputs
nice -n 15 ionice -c 3 python -m dod.train --inputs runs/dod-inputs --out runs/dod-train --seeds 42 7 2026
```

[预处理](prepare.py)只生成训练和验证缓存。[训练脚本](train.py)先核对数组摘要，在每个种子目录下保存最佳权重、断点和历史。中断后可加 `--resume`。新训练输出与发布权重隔离，默认推理始终使用已冻结成员。D7 只参与消融，分支保留三次训练日志及测试明细，未附 D7、PointNeXt-S 等对照权重。
