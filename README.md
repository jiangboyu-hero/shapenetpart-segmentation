# ShapeNetPart 三维点云部件分割

> **1024 点 DOD 稳定版** · [实验报告和复现说明](dod/README.md) · [课堂汇报用图](dod/results/comparison.png) · [权重清单](dod/model.json)
>
> 在相同测试点上，原三模型集成与 DOD 的 Instance mIoU 分别为 **86.275% 和 87.313%**，Class mIoU 分别为 **83.306% 和 85.159%**。安装 NumPy 后在本分支根目录运行 `python -m dod.compare` 即可复算。下文为组员原版说明，其中默认分支的克隆和演示命令对应原版。

输入一个物体的点云和已知类别，给每个点预测部件标签。项目以 PointNet 风格网络为基线，比较了法向量、类别条件调制和多尺度局部邻域的作用。公开的十组实验包含可加载的最佳权重、逐轮日志和逐类测试指标。

## 答辩时从这里开始

```bash
git clone https://github.com/jiangboyu-hero/shapenetpart-segmentation.git
cd shapenetpart-segmentation
```

1. 在克隆目录双击 **`demo/preview.html`**。拖动任意一幅点云可以同步旋转三个视图，红色点表示错分。该页是随仓库提供的程序生成椅子，用真实权重在 CPU 上推理后导出，浏览器离线即可打开。
2. 展示真实测试结果时，打开 **`最终图集`** 查看 2048 点单模型的 16 类样例。下图展示 1024 点三模型集成在测试清单中第一把椅子上的输出。左右分别为真值和预测，部件编号 12、13、14 分别对应椅背、椅面、椅腿。
3. 按讲解提纲介绍数据、模型和对照实验。[答辩与复现说明](答辩与复现说明.md) · [最终综合报告](作业六_最终综合报告.md) · [16 类真实测试图](最终图集)

![真实椅子测试样本的逐点真值和预测](demo/chair-test.png)

## 可以引用的成绩

| 模型与评测协议 | Instance mIoU | Class mIoU |
| --- | ---: | ---: |
| 1024 点，条件模型＋法向量，三种子均值 ± 样本标准差 | 84.41% ± 0.10 个百分点 | 80.84% ± 0.33 个百分点 |
| 1024 点，增加局部几何，三种子均值 ± 样本标准差 | **85.58% ± 0.05 个百分点** | **82.39% ± 0.44 个百分点** |
| 1024 点，三份局部模型在同一批点上做概率平均 | **86.27%** | **83.31%** |
| 2048 点，原局部模型直接评测，seed 42 | 84.77% | 82.21% |
| 2048 点，额外微调 40 轮，seed 42 | **85.49%** | **83.11%** |

测试集共 **2,874 个物体、16 类**。每个物体固定采样一次。1024 点实验使用训练种子 42、7、2026，评测采样种子统一为 42。增加局部几何后，三种子的 Instance 和 Class mIoU 平均分别增加 1.17、1.55 个百分点。2048 点的两行使用同一批测试点，单列报告额外微调的结果。[原始统计](最终实验统计.json) · [各实验的权重、配置和指标](experiments)

发布版复用了三个训练种子的现成权重，逐点等权平均 softmax 概率后取最大项。相对同为 1024 点的 seed 42 单模型（85.55% / 82.90%），两项测试指标分别提升 **0.72 和 0.41 个百分点**。在 RTX 5070 上，8 个物体一批的前向耗时从 2.73 ms 增至 8.33 ms。三种子均值衡量独立训练的稳定性，概率集成衡量三个模型共同预测的效果。[集成验证集结果](experiments/local_geometry_ensemble1024/val/metrics.json) · [集成测试集结果](experiments/local_geometry_ensemble1024/test/metrics.json)

## 现场运行模型

训练和复测环境为 Python 3.10、NumPy 2.2.6 和 PyTorch 2.7.1。下面是 Windows PowerShell 的 CPU 安装命令，创建虚拟环境后可直接调用其中的 Python。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python demo.py --ensemble
```

打开 `runs/demo/Chair.html` 查看本次推理，也会得到 PNG 和含逐点预测的 NPZ。Linux 可用 `python3.10 -m venv .venv`，之后用 `.venv/bin/python`。Windows/Linux 配有兼容 NVIDIA 驱动时，可将安装命令中的 `/whl/cpu` 改为 `/whl/cu128`。以下示例中的 `python` 表示已安装上述依赖的解释器。[PyTorch 2.7.1 安装选项](https://pytorch.org/get-started/previous-versions/#v271)

## 复测真实数据

```bash
python download_data.py
python -m unittest discover -v
python demo.py --data data/shapenetcore_partanno_segmentation_benchmark_v0_normal --category Airplane --out runs/demo_airplane
python evaluate.py --checkpoint experiments/local_geometry_normals/best.pt --out runs/recheck1024
python evaluate.py --checkpoint experiments/local_geometry_2048_finetune/best.pt --out runs/recheck2048
python evaluate.py --checkpoint experiments/local_geometry_normals/best.pt --ensemble-with experiments/local_geometry_normals_seed7/best.pt experiments/local_geometry_normals_seed2026/best.pt --eval-seed 42 --out runs/recheck_ensemble
```

下载程序支持断点续传，按归档的 SHA-256 校验后解压。已有完整数据时，可在评测命令加 `--data 数据集根目录`，根目录应包含 `synsetoffset2category.txt` 和 `train_test_split`。评测默认按设备选择 CUDA 或 CPU，`--device cpu --batch-size 2` 可在小内存机器运行。加 `--visualize` 会为每类首个样本生成 PNG、可旋转 HTML 和 NPZ，保留输出目录中的 `plotly.min.js` 可离线查看整组图。[课程数据源](https://huggingface.co/datasets/cminst/ShapeNet/blob/main/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip) · [归档校验值](experiments/data_source.json)

复测 seed 42 的两份权重，1024 点预期得到 **85.55% / 82.90%**，2048 点预期得到 **85.49% / 83.11%**，顺序均为 Instance / Class mIoU。`metrics.json` 包含每类 IoU、点准确率和测试物体数。CPU、GPU 与浮点实现可能造成末位差异。

发布版在一个批次内按物体统计部件交并集，单次评测时逐个释放已处理的原始点云。本机对 16 类各一个真实预测（每个 2048 点）重复计时 7 组，每组 150 次，指标计算的单批中位用时由 0.43 ms 降至 0.26 ms。计时范围仅为指标汇总。十组验证集最佳权重合计 21.1 MB，导出时逐张量核对了参数。

## 训练与评分项

```bash
python train.py --variant local_geometry --normals --seed 42 --eval-seed 42 --points 1024 --batch-size 24 --epochs 80 --out runs/my_local
python evaluate.py --checkpoint runs/my_local/best.pt --out runs/my_local/test --visualize
```

四组基础消融可运行 `python run_experiments.py --epochs 80`。使用相同配置和 `--resume` 可从本地训练输出的 `last.pt` 恢复。发布权重 `experiments/*/best.pt` 保留验证集选中的模型参数，适用于复测、推理或通过 `--init-checkpoint` 微调。

| 评分项 | 实现与实验依据 |
| --- | --- |
| 数据处理 | `data.py` 读取 XYZ、法向量和部件标签，对完整物体中心化并按最大半径归一化，随后以同一组索引采样输入和标签。保留测试集，从训练和验证中剔除跨集合重复，得到 12,105 / 1,867 / 2,874 个互斥物体。[数据审计](experiments/data_audit.json) |
| 网络与创新 | `model.py` 用共享 1×1 卷积提取逐点特征；最大值与均值池化形成全局特征，物体类别嵌入参与 FiLM 调制和分割头。局部分支在 XYZ 上建静态图，分别聚合最近 8 / 24 个邻点的边特征，以残差融合。输出为 `[B,50,N]`。 |
| 损失与指标 | `train.py` 使用逐点交叉熵，预测限制在已知物体类别的合法部件内。`metrics.py` 先在单个物体内计算合法部件 IoU，空并集取 1；Instance 对物体等权，Class 先在类别内平均，再对 16 类等权。 |
| 法向量与可视化 | 相同训练协议下，基线加入法向量后 Instance mIoU 从 83.57% 升至 84.25%，Class mIoU 从 79.08% 升至 80.33%。旋转增强同步旋转坐标和法向量。模型输出逐点标签，可直接与真值着色对照。[四组消融](作业六_最终综合报告.md) |

共享映射和对称池化使输出随点序同步重排。局部图按坐标建立，近邻截断处遇到等距点时可能出现不同选点。基线参考 PointNet，局部边特征参考 EdgeConv。[PointNet](https://stanford.edu/~rqi/pointnet/) · [Dynamic Graph CNN](https://arxiv.org/abs/1801.07829)
