# DTCWT UAV HPatches V3 — ResNet18 改进版

这是基于 kelerong-max/dtcwt-uav-hpatches main 分支（上一轮已阅读的 V2.4 核心源码，commit 29cc852）编写的**独立覆盖包**。由于当前环境无法直接克隆原 GitHub 仓库，未修改远端分支，不包含原始 Git 历史、旧版说明、数据集和权重。可以独立运行 V3，也可以复制到原仓库根目录，先备份同名文件。

## 1. 改进内容
- ResNet18 截断骨干：Stem + Layer1/2/3，默认 3 stages；Layer4/分类头不使用。可选择 `--stages 2` 降低计算成本。
- 多尺度视觉特征：每个保留阶段经过 1×1 投影至 64 通道，在 Layer1 的 stride-4 网格上融合为 128 通道。
- DTCWT：默认三层六方向复小波幅值，使用每尺度归一化和跨尺度稳定性（最小/平均响应）；使用局部方向分散度衡量多方向结构；低频分支通过卷积生成上下文门控。
- 结构置信度引导残差门控：RGB 特征保留为残差主路，小波特征经过通道投影、学习门控与空间置信度调制后融合。置信度使用伪标签辅助监督，并非标定过的概率。
- 伪标签改为多尺度强度、跨尺度稳定性、方向分散度结合的局部极大点；用已知单应矩阵检查另一图像中附近是否有对应候选，重叠区内不一致的候选不作为负例。重叠区外保留单图候选。
- InfoNCE 对应描述子、加权 BCE 检测/置信度损失、双向几何一致性、稀疏性、峰值性、局部竞争和可微 NMS 正则项全部实现。
- 训练、评估、可视化共用像素中心坐标（stride-4 网格对应 x=4j+1.5、y=4i+1.5）、一致的描述子采样和硬 NMS。
- HPatches 按序列划分训练/验证，默认按 i/v 类型分层 80/20、随机种子 42，避免图像对泄漏。若需严格论文测试，请使用额外独立测试集。原版曾整库训练/评估，因此新旧指标不可直接对照。
- 仍输出 stride-4 检测图和 128 维描述子图，**尚未实现独立亚像素偏移头**。方向稳定性、门控、各权重是待验证的初始方案，不保证性能提升。

## 2. 文件列表
| 文件 | 作用 |
| --- | --- |
| model.py | ResNetVisual、DTCWTStructure、DTCWTFeatureNet |
| geometry.py | 坐标网格、单应变换、特征采样、一致硬 NMS |
| losses.py | 配对伪标签及完整训练损失 |
| hpatches.py | 数据集、尺寸变换、可复现序列划分 |
| train_hpatches.py | V3 主训练入口、验证与最佳/最新检查点 |
| evaluate.py | NMS 特征提取，余弦双向匹配，评价 |
| visualize.py | 匹配可视化 |
| test_v3.py | CPU 单元及 forward/backward 测试 |
| requirements.txt | 依赖 |
| README_V3.md | 本说明 |

旧版 train.py 仅为原型脚本，不建议用于 V3。V2.x 权重与本架构不兼容，必须重新训练；只可以使用 torchvision 官方 ResNet18 ImageNet 初始化。

## 3. 安装和测试

建议使用已经配置好 CUDA 的独立 PyTorch 环境（torch 2.x、匹配版本的 torchvision）。如果尚未安装，请按 PyTorch 官方安装方式选择与你的 CUDA 对应的 torch/torchvision 版本。避免覆盖已有工作环境。

```bash
pip install pytorch_wavelets PyWavelets Pillow numpy
python -m unittest -v test_v3.py
```

也可用 requirements.txt 在新环境安装：

```bash
pip install -r requirements.txt
```

前向测试（不下载权重）：

```bash
python -c "import torch; from model import DTCWTFeatureNet; m=DTCWTFeatureNet().eval(); x=torch.rand(1,3,256,256); print({k:tuple(v.shape) for k,v in m(x).items()})"
```

预期 score(confidence/prior/stability/diversity) 为 [1,1,64,64]，desc 为 [1,128,64,64]，orientation_energy 为 [1,6,64,64]。

## 4. 数据结构

data 路径指向包含 HPatches 序列的文件夹（不是仅某一张图像）：

```text
HPatches/
  i_.../
    1.ppm
    2.ppm
    ...
    6.ppm
    H_1_2
    ...
    H_1_6
  v_.../
    ...
```

## 5. 训练

Linux 路径示例，替换为自己数据集的实际位置（Windows 也支持直接填写带引号的路径）：

```bash
python train_hpatches.py --data "/path/to/HPatches" --epochs 20 --batch 2 --size 256 --stages 3 --pretrained --out dtcwt_hpatches_v3.pt
```

若网络不能下载 ImageNet 权重，删除 `--pretrained` 参数，即随机初始化 ResNet18，其他逻辑相同。显存不足可用 `--batch 1` 或 `--stages 2`。训练过程中输出各主要损失、平均伪标签数与验证指标；按验证 matching_accuracy 保存最佳权重，另保存 `*_last.pt`。

自备不重叠的训练和验证序列根路径时：

```bash
python train_hpatches.py --data "/path/to/train" --val-data "/path/to/val" --epochs 20 --batch 2 --pretrained --out dtcwt_hpatches_v3.pt
```

原版常用的 --geom-weight、--sparse-weight、--peak-weight、--competition-weight、--dnms-weight、--dnms-temperature 均保留。新增 --conf-weight、--desc-weight、--pseudo-geo-radius、--stages 等参数。可执行 `python train_hpatches.py --help` 查看。

## 6. 评估与可视化

默认验证集重用训练时保存的序列划分配置；若用户指定独立验证数据根，必须将 --data 指向独立验证目录，默认使用其中所有序列。

```bash
python evaluate.py --data "/path/to/HPatches" --ckpt dtcwt_hpatches_v3.pt --topk 500 --tol 3 --nms-radius 1
python visualize.py --data "/path/to/HPatches" --ckpt dtcwt_hpatches_v3.pt --pair 0 --topk 200 --out matches_v3.jpg
```

- repeatability：可见参考点中距离最近目标点小于 tol 的比例，按有效图像对平均。
- matching_accuracy：可见参考点中正确且双向匹配的比例，按有效图像对平均。
- mutual_precision：在可见双向候选匹配中，正确匹配所占比例（全体有效点汇总）。
- mean_points：两幅图像平均检测点数。NMS 后可能小于 topk，这比强行补满背景点更合理。
- 绿色正确匹配，红色错误的双向匹配；加 --show-nonmutual 可显示灰色非双向候选。
- 可用 `--split all` 明确评估整库（含训练序列，不作为独立验证结果）。

## 7. 验证状态与注意事项

本覆盖包已对所有 8 个 Python 文件进行 Python AST 解析/compileall 静态检查。当前生成环境缺少 torch、torchvision 和 pytorch_wavelets，运行单元测试时在 import torch 阶段停止；未进行真实前向/反向传播、CUDA 或 HPatches 训练。请先在目标环境执行 test_v3.py。在训练初期观察 pseudo/img 是否接近 0、loss 是否有限以及 matching_accuracy 是否正常变化，并据此调整伪标签阈值、伪标签邻域和损失权重。

不建议未经测试直接覆盖远端 main 分支。推荐在新分支（例如 feature/resnet18-dtcwt-v3）中验证后，再提交或合并。
