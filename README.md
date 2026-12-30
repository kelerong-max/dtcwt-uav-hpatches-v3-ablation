# DTCWT UAV HPatches V3 Ablation

独立于原 V3 项目的实验仓库。源码基于 V3 原始包复制，原文件保持不改。

## 统一评估协议

`evaluate_unified.py` 对齐昨天的 HPatches full-image benchmark：

- sequence-level train/validation split，`val_ratio=0.2`，`split_seed=42`
- 原图坐标 `topk=1000`
- coordinate-space NMS 半径 `4` 像素
- repeatability、matching score、MMA@1/3/5/10

V3 原始 `evaluate.py` 的 NMS 半径以 stride-4 网格为单位，不能用于这个协议，因此统一评估单独实现。

## score×confidence

```powershell
python evaluate_unified.py --data <HPatches> --ckpt <checkpoint> `
  --split val --score-mode score_x_confidence --out results/confidence
```

`score` 模式保持原始 V3 推理。`score_x_confidence` 使用：

```text
final_score = detector_score * confidence
```

## 三组权重消融

`ablation_configs.json` 包含基线和三组单因素消融：

| 配置 | desc_weight | geom_weight | conf_weight |
|---|---:|---:|---:|
| baseline | 0.2 | 0.25 | 0.1 |
| descriptor_focus | 0.4 | 0.25 | 0.1 |
| geometry_focus | 0.2 | 0.5 | 0.1 |
| confidence_focus | 0.2 | 0.25 | 0.2 |

Windows PowerShell：

```powershell
.\run_ablation.ps1 -Data D:\path\to\HPatches `
  -Epochs 20 -OutputRoot .\ablation_results
```

训练命令使用 torchvision 的 ImageNet `--pretrained` 初始化。每组都会生成 `unified_score` 和 `unified_score_x_confidence` 两套结果。

## 复现依赖

```powershell
pip install -r requirements.txt
python -m unittest -v test_v3.py
```
