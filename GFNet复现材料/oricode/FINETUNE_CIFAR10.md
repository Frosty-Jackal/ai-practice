# GFNet-Ti CIFAR-10 微调指南

本指南介绍如何使用预训练的GFNet-Ti模型在CIFAR-10数据集上进行微调。

## 准备工作

1. 确保你已经下载了预训练权重文件 `gfnet-ti.pth`，并将其放在项目根目录下。
2. 确保你已经安装了所有依赖：
   ```bash
   pip install torch torchvision timm
   ```

## 运行微调

### 方法1：使用脚本文件

#### Windows
直接运行 `run_finetune.bat` 文件：
```bash
run_finetune.bat
```

#### Linux/Mac
首先赋予脚本执行权限：
```bash
chmod +x run_finetune.sh
```
然后运行脚本：
```bash
./run_finetune.sh
```

### 方法2：手动运行命令

```bash
python finetune_cifar10.py \
    --arch gfnet-ti \
    --input-size 32 \
    --batch-size 128 \
    --epochs 100 \
    --lr 5e-4 \
    --weight-decay 0.05 \
    --smoothing 0.1 \
    --reprob 0.25 \
    --data-path ./data \
    --output_dir ./logs/gfnet-ti-cifar10 \
    --finetune ./gfnet-ti.pth \
    --device cuda
```

## 参数说明

- `--arch`: 模型架构（默认：gfnet-ti）
- `--input-size`: 输入图像尺寸（默认：32，CIFAR-10的标准尺寸）
- `--batch-size`: 批次大小（默认：128）
- `--epochs`: 训练轮数（默认：100）
- `--lr`: 学习率（默认：5e-4）
- `--weight-decay`: 权重衰减（默认：0.05）
- `--smoothing`: 标签平滑（默认：0.1）
- `--reprob`: 随机擦除概率（默认：0.25）
- `--data-path`: 数据集存储路径（默认：./data）
- `--output_dir`: 模型保存路径（默认：./logs/gfnet-ti-cifar10）
- `--finetune`: 预训练权重文件路径（默认：./gfnet-ti.pth）
- `--device`: 训练设备（默认：cuda）

## 输出结果

训练过程中，模型会自动保存到 `./logs/gfnet-ti-cifar10` 目录下，包含：
- 模型权重
- 优化器状态
- 学习率调度器状态
- 训练参数

## 预期结果

在CIFAR-10数据集上微调GFNet-Ti模型，预期可以达到约90%以上的准确率。

## 注意事项

1. 第一次运行时，脚本会自动下载CIFAR-10数据集到 `./data` 目录。
2. 确保你的GPU有足够的显存（建议至少4GB）。
3. 你可以根据需要调整学习率、批次大小等超参数。