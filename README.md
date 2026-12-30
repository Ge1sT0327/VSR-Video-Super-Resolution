# Video Super-Resolution (VSR) — 基于深度学习的 4× 视频超分辨率重建

![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.10-ee4c2c?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-4x%20Video%20SR-3498db)
![Dataset](https://img.shields.io/badge/Dataset-Vimeo--90K-2ecc71)
![License](https://img.shields.io/badge/License-MIT-green)

本项目使用 PyTorch 完整实现并系统对比了三种代表性深度学习**视频超分辨率 (4× VSR)** 架构——**光流对齐双向循环 (BasicVSR)**、**时空 3D 卷积 (3D CNN Early Fusion)** 与 **双向循环神经网络 (ConvLSTM)**，并额外拓展了面向长视频 / 流式场景的**滑动窗口与状态传递推理**方案。

---

## 1. 模型对比与核心设计

所有模型均采用 **Charbonnier Loss**、**Adam 优化器**、**Cosine / Multi-Phase 学习率调度**、**梯度裁剪 (`max_norm=3.0`)** 与**全局残差学习**（在插值上采样基础上预测高频细节）：

| 模型 | 架构路线 | 参数量 | 核心特点 |
| :--- | :--- | :---: | :--- |
| **`basicvsr_light`** | 轻量光流对齐 + 双向传播 (`BasicVSR`) | **0.44M** (441,525) | 显式运动补偿，帧对齐精准，长轮次收敛优势明显 |
| **`vsr_3dcnn`** | Early Fusion + 时空 3D 卷积 | **0.44M** (436,483) | 结构简洁、推理速度快，适合低延迟场景 |
| **`vsr_convlstm`** | 双向 ConvLSTM 时序建模 | **0.53M** (533,027) | 隐式建模长期时序依赖，无需显式光流估计 |

---

## 2. 实验结果

### 2.1 Vimeo-90K 完整训练对比（30 Epochs, 4× SR）

在 Vimeo-90K Septuplet 数据集（7 帧/序列，Cosine 学习率调度 `2e-4 → 1e-7`）上的完整验证结果（原始逐轮日志见 [`results_full/`](results_full/)）：

| 模型 | 参数量 | Epoch 1 PSNR / SSIM | Epoch 30 PSNR | Epoch 30 SSIM | Final Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`basicvsr_light`** | 0.44M | 29.96 dB / 0.8966 | **31.30 dB** | **0.9166** | **0.014014** |
| **`vsr_3dcnn`** | 0.44M | 30.01 dB / 0.8974 | 30.95 dB | 0.9110 | 0.014344 |
| **`vsr_convlstm`** | 0.53M | 29.87 dB / 0.8949 | 30.93 dB | 0.9106 | 0.014438 |

> 完整 30 Epoch 收敛后，`BasicVSR-Light` 凭借光流对齐与双向特征传播，在同等参数规模下比 3D CNN 和 ConvLSTM 高出 **+0.35 ~ +0.37 dB PSNR** 与 **+0.0056 ~ +0.0060 SSIM**。

#### 训练收敛曲线

![Training Curves](results_full/figures/A_training_curves.png)

| PSNR & SSIM 对比 | 学习率调度与 PSNR 收敛 |
| :---: | :---: |
| ![PSNR and SSIM Curves](results_full/figures/C_ssim_curves.png) | ![LR vs PSNR](results_full/figures/B_lr_vs_psnr.png) |

#### 超分视觉效果对比（LR / Bicubic / SR / HR）

**BasicVSR-Light (`results_full/report_images/basicvsr_light_seq0.png`)**
![BasicVSR Visual Comparison](results_full/report_images/basicvsr_light_seq0.png)

**3D CNN (`results_full/report_images/vsr_3dcnn_seq0.png`)**
![3D CNN Visual Comparison](results_full/report_images/vsr_3dcnn_seq0.png)

### 2.2 长视频 / 流式处理拓展 (`inference_long.py`)

针对仅用 7 帧窗口训练的模型直接处理 30+ 帧长视频时的显存瓶颈，项目实现了**朴素滑动窗口**与**跨窗口状态传递滑动窗口**两种流式推理策略（显存复杂度 $O(\text{window\_size})$），在 30 帧测试序列上较 Bicubic 基线稳定提升 **+0.79 dB**（详见 [`results/experiment/experiment_report.txt`](results/experiment/experiment_report.txt)）。

---

## 3. 项目结构

```text
VSR-Video-Super-Resolution/
├── models/
│   ├── __init__.py          # 模型工厂 create_model()
│   ├── basicvsr.py          # BasicVSR / BasicVSRLight (光流对齐 + 双向传播)
│   ├── vsr_3dcnn.py         # VSR3DCNN (Early Fusion + 3D 卷积)
│   └── vsr_convlstm.py      # VSRConvLSTM (双向 ConvLSTM 时序建模)
├── data/
│   ├── __init__.py
│   └── dataset.py           # TinyDataset / Vimeo90KDataset / VideoTestDataset (VID4, UDM10)
├── utils/
│   ├── __init__.py
│   ├── common.py            # PSNR / SSIM、光流 warp、对比图生成、设备检测
│   └── visualize.py         # 训练曲线、模型对比、效率与长视频分析可视化
├── results/                 # 快速验证报告与实验汇总
├── results_full/            # 30-Epoch Vimeo-90K 完整日志、训练曲线与视觉对比图
├── train.py                 # 统一训练脚本 (支持 AMP、多阶段 LR、断点续训)
├── evaluate.py              # 多模型统一评估与对比报告
├── inference.py             # 单序列 / 文件夹 / 演示推理
├── inference_long.py        # 长视频滑动窗口与状态传递对比实验
├── run_experiment.py        # 一键运行完整实验 / 消融实验
├── run_all.sh               # 本地批量运行脚本
├── setup_autodl.sh          # AutoDL 环境初始化脚本
├── run_autodl.sh            # AutoDL 完整训练启动脚本
├── requirements.txt
└── LICENSE
```

---

## 4. 快速开始

### 4.1 环境安装

```bash
git clone https://github.com/Ge1sT0327/VSR-Video-Super-Resolution.git
cd VSR-Video-Super-Resolution
pip install -r requirements.txt
```

### 4.2 一键运行实验

```bash
# 快速流程验证 (合成数据, 2 epochs)
python run_experiment.py --mode quick

# 标准验证 (合成数据, 5 epochs)
python run_experiment.py --mode standard

# 完整 Vimeo-90K 实验 (30 epochs)
python run_experiment.py --mode full --epochs 30 --vimeo_root /path/to/vimeo_septuplet

# 50 Epoch 三阶段学习率调度实验
python run_experiment.py --mode full --epochs 50 --lr_schedule multi_phase --vimeo_root /path/to/vimeo_septuplet
```

### 4.3 单独训练与断点续训

```bash
# 训练 BasicVSR-Light / 3D CNN / ConvLSTM
python train.py --model basicvsr_light --dataset vimeo --vimeo_root /path/to/vimeo_septuplet --epochs 30
python train.py --model vsr_3dcnn --dataset vimeo --vimeo_root /path/to/vimeo_septuplet --epochs 30
python train.py --model vsr_convlstm --dataset vimeo --vimeo_root /path/to/vimeo_septuplet --epochs 30

# 从检查点恢复训练
python train.py --model basicvsr_light --epochs 50 --lr_schedule multi_phase --resume results/basicvsr_light/checkpoint_epoch30.pth
```

### 4.4 评估、推理与可视化

```bash
# 多模型对比评估
python evaluate.py \
  --model_paths results/basicvsr_light/best_model.pth results/vsr_3dcnn/best_model.pth \
  --model_types basicvsr_light vsr_3dcnn

# 图像帧目录或合成演示推理
python inference.py --model_path results/basicvsr_light/best_model.pth --model_type basicvsr_light

# 长视频流式推理对比 (朴素滑动窗口 vs 状态传递)
python inference_long.py --model_type basicvsr_light --model_path results/basicvsr_light/best_model.pth --num_frames 30

# 从训练日志重新生成训练曲线图
python -m utils.visualize --results_root results_full --save_root results_full/figures
```

---

## 5. 参考文献

1. Chan, K. C. K., Wang, X., Yu, K., Dong, C., & Loy, C. C. (2021). *BasicVSR: The Search for Essential Components in Video Super-Resolution and Beyond.* CVPR.
2. Shi, W., et al. (2016). *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network.* CVPR.
3. Wang, X., Chan, K. C. K., Yu, K., Dong, C., & Loy, C. C. (2019). *EDVR: Video Restoration with Enhanced Deformable Convolutional Networks.* CVPRW.
4. Xue, T., Chen, B., Wu, J., Wei, D., & Freeman, W. T. (2019). *Video Enhancement with Task-Oriented Flow.* IJCV (Vimeo-90K).

---

## 6. License

本项目基于 [MIT License](LICENSE) 开源。
