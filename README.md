
<h2 align="center"> <a href="https://github.com/xzcguren/AIGC/">Rectified Flow Transformers: Exploration on CIFAR-10</a></h2>
<h5 align="center"> 图像生成方向 </h5>



<p align="center">
  <img src="contents/sample_clip_99.gif" alt="CLIP Guided Generation" width="300">
  <img src="contents/sample_99.gif" alt="AdaLN Guided Generation" width="300">
</p>

> 左侧为接入 CLIP 文本特征引导生成的 Rectified Flow 模型效果，右侧为原生 AdaLN 机制控制生成的模型效果。两款模型均在 CIFAR-10 数据集上从头训练。

本项目是一个基于 DiT 架构实现 Rectified Flow，专门针对 CIFAR-10 数据集设计的实践。项目涵盖了从基础架构搭建、多模态条件注入对比、到端侧设备量化推理的完整探索链路。

代码实现轻量，核心逻辑被拆分为模型架构与训练推理脚本，方便阅读与二次开发。

## 🌟 核心特性 

1. **基础算法实现**: 基于 Rectified Flow 范式，通过线性 ODE 轨迹高效连接噪声与真实数据分布。
2. **架构设计**: 采用纯净版 Diffusion Transformer 作为生成骨干网络。
3. **多模态控制对比**: 从底层代码实现并横向对比了三种主流 Conditioning 机制：
    - **AdaLN**: 将标签嵌入映射为缩放因子与平移量，控制 Transformer Block 全局特征。
    - **Cross-Attention**: 将类别标签编码为文本序列上下文，通过交叉注意力引导实现多模态对齐。
    - **CLIP Text Embeddings**: 摒弃硬编码标签，接入 HuggingFace 预训练 CLIP 模型，接受自由文本指导生成。
4. **边缘端性能压测**:
    - 实施 **FP16/BF16/INT8 量化**，大幅压缩模型体积。
    - 实现纯 CPU 环境下的极速推理评测。


# 核心结论

## 不同采样方式对比

在 CIFAR-10 数据集上，不同采样器（Euler, Heun, RK4）与不同采样步数（1步、4步、50步）的生成质量横向对比。


<table>
  <thead>
    <tr>
      <th align="center">Sampling Steps</th>
      <th align="center">Euler</th>
      <th align="center">Heun</th>
      <th align="center">RK4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>1 Step</strong></td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps1_seed42.png" alt="Euler 1 Step">
      </td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps1_seed42_heun.png" alt="Heun 1 Step">
      </td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps1_seed42_rk4.png" alt="RK4 1 Step">
      </td>
    </tr>
    <tr>
      <td align="center"><strong>4 Steps</strong></td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps4_seed42.png" alt="Euler 4 Steps">
      </td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps4_seed42_heun.png" alt="Heun 4 Steps">
      </td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps4_seed42_rk4.png" alt="RK4 4 Steps">
      </td>
    </tr>
    <tr>
      <td align="center"><strong>50 Steps</strong></td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps50_seed42.png" alt="Euler 50 Steps">
      </td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps50_seed42_heun.png" alt="Heun 50 Steps">
      </td>
      <td align="center">
        <img src="contents/generated_3_cfg4.0_steps50_seed42_rk4.png" alt="RK4 50 Steps">
      </td>
    </tr>
  </tbody>
</table>

## 量化模型和加速推理

为了验证模型量化在不同计算环境和不同精度下的实际表现，在同一硬件平台上进行了测试（采样步数: 50，Batch Size: 16）。

测试结果表明：
1. **GPU 加速**: FP16/BF16 在 GPU 上实现了接近 1.9x 的显著加速，且生成质量与 FP32 肉眼无异。
2. **CPU 边缘端部署**: 通过实施 **INT8 动态量化**，在纯 CPU 环境下成功实现了约 21% 的速度提升，有效验证了量化的合理性。

<div align="center">
  <img src="contents/inference_speed_chart.png" style="max-width: 80%; margin-bottom: 20px;" alt="Inference Speed Comparison">
</div>

| 测试环境 (Device) | 模型精度 (Precision) | 推理耗时 (s) | 模型大小 (MB) | 生成图像 (Generated Image) |
| :--- | :---: | :---: | :---: | :---: |
| **GPU (CUDA)** | FP32 (Base) | 2.29 | 53.30 | <img src="contents/compare_1_gpu_fp32_seed1024.png" width="150"> |
| **GPU (CUDA)** | FP16 | 1.19 | 26.68 | <img src="contents/compare_2_gpu_fp16_seed1024.png" width="150"> |
| **GPU (CUDA)** | BF16 | 1.20 | 26.68 | <img src="contents/compare_3_gpu_bf16_seed1024.png" width="150"> |
| **CPU** | FP32 (Base) | 21.69 | 53.30 | <img src="contents/compare_4_cpu_fp32_seed1024.png" width="150"> |
| **CPU** | BF16 | 26.17 | 26.68 | <img src="contents/compare_6_cpu_bf16_seed1024.png" width="150"> |
| **CPU** | **INT8** | **17.09** | **14.82** | <img src="contents/compare_7_cpu_int8_seed1024.png" width="150"> |

> 注：CPU 环境下未专门优化 FP16 算子，脚本中已跳过


## 条件控制机制与生成质量评估

在本项目中，我们从底层实现了三种不同的类别/文本条件注入机制，并在 CIFAR-10 数据集上进行了严格的定量评估。

<div align="center">
  </div>

| 注入机制| FID (↓) | KID (↓) | IS (↑) | 类别控制准确率 (↑) |
| :--- | :---: | :---: | :---: | :---: |
| **AdaLN (Base)** | 27.03 | 0.0053| 9.03 | 94.00% |
| **Cross-Attention** | 27.27 | 0.0057 | 9.15 | 94.78% |
| **CLIP Text Embeddings**| 25.97 | 0.0059 | 9.28 | 94.88% |




# 实验结果复现

## 🛠️ 环境准备

```bash
git clone https://github.com/CharlieLong-S/AIGC
cd AIGC
conda create -n AIGC python=3.10 -y
conda activate AIGC
pip install torch torchvision tqdm transformers torchmetrics 
```


## 🤖 快速启动

模型推理，请执行以下命令:

```bash
python inference.py 
```
模型训练，请执行以下命令:

```bash
python rf.py 
```

### 训练收敛性

为了直观展示训练过程的收敛趋势与稳定性，在下图中记录了原始模型在训练期间的损失下降曲线：

<div align="center">
  <img src="contents/training_loss.svg" style="max-width: 80%;" alt="Training Loss Curve">
</div>
