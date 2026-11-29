# ANWM 官方工程复现路线

> 本文档对应 `paper-reproduction` 分支。目标是把 Lite pilot 与 ANWM 官方工程分开管理，先验证官方推理链路，再决定是否进行完整训练。这里不把 Lite 的结果称为论文复现结果。

## 1. 工程组织

- 仓库根目录：保留原有 `ANWM-Lite-AirVLN42` 轻量实验，包含小型 CDiT、当前 VAE、AirVLN42 数据读取与 pilot 结果。
- `official/ANWM.code`：Git Submodule，固定指向官方仓库 `EmbodiedCity/ANWM.code` 的提交 `657a80268505fa9149c4df502e35aa0f5bce11e5`。
- Lite 的权重、指标和可视化不会被覆盖。

官方子模块采用固定提交引用，目的是保留原作者的源码与版本边界；不要把 Lite 文件直接覆盖到官方目录，也不要把官方源码误认为本仓库自行实现。

## 2. 克隆

推荐首次克隆时初始化子模块：

```bash
git clone --branch paper-reproduction --recurse-submodules https://github.com/FIyChan/ANWM-Lite-AirVLN42.git
cd ANWM-Lite-AirVLN42
```

如果已经克隆了仓库：

```bash
git checkout paper-reproduction
git submodule update --init --recursive
```

检查官方代码是否正确检出：

```bash
git submodule status
```

应看到 `official/ANWM.code` 对应固定的上游提交。

## 3. 环境准备

官方工程要求 Python 3.9 或更新版本，并且需要与本机 CUDA 匹配的 PyTorch。建议先安装对应 CUDA 版本的 PyTorch，再安装项目依赖。

```bash
cd official/ANWM.code
python -m pip install -e ".[metrics]"
python scripts/check_environment.py --component metrics --verify-imports
```

如果只做模型推理和基础验证，可先按官方环境检查脚本提示安装必需依赖；LPIPS、DreamSim、FID 等评估依赖按需安装。

## 4. 数据准备

官方训练入口使用的是**解压后的 AirVLN-16 轨迹目录**，不是 Lite 的 `run_airvln42.py --data xxx.tar` 参数格式。

官方数据说明与预处理 notebook 位于子模块：

- `data/README.md`
- `data/preprocessing/Data_preprocessing_airvln_16.ipynb`
- `data/splits/airvln_16/`

从 Hugging Face 获取官方数据集后，按官方说明解压到 `data/airvln_16/`。Linux 示例：

```bash
huggingface-cli download EmbodiedCity/ANWM-Dataset --repo-type dataset --local-dir data/airvln_16_shards
mkdir -p data/airvln_16
for f in data/airvln_16_shards/airvln_16-*.tar; do
  tar -xf "$f" -C data/airvln_16
done
```

Windows PowerShell 可使用：

```powershell
huggingface-cli download EmbodiedCity/ANWM-Dataset --repo-type dataset --local-dir data/airvln_16_shards
New-Item -ItemType Directory -Force data/airvln_16 | Out-Null
Get-ChildItem data/airvln_16_shards/airvln_16-*.tar | ForEach-Object {
    tar -xf $_.FullName -C data/airvln_16
}
```

数据预处理、目录结构和 split 文件必须以子模块中的官方说明为准。原始 RGB-D 数据体积较大，不放入 Git 仓库。

## 5. 推荐验证顺序

### 第一步：环境检查

在 `official/ANWM.code` 目录下执行：

```bash
python scripts/check_environment.py --component metrics --verify-imports
```

### 第二步：下载官方权重

官方 README 给出的检查点下载方式：

```bash
huggingface-cli download EmbodiedCity/ANWM 0200000.pth.tar \
  --local-dir logs/anwm_cdit_airvln/checkpoints
```

### 第三步：先跑官方推理，不急着重新训练

```bash
torchrun --standalone --nproc_per_node=1 infer.py \
  --exp config/anwm.yaml \
  --ckp 0200000 \
  --datasets airvln_16 \
  --eval_type rollout \
  --rollout_fps_values 1,4
```

同时生成 Ground Truth 对照：

```bash
torchrun --standalone --nproc_per_node=1 infer.py \
  --exp config/anwm.yaml \
  --datasets airvln_16 \
  --eval_type rollout \
  --rollout_fps_values 1,4 \
  --gt 1
```

### 第四步：运行官方评估

```bash
python evaluate.py \
  --datasets airvln_16 \
  --gt_dir outputs/inference/gt \
  --exp_dir outputs/inference/anwm \
  --eval_types rollout \
  --rollout_fps_values 1,4
```

评估指标包括 LPIPS、DreamSim 和 FID。具体参数和输出路径以官方脚本为准。

### 第五步：再考虑从头训练

官方发布配置为 CDiT-XL/2，图像分辨率 224×224、4 帧历史、16 步预测，官方 README 说明发布训练使用 6 张 GPU：

```bash
torchrun --standalone --nproc_per_node=6 train.py \
  --config config/anwm.yaml \
  --global-seed 0 \
  --bfloat16 1 \
  --torch-compile 1
```

这不是 Lite 的单卡小规模训练。完整训练需要官方规模的数据、足够的 GPU 显存与训练时间；不要把单分片 pilot 的训练轮次与官方 200,000-step 检查点等同。

## 6. Lite 与官方工程的边界

| 项目 | 根目录 Lite | 官方子模块 |
| --- | --- | --- |
| 数据输入 | AirVLN42 单分片 tar | 解压后的官方 AirVLN-16 轨迹目录 |
| 图像尺寸 | 128×128 | 224×224 |
| VAE | 当前小型 VAE / 可选 StableVAE 封装 | 预训练 Stable Diffusion VAE |
| CDiT | 4 层、隐藏维度 128 | CDiT-XL/2 |
| 预测方式 | 当前 pilot 的滚动验证流程 | 官方 16 步长时域生成与 rollout |
| 评估 | MAE、coverage、hold 基线 | 官方 LPIPS、DreamSim、FID 等 |

两套结果不可直接横向比较，除非数据划分、预处理、预测时间点和指标实现完全一致。

## 7. 当前复现状态

- [x] 保留 Lite pilot 源码、权重和结果。
- [x] 在独立分支固定引用官方 ANWM 源码提交。
- [ ] 初始化子模块并完成官方依赖检查。
- [ ] 准备完整官方数据及 split。
- [ ] 用官方预训练权重跑通推理。
- [ ] 复现官方评估指标。
- [ ] 在资源允许时尝试完整训练。

**当前状态：官方源码接入已完成；完整数据、推理和训练尚未在本机验证。** 在完成后续验证之前，不宣称已完成论文完整复现。

## 8. 上游来源与许可边界

- 官方工程：<https://github.com/EmbodiedCity/ANWM.code>
- 固定提交：`657a80268505fa9149c4df502e35aa0f5bce11e5`
- 论文：<https://arxiv.org/abs/2512.21887>

官方工程以 Git Submodule 形式引用，不将上游文件复制到本仓库。上游仓库当前未在根目录提供独立的 LICENSE 文件；使用、修改和再分发上游代码前，请确认作者公布的许可条件。根目录的 CC BY-NC 4.0 不自动扩展到该子模块。
