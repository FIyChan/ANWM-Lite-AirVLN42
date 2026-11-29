# ANWM-Lite-AirVLN42

面向无人机世界模型的学习与小规模复现实验。参考 [ANWM 论文](https://arxiv.org/abs/2512.21887)，使用历史 RGB-D、动作条件、FFP 几何先验、VAE 和 CDiT 潜空间扩散预测未来图像。

**本仓库源码独立运行，不需要克隆官方 ANWM 工程，不使用 Git 子模块。** GitHub 默认分支 Download ZIP 包含全部项目源码及已有 pilot 结果。数据与第三方预训练 VAE 权重需另行获取。

## 1. 安装

在 Windows PowerShell 或 Linux 终端进入解压后的目录：

```bash
conda create -n anwm python=3.10 -y
conda activate anwm
# GPU 用户先安装与 CUDA 匹配的 PyTorch，再执行：
pip install -r requirements.txt
python anwm_run.py --help
python anwm_run.py smoke
```

smoke 使用随机合成张量，检查训练前向和反向传播，不需要数据或网络下载（依赖已安装时），不代表模型效果。

## 2. 新版本训练

从 [官方数据集](https://huggingface.co/datasets/EmbodiedCity/ANWM-Dataset) 获取可信的 AirVLN 分片，例如 airvln_16-000042.tar。请修改下面的数据路径；所有命令均为单行。

```bash
python anwm_run.py prepare --shards airvln_16-000042.tar --data data/airvln42 --splits data/pilot_splits
python anwm_run.py train --data data/airvln42 --splits data/pilot_splits --out results/unified_lite --model Lite --size 224 --max-steps 100
python anwm_run.py rollout --data data/airvln42 --splits data/pilot_splits --checkpoint results/unified_lite/unified.pt --out results/unified_eval --frames 4 --sample-steps 25
```

默认自动下载 Stable Diffusion VAE 权重，训练时冻结 VAE；可用 --vae 指定本地模型目录或兼容 SmallVAE 权重。第一次使用需要联网获取权重；建议 GPU 训练。输出目录必须为新目录。prepare 只提取原始 JPEG 和轨迹元数据；只使用可信数据（pickle 不安全）。已解压数据可省略 --shards。多分片可在 --shards 后列出多个 tar。默认按完整轨迹划分留出集，非官方测试协议；可提供自己取得的官方 train/test 名单（--train-list / --test-list），自动匹配本地可用轨迹。

## 3. 模型规模

| 模型 | 深度 | 隐藏维度 | 主干注意力头 |
|---|---:|---:|---:|
| Lite | 4 | 128 | 4 |
| CDiT-S/2 | 12 | 384 | 6 |
| CDiT-B/2 | 12 | 768 | 12 |
| CDiT-L/2 | 24 | 1024 | 16 |
| CDiT-XL/2 | 28 | 1152 | 16 |

默认 224×224、4 历史帧、每次训练 4 个目标、1000 扩散训练步、250 默认采样步。小 GPU 可尝试 --size 128，先运行 smoke，再进行少量训练；XL 单卡 FP32 的显存需求很高，不能保证普通 GPU 可运行。

## 4. 源码学习顺序

| 文件 | 内容 |
|---|---|
| anwm_run.py | 统一入口：prepare / train / rollout / smoke |
| airvln_data.py | 数据接入、划分、滑窗、多目标采样、动作条件 |
| ffp.py | 历史 RGB-D 点云融合、目标位姿投影、Z-buffer |
| codec.py | VAE 编解码、冻结、潜空间缩放 |
| cdit.py / layers.py | CDiT、AdaLN、注意力、条件融合 |
| gaussian/ | 高斯扩散、损失与采样 |
| results_airvln42/ | 原有权重、图像和指标 |
| run_airvln42.py / run.py | 历史 pilot 入口（保留旧权重兼容性） |

## 5. 复现边界

新流程复用已有本地模块，增加原始分辨率 FFP、4 目标条件训练、官方风格的动作归一化和滚动 delta、预训练 VAE 及配置化模型。FFP 像素取整、图像预处理及单卡训练实现仍可能与官方不同；评估是 MAE / hold，不是论文 LPIPS、DreamSim、FID。旧模型和旧 VAE 与新版默认模型不兼容。新入口尚未进行真实数据 GPU 训练或推理验证。

历史 pilot 的真实记录和原有复测方法见 [docs/pilot.md](docs/pilot.md)。历史模型误差高于 hold 基线，不应视作论文效果复现。完整论文结果需使用官方数据规模、检查点和评估协议。

## 6. 来源与使用许可

研究方法参考 [ANWM](https://github.com/EmbodiedCity/ANWM.code)、[DiT](https://github.com/facebookresearch/DiT) 及相关扩散实现。保留已有 NOTICE 和 LICENSE，新增本地训练脚本不要求官方工程。上游 ANWM 根目录未见明确许可证，已有 CDiT 衍生代码的授权仍需向原作者确认；本仓库的许可不自动授予第三方代码或权重的再分发权限。学习用途亦应遵循各来源条款。
