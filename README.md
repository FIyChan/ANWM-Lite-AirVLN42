# ANWM-Lite-AirVLN42

> ANWM Paper-Lite 在 **AirVLN-16 第 42 分片** 上的最小可运行复现：四帧历史 + 几何投影（FFP）作条件，潜空间扩散（CDiT）做滚动预测，仓库内附小模型权重与逐帧评估结果。

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)
![Status](https://img.shields.io/badge/status-pilot%20experiment-yellow.svg)



## 两条实验路线（paper-reproduction 分支）

本仓库保留轻量实验与官方工程两条路线，避免用不完整的 Lite 实验覆盖原始实现：

| 路线 | 位置 | 用途 |
| --- | --- | --- |
| Lite pilot | 当前仓库根目录 | AirVLN-16 第 42 分片上的轻量训练、滚动预测与指标验证 |
| 官方工程 | `official/ANWM.code` | 通过 Git Submodule 固定引用 ANWM 官方仓库，保留原始模型、数据加载、训练、推理与评估实现 |

**注意：** `official/ANWM.code` 是 Git 子模块，不是复制进本仓库的源码。克隆本分支时请使用 `--recurse-submodules`；已有克隆则执行 `git submodule update --init --recursive`。完整操作说明见 [REPRODUCTION.md](REPRODUCTION.md)。

![结果预览](results_airvln42/window_3.png)

## 目录

- [项目简介](#项目简介)
- [结果](#结果)
- [目录结构](#目录结构)
- [环境准备](#环境准备)
- [快速开始](#快速开始)
- [数据说明](#数据说明)
- [本次设置](#本次设置)
- [已知局限](#已知局限)
- [参考与致谢](#参考与致谢)
- [许可证](#许可证)

## 项目简介

本项目是一份**论文方法的最小化复现（pilot）**，不是完整实现：

- 从官方 `airvln_16-000042.tar` 归档中直接读取两段轨迹（图像、深度、内外参、位姿）；
- 用 4 帧历史图像与点云前向投影（FFP）作为条件，条件向量包含原版 AirVLN 的平移/航向编码；
- 在 128×128 分辨率上先训练一个小 VAE，再用 CDiT（继承自 DiT 的三维条件扩展）做扩散训练；
- 用 25 步扩散采样在留出轨迹上滚动预测 4 帧，并与沿用最后一帧真实输入的基线（hold）逐帧对比。

目标是把「数据接入 → 条件编码 → 训练 → 采样出图 → 指标」这条链路跑通并给出可复现的数值。

## 结果

三个独立起点，每张图自上而下是第 1–4 步，从左到右依次为：起始图像、几何投影、扩散预测、该时刻的仿真真值图像。

| 起点 | 覆盖率 coverage | 本模型 MAE | hold 基线 MAE | 预览 |
| --- | --- | --- | --- | --- |
| window 3 | 0.989 | 0.442 | 0.039 | [`window_3.png`](results_airvln42/window_3.png) |
| window 139 | 0.818 | 0.392 | 0.069 | [`window_139.png`](results_airvln42/window_139.png) |
| window 273 | 0.650 | 0.482 | 0.196 | [`window_273.png`](results_airvln42/window_273.png) |
| **合计** | — | **0.439** | **0.101** | — |

> MAE 在 `[0,1]` 上计算。逐帧明细见 [`metrics.csv`](results_airvln42/metrics.csv)。
>
> 需要直说的一点：在这个小实验里，扩散预测的误差**明显高于**「沿用最后一帧」的 hold 基线。这符合 pilot 的定位——它验证的是数据接入与训练/采样流程能否跑通、条件数值是否与原版一致，而不是预测质量。若要复现论文量级的效果，需要完整数据规模、更长的训练与更大的模型。

## 目录结构

```text
ANWM-Lite-AirVLN42/
├── run_airvln42.py      # 主入口：读官方 tar 分片 → 训练 / 评估 → 出图与指标
├── run.py               # 通用 Paper-Method 流程（QueensCAMP 序列，含 rank/rollout 模式）
├── cdit.py              # CDiT 主干：继承自 DiT，扩展三维空间条件
├── layers.py            # DiT 基础层（PatchEmbed / Attention / Mlp）
├── codec.py             # SmallVAE（可离线预训练）与 StableVAE 封装
├── dataset.py           # 滑窗数据集：先切训练/验证，再在区间内滑窗
├── ffp.py               # 前向投影（Feed-Forward Projection）几何模块
├── geometry.py          # 相机投影与相对动作编码
├── gaussian/            # 高斯扩散：采样循环、损失、时间步重采样
├── config.py            # 分辨率、层数、扩散步数等超参数
└── results_airvln42/    # 三个起点的可视化、metrics.csv 与两份权重
```

## 环境准备

在 Windows + Conda 下验证（示例环境名 `maddpg_uav`）：

```powershell
conda create -n maddpg_uav python=3.10 -y
conda activate maddpg_uav
pip install -r requirements.txt
```

`lpips` 只在 `run.py rank` 模式下用到；只用 `run_airvln42.py` 时可以不装。GPU 可选，CPU 也能跑通（慢很多）。

## 快速开始

在项目目录下运行。训练数据保留在本地，不随仓库分发。

### 复测（用仓库内的权重）

```powershell
conda activate maddpg_uav
python run_airvln42.py --data D:\USTB\Code\data\airvln_16-000042.tar --evaluate-weights results_airvln42 --out my_evaluation
```

`results_airvln42/` 里是本次小模型的权重：`airvln_cdit.pt`（CDiT/EMA）与 `airvln_vae.pt`（小 VAE）。输出目录必须是**不存在**的新目录。

### 从头训练

```powershell
python run_airvln42.py --data D:\USTB\Code\data\airvln_16-000042.tar --out my_training --vae-epochs 5 --epochs 1
```

先训练 5 轮 VAE，再训练 1 轮 CDiT，最后用 25 步扩散采样在留出轨迹上滚动预测 4 帧。

## 数据说明

- 输入应为来自 **EmbodiedCity / ANWM** 的可信原始归档，形如 `airvln_16-000042.tar`，内含 `traj_data.pkl`（`images`、`depth`、`pose`、`point`、`yaw`、`K`）与逐帧 jpg。
- 第 42 分片校验值：`SHA-256 = 34065d4181f50edf43283c28def216e0293103a2753b9856e41079042cfd3715`。
- 数据不随仓库提供，请自行从官方渠道获取并核对校验值。
- 代码用 `pickle` 读取归档内容，仅可对可信来源的归档使用。

## 本次设置

- 683 帧的轨迹用于训练，278 帧的独立轨迹仅供本地验证，两者均来自官方训练名单；
- 图像、深度及内参缩放为 128×128，沿用 Lite 的四帧点云投影；
- 平移和航向条件依据原版 AirVLN 数据加载器：原始 `point`/`yaw`、航向局部坐标、航点系数 3.30、原版 min/max；
- 以 3692 对原始帧对照官方函数，最大条件数值误差小于 `1e-6`——该结果**只验证动作条件**，Lite 的图像缩放与投影取整仍与原版有差异；
- 图像 MAE 在 `[0,1]` 上计算。

## 已知局限

- 单分片、两段轨迹的 pilot，规模远小于论文实验，数值不可与论文直接比较；
- 128×128 分辨率下的缩放与投影取整和原版实现存在差异（见上节）；
- 预测质量目前低于 hold 基线，仅证明流程可跑通；
- 权重只对 `action_convention = airvln16_yaw_local` 且训练轨迹名匹配的检查点有效，否则脚本会主动报错。

## 参考与致谢

- 方法来源：EmbodiedCity **ANWM** 项目 —— <https://github.com/EmbodiedCity/ANWM.code>
- 扩散与 DiT 代码结构：Meta **DiT**（CC BY-NC 4.0）、OpenAI **guided-diffusion / GLIDE / improved-diffusion**（MIT）
- 数据集：EmbodiedCity **AirVLN-16**（请遵循其原始使用条款）
- 第三方组件的具体归属见 [NOTICE.md](NOTICE.md)

## 许可证

本仓库根目录下 Lite 实验代码及相关文件以 **CC BY-NC 4.0**（署名—非商业性使用 4.0 国际）发布，详见 [LICENSE](LICENSE)。\n\n注意：`official/ANWM.code` 是指向上游仓库的 Git 子模块，不属于本仓库根目录许可证覆盖的文件；请遵循上游作者对该仓库规定的使用与分发条件。

这与代码来源保持一致：`cdit.py`、`layers.py`、`gaussian/` 衍生自 Meta DiT（CC BY-NC 4.0，禁止商业使用），因此整个仓库不提供商业使用授权。若需商用，请分别联系相应权利人。第三方组件（OpenAI 扩散代码、`diffusers`、`lpips` 等）仍遵循各自原始许可。
