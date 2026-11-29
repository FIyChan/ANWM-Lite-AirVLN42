# 第三方组件与归属（NOTICE）

本仓库的代码**不是**从零开始写的，其中若干部分衍生自其他开源项目。下表说明各部分的来源与适用许可。仓库整体以 **CC BY-NC 4.0** 发布（见 [LICENSE](LICENSE)），但下列第三方组件仍遵循其各自的原始许可。

## 衍生代码

| 路径 | 上游来源 | 许可 | 说明 |
| --- | --- | --- | --- |
| `cdit.py`、`layers.py` | [facebookresearch/DiT](https://github.com/facebookresearch/DiT) | CC BY-NC 4.0 | 继承自 DiT 的主干与基础层，扩展三维空间条件（`x_supervised` 交叉注意力） |
| `gaussian/` | [facebookresearch/DiT](https://github.com/facebookresearch/DiT) 的 `diffusion/` 目录 | CC BY-NC 4.0 | 文件头保留了 Meta 的版权声明；DiT 版本又整理自下列 OpenAI 仓库 |
| ↳ 其底层来源 | [openai/glide-text2im](https://github.com/openai/glide-text2im)、[openai/guided-diffusion](https://github.com/openai/guided-diffusion)、[openai/improved-diffusion](https://github.com/openai/improved-diffusion) | MIT | 高斯扩散的采样、损失与时间步重采样实现 |
| `codec.py` 中的 `StableVAE` | [huggingface/diffusers](https://github.com/huggingface/diffusers) `AutoencoderKL` | Apache-2.0 | 仅封装调用，权重从 `stabilityai/sd-vae-ft-ema` 按需下载，遵循其原始模型许可 |
| `run.py` 的 `rank` 模式 | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity)（`lpips`） | BSD-2-Clause | 候选路径排序指标 |

> 「CC BY-NC 4.0」即 Attribution-NonCommercial 4.0 International：允许共享与演绎，但**禁止商业性使用**，且须署名。由于上表前两项是本仓库的核心代码，**整个仓库不提供商业使用授权**。如需商用，请分别联系 Meta、OpenAI 及本仓库作者取得授权。

## 方法与数据

| 对象 | 来源 | 说明 |
| --- | --- | --- |
| 方法（ANWM / Paper-Lite） | [EmbodiedCity/ANWM.code](https://github.com/EmbodiedCity/ANWM.code) | 参考其论文实现思路；该仓库根目录未见明确许可证。已有 cdit.py 主体与上游 model.py 基本一致（主要替换基础层导入），其 ANWM 扩展部分的再分发权限需向原作者确认；本仓库的许可证不能替代上游授权。新版仅复用仓库既有代码并新增本地数据及训练入口，不引入官方工程子模块 |
| 数据集 AirVLN-16 | EmbodiedCity / ANWM 数据集 | 数据**不随本仓库分发**；使用者需自行从官方渠道获取并遵循其使用条款 |
| 条件编码约定 | 原版 AirVLN 数据加载器 | 平移/航向的归一化系数与 min/max 沿用原版，用于与官方数值对齐 |

## 本仓库原创部分

`anwm_run.py`、`airvln_data.py`、`run_airvln42.py`、`dataset.py`、`ffp.py`、`geometry.py`、`config.py`、`README.md` 及 `results_airvln42/` 中的权重与图表为本仓库作者所写 / 生成，同样以 CC BY-NC 4.0 发布。

## 联系方式

如需商业授权或其他许可安排，请通过 GitHub Issue 或仓库主页所示方式联系作者。
