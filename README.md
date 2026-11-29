# ANWM 统一复现工程

本分支把 Lite 的单分片、小模型实验与官方 ANWM 方法连接为同一条训练、推理链路。默认使用官方 CDiT 实现的小尺寸配置（4 层、128 隐藏维度），官方 Stable Diffusion VAE、官方 FFP、官方 AirVLN 数据集和动作条件。切换 `--model` 可使用官方 S/B/L/XL 配置。旧实验代码及结果仅作为历史基线，不参与新训练。

## 安装

```bash
git clone -b paper-reproduction --recurse-submodules https://github.com/FIyChan/ANWM-Lite-AirVLN42.git
cd ANWM-Lite-AirVLN42
python -m pip install -e "./official/ANWM.code"
```

建议 Python 3.10+ 与匹配 CUDA 的 PyTorch。官方子模块固定在提交 `657a80268505fa9149c4df502e35aa0f5bce11e5`。GPU 训练与推理尚待实际验证。

## 单分片实验（同一套代码）

以下命令可以在 PowerShell 或 Bash 中单行执行，修改 tar 路径。仅使用可信官方数据和权重（包含 pickle）。

```bash
python anwm_run.py prepare --shards /path/to/airvln_16-000042.tar --data data/airvln42 --splits data/pilot_splits --pilot
python anwm_run.py train --data data/airvln42 --splits data/pilot_splits --out results/unified_lite --model Lite --epochs 1 --max-steps 100
python anwm_run.py rollout --data data/airvln42 --splits data/pilot_splits --checkpoint results/unified_lite/unified.pt --out results/unified_eval --model Lite --frames 4 --sample-steps 25
```

prepare 只提取原始 JPEG 和 traj_data.pkl，不缩放图像；请使用新目录避免覆盖数据。--pilot 将两条轨迹按帧数分开，较长训练、较短留出。两者来自官方训练集合，不是论文测试。已解压可省略 --shards。检查点、训练损失和预测/真值/FFP 图片写入独立目录。旧 SmallVAE 权重与新模型不兼容。

## 扩展到官方规模

不使用 --pilot 时，prepare 根据官方 train/test 名单和本地可用轨迹生成交集，必须同时存在训练和测试轨迹。提供更多分片，或使用已解压的数据目录。可切换 --model CDiT-S/2 或 CDiT-XL/2；224×224、4 帧历史、4 个目标、1000 扩散训练步、16 步评估窗口保持一致。单卡默认 FP32，XL 对显存要求很高。统一入口的 rollout 使用官方 EvalDataset 的 delta 和官方采样函数，逐帧更新历史，输出 MAE 与 hold；不是官方 LPIPS/DreamSim/FID 评估协议。

完整官方多 GPU 训练、发布权重与正式评估命令见 [REPRODUCTION.md](REPRODUCTION.md) 和 [上游 README](https://github.com/EmbodiedCity/ANWM.code/tree/657a80268505fa9149c4df502e35aa0f5bce11e5)。

## 代码地图

| 文件 | 作用 |
|---|---|
| anwm_run.py | 唯一推荐的新实验入口：prepare / train / rollout |
| official/ANWM.code/anwm/model.py | 官方 CDiT |
| official/ANWM.code/anwm/data/airvln.py | 官方历史/目标采样、FFP、动作条件、推理 delta |
| official/ANWM.code/anwm/projection.py | 官方投影 |
| official/ANWM.code/anwm/diffusion/ | 官方扩散 |
| official/ANWM.code/anwm/rollout.py | 官方单步生成 |
| run_airvln42.py、run.py 等 | 旧 pilot 源码，仅作历史对照 |
| results_airvln42/ | 原有小模型权重和实验结果 |

当前新入口完成源码接入，尚未执行 GPU 训练或推理。不能宣称已复现论文指标。根目录许可与子模块边界见 LICENSE、NOTICE.md 及 REPRODUCTION.md。
