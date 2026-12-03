# ANWM Paper-Lite · AirVLN-16 第 42 分片

从项目目录运行。训练数据保留在自己的电脑上。项目使用 PyTorch、NumPy 和 Pillow，在 Windows 的 maddpg_uav 环境验证。

## 查看已生成的结果

results_airvln42/window_3.png、window_139.png、window_273.png 对应三个独立起点，每张从上到下是第 1 至 4 步。从左到右为起始图像、几何投影、扩散预测、对应时刻的仿真真值图像。逐帧指标在 metrics.csv，hold_mae 是沿用最后一张真实输入的基线。两份 .pt 是本次小模型的权重。

## 复测

```powershell
conda activate maddpg_uav
python run_airvln42.py --data D:\USTB\Code\data\airvln_16-000042.tar --evaluate-weights results_airvln42 --out my_evaluation
```

## 从头训练

```powershell
python run_airvln42.py --data D:\USTB\Code\data\airvln_16-000042.tar --out my_training --vae-epochs 5 --epochs 1
```

输出请选新的目录。输入应为来自 EmbodiedCity/ANWM-Dataset 的可信原始归档。第 42 分片校验值 SHA-256 为 34065d4181f50edf43283c28def216e0293103a2753b9856e41079042cfd3715。

## 本次设置

683 帧的轨迹用于训练，278 帧的独立轨迹仅供本地验证。两者均来自官方训练名单。图像、深度及内参缩放为 128×128，沿用 Lite 的四帧点云投影。平移和航向条件依据原版 AirVLN 数据加载器，使用原始 point/yaw、航向局部坐标、航点系数 3.30 及原版 min/max。以 3692 对原始帧对照官方函数，最大条件数值误差小于 0.000001。该结果只验证动作条件。Lite 的图像缩放和投影取整仍与原版有差异。

从头在训练轨迹上训练小 VAE 五轮、CDiT 一轮，每个历史窗口随机抽取一个目标，最后用 25 步扩散采样在留出轨迹滚动预测四帧。图像 MAE 在 [0,1] 上计算。这是检查数据接入和训练流程的小实验。源码参考 https://github.com/EmbodiedCity/ANWM.code 。

