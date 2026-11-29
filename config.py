# 数据集参数
image_size = 128
history_frames = 4
target_frames = 1
residual_size = 32  # 在小图上学习颜色残差，投影仍使用原训练分辨率

# CDiT 参数
hidden_size = 128
num_layers = 4
num_heads = 4
patch_size = 2

# 扩散模型参数
diffusion_steps = 1000
sample_steps = 50

# 训练参数
batch_size = 1
learning_rate = 1e-4

# 数据保存路径
data_dir = "data"
output_dir = "outputs"
