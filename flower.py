# import torch
# import torch.nn as nn
# import torchvision.transforms as transforms
# from PIL import Image
# import matplotlib.pyplot as plt
# import numpy as np
#
# # 1. 设置设备
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # 2. 图片路径
# image_path = "static/flower.jpg"
#
# # 3. 预处理
# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# ])
#
# # 4. 读取图片
# try:
#     image = Image.open(image_path).convert("RGB")
#     input_tensor = transform(image).unsqueeze(0).to(device)
#     print(f"✅ 图片加载成功，输入尺寸: {input_tensor.shape}")
# except FileNotFoundError:
#     print(f"❌ 错误：找不到图片 {image_path}，请检查路径和文件名！")
#     exit()
#
#
# # 5. 定义模型 (输出通道改为 4，正好输出4张图)
# class-soybean SimpleCNN(nn.Module):
#     def __init__(self):
#         super(SimpleCNN, self).__init__()
#         self.conv = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
#         self.relu = nn.ReLU()
#         self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
#
#     def forward(self, x):
#         x_conv = self.conv(x)  # 卷积后的原始数据
#         x_relu = self.relu(x_conv)  # 激活
#         x_pool = self.pool(x_relu)  # 池化
#         return x_conv, x_pool
#
#
# # 6. 推理
# model = SimpleCNN().to(device)
# model.eval()
# with torch.no_grad():
#     conv_output, pool_output = model(input_tensor)
#
# print(f"卷积后尺寸: {conv_output.shape}")
# print(f"池化后尺寸: {pool_output.shape}")
#
#
# # ================= 7. 定制化可视化界面 (核心修改) =================
#
# def visualize_comparison(original_img, conv_tensor, pool_tensor):
#     # 将 Tensor 转回 CPU 并转为 numpy 数组
#     conv_tensor = conv_tensor.squeeze(0).cpu()
#     pool_tensor = pool_tensor.squeeze(0).cpu()
#
#     num_channels = conv_tensor.shape[0]  # 这里是 4
#
#     # 准备原图数据：反归一化，让原图颜色正常
#     original_np = original_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
#     # 反归一化公式
#     mean = np.array([0.485, 0.456, 0.406])
#     std = np.array([0.229, 0.224, 0.225])
#     original_np = std * original_np + mean
#     original_np = np.clip(original_np, 0, 1)  # 限制像素值在0-1
#
#     # 创建大画布：行数 = 1(原图) + 1(卷积) + 1(池化) = 3行，列数 = 4列
#     fig, axes = plt.subplots(3, 8, figsize=(20, 12))
#
#     #第 0 行：放原图
#     # 原图占满第一行的所有4列空间
#     for i in range(8):
#         axes[0, i].imshow(original_np)
#         axes[0, i].axis('off')
#         if i == 0:
#             axes[0, i].set_title("Original Image (Input)", fontsize=14, fontweight='bold')
#         else:
#             axes[0, i].set_title("")  # 其他列标题留空
#
#     #第 1 行：放卷积特征图
#     for i in range(8):
#         feature_map = conv_tensor[i, :, :].numpy()
#         # 归一化到 0-1 方便显示
#         feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min() + 1e-8)
#
#         axes[1, i].imshow(feature_map, cmap='viridis')  # 使用热力图颜色
#         axes[1, i].axis('off')
#         if i == 0:
#             axes[1, i].set_title("Convolution Output (224x224)", fontsize=14, fontweight='bold')
#         else:
#             axes[1, i].set_title(f"Channel {i + 1}")
#
#     #第 2 行：放池化特征图
#     for i in range(8):
#         feature_map = pool_tensor[i, :, :].numpy()
#         feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min() + 1e-8)
#
#         axes[2, i].imshow(feature_map, cmap='viridis')
#         axes[2, i].axis('off')
#         if i == 0:
#             axes[2, i].set_title("Pooling Output (112x112)", fontsize=14, fontweight='bold')
#
#     # 调整子图间距
#     plt.subplots_adjust(wspace=0.05, hspace=0.2)
#     plt.show()


# 执行展示
# visualize_comparison(input_tensor, conv_output, pool_output)

import torch  # 📝 导入 PyTorch 核心库，用于张量运算和神经网络
import torch.nn as nn  # 📝 导入神经网络模块，用于构建卷积层、池化层
import torchvision.transforms as transforms  # 📝 导入图像预处理工具，用于把图片转成模型能读的数字矩阵
from PIL import Image  # 📝 导入 Python 图像处理库，用于读取图片文件
import matplotlib.pyplot as plt  # 📝 导入绘图库，用于画出我们最终看到的对比图
import numpy as np  # 📝 导入数值计算库，用于处理矩阵数据（特征图归一化）

# 1. 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 📝 检查电脑有没有显卡。有就用 GPU 加速，没有就用 CPU。

# 2. 图片路径
image_path = "static/flower.jpg"  # 📝 定义你图片的文件名。请确保这个文件和 python 代码在同一个文件夹下。

# 3. 预处理
transform = transforms.Compose([  # 📝 把几个图像处理步骤打包成一个流程
    transforms.Resize((224, 224)),  # 📝 1. 不管图片原来多大，强行拉伸/压缩成 224x224 像素的正方形
    transforms.ToTensor(),  # 📝 2. 把图片像素 (0-255) 转换成计算机能算的 Tensor 张量 (0-1 的浮点数)，并调整通道顺序
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # 📝 3. 数据标准化。把像素值变成符合正态分布的数值（这是深度学习模型训练的惯用操作，能让模型更快收敛）
])

# 4. 读取图片
try:
    image = Image.open(image_path).convert("RGB")  # 📝 用 PIL 打开图片，强制转为 RGB 3通道模式（防止有些图片有透明通道导致报错）
    input_tensor = transform(image).unsqueeze(0).to(
        device)  # 📝 经过上面的预处理转成 Tensor，然后加一个 batch 维度（[C, H, W] -> [1, C, H, W]），再搬到显卡/CPU上
    print(f"✅ 图片加载成功，输入尺寸: {input_tensor.shape}")  # 📝 打印提示信息，显示输入给神经网络的矩阵形状
except FileNotFoundError:  # 📝 捕获找不到文件的错误
    print(f"❌ 错误：找不到图片 {image_path}，请检查路径和文件名！")  # 📝 报错提示
    exit()  # 📝 遇到致命错误，直接终止程序


# 5. 定义模型 (输出通道改为 4，正好输出4张图)
class SimpleCNN(nn.Module):  # 📝 继承 PyTorch 的神经网络基类，自定义我们的简单模型
    def __init__(self):  # 📝 类的初始化函数，在这里定义模型里有哪些层
        super(SimpleCNN, self).__init__()  # 📝 调用父类的初始化（必须写，否则 PyTorch 无法正常使用这个网络）
        self.conv = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3,
                              padding=1)  # 📝 【核心】卷积层：输入3通道(RGB)，输出4通道(4个特征图)。卷积核3x3，padding=1保证输出尺寸和输入一样大(224x224)
        self.relu = nn.ReLU()  # 📝 激活函数 ReLU，把卷积结果里的负数全变成0，保留正数。增加非线性。
        self.pool = nn.MaxPool2d(kernel_size=2,
                                 stride=2)  # 📝 【核心】最大池化层：在 2x2 的小方块里取最大值。stride=2 代表每走2步，这会让图片的宽和高直接砍半（224 -> 112）

    def forward(self, x):  # 📝 定义数据在网络中流动的路径（前向传播）
        x_conv = self.conv(x)  # 📝 第一步：输入图片 x 穿过卷积层，得到卷积结果
        x_relu = self.relu(x_conv)  # 📝 第二步：穿过 ReLU 激活函数
        x_pool = self.pool(x_relu)  # 📝 第三步：穿过池化层，得到压缩后的结果
        return x_conv, x_pool  # 📝 把卷积后的特征和池化后的特征**一起返回**，方便后面画对比图


# 6. 推理
model = SimpleCNN().to(device)  # 📝 实例化上面写的模型，并把它搬到指定的设备（GPU/CPU）上
model.eval()  # 📝 开启推理/评估模式。告诉模型“现在不用学东西了，权重锁死，只管跑一遍”
with torch.no_grad():  # 📝 关闭梯度计算。推理时不需要算反向传播，这能省很多内存并加速运行
    conv_output, pool_output = model(input_tensor)  # 📝 把我们刚才处理好的图片数据喂给模型，拿到两个输出结果

print(f"卷积后尺寸: {conv_output.shape}")  # 📝 打印卷积结果形状，预期是 [1, 4, 224, 224]
print(f"池化后尺寸: {pool_output.shape}")  # 📝 打印池化结果形状，预期是 [1, 4, 112, 112]


# ================= 7. 定制化可视化界面 (核心修改) =================

def visualize_comparison(original_img, conv_tensor, pool_tensor):  # 📝 定义一个画图函数，接收原图、卷积结果、池化结果三个参数
    # 将 Tensor 转回 CPU 并转为 numpy 数组
    conv_tensor = conv_tensor.squeeze(0).cpu()  # 📝 把卷积结果的 batch 维度去掉 ([1,4,224,224] -> [4,224,224])，并搬回 CPU 内存
    pool_tensor = pool_tensor.squeeze(0).cpu()  # 📝 同上，去掉池化结果的 batch 维度

    num_channels = conv_tensor.shape[0]  # 📝 获取通道数（这里是 4），用于后续循环

    # 准备原图数据：反归一化，让原图颜色正常
    original_np = original_img.squeeze(0).permute(1, 2,
                                                  0).cpu().numpy()  # 📝 去掉原图 batch 维度 -> 把通道从 [C,H,W] 变成 [H,W,C] (方便画图库显示) -> 转成 numpy
    mean = np.array([0.485, 0.456, 0.406])  # 📝 定义之前标准化用的均值
    std = np.array([0.229, 0.224, 0.225])  # 📝 定义之前标准化用的标准差
    original_np = std * original_np + mean  # 📝 反向操作：把刚才标准化减去的均值和除以的标准差恢复回来，让图片变回肉眼看的正常颜色
    original_np = np.clip(original_np, 0, 1)  # 📝 限制像素值在 0-1 之间（防止某些像素计算越界变成纯黑或纯白）

    # 创建大画布：行数 = 1(原图) + 1(卷积) + 1(池化) = 3行，列数 = 4列
    fig, axes = plt.subplots(3, 8, figsize=(20, 12))  # 📝 创建 3行 4列 的网格画布，总图片尺寸设定为 20x12 英寸

    # --- 第 0 行：放原图 ---
    # 原图占满第一行的所有4列空间
    for i in range(8):  # 📝 循环 4 次（因为是 4 列）
        axes[0, i].imshow(original_np)  # 📝 在网格的 (第0行, 第i列) 这个位置画上原图
        axes[0, i].axis('off')  # 📝 隐藏该图片的 X/Y 坐标轴刻度线，让图更干净
        if i == 0:  # 📝 如果是第 1 列 (索引为0)
            axes[0, i].set_title("Original Image (Input)", fontsize=14, fontweight='bold')  # 📝 写一个大标题：原图
        else:  # 📝 其他列 (2,3,4)
            axes[0, i].set_title("")  # 📝 标题留空，不重复写

    # --- 第 1 行：放卷积特征图 ---
    for i in range(8):  # 📝 循环 4 次，读取 4 个卷积通道
        feature_map = conv_tensor[i, :, :].numpy()  # 📝 取出第 i 个通道的所有像素数据 (2D矩阵) 并转成 numpy
        # 归一化到 0-1 方便显示
        feature_map = (feature_map - feature_map.min()) / (
                    feature_map.max() - feature_map.min() + 1e-8)  # 📝 把特征图的数值缩放到 0~1 之间。加 1e-8 是为了防止除以 0 导致程序崩溃。

        axes[1, i].imshow(feature_map,
                          cmap='viridis')  # 📝 在第 1 行画这张特征图。cmap='viridis' 表示使用蓝-黄-绿热力图颜色方案（数据越大越黄亮，越小越蓝暗）。
        axes[1, i].axis('off')  # 📝 隐藏坐标轴
        if i == 0:  # 📝 如果是第一列
            axes[1, i].set_title("Convolution Output (224x224)", fontsize=14, fontweight='bold')  # 📝 标题：卷积层输出 + 尺寸
        else:  # 📝 其他列
            axes[1, i].set_title(f"Channel {i + 1}")  # 📝 标题写上通道编号 (Channel 1, 2, 3, 4)

    # --- 第 2 行：放池化特征图 ---
    for i in range(8):  # 📝 循环 4 次，读取池化后的 4 个特征通道
        feature_map = pool_tensor[i, :, :].numpy()  # 📝 取出池化层的第 i 个通道
        feature_map = (feature_map - feature_map.min()) / (
                    feature_map.max() - feature_map.min() + 1e-8)  # 📝 同样缩放到 0~1 显示

        axes[2, i].imshow(feature_map, cmap='viridis')  # 📝 在第 2 行画池化特征图
        axes[2, i].axis('off')  # 📝 隐藏坐标轴
        if i == 0:  # 📝 如果是第一列
            axes[2, i].set_title("Pooling Output (112x112)", fontsize=14,
                                 fontweight='bold')  # 📝 标题：池化层输出 + 尺寸（注意这里尺寸变一半了！）

    # 调整子图间距
    plt.subplots_adjust(wspace=0.05, hspace=0.2)  # 📝 wspace 调整横向子图的间距，hspace 调整纵向子图间距，让排列更紧凑美观
    plt.show()  # 📝 最终渲染并弹出一个窗口显示你画的图！


# 执行展示
visualize_comparison(input_tensor, conv_output, pool_output)  # 📝 调用上面定义的函数，把读好的图、卷积结果、池化结果传进去开始画图。