from flask import Flask, render_template, jsonify, request
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import base64
import io

app = Flask(__name__)

# 1. 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 2. 定义模型 (输出通道 4)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Conv2d(in_channels=3, out_channels=4, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x_conv = self.conv(x)
        x_relu = self.relu(x_conv)
        x_pool = self.pool(x_relu)
        return x_conv, x_pool


# 3. 初始化模型并预加载图片
model = SimpleCNN().to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# 4. 解析图片成网页可用的 Base64 字符串
def pil_to_base64(img):
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


# 加载原图用于展示
# 【注意】如果你的图片和 app.py 同级，请把 "static/flower.jpg" 改为 "flower.jpg"
try:
    original_image_pil = Image.open("static/flower.jpg").convert("RGB")
except FileNotFoundError:
    # 如果没找到 static 下的，尝试找同级的
    original_image_pil = Image.open("flower.jpg").convert("RGB")

original_base64 = pil_to_base64(original_image_pil)
input_tensor = transform(original_image_pil).unsqueeze(0).to(device)

# 预先计算卷积和池化结果
with torch.no_grad():
    conv_feature_maps, pool_feature_maps = model(input_tensor)


# 5. 数据转图片的辅助函数
def tensor_to_base64(tensor, index):
    feature_map = tensor[0, index, :, :].cpu().numpy()
    feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min() + 1e-8)
    img = Image.fromarray((feature_map * 255).astype(np.uint8))
    return pil_to_base64(img)


# ================= 网页路由 =================

@app.route('/')
def index():
    # 把原图传给网页
    return render_template('index.html', original_image=original_base64)


@app.route('/get_layer_image', methods=['POST'])
def get_layer_image():
    data = request.get_json()
    layer_type = data.get('layer')
    channel_index = data.get('index')

    image_b64 = ""
    if layer_type == 'conv':
        image_b64 = tensor_to_base64(conv_feature_maps, channel_index)
    elif layer_type == 'pool':
        image_b64 = tensor_to_base64(pool_feature_maps, channel_index)

    return jsonify({'image': image_b64})


# ================= 新增：获取全部图片接口 =================
@app.route('/get_all_images', methods=['POST'])
def get_all_images():
    all_images = {'conv': [], 'pool': []}
    for i in range(4):
        all_images['conv'].append(tensor_to_base64(conv_feature_maps, i))
        all_images['pool'].append(tensor_to_base64(pool_feature_maps, i))
    return jsonify(all_images)


if __name__ == '__main__':
    app.run(debug=True, port=5000)