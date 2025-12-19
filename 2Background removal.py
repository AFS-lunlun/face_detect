import os
import torch
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 指定输入和输出文件夹路径
input_folder = '正常面容'  # 替换为您的输入文件夹路径
output_folder = 'Q/T'  # 替换为您想要保存结果的文件夹路径

# 如果输出文件夹不存在，则创建它
os.makedirs(output_folder, exist_ok=True)

# 加载预训练的DeepLabV3模型
model = models.segmentation.deeplabv3_resnet101(pretrained=True).eval()

# 定义数据转换，包括Resize和CenterCrop
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

display_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor()
])

# 获取输入文件夹中的所有图像文件（这里假设都是JPG格式）
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.png'))]

for image_file in image_files:
    input_image_path = os.path.join(input_folder, image_file)

    # 加载和预处理输入图像
    input_image = Image.open(input_image_path).convert('RGB')
    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0)  # 创建一个batch维度

    # 为显示准备一张未归一化的图像
    display_tensor = display_transform(input_image)
    display_img = display_tensor.permute(1, 2, 0).numpy()  # 转换回numpy数组并调整维度顺序
    display_img = (display_img * 255).astype(np.uint8)

    # 推理
    with torch.no_grad():
        output = model(input_batch)['out'][0]
    output_predictions = output.argmax(0)

    # 创建二值掩码，假设类别15为人脸（具体类别号取决于使用的模型）
    mask = output_predictions.byte().cpu().numpy()
    mask = mask == 15  # 将人脸部分设置为True，请根据实际情况调整类别号

    # 应用掩码到原始图像上
    masked_img = np.zeros_like(display_img)
    masked_img[mask] = display_img[mask]

    # 创建PIL图像对象并保存
    masked_pil_image = Image.fromarray(masked_img)
    output_image_path = os.path.join(output_folder, image_file)
    masked_pil_image.save(output_image_path)

    print(f"Processed and saved {image_file}")

print("Batch processing completed.")