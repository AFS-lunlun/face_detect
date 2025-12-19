import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torchcam.methods import GradCAM
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import cv2
import numpy as np

# 定义数据预处理转换
data_transforms = {
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'display': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])
}

# 加载验证集以获取类别名称
data_dir = 'Q'  # 替换为你的数据集路径
image_datasets = datasets.ImageFolder(os.path.join(data_dir, 'val'), data_transforms['val'])
class_names = image_datasets.classes  # 获取类别名称

# 加载预训练的ResNet34模型并加载微调后的权重
model = models.resnet18(weights=None)
num_classes = len(class_names)  # 使用已定义的class_names
model.fc = nn.Linear(model.fc.in_features, num_classes)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load('output/resnet18/model.pth', map_location=device))
model.to(device)

# 确保模型处于评估模式，但保持梯度计算开启
model.eval()
for param in model.layer4.parameters():
    param.requires_grad = True


def get_gradcam_heatmap(image_path, model, device, transform, display_transform):
    if not os.path.exists(image_path):
        print(f"Image path {image_path} does not exist.")
        return None, None, None, None

    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    raw_img_tensor = display_transform(image)
    raw_img_np = raw_img_tensor.permute(1, 2, 0).numpy()
    raw_img_np = (raw_img_np * 255).astype(np.uint8)

    cam_extractor = GradCAM(model, target_layer=model.layer4[-1])

    out = model(input_tensor)

    activation_maps = cam_extractor(out.squeeze(0).argmax().item(), out)

    if isinstance(activation_maps, (list, tuple)):
        activation_map = activation_maps[0]
    else:
        activation_map = activation_maps

    heatmap = (255 * activation_map.squeeze()).cpu().numpy().astype(np.uint8)
    heatmap_resized = cv2.resize(heatmap, (224, 224))

    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    heatmap_pil = Image.fromarray(heatmap_rgb.astype(np.uint8))
    raw_img_pil = Image.fromarray(raw_img_np.astype(np.uint8))

    heatmap_pil_overlay = heatmap_pil.convert('RGBA')
    raw_img_pil_overlay = raw_img_pil.convert('RGBA')
    heatmap_pil_overlay = Image.blend(raw_img_pil_overlay, heatmap_pil_overlay, alpha=0.5)

    _, predicted = torch.max(out, 1)
    predicted_class = class_names[predicted.item()]

    return heatmap_pil, raw_img_pil, heatmap_pil_overlay, predicted_class


def process_and_save_images(input_dir, output_dir, model, device, transform, display_transform):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                image_path = os.path.join(root, file)
                save_path_prefix = os.path.join(output_dir, os.path.splitext(file)[0])

                heatmap_pil, raw_img_pil, heatmap_pil_overlay, predicted_class = get_gradcam_heatmap(
                    image_path, model, device, transform, display_transform)

                if heatmap_pil is not None and raw_img_pil is not None and heatmap_pil_overlay is not None:
                    # 创建一个空白画布用于放置三个图像
                    combined_image = Image.new('RGB', (224*3, 224), color=(255, 255, 255))
                    combined_image.paste(raw_img_pil, (0, 0))
                    combined_image.paste(heatmap_pil, (224, 0))
                    combined_image.paste(heatmap_pil_overlay, (224*2, 0))

                    # 添加文本标注
                    draw = ImageDraw.Draw(combined_image)
                    try:
                        font = ImageFont.truetype("arial.ttf", 16)  # 尝试加载系统字体
                    except IOError:
                        font = ImageFont.load_default()  # 如果失败则使用默认字体

                    draw.text((10, 10), f'Original', fill=(0, 0, 0), font=font)
                    draw.text((224+10, 10), f'Heatmap', fill=(0, 0, 0), font=font)
                    draw.text((224*2+10, 10), f'Overlay\nPredicted: {predicted_class}', fill=(0, 0, 0), font=font)

                    # 保存合并后的图像
                    combined_image.save(f"{save_path_prefix}_combined_{predicted_class}.png")

                    print(f"Processed and saved images for {file} with prediction: {predicted_class}")


# 使用示例：
input_directory = 'Q/train/F'  # 替换为你的图片所在文件夹路径
output_directory = 'Q/18FR' # 输出图片将保存到此文件夹

process_and_save_images(input_directory, output_directory, model, device, data_transforms['val'],
                        data_transforms['display'])