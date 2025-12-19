from yoloface import face_analysis
import cv2
import os
import shutil

# 初始化人脸分析实例
face = face_analysis()

# 设置边距比例或固定像素值
margin_ratio = 0.4  # 边距为原框大小的40%

# 定义输入和输出文件夹路径
input_folder = 'data/val/Abnormal'  # 替换为你的输入文件夹路径
output_folder = 'data/val/Abnormal_faces'  # 输出文件夹路径

# 创建输出文件夹（如果不存在）
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 遍历输入文件夹中的所有文件
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):  # 确保只处理图像文件
        image_path = os.path.join(input_folder, filename)

        # 加载图片
        img = cv2.imread(image_path)

        if img is None:
            print(f"Failed to load image {image_path}. Skipping.")
            continue

        # 检测人脸
        _, boxes, _ = face.face_detection(image_path=image_path, model='full')

        # 如果没有检测到人脸，跳过该图片
        if not boxes:
            print(f"No faces detected in {filename}. Skipping.")
            continue

        # 对于每个检测到的人脸框，进行裁剪并保存
        for i, box in enumerate(boxes):
            # 获取边界框坐标
            x, y, w, h = box

            # 计算边距（基于比例）
            margin_w = int(w * margin_ratio)
            margin_h = int(h * margin_ratio)

            # 调整裁剪区域，添加边距
            x_start = max(x - margin_w, 0)  # 确保不越界
            y_start = max(y - margin_h, 0)  # 确保不越界
            x_end = min(x + w + margin_w, img.shape[1])  # 确保不越界
            y_end = min(y + h + margin_h, img.shape[0])  # 确保不越界

            # 裁剪人脸部分
            face_image = img[y_start:y_end, x_start:x_end]

            # 构建新的文件名，确保不同人脸不会覆盖
            base_name, ext = os.path.splitext(filename)
            output_filename = f"{base_name}_face_{i}{ext}"
            output_path = os.path.join(output_folder, output_filename)

            # 保存裁剪后的人脸图片
            cv2.imwrite(output_path, face_image)
            print(f'Saved {output_filename}')

print('All faces have been cropped with added margins and saved.')