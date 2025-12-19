import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score

# 1. 数据预处理
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

# 2. 加载数据集
data_dir = 'Q'  # 替换为你数据路径
image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in ['train', 'val']}
dataloaders = {x: DataLoader(image_datasets[x], batch_size=32, shuffle=True, num_workers=0) for x in ['train', 'val']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
class_names = image_datasets['train'].classes
num_classes = len(class_names)

# 3. 输出目录
output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)

# 4. 模型列表
model_configs = {
    'resnet18': models.resnet18,
    'resnet34': models.resnet34,
    'resnet50': models.resnet50
}

# 5. 设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 6. 主训练函数
def train_model(model, model_name, criterion, optimizer, num_epochs=25):
    best_model_wts = model.state_dict()
    best_auc = 0.0
    best_fpr, best_tpr, best_roc_auc = None, None, None

    val_aucs, val_accs, val_precs, val_recalls, val_f1s = [], [], [], [], []

    model_output_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    for epoch in range(num_epochs):
        print(f'{model_name} Epoch {epoch}/{num_epochs - 1}')

        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            running_loss, running_corrects = 0.0, 0
            y_true, y_score = [], []

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                if phase == 'val':
                    y_true.extend(labels.cpu().numpy())
                    if num_classes == 2:
                        y_score.extend(outputs[:, 1].detach().cpu().numpy())
                    else:
                        y_score.extend(torch.softmax(outputs, dim=1).detach().cpu().numpy())

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            if phase == 'val':
                y_true_np = np.array(y_true)

                if num_classes == 2:
                    y_pred = [1 if s > 0.5 else 0 for s in y_score]
                    fpr, tpr, _ = roc_curve(y_true_np, y_score)
                    roc_auc = auc(fpr, tpr)
                else:
                    y_pred = np.argmax(np.array(y_score), axis=1)
                    roc_auc = np.mean([
                        auc(*roc_curve((y_true_np == i).astype(int), np.array(y_score)[:, i])[:2])
                        for i in range(num_classes)
                    ])
                    fpr, tpr, _ = roc_curve((y_true_np == 0).astype(int), np.array(y_score)[:, 0])  # 代表类

                precision = precision_score(y_true_np, y_pred, average='binary' if num_classes == 2 else 'weighted')
                recall = recall_score(y_true_np, y_pred, average='binary' if num_classes == 2 else 'weighted')
                f1 = f1_score(y_true_np, y_pred, average='binary' if num_classes == 2 else 'weighted')
                acc = accuracy_score(y_true_np, y_pred)

                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {acc:.4f} AUC: {roc_auc:.4f} '
                      f'Precision: {precision:.4f} Recall: {recall:.4f} F1: {f1:.4f}')

                val_aucs.append(roc_auc)
                val_accs.append(acc)
                val_precs.append(precision)
                val_recalls.append(recall)
                val_f1s.append(f1)

                if roc_auc > best_auc:
                    best_auc = roc_auc
                    best_model_wts = model.state_dict()
                    best_fpr, best_tpr, best_roc_auc = fpr, tpr, roc_auc

    print(f'{model_name} Best AUC: {best_auc:.4f}')
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), os.path.join(model_output_dir, 'model.pth'))

    return {
        'model': model,
        'fpr': best_fpr,
        'tpr': best_tpr,
        'auc': best_roc_auc,
        'acc': max(val_accs),
        'precision': max(val_precs),
        'recall': max(val_recalls),
        'f1': max(val_f1s)
    }

# 7. 模型训练循环
criterion = nn.CrossEntropyLoss()
roc_data = {}
metric_table = []

for model_name, model_fn in model_configs.items():
    print(f'\nTraining {model_name}...\n')

    model = model_fn(weights='IMAGENET1K_V1')
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    optimizer = optim.SGD(model.fc.parameters(), lr=0.001, momentum=0.9)

    result = train_model(model, model_name, criterion, optimizer, num_epochs=100)

    roc_data[model_name] = (result['fpr'], result['tpr'], result['auc'])

    metric_table.append({
        'Model': model_name,
        'Accuracy': result['acc'],
        'Precision': result['precision'],
        'Recall': result['recall'],
        'F1-score': result['f1'],
        'AUC': result['auc']
    })

# 8. 保存指标表格
df_metrics = pd.DataFrame(metric_table)
df_metrics.to_excel(os.path.join(output_dir, 'model_metrics.xlsx'), index=False)
print(df_metrics)

# 9. 可视化对比柱状图
def plot_metric_bar(df, output_dir):
    plt.figure(figsize=(12, 6))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'AUC']
    for i, metric in enumerate(metrics):
        plt.subplot(1, len(metrics), i + 1)
        sns.barplot(data=df, x='Model', y=metric, palette='viridis')
        plt.ylim(0, 1)
        plt.title(metric)
        plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metric_comparison.png'))
    plt.close()

plot_metric_bar(df_metrics, output_dir)

# 10. 绘制 ROC 比较图
def plot_roc_comparison(roc_data):
    plt.figure(figsize=(8, 6))
    for model_name, (fpr, tpr, roc_auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_dir, 'roc_comparison.png'))
    plt.close()

plot_roc_comparison(roc_data)
