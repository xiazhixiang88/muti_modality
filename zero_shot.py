import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from conch.open_clip_custom import create_model_from_pretrained

# --------------------------
# 特征提取模块 (适配单一标签)
# --------------------------
def extract_features(model, loader, device):
    model.eval()
    features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="提取 CONCH 特征"):
            images = images.to(device)
            emb = model.encode_image(images)
            emb = F.normalize(emb, dim=-1) # L2归一化
            features.append(emb.cpu())
            all_labels.append(labels)

    return torch.cat(features), torch.cat(all_labels)

# --------------------------
# 分类头 (保持原架构，输出变为3类)
# --------------------------
class MLPClassifier(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_classes=3, dropout_rate=0.3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.layers(x)

# --------------------------
# 训练与评估模块
# --------------------------
def train_and_save(X_train, y_train, X_test, y_test, num_classes, class_names, device, save_name, epochs=200, lr=1e-4):
    model = MLPClassifier(input_dim=512, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    test_ds = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    best_acc = 0.0
    best_preds = []
    best_labels = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # 验证阶段
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                logits = model(x)
                preds = torch.argmax(logits, dim=1)
                all_preds.append(preds.cpu())
                all_labels.append(y.cpu())

        all_preds = torch.cat(all_preds).numpy()
        all_labels = torch.cat(all_labels).numpy()
        acc = accuracy_score(all_labels, all_preds)

        # 保存最优模型
        if acc > best_acc:
            best_acc = acc
            best_preds = all_preds
            best_labels = all_labels
            torch.save(model.state_dict(), save_name)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:3d} | Loss {train_loss:.4f} | Test Acc {acc:.4f} | Best {best_acc:.4f}")

    print(f"\n💾 最优模型已保存：{save_name}")
    
    # 直接在函数内打印最终的详细报告
    print("\n" + "="*60)
    print("📊 最优测试集评估报告")
    print("="*60)
    print(f"Overall Accuracy: {best_acc:.4f}\n")
    print(classification_report(best_labels, best_preds, target_names=class_names))

# --------------------------
# 主函数
# --------------------------
def main():
    device = torch.device('cuda:7' if torch.cuda.is_available() else 'cpu')

    # 1. 加载 CONCH 模型
    print("🚀 加载 CONCH 模型...")
    model, preprocess = create_model_from_pretrained(
        model_cfg='conch_ViT-B-16',
        checkpoint_path='/11_data/xzx/LNC/CLAM/checkpoints/conch/pytorch_model.bin'
    )
    model = model.to(device).eval()

    # 2. 加载数据集 (ImageFolder 会自动根据文件夹名称进行分类)
    # ⚠️ 请修改这里的 data_dir 为你上一步生成的 patch_dataset 的路径
    data_dir = '/11_data/xzx/LNC/data/zero_shot_test/Tiger' 
    
    print(f"\n📁 正在从 {data_dir} 加载数据...")
    dataset = ImageFolder(root=data_dir, transform=preprocess)
    class_names = dataset.classes  # 自动获取 ['Background_Noise', 'Lesion_Tissue', 'Normal_Tissue'] 
    num_classes = len(class_names)
    print(f"✅ 发现 {len(dataset)} 张图片，类别映射: {dataset.class_to_idx}")

    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

    # 3. 提取特征
    print("\n📌 开始提取图像特征...")
    features, labels = extract_features(model, loader, device)

    # 4. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"数据划分完毕：训练集 {len(X_train)} 样本，测试集 {len(X_test)} 样本。")

    # 5. 训练并保存模型
    print("\n📌 启动三分类 MLP 训练...")
    save_path = "/11_data/xzx/LNC/data/zero_shot_test/tiger_3class_filter.pth"
    
    train_and_save(
        X_train=X_train, 
        y_train=y_train, 
        X_test=X_test, 
        y_test=y_test,
        num_classes=num_classes, 
        class_names=class_names,
        device=device,
        save_name=save_path,
        epochs=100,  # 提取好特征后，MLP 训练极快，100 个 epoch 足够收敛
        lr=1e-4
    )

if __name__ == '__main__':
    main()