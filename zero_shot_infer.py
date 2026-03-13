import os
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path
from conch.open_clip_custom import create_model_from_pretrained

# ======================
# 1. 类别定义 (必须与训练时 ImageFolder 的字母顺序绝对一致！)
# ======================
CLASSES = [
    'Background_Noise', # 标签 0
    'Lesion_Tissue',    # 标签 1
    'Normal_Tissue'     # 标签 2
]

# ======================
# 2. 路径配置 (请根据你的实际路径修改)
# ======================
# 你要测试的 Patch 所在文件夹（里面可以有子文件夹，代码会自动递归寻找图片）
INPUT_PATCH_DIR = "/11_data/xzx/LNC/data/zero_shot_test/my_data/patches" 

# 之前训练好的 3分类 MLP 权重路径
MLP_WEIGHT_PATH = "/11_data/xzx/LNC/data/zero_shot_test/tiger_3class_filter.pth"

# 分拣结果保存的根目录
SAVE_ROOT = "/11_data/xzx/LNC/data/zero_shot_test/Tiger2mydata_results"

# ======================
# 3. 分类模型架构 (保持与训练时绝对一致)
# ======================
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

# ======================
# 4. 自定义推理数据集 (只返回图片 Tensor 和 原始物理路径)
# ======================
class InferencePatchDataset(Dataset):
    def __init__(self, img_dir, preprocess):
        self.preprocess = preprocess
        self.img_paths = []
        
        # 递归寻找所有常见格式的图片
        valid_exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
        for file_path in Path(img_dir).rglob('*'):
            if file_path.suffix.lower() in valid_exts:
                self.img_paths.append(str(file_path))
                
        print(f"📦 共发现 {len(self.img_paths)} 张待测试 Patch。")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        try:
            image = Image.open(path).convert('RGB')
            tensor = self.preprocess(image)
        except Exception as e:
            # 防御性编程：如果有坏图，返回一个全零张量，后续可筛掉
            print(f"\n⚠️ 读取图片失败: {path}, 错误: {e}")
            tensor = torch.zeros((3, 224, 224))
            
        return tensor, path

# ======================
# 5. 主推理与自动分拣流程
# ======================
def main():
    device = torch.device('cuda:7' if torch.cuda.is_available() else 'cpu')
    
    # --- A. 创建输出文件夹 ---
    for c in CLASSES:
        os.makedirs(os.path.join(SAVE_ROOT, c), exist_ok=True)
    
    # --- B. 加载 CONCH ---
    print("🚀 加载 CONCH 模型...")
    conch_model, preprocess = create_model_from_pretrained(
        model_cfg='conch_ViT-B-16',
        checkpoint_path='/11_data/xzx/LNC/CLAM/checkpoints/conch/pytorch_model.bin'
    )
    conch_model = conch_model.to(device).eval()
    
    # --- C. 加载你训练好的 3分类 MLP ---
    print("🧠 加载 MLP 分类器权重...")
    mlp_model = MLPClassifier(input_dim=512, num_classes=3).to(device)
    mlp_model.load_state_dict(torch.load(MLP_WEIGHT_PATH, map_location=device))
    mlp_model.eval()
    
    # --- D. 准备 DataLoader ---
    dataset = InferencePatchDataset(INPUT_PATCH_DIR, preprocess)
    if len(dataset) == 0:
        print("❌ 没找到图片，请检查 INPUT_PATCH_DIR 路径是否正确！")
        return
        
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=8)
    
    # --- E. 批量推理与物理拷贝 ---
    print("⚡ 开始极速推理与分拣...")
    
    # 统计数据
    counts = {c: 0 for c in CLASSES}
    
    with torch.no_grad():
        for images, paths in tqdm(loader, desc="处理进度"):
            images = images.to(device)
            
            # 1. CONCH 提取特征并归一化
            features = conch_model.encode_image(images)
            features = F.normalize(features, dim=-1)
            
            # 2. MLP 进行预测
            logits = mlp_model(features)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            # 3. 物理拷贝图片到对应文件夹
            for idx, pred_class_idx in enumerate(preds):
                src_path = paths[idx]
                class_name = CLASSES[pred_class_idx]
                
                # 提取原文件名，拷贝到目标文件夹
                file_name = os.path.basename(src_path)
                dst_path = os.path.join(SAVE_ROOT, class_name, file_name)
                
                # 使用 shutil.copy 高效拷贝文件 (保留原图)
                shutil.copy(src_path, dst_path)
                
                counts[class_name] += 1
                
    # --- F. 输出汇总报告 ---
    print("\n" + "="*40)
    print("✅ 测试与分拣完成！结果汇总：")
    print("="*40)
    for c in CLASSES:
        print(f"📁 {c}: {counts[c]} 张")
    print(f"\n查看结果请前往 👉: {SAVE_ROOT}")

if __name__ == '__main__':
    main()