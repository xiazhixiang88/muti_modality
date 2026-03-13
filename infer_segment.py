import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc
import warnings

# 引入模型定义
from models.seg.csnet import CSNet_ResNet, CSNet
from models.seg.unet import UNet_ResNet
from models.seg.UTAnet import UTANet

warnings.filterwarnings("ignore")

# ========================== 1. 基础配置 ==========================
class Config:
    # 输入图片根目录
    INPUT_ROOT = Path("/11_data/xzx/LNC/data/test_del")
    # 结果输出根目录
    OUTPUT_ROOT = Path("/11_data/xzx/LNC/results/seg/test_del")
    # 权重文件的根目录
    WEIGHTS_ROOT = Path("/11_data/xzx/LNC/results/seg")
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = (256, 256)
    BATCH_SIZE = 8
    NUM_WORKERS = 4
    EXTENSIONS = ('*.jpg', '*.jpeg', '*.png', '*.bmp')

# ========================== 2. 模型注册 ==========================
REGISTERED_DATASETS = ["BUSBRA", "BUSI"]
REGISTERED_ARCHITECTURES = {
    "CSNet_ori":  {"class": CSNet, "folder": "csnet"},
    "CSNet":  {"class": CSNet_ResNet, "folder": "csnet_resnet"},
    "UNet":   {"class": UNet_ResNet,  "folder": "unet_resnet"},
    "UTANet": {"class": UTANet,       "folder": "utanet"},
}

def build_model_zoo():
    model_zoo = []
    for dataset_name in REGISTERED_DATASETS:
        for arch_name, arch_conf in REGISTERED_ARCHITECTURES.items():
            full_model_name = f"{arch_name}_{dataset_name}"
            weight_path = Config.WEIGHTS_ROOT / dataset_name / arch_conf["folder"] / "best_model.pth"
            if weight_path.exists():
                model_zoo.append({
                    "name": full_model_name,
                    "class": arch_conf["class"],
                    "weight": weight_path
                })
    return model_zoo

# ========================== 3. 数据集 (严格对应您的预处理) ==========================
class InferenceDataset(Dataset):
    def __init__(self, root_dir, image_size):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.files = []
        for ext in Config.EXTENSIONS:
            self.files.extend(list(self.root_dir.rglob(ext)))
        self.files = sorted(self.files)
        
        # [Strict] 严格保留您的 Transform 配置
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.0], std=[1.0])  # 此处绝不可动，训练、验证参数就是这样，保持一致
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        
        # [Strict] 严格保留：读取灰度图
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros(self.image_size, dtype=np.uint8)
            
        # [Strict] 严格保留：缩放
        img_resized = cv2.resize(img, self.image_size)
        
        # [Strict] 严格保留：Transform
        # 注意：这里不需要 unsqueeze(0)，因为 DataLoader 会自动加 Batch 维度
        img_tensor = self.transform(img_resized)
        
        # 返回路径字符串以便后续解析
        return img_tensor, str(img_path), img_resized

# ========================== 4. 推理引擎 (严格对应您的后处理) ==========================
def run_single_inference(config_item, dataloader):
    model_name = config_item["name"]
    weight_path = config_item["weight"]
    ModelClass = config_item["class"]
    
    print(f"🚀 [Start] Model: {model_name}")
    save_root = Config.OUTPUT_ROOT / model_name
    
    try:
        model = ModelClass().to(Config.DEVICE)
        model.load_state_dict(torch.load(weight_path, map_location=Config.DEVICE))
        model.eval()
    except Exception as e:
        print(f"❌ Load Error: {e}")
        return

    with torch.no_grad():
        for images, img_paths_str, originals in tqdm(dataloader, desc="   Inferencing"):
            images = images.to(Config.DEVICE)
            outputs = model(images)
            
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            
            # [Strict] 核心逻辑修正：完全移除 Sigmoid，还原您的原始逻辑
            # 您提供的代码是：pred_tensor = output...numpy() -> pred_tensor > 0.5
            # 如果 output 是 logits，这里其实是不对的，但我必须遵从您的代码逻辑
            preds_batch = outputs.detach().cpu().numpy() # [B, 1, H, W]
            originals = originals.numpy()
            
            for i, img_path_str in enumerate(img_paths_str):
                # 1. 还原单张图的数据 (去除 channel 维度)
                # 对应您的: pred_tensor = output.squeeze(0).squeeze(0)...
                pred_tensor = preds_batch[i].squeeze() # shape: (256, 256)
                
                # 2. [Strict] 严格保留：阈值处理 (无Sigmoid)
                pred_mask = (pred_tensor > 0.5).astype(np.uint8) * 255
                
                # 3. 路径与命名解析
                p = Path(img_path_str)
                # 解析层级: .../人名/化疗状态/1.jpg
                # parts[-3] = 人名, parts[-2] = 状态
                if len(p.parts) >= 3:
                    person_name = p.parts[-3]
                    status_name = p.parts[-2]
                else:
                    person_name = "Unknown"
                    status_name = "Unknown"
                
                file_id = p.stem
                
                # 4. 构造保存路径
                final_folder = save_root
                final_folder.mkdir(parents=True, exist_ok=True)
                
                mask_name = f"mask_{person_name}_{status_name}_{file_id}.png"
                overlay_name = f"overlay_{person_name}_{status_name}_{file_id}.png"
                
                # 5. 绘制覆盖图 (Overlay)
                img_gray = originals[i]
                img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
                contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img_rgb, contours, -1, (0, 0, 255), 2)
                
                # 6. 保存
                cv2.imwrite(str(final_folder / mask_name), pred_mask)
                cv2.imwrite(str(final_folder / overlay_name), img_rgb)

    del model
    torch.cuda.empty_cache()
    gc.collect()
    print(f"✅ [Done] {model_name}\n")

# ========================== 5. 主程序 ==========================
if __name__ == "__main__":
    model_zoo = build_model_zoo()
    dataset = InferenceDataset(Config.INPUT_ROOT, Config.IMAGE_SIZE)
    
    # 这里的 batch_size 建议根据显存调整，如果这里报错，请改为 1
    dataloader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)
    
    print(f"📂 处理 {len(dataset)} 张图片...")
    for model_conf in model_zoo:
        run_single_inference(model_conf, dataloader)
    print("🎉 完成")