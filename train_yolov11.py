# from ultralytics import YOLO
# import os
# import warnings
# warnings.filterwarnings('ignore')  # 屏蔽无关警告

# # 1. 数据集配置文件路径（填你刚创建的yaml文件路径）
# DATA_YAML = "/11_data/xzx/LNC/configs/ultrasound_tumor.yaml"
# # 2. 设备选择（0=GPU，-1=CPU，有GPU优先用0）
# DEVICE = 0
# # 3. 训练参数（根据你的数据集大小调整）
# EPOCHS = 100  # 小数据集（<200张）设80-150，大数据集（>500张）设50-100
# BATCH_SIZE = 32  # GPU显存≥8GB设16，4-8GB设8，<4GB设4，CPU设2
# IMG_SIZE = 512  # 超声影像推荐640（或512，越小速度越快）

# # -------------------------- 无需修改的固定配置 --------------------------
# # 模型选择（yolov11m=中等模型，平衡精度/速度，推荐）
# MODEL_TYPE = "yolo11m.pt"
# # 训练结果保存目录（自动创建）
# PROJECT_DIR = "results/yolov11"
# RUN_NAME = "yolov11_tumor_detect"

# # -------------------------- 1. 加载预训练模型 --------------------------
# print("===== 1. 加载YOLOv11预训练模型 =====")
# cache_dir = os.path.expanduser("~/.ultralytics/models")
# yolov11m_path = os.path.join(cache_dir, "yolov11m.pt")
# if os.path.exists(yolov11m_path) and os.path.getsize(yolov11m_path) < 1024:  # 若缓存文件是空的
#     os.remove(yolov11m_path)
# model = YOLO(MODEL_TYPE)
# print(f"✅ 成功加载模型：{MODEL_TYPE}")

# # -------------------------- 2. 开始训练模型（核心步骤） --------------------------
# print("\n===== 2. 开始训练超声肿瘤检测模型 =====")
# # 训练参数针对超声影像优化（噪声抑制、小目标增强）
# train_results = model.train(
#     # 基础配置
#     data=DATA_YAML,
#     epochs=EPOCHS,
#     batch=BATCH_SIZE,
#     imgsz=IMG_SIZE,
#     device=DEVICE,
#     project=PROJECT_DIR,
#     name=RUN_NAME,
#     # 超声影像专用优化（重点！）
#     lr0=0.0001,          # 初始学习率（适配小数据集）
#     lrf=0.01,           # 学习率衰减系数
#     warmup_epochs=5,    # 热身轮数，避免初始震荡
#     patience=20,        # 早停策略：20轮精度不涨则停止
#     save=True,          # 保存最佳模型
#     save_period=-1,     # 只保存最佳模型（best.pt）
#     val=True,           # 训练时同步验证
#     plots=True,         # 生成训练曲线/混淆矩阵
#     # 数据增强（适配超声低对比度、高噪声特点）
#     hsv_h=0.015,        # 色调小幅增强（避免肿瘤特征失真）
#     hsv_s=0.7,          # 饱和度增强（提升肿瘤/背景对比度）
#     hsv_v=0.4,          # 亮度增强
#     degrees=10.0,       # 旋转角度（超声肿瘤无方向，小幅旋转）
#     flipud=0.2,         # 上下翻转概率
#     fliplr=0.5,         # 左右翻转概率
#     mosaic=1.0,         # 马赛克增强（提升小肿瘤检测）
#     mixup=0.2,          # 混合增强（小幅，避免特征混淆）
#     # 其他关键配置
#     conf=0.7,           # 置信度阈值
#     iou=0.4,            # NMS阈值
#     single_cls=True,    # 强制单类别训练（适配你的肿瘤检测）
#     save_dir="results/yolov11"
# )

# # -------------------------- 3. 验证模型精度（训练后自动评估） --------------------------
# print("\n===== 3. 验证模型精度 =====")
# val_results = model.val(
#     data=DATA_YAML,
#     imgsz=IMG_SIZE,
#     device=DEVICE,
#     batch=BATCH_SIZE,
#     plots=True,  # 生成PR曲线、混淆矩阵
#     save_json=False
# )

# # -------------------------- 4. 测试单张/批量图像（实际推理） --------------------------
# def test_model(test_image_path, best_model_path):
#     """
#     测试模型：输入单张/文件夹路径，输出肿瘤检测结果
#     :param test_image_path: 单张图像路径（如D:/ultrasound/ultrasound_tumor/images/test/bus_0051-l.png）
#                            或文件夹路径（如D:/ultrasound/ultrasound_tumor/images/test/）
#     :param best_model_path: 训练好的最佳模型路径
#     """
#     print(f"\n===== 4. 测试模型（路径：{test_image_path}） =====")
#     # 加载训练好的最佳模型
#     best_model = YOLO(best_model_path)
#     # 推理（适配超声肿瘤检测）
#     test_results = best_model.predict(
#         source=test_image_path,
#         imgsz=IMG_SIZE,
#         device=DEVICE,
#         conf=0.3,  # 测试时降低置信度，避免漏检微小肿瘤
#         iou=0.4,
#         save=True,  # 保存带检测框的图像
#         show=False, # 无界面环境设False，有界面可设True（弹出检测窗口）
#         save_txt=True,  # 保存检测结果到txt
#         project=PROJECT_DIR,
#         name="test_results"
#     )
#     # 打印检测结果
#     for r in test_results:
#         img_name = os.path.basename(r.path)
#         boxes = r.boxes
#         if boxes is not None:
#             print(f"   ✅ {img_name} 检测到 {len(boxes)} 个肿瘤区域：")
#             for box in boxes:
#                 # 肿瘤框坐标（像素值）、置信度
#                 x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
#                 conf = box.conf[0].cpu().numpy()
#                 print(f"      框坐标：({x1:.1f}, {y1:.1f})-({x2:.1f}, {y2:.1f})，置信度：{conf:.4f}")
#         else:
#             print(f"   ❌ {img_name} 未检测到肿瘤")
#     print(f"\n📁 检测结果保存路径：{os.path.join(PROJECT_DIR, 'test_results')}")

# # --------------- 测试配置（改这里！填你的测试集路径） ---------------
# # 可选：测试单张图像 OR 测试整个测试集文件夹
# TEST_PATH = "/11_data/xzx/LNC/data/us_data/original_us/all_heibai/images/test"  # 测试集文件夹
# # TEST_PATH = "D:/ultrasound/ultrasound_tumor/images/test/bus_0051-l.png"  # 单张图像
# # 最佳模型路径（训练后自动生成，无需改）
# BEST_MODEL_PATH = os.path.join(PROJECT_DIR, "weights", "best.pt")

# # 执行测试
# if os.path.exists(BEST_MODEL_PATH):
#     test_model(TEST_PATH, BEST_MODEL_PATH)
# else:
#     print(f"❌ 最佳模型不存在：{BEST_MODEL_PATH}")

# # -------------------------- 5. 训练/测试结果说明 --------------------------
# print("\n===== 5. 结果文件位置 =====")
# print(f"   📌 训练日志/曲线：{os.path.join(PROJECT_DIR, RUN_NAME)}")
# print(f"   📌 最佳模型：{BEST_MODEL_PATH}")
# print(f"   📌 测试结果图像：{os.path.join(PROJECT_DIR, 'test_results')}")
# print(f"   📌 训练曲线：{os.path.join(PROJECT_DIR, RUN_NAME, 'results.png')}")
# print(f"   📌 混淆矩阵：{os.path.join(PROJECT_DIR, RUN_NAME, 'confusion_matrix.png')}")

import os
import torch
import numpy as np
import yaml
import warnings
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from sklearn.model_selection import KFold
from tqdm import tqdm

warnings.filterwarnings('ignore')

class YOLOUltraPipeline:
    def __init__(self, config):
        self.cfg = config
        self.root_img = Path(config['root_img'])
        self.root_label = Path(config['root_label'])
        self.output_dir = Path(config['output_dir'])
        self.work_dir = Path(config['work_dir'])
        
        # Initialize directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        
        # Seed for reproducibility
        np.random.seed(config['seed'])
        torch.manual_seed(config['seed'])

    def create_fold_config(self, fold, train_idx, val_idx, test_idx, all_files):
        """Generates YOLO manifests and YAML for a specific fold."""
        fold_dir = self.work_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        
        sets = {
            'train': all_files[train_idx],
            'val': all_files[val_idx],
            'test': all_files[test_idx]
        }
        
        for name, files in sets.items():
            content = [str((self.root_img / f).absolute()) for f in files]
            with open(fold_dir / f"{name}.txt", 'w') as f:
                f.write('\n'.join(content))
        
        yaml_data = {
            'path': str(fold_dir.absolute()),
            'train': 'train.txt',
            'val': 'val.txt',
            'test': 'test.txt',
            'nc': 1,
            'names': ['tumor']
        }
        
        yaml_path = fold_dir / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_data, f)
            
        return yaml_path, sets['test']

    def expand_and_crop(self, img_path, boxes, factor=0.2):
        """Crops ROI with 50% expansion and boundary clamping."""
        img = Image.open(img_path).convert('L')
        w_img, h_img = img.size
        
        if len(boxes) > 0:
            # Take highest confidence box
            x1, y1, x2, y2 = boxes[0].xyxy[0].cpu().numpy()
            bw, bh = x2 - x1, y2 - y1
            
            # 50% Expansion logic
            x1_new = max(0, x1 - bw * factor)
            y1_new = max(0, y1 - bh * factor)
            x2_new = min(w_img, x2 + bw * factor)
            y2_new = min(h_img, y2 + bh * factor)
            
            return img.crop((x1_new, y1_new, x2_new, y2_new))
        return img # Fallback to original image if no detection

    def run(self):
        all_files = np.array(sorted([f for f in os.listdir(self.root_img) if f.endswith(('.jpg', '.png'))]))
        kf = KFold(n_splits=self.cfg['n_splits'], shuffle=True, random_state=self.cfg['seed'])
        
        print(f"Starting {self.cfg['n_splits']}-Fold Cross-Inference...")
        
        for fold, (train_val_idx, test_idx) in enumerate(kf.split(all_files)):
            # Nested split for validation (e.g., 20% of train_val)
            np.random.shuffle(train_val_idx)
            split_point = int(len(train_val_idx) * 0.8)
            train_idx = train_val_idx[:split_point]
            val_idx = train_val_idx[split_point:]
            
            yaml_path, test_files = self.create_fold_config(fold, train_idx, val_idx, test_idx, all_files)
            
            # --- Phase 1: Train ---
            print(f"\n--- Training Fold {fold} ---")
            model = YOLO(self.cfg['model_type'])
            model.train(
                data=yaml_path,
                epochs=self.cfg['epochs'],
                imgsz=self.cfg['img_sz'],
                batch=self.cfg['batch'],
                device=self.cfg['device'],
                project=str(self.work_dir),
                name=f"train_fold_{fold}",
                lr0=0.0001,
                lrf=0.01,
                warmup_epochs=5,
                patience=20,
                mosaic=1.0,
                mixup=0.2,
                single_cls=True,
                verbose=False,
                plots=True
            )
            
            # --- Phase 2: Inference (OOF) ---
            print(f"--- Inference Fold {fold} ---")
            best_weight = self.work_dir / f"train_fold_{fold}/weights/best.pt"
            inference_model = YOLO(best_weight)
            
            # 创建该折的检测结果存储路径
            detect_labels_dir = self.work_dir / f"train_fold_{fold}/test_labels"
            detect_labels_dir.mkdir(parents=True, exist_ok=True)

            for f_name in tqdm(test_files, desc=f"Cropping Fold {fold}"):
                img_path = self.root_img / f_name
                # 【修改】加入 save_txt=True，这样坐标会被永久保存
                res = inference_model.predict(
                    source=img_path, 
                    imgsz=self.cfg['img_sz'], 
                    conf=0.25, 
                    verbose=False,
                    save_txt=True, # 保存坐标，方便以后直接操作
                    project=str(self.work_dir / f"train_fold_{fold}"),
                    name="inference_results",
                    exist_ok=True
                )[0]
                
                # 这里改变比例，比如改为 0.1
                expansion_factor = 0
                roi_result = self.expand_and_crop(img_path, res.boxes, factor=expansion_factor)
                roi_result.save(self.output_dir / f_name)

        print(f"\nFull Dataset Aligned. ROI folder: {self.output_dir}")

# -------------------------- Configuration --------------------------
if __name__ == "__main__":
    pipeline_config = {
        # Paths
        'root_img': '/11_data/xzx/LNC/data/us_data/original_us/all/images',
        'root_label': '/11_data/xzx/LNC/data/us_data/original_us/all/labels',
        'output_dir': '/11_data/xzx/LNC/data/us_data/original_us/all/ROIs_yolo',
        'work_dir': '/11_data/xzx/LNC/configs/yolo_kfold_setup',
        
        # Model & Training
        'model_type': 'yolo11m.pt',
        'n_splits': 10,
        'epochs': 100,
        'batch': 16,
        'img_sz': 512,
        'device': 7,
        'seed': 42
    }

    pipeline = YOLOUltraPipeline(pipeline_config)
    pipeline.run()      