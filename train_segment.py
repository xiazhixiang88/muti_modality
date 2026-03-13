import os
import random
import yaml
import torch
import numpy as np
import argparse  # 新增：用于接收命令行参数
from types import SimpleNamespace
from mydatasets.seg_datasets import load_data
from trainer.seg_trainer import SegmentationTrainer
import warnings
warnings.filterwarnings("ignore")

# 预定义数据集路径映射（根据你提供的yaml内容）
DATASET_PATHS = {
    "BUSI": "/11_data/xzx/LNC/data/BUSI/Dataset_BUSI_with_GT",
    "BUSBRA": "/11_data/xzx/LNC/data/BUSBRA"
}

def get_args():
    """解析命令行参数，允许覆盖yaml配置"""
    parser = argparse.ArgumentParser(description="Segmentation Training")
    parser.add_argument('--dataset', type=str, default=None, help='Dataset name (BUSI or BUSBRA)')
    parser.add_argument('--model', type=str, default=None, help='Model name (csnet, CSNet_ResNet, utanet)')
    parser.add_argument('--device', type=str, default=None, help='Device ID (e.g., cuda:0)')
    return parser.parse_args()

def load_config(config_path, args):
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    # --- 核心修改：使用命令行参数覆盖 YAML 配置 ---
    
    # 1. 覆盖数据集及相关路径
    if args.dataset:
        config_dict['dataset'] = args.dataset
        # 自动根据数据集名称切换路径
        if args.dataset in DATASET_PATHS:
            config_dict['data_path'] = DATASET_PATHS[args.dataset]
            config_dict['save_path'] = f"results/seg/{args.dataset}"
        else:
            print(f"Warning: Unknown dataset {args.dataset}, using path from yaml or default.")
            
    # 2. 覆盖模型名称及 Loss (根据你的注释逻辑)
    if args.model:
        config_dict['model_name'] = args.model
        # 自动匹配 Loss (根据你yaml里的注释逻辑)
        if "utanet" in args.model.lower():
            config_dict['loss_name'] = "UTALoss"
        else:
            config_dict['loss_name'] = "DiceBCELoss" # 默认 Loss
            
    # 3. 覆盖设备
    if args.device:
        config_dict['device'] = args.device
    
    # -------------------------------------------

    # 处理 Device 对象
    if config_dict['device'] == 'auto':
        config_dict['device'] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        config_dict['device'] = torch.device(config_dict['device'])

    config = SimpleNamespace(**config_dict)
    
    # 打印一下当前运行配置，确认是否正确
    print(f"Running Config -> Model: {config.model_name}, Dataset: {config.dataset}, Device: {config.device}")
    
    return config

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def main():
    args = get_args() # 获取外部参数
    config_path = "configs/seg_config.yaml"
    config = load_config(config_path, args) # 传入 args
    set_seed(config.seed)

    train_loader, val_loader, test_loader = load_data(config)
    trainer = SegmentationTrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader
    )

    # 只有在非只有测试模式下才训练 (这里假设你要训练)
    trainer.train(epochs=config.epochs) 
    
    test_loss, dice_loss, bce_loss, actual_dice = trainer.infer_and_save_results(test_loader)
    print(f"\n[{config.dataset}-{config.model_name}] Test Loss: {test_loss:.4f}; Dice Loss: {dice_loss:.4f}; BCE Loss: {bce_loss:.4f}; Dice: {actual_dice:.4f}")

if __name__ == "__main__":
    main()