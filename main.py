from utils.utils import get_config, set_seed
from trainer.cls_trainer import Trainer
from data.datasets.datasets import MultimodalDataset
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold, train_test_split
import numpy as np
import pandas as pd
import os
import torch
import torch.multiprocessing as mp


import warnings
warnings.filterwarnings("ignore")

def process_worker(task_info, cfg, ds, tr_val_idx, ts_idx, ret_dict):
    res = train_fold(task_info, cfg, ds, tr_val_idx, ts_idx)
    ret_dict[task_info[0]] = res
def train_fold(fold_info, config, dataset, train_val_idx, test_idx):
    set_seed(config.seed)
    fold, (t_idx_in_pool, v_idx_in_pool), gpu_id = fold_info
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    original_output_dir = config.output_dir
    config.output_dir = os.path.join(original_output_dir, f'fold_{fold}')
    
    dataset.dynamic_get_wsi()
    
    print(f"Fold {fold} 启动 | 使用 GPU: {gpu_id} | 路径: {config.output_dir}")
    actual_train_idx = train_val_idx[t_idx_in_pool]
    actual_val_idx = train_val_idx[v_idx_in_pool]
    
    train_ds = Subset(dataset, actual_train_idx)
    val_ds = Subset(dataset, actual_val_idx)
    test_ds = Subset(dataset, test_idx)
    
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    trainer = Trainer(config, fold)
    trainer.train(train_loader, val_loader)
    
    print(f"Fold {fold} 开始测试...")
    fold_results = trainer.test(test_loader)
    if "_".join(config.mode)=='wsi':
        trainer.extract_features(train_loader, val_loader, test_loader)
    fold_results['fold'] = fold
    
    
    return fold_results

if __name__ == "__main__":
    config_path = "configs/cls_config.yaml"
    drop_ids = [310, 311, 327, 334, 360, 411, 414, 497, 402]
    us_collection = pd.read_excel("/11_data/xzx/LNC/data/us_collection.xlsx")
    remain_names = us_collection[us_collection['是否彩色替代(前乳/前腋/后乳/后腋)']=="否；否；否；否"]['姓名'].values
    config = get_config(config_path)
    config.output_dir = os.path.join(config.output_root, "_".join(config.mode),  f'{config.kfold}fold')
    os.makedirs(config.output_dir, exist_ok=True)
    set_seed(config.seed)
    dataset = MultimodalDataset(config, drop_ids, remain_names)

    print(f"Sample num: {len(dataset)}")
    
    labels = dataset.clinical_data["淋巴pCR"].values
    
    print(f"label num pCR=0: {sum(labels==0)}, label num pCR=1: {sum(labels==1)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.seed)

    all_indices = np.arange(len(dataset))
    train_val_idx, test_idx = train_test_split(
        all_indices, 
        test_size=config.test_size, 
        random_state=config.seed, 
        stratify=labels
    )
    print(f"train+val num: {len(train_val_idx)}, test num: {len(test_idx)}")
    print(f"test label num pCR=0: {sum(labels[test_idx]==0)}, test label num pCR=1: {sum(labels[test_idx]==1)}")

    train_val_labels = labels[train_val_idx]
    if config.kfold > 1:
        mp.set_start_method('spawn', force=True)
        print(f"{config.kfold} Fold 训练")
        all_fold_metrics = []
        skf = StratifiedKFold(n_splits=config.kfold, shuffle=True, random_state=config.seed)
        folds_data = list(skf.split(train_val_idx, train_val_labels))
        num_gpus = torch.cuda.device_count()
        fold_tasks = [(i+1, folds_data[i], i % num_gpus) for i in range(config.kfold)]
        
        # 多进程训练
        manager = mp.Manager()
        return_dict = manager.dict()

        processes = []
        for task in fold_tasks:
            p = mp.Process(target=process_worker, 
                           args=(task, config, dataset, train_val_idx, test_idx, return_dict))
            p.start()
            processes.append(p)
            
        for p in processes:
            p.join()
        all_fold_metrics = [return_dict[i+1] for i in range(config.kfold)]
        
        # 保存结果
        summary_df = pd.DataFrame(all_fold_metrics)
        summary_df.set_index('fold', inplace=True)
        summary_df.loc['mean'] = summary_df.mean(numeric_only=True)
        summary_df.loc['std'] = summary_df.std(numeric_only=True)
        out_path = os.path.join(config.output_dir, 'test', f'final_{config.kfold}fold_summary.csv')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        summary_df.to_csv(out_path)

    else:
        print("Single Fold 训练 (80% Train, 20% Val)")
        t_idx, v_idx = train_test_split(
            train_val_idx, 
            test_size=0.2, 
            random_state=config.seed, 
            stratify=train_val_labels
        )
        
        train_ds = Subset(dataset, t_idx)
        val_ds = Subset(dataset, v_idx)
        test_ds = Subset(dataset, test_idx)
        
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
        
        trainer = Trainer(config)
        trainer.train(train_loader, val_loader)
        
        print("在独立测试集上的表现:")
        test_metrics = trainer.test(test_loader)
        
        summary_df = pd.DataFrame([test_metrics])
        summary_df.to_csv(os.path.join(config.output_dir, 'test', 'test_summary.csv'), index=False)

    print("Done")