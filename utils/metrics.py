import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def cal_dice(pred, target, smooth=1e-6):
    pred_flat = pred.view(pred.size(0), -1)
    pred_flat = pred_flat > 0.5
    target_flat = target.view(target.size(0), -1)
    target_flat = target_flat > 0.5
    intersection = (pred_flat * target_flat).sum(dim=1)
    dice = (2. * intersection + smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + smooth)
    dice = dice.mean()
    return dice

def calculate_detailed_metrics(all_labels, all_probs, all_preds):
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    
    # 1. 基础指标
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0) 
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    # 2. 计算特异度 (Specificity) - 医学任务核心指标
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # 3. 封装结果
    metrics = {
        'auc': auc,
        'accuracy': acc,
        'sensitivity': recall, # 召回率
        'specificity': specificity, # 特异度
        'precision': precision,
        'f1_score': f1,
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    }
    
    # 打印结果方便查看
    print(f"\nFinal Test Results:")
    print(f"AUC: {auc:.4f} | Acc: {acc:.4f} | Sens: {recall:.4f} | Spec: {specificity:.4f} | F1: {f1:.4f}")
    
    return metrics