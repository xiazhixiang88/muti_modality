import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Subset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class TransformedSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        img, mask = self.subset[idx]
        
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            mask = mask.float()
        else:
            if isinstance(img, np.ndarray):
                img = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0 # HWC -> CHW
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask).float().unsqueeze(0)
                
        return img, mask

    def __len__(self):
        return len(self.subset)

class BUSIDataset(Dataset):
    def __init__(self, data_dir, img_size):
        self.data_dir = data_dir
        self.img_size = img_size
        self.img_mask_pairs = self._get_img_mask_pairs()

    def _get_img_mask_pairs(self):
        img_mask_pairs = []
        all_files = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                full_path = os.path.join(root, file)
                all_files.append(full_path)

        img_files = [f for f in all_files if ".png" in f and "_mask" not in f]
        
        for img_file in img_files:
            img_prefix = os.path.splitext(img_file)[0]
            mask_files = [
                f for f in all_files 
                if f.startswith(img_prefix + "_mask") and ".png" in f
            ]
            if not mask_files:
                continue
            img_mask_pairs.append((img_file, mask_files)) # 存 mask 文件列表
        return img_mask_pairs

    def _merge_masks(self, mask_files):
        merged_mask = None
        for mask_file in mask_files:
            mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
            if mask is None: continue
            mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
            mask = (mask > 0).astype(np.uint8)
            if merged_mask is None:
                merged_mask = mask
            else:
                merged_mask = np.maximum(merged_mask, mask)
        return merged_mask

    def __len__(self):
        return len(self.img_mask_pairs)

    def __getitem__(self, idx):
        img_path, mask_files = self.img_mask_pairs[idx]
        
        img = cv2.imread(img_path) 
        if img is None:
            raise ValueError(f"Could not load image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
        img = cv2.resize(img, self.img_size) 

        mask = self._merge_masks(mask_files)
        if mask is None: 
             mask = np.zeros(self.img_size, dtype=np.uint8)
        return img, mask

class BUSBRADataset(Dataset):
    def __init__(self, data_dir, img_size):
        self.data_dir = data_dir
        self.img_size = img_size
        self.img_mask_pairs = self._get_img_mask_pairs()

    def _get_img_mask_pairs(self):
        img_mask_pairs = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if ".png" in file and "mask_" not in file:
                    img_path = os.path.join(root, file)
                    mask_path = img_path.replace("Images", "Masks").replace("bus", "mask")
                    
                    if os.path.exists(mask_path):
                        img_mask_pairs.append((img_path, mask_path))
                    else:
                        pass 
        return img_mask_pairs

    def __len__(self):
        return len(self.img_mask_pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.img_mask_pairs[idx]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None or mask is None:
             raise ValueError(f"Error loading {img_path} or {mask_path}")

        img = cv2.resize(img, self.img_size)
        mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST) 
        mask = (mask > 0).astype(np.uint8) 
        
        return img, mask

def load_data(config):
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        A.Normalize(mean=0.0, std=1.0), 
        ToTensorV2()
    ], additional_targets={"mask": "mask"})

    infer_transform = A.Compose([
        A.Normalize(mean=0.0, std=1.0),
        ToTensorV2()
    ], additional_targets={"mask": "mask"})

    if config.dataset.lower() == "busi":
        full_dataset = BUSIDataset(config.data_path, config.img_size)
    elif config.dataset.lower() == "busbra":
        full_dataset = BUSBRADataset(config.data_path, config.img_size)
    else:
        raise ValueError("Invalid dataset")
        
    total_samples = len(full_dataset)
    indices = np.random.permutation(total_samples)
    
    n_train = int(config.train_prop * total_samples)
    n_val = int(config.val_prop * total_samples)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)
    test_subset = Subset(full_dataset, test_idx)

    train_dataset = TransformedSubset(train_subset, transform=train_transform)
    val_dataset = TransformedSubset(val_subset, transform=infer_transform)
    test_dataset = TransformedSubset(test_subset, transform=infer_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4)
    
    return train_loader, val_loader, test_loader