import torch
import torch.optim as optim
from losses.seg_loss import DiceBCELoss, DiceLoss, UTALoss
from models.seg.model_factory import ModelFactory
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import numpy as np
import cv2
from utils.metrics import cal_dice
import pandas as pd

class SegmentationTrainer:
    def __init__(self, config, train_loader, val_loader):
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = config.device
        
        self.model = ModelFactory.create_model(
            config.model_name, 
            **config.model_params
        ).to(self.device)
        self.save_path = os.path.join(config.save_path, self.config.model_name.lower())
        os.makedirs(self.save_path, exist_ok=True)
        if config.loss_name == "DiceBCELoss":
            self.criterion = DiceBCELoss()
        elif config.loss_name == "DiceLoss":
            self.criterion = DiceLoss()
        elif self.config.loss_name == "UTALoss":
            self.criterion = UTALoss()
        else:
            raise ValueError(f"Invalid loss name: {self.config.loss_name}")

        self.optimizer = optim.Adam(self.model.parameters(), lr=config.lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(tqdm(self.train_loader)):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss, _, _ = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def inference(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for data, target in dataloader:
                data = data.to(self.device)
                target = target.to(self.device)
                output = self.model(data)
                loss, _, _ = self.criterion(output, target)
                total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        return avg_loss
    
    def infer_and_save_results(self, dataloader):
        save_dir = self.save_path
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, "overlay"), exist_ok=True) 
        
        best_model_path = os.path.join(self.save_path, "best_model.pth")
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        self.model.eval()
        
        total_loss = 0.0
        total_dice_loss = 0.0
        total_bce_loss = 0.0
        actual_dice = 0.0
        img_idx = 0
        
        with torch.no_grad():
            for _, (data, target) in enumerate(tqdm(dataloader, desc="Processing test set")):
                data = data.to(self.device)
                target = target.to(self.device)
                output = self.model(data)
                
                loss, dice_loss, bce_loss = self.criterion(output, target)
                total_loss += loss.item()
                total_dice_loss += dice_loss.item()
                total_bce_loss += bce_loss.item()
                if self.config.model_name.lower() == "utanet":
                    output = output[0]
                
                actual_dice_batch = cal_dice(output, target)
                actual_dice += actual_dice_batch

                for i in range(data.shape[0]):
                    img_tensor = data[i].squeeze(0).cpu().numpy()
                    img_tensor = (img_tensor * 0.5 + 0.5) * 255
                    img_original = img_tensor.astype(np.uint8)
                    pred_tensor = output[i].squeeze(0).cpu().numpy()
                    pred_mask = (pred_tensor > 0.5).astype(np.uint8) * 255 

                    img_rgb = cv2.cvtColor(img_original, cv2.COLOR_GRAY2RGB)
                    
                    target_tensor = target[i].squeeze(0).cpu().numpy()
                    target_mask = (target_tensor > 0.5).astype(np.uint8) * 255
                    
                    pred_contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img_rgb, pred_contours, -1, (0, 0, 255), 2)
                    
                    target_contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img_rgb, target_contours, -1, (0, 255, 0), 2)
                    
                    overlay_img = img_rgb

                    save_name = f"test_img_{img_idx}.png"
                    cv2.imwrite(os.path.join(save_dir, "overlay", save_name), overlay_img)
                    
                    img_idx += 1
        
        avg_loss = total_loss / len(dataloader)
        avg_dice_loss = total_dice_loss / len(dataloader)
        avg_bce_loss = total_bce_loss / len(dataloader)
        avg_actual_dice = actual_dice / len(dataloader)
        log_data = {
            'test_loss': avg_loss,
            'dice_loss': avg_dice_loss,
            'bce_loss': avg_bce_loss,
            'actual_dice': avg_actual_dice 
        }
        csv_file = 'training_log.csv'
        csv_path = os.path.join(self.save_path, csv_file)
        pd.DataFrame([log_data]).to_csv(csv_path, index=False)


        print(f"Scales have been saved to {csv_path}")
        print(f"Figs have been saved to: {save_dir}")
        return avg_loss, avg_dice_loss, avg_bce_loss, avg_actual_dice
            
    def train(self, epochs):
        best_val_loss = float('inf')
        patience_counter = 0
        
        train_losses = []
        val_losses = []
        for epoch in range(epochs):
            train_loss = self.train_epoch()
            val_loss = self.inference(self.val_loader)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_path = f"{self.save_path}/best_model.pth" if self.save_path else "best_model.pth"
                torch.save(self.model.state_dict(), save_path)
                print(f"Epoch {epoch+1}: Save best model (Val Loss: {best_val_loss:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
            
            self.scheduler.step(val_loss)
            
            if patience_counter >= self.config.patience:
                print(f"Early stopping triggered at Epoch {epoch+1} (patience: {self.config.patience})")
                break
            
        plt.plot(range(1, epoch+2), train_losses, label='Train Loss')
        plt.plot(range(1, epoch+2), val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.show()
        save_path = f"{self.save_path}/loss_curve.png" if self.save_path else "loss_curve.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Loss curve saved: {save_path}")