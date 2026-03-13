import torch.nn as nn
import torch

class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCELoss()
    def forward(self, pred, target):
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        intersection = (pred_flat * target_flat).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.smooth)
        dice_loss = 1 - dice.mean()
        bce_loss = self.bce(pred, target)
        return 0.5 * dice_loss + 0.5 * bce_loss, dice_loss, bce_loss
    
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    def forward(self, pred, target):
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        intersection = (pred_flat * target_flat).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.smooth)
        dice_loss = 1 - dice.mean()
        return dice_loss, dice_loss, torch.Tensor([0.0])
    
class UTALoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        self.bce = nn.BCELoss()
    def forward(self, pred_and_aux_loss, target):
        pred, aux_loss = pred_and_aux_loss
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        intersection = (pred_flat * target_flat).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.smooth)
        dice_loss = 1 - dice.mean()
        bce_loss = self.bce(pred, target)
        final_loss = 0.5 * dice_loss + 0.5 * bce_loss + 0.001 * aux_loss.mean()
        return final_loss, dice_loss, bce_loss