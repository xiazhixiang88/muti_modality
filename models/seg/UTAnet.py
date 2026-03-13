"""
UTANet: Task-Adaptive Mixture of Skip Connections for Enhanced Medical Image Segmentation
适配版：修复尺寸不匹配问题，兼容任意2的整数次幂输入尺寸（如224/256/512）
"""

# 核心：算法不再直接跳跃连接之前降采样的结果，
# 而是降采样的结果需要输入到专家里去学习融合得到更有意义的特征图再连接到上采样，使得拼接结果更有意义
# Moe的损失为平方变异系数，即专家使用量的“不均衡程度”，目的是防止部分专家过度学习，部分专家没有成功学习

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional, Tuple
from .ta_mosc import MoE  


class Flatten(nn.Module):
    """Flatten a tensor into a 2D matrix (batch_size, feature_dim)"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class Reconstruct(nn.Module):
    """Reconstruct feature maps from flattened tensors with upsampling"""
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 3, 
        scale_factor: Tuple[int, int] = (2, 2)
    ):
        super().__init__()
        self.padding = 1 if kernel_size == 3 else 0
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=self.padding)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, n_patches, hidden = x.size()
        h, w = int(n_patches ** 0.5), int(n_patches ** 0.5)
        x = x.permute(0, 2, 1).contiguous().view(B, hidden, h, w)
        if self.scale_factor[0] > 1:
            x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        out = self.conv(x)
        out = self.norm(out)
        out = self.activation(out)
        return out


class DownBlock(nn.Module):
    """Downsampling block with MaxPooling followed by convolution"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(x)
        return self.conv(x)


class UpBlock(nn.Module):
    """Upsampling block with transposed convolution and skip connections"""
    def __init__(
        self, 
        in_ch: int, 
        skip_ch: int, 
        out_ch: int, 
        img_size: int, 
        scale_factor: Optional[Tuple[int, int]] = None
    ):
        super().__init__()
        self.scale_factor = scale_factor or (img_size // 14, img_size // 14)
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, in_ch//2, 2, 2),
            nn.BatchNorm2d(in_ch//2),
            nn.ReLU(inplace=True)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch//2 + skip_ch, out_ch, 3, 1, 1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, decoder_feat: torch.Tensor, skip_feat: torch.Tensor) -> torch.Tensor:
        """
        修复：强制up_feat尺寸匹配skip_feat，兼容任意2的倍数尺寸
        """
        up_feat = self.up(decoder_feat)
        # 核心修复：尺寸不匹配时强制对齐
        if up_feat.shape[2:] != skip_feat.shape[2:]:
            up_feat = F.interpolate(
                up_feat, size=skip_feat.shape[2:], mode='bilinear', align_corners=False
            )
        fused_feat = torch.cat([skip_feat, up_feat], dim=1)
        return self.conv(fused_feat)


class UTANet(nn.Module):
    """U-shaped Transformer Attention Network with Mixture of Experts
    适配版：兼容补0后按2的倍数变化的尺寸逻辑
    """
    def __init__(
        self, 
        pretrained: bool = True, 
        topk: int = 2, 
        n_channels: int = 1, 
        n_classes: int = 1, 
        img_size: int = [256, 256]
    ):
        super().__init__()
        self.n_classes = n_classes
        self.pretrained = pretrained
        self.img_size = img_size[0]

        # Encoder based on ResNet34
        self.resnet = models.resnet34(pretrained=True)
        self.filters_resnet = [64, 64, 128, 256, 512]
        self.filters_decoder = [32, 64, 128, 256, 512]

        # Custom first convolution layer（适配你的补0逻辑，卷积尺寸不变）
        self.conv1 = nn.Sequential(
            nn.Conv2d(n_channels, self.filters_resnet[0], 3, 1, 1, bias=True),  # padding=1保证尺寸不变
            nn.BatchNorm2d(self.filters_resnet[0]),
            nn.ReLU(inplace=True)
        )
        self.maxpool = nn.MaxPool2d(2, 2)  # 仅这里下采样2倍

        # Extract ResNet layers（ResNet layer1-layer4无额外下采样，尺寸仅由maxpool决定）
        self.conv2 = self.resnet.layer1   # 64, img_size/2 x img_size/2
        self.conv3 = self.resnet.layer2   # 128, img_size/4 x img_size/4
        self.conv4 = self.resnet.layer3   # 256, img_size/8 x img_size/8
        self.conv5 = self.resnet.layer4   # 512, img_size/16 x img_size/16

        # MoE routing and feature fusion (only used in pretrained mode)
        if pretrained:
            # Feature fusion module
            self.fuse = nn.Sequential(
                nn.Conv2d(512, 64, 1, 1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
            # MoE模块：适配作者原版参数，无需修改
            self.moe = MoE(num_experts=4, top=topk, emb_size=64)
            # Feature routers (Dokers)
            self.docker1 = self._create_docker(64, self.filters_resnet[0])
            self.docker2 = self._create_docker(64, self.filters_resnet[1])
            self.docker3 = self._create_docker(64, self.filters_resnet[2])
            self.docker4 = self._create_docker(64, self.filters_resnet[3])

        # Decoder modules（适配你的2倍上下采样逻辑）
        self.up5 = UpBlock(self.filters_resnet[4], self.filters_resnet[3], self.filters_decoder[3], self.img_size)
        self.up4 = UpBlock(self.filters_decoder[3], self.filters_resnet[2], self.filters_decoder[2], self.img_size)
        self.up3 = UpBlock(self.filters_decoder[2], self.filters_resnet[1], self.filters_decoder[1], self.img_size)
        self.up2 = UpBlock(self.filters_decoder[1], self.filters_resnet[0], self.filters_decoder[0], self.img_size)

        # Output prediction head
        self.pred = nn.Sequential(
            nn.Conv2d(self.filters_decoder[0], self.filters_decoder[0]//2, 1),
            nn.BatchNorm2d(self.filters_decoder[0]//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.filters_decoder[0]//2, n_classes, 1)
        )
        self.sigmoid = nn.Sigmoid() if n_classes == 1 else nn.Identity()

    def _create_docker(self, in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, 1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        核心修复：所有缩放操作改用size=目标尺寸，适配你的补0后2倍变化逻辑
        """
        # Encoder path（尺寸严格按2的倍数变化）
        e1 = self.conv1(x)           # (B, 64, img_size, img_size) → 卷积尺寸不变
        e1_maxp = self.maxpool(e1)   # (B, 64, img_size/2, img_size/2) → 仅这里下采样2倍
        e2 = self.conv2(e1_maxp)     # (B, 64, img_size/2, img_size/2) → 尺寸不变
        e3 = self.conv3(e2)          # (B, 128, img_size/4, img_size/4) → 下采样1次
        e4 = self.conv4(e3)          # (B, 256, img_size/8, img_size/8) → 下采样1次
        e5 = self.conv5(e4)          # (B, 512, img_size/16, img_size/16) → 下采样1次

        aux_loss = torch.tensor(0.0, device=x.device)

        if self.pretrained:
            # 核心修复：以e2的尺寸为基准，统一所有张量尺寸（适配你的补0逻辑）
            target_size = e2.shape[2:]  # 获取e2的实际尺寸（img_size/2 x img_size/2）
            
            # 放弃scale_factor，改用size强制对齐
            e1_resized = F.interpolate(
                e1, size=target_size, mode='bilinear', align_corners=False
            )   # (B, 64, img_size/2, img_size/2)
            e3_resized = F.interpolate(
                e3, size=target_size, mode='bilinear', align_corners=False
            )   # (B, 128, img_size/2, img_size/2)
            e4_resized = F.interpolate(
                e4, size=target_size, mode='bilinear', align_corners=False
            )   # (B, 256, img_size/2, img_size/2)
            
            # Feature fusion（所有张量尺寸一致，拼接不报错）
            fused = torch.cat([e1_resized, e2, e3_resized, e4_resized], dim=1)  # (B, 512, img_size/2, img_size/2)
            fused = self.fuse(fused)                                           # (B, 64, img_size/2, img_size/2)
            
            # MoE routing
            o1, o2, o3, o4, loss = self.moe(fused)
            aux_loss = loss

            # Route to respective scales
            o1 = self.docker1(o1)     # (B, 64, img_size/2, img_size/2)
            o2 = self.docker2(o2)     # (B, 64, img_size/2, img_size/2)
            o3 = self.docker3(o3)     # (B, 128, img_size/2, img_size/2)
            o4 = self.docker4(o4)     # (B, 256, img_size/2, img_size/2)
            
            # 修复：改用目标尺寸对齐，适配你的2倍缩放逻辑
            o4 = F.interpolate(
                o4, size=e5.shape[2:], mode='bilinear', align_corners=False
            )  # (B, 256, img_size/16, img_size/16)
            o3 = F.interpolate(
                o3, size=e4.shape[2:], mode='bilinear', align_corners=False
            )   # (B, 128, img_size/8, img_size/8)
            o1 = F.interpolate(
                o1, size=e1.shape[2:], mode='bilinear', align_corners=False
            )     # (B, 64, img_size, img_size)
        else:
            # Use encoder features directly in non-pretrained mode
            o1, o2, o3, o4 = e1, e2, e3, e4

        # Decoder path（UpBlock已修复尺寸匹配）
        d4 = self.up5(e5, o4)  # (B, 256, img_size/8, img_size/8)
        d3 = self.up4(d4, o3)  # (B, 128, img_size/4, img_size/4)
        d2 = self.up3(d3, o2)  # (B, 64, img_size/2, img_size/2)
        d1 = self.up2(d2, o1)  # (B, 32, img_size, img_size)

        # Output prediction
        logits = self.pred(d1)       # (B, n_classes, img_size, img_size)
        out = self.sigmoid(logits)   # Sigmoid for binary, Identity for logits

        return out, aux_loss