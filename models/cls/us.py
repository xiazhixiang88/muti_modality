import torch
import torch.nn as nn
import torchvision.models as models

class FeatureExtractor(nn.Module):
    def __init__(self, args):
        super(FeatureExtractor, self).__init__()
        us_args = args.us_args
        self.in_channels = us_args.in_channels
        
        # 1. ResNet34 编码器
        resnet = models.resnet34(pretrained=us_args.pretrained)
        self.conv1 = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if us_args.pretrained:
            # 处理单通道灰度图输入
            self.conv1.weight.data = resnet.conv1.weight.data.mean(dim=1, keepdim=True)
            
        self.bn1, self.relu, self.maxpool = resnet.bn1, resnet.relu, resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4

        # 2. 标准 U-Net 瓶颈层
        self.bottleneck = self._double_conv(512, 1024)
        
        # 3. 标准 U-Net 解码器 (逐级恢复分辨率并融合)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_conv1 = self._double_conv(768, 512)  # 512(up1) + 256(e3)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_conv2 = self._double_conv(384, 256)  # 256(up2) + 128(e2)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv3 = self._double_conv(192, 128)  # 128(up3) + 64(e1)

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv4 = self._double_conv(128, 64)   # 64(up4) + 64(x0)

        # 4. 分类适配层 (针对 pCR 预测)
        # 经过 up_conv4 后，x 的维度是 [Batch, 64, H, W]
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, us_args.output_dim)

    def _double_conv(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # --- Encoder ---
        x0 = self.relu(self.bn1(self.conv1(x))) # [64, H/2, W/2]
        x0_pool = self.maxpool(x0)              # [64, H/4, W/4]
        
        e1 = self.layer1(x0_pool)               # [64, H/4, W/4]
        e2 = self.layer2(e1)                    # [128, H/8, W/8]
        e3 = self.layer3(e2)                    # [256, H/16, W/16]
        e4 = self.layer4(e3)                    # [512, H/32, W/32]

        # --- Bottleneck ---
        x_bottleneck = self.bottleneck(e4)      # [1024, H/32, W/32]

        # --- Decoder (标准的级联拼接) ---
        x = self.up1(x_bottleneck)              # [512, H/16, W/16]
        x = torch.cat([x, e3], dim=1)           # [512+256, H/16, W/16]
        x = self.up_conv1(x)

        x = self.up2(x)                         # [256, H/8, W/8]
        x = torch.cat([x, e2], dim=1)           # [256+128, H/8, W/8]
        x = self.up_conv2(x)

        x = self.up3(x)                         # [128, H/4, W/4]
        x = torch.cat([x, e1], dim=1)           # [128+64, H/4, W/4]
        x = self.up_conv3(x)

        x = self.up4(x)                         # [64, H/2, W/2]
        x = torch.cat([x, x0], dim=1)           # [64+64, H/2, W/2]
        x = self.up_conv4(x)

        # --- 分类特征输出 ---
        x = torch.flatten(self.global_pool(x), 1)
        feat = self.fc(x)
        
        return feat, None # 保持与 US_MultiView_Net 的返回接口一致
    
class US_MultiView_Net(nn.Module):
    def __init__(self, args):
        super(US_MultiView_Net, self).__init__()
        
        us_args = args.us_args
        self.in_channels = getattr(us_args, 'in_channels', 1)
        self.output_dim = us_args.output_dim  # 融合后的特征维度
        self.n_classes = us_args.n_classes    # 分类类别数
        
        # 1. 共享权重的特征提取器 (Siamese Backbone)
        # 负责将单张图片转为向量 (例如 512维)
        self.backbone = FeatureExtractor(args)

        # 2. 自适应加权模块 (Self-Attention Fusion)
        # 代替临床门控，让模型自己学习四张图中哪张对 pCR 最重要
        self.attention = nn.Sequential(
            nn.Linear(us_args.output_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # 3. 最终分类头
        self.classifier = nn.Linear(self.output_dim, self.n_classes)

    def forward(self, x):
        """
        x: [batch, 4, 1, 224, 224] -> 四个部位：前乳、前腋、后乳、后腋
        """
        batch_size, num_views, c, h, w = x.size()
        
        # --- Step 1: 提取各视图特征 ---
        # 合并 batch 和 views 维度: [batch * 4, 1, 224, 224]
        x_flat = x.view(-1, c, h, w)
        
        # 每个视图提取出特征向量: [batch * 4, output_dim]
        # 注意：这里调用的是 backbone 的前向传播
        view_feats_flat, _ = self.backbone(x_flat) 
        
        # 恢复维度: [batch, 4, output_dim]
        view_feats = view_feats_flat.view(batch_size, num_views, -1)

        # --- Step 2: 内部注意力权重计算 (无临床数据) ---
        # 计算每张图的贡献得分: [batch, 4, 1]
        attn_weights = self.attention(view_feats)
        attn_weights = torch.softmax(attn_weights, dim=1)
        
        # --- Step 3: 加权特征融合 ---
        # 融合后的特征: [batch, output_dim]
        fused_feat = torch.sum(attn_weights * view_feats, dim=1)

        # --- Step 4: 输出分类结果 ---
        logits = self.classifier(fused_feat)

        # 返回特征向量和 Logits，方便后续多模态拼接
        return fused_feat, logits

