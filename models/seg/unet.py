import torch
import torch.nn as nn
from .base_segmentation_model import BaseSegmentationModel


class UNet(BaseSegmentationModel):
    def __init__(self, in_channels=1, out_channels=1):
        super(UNet, self).__init__(in_channels, out_channels)
        self.down1 = self._double_conv(in_channels, 64)
        self.down2 = self._double_conv(64, 128)
        self.down3 = self._double_conv(128, 256)
        self.down4 = self._double_conv(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = self._double_conv(512, 1024)
        
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)

        self.up_conv1 = self._double_conv(1024, 512)
        self.up_conv2 = self._double_conv(512, 256)
        self.up_conv3 = self._double_conv(256, 128)
        self.up_conv4 = self._double_conv(128, 64)

        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def _double_conv(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.pool(x1)
        x3 = self.down2(x2)
        x4 = self.pool(x3)
        x5 = self.down3(x4)
        x6 = self.pool(x5)
        x7 = self.down4(x6)
        x8 = self.pool(x7)
        
        x9 = self.bottleneck(x8)
        
        x = self.up1(x9)
        x = torch.cat([x, x7], dim=1)
        x = self.up_conv1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x5], dim=1)
        x = self.up_conv2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x3], dim=1)
        x = self.up_conv3(x)
        
        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up_conv4(x)
        
        out = self.out(x)
        out = self.sigmoid(out)
        return out
    
    
    
import torchvision.models as models
class UNet_ResNet(BaseSegmentationModel):
    def __init__(self, in_channels=1, out_channels=1, pretrained=True):
        super(UNet_ResNet, self).__init__(in_channels, out_channels)
        self.pretrained = pretrained
        
        # 1. ResNet编码器部分（不变）
        resnet = models.resnet34(pretrained=pretrained)
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            self.conv1.weight.data = resnet.conv1.weight.data.mean(dim=1, keepdim=True)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # 2. 瓶颈层（不变）
        self.bottleneck = self._double_conv(512, 1024)
        
        # 3. 解码器（不变）
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up5 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)

        # ✅ 关键修复：提前定义适配通道数的up_conv层，而非在forward中动态创建
        self.up_conv1 = self._double_conv(768, 512)  # 512(up1)+256(e3)=768
        self.up_conv2 = self._double_conv(384, 256)  # 256(up2)+128(e2)=384
        self.up_conv3 = self._double_conv(192, 128)  # 128(up3)+64(e1)=192
        self.up_conv4 = self._double_conv(128, 64)   # 64(up4)+64(x0)=128

        # 输出层（不变）
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def _double_conv(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 编码器（不变）
        x0 = self.conv1(x)
        x0 = self.bn1(x0)
        x0 = self.relu(x0)
        x0_pool = self.maxpool(x0)
        e1 = self.layer1(x0_pool)
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        # 瓶颈层（不变）
        x_bottleneck = self.bottleneck(e4)

        # 解码器（删除动态创建层的代码）
        x = self.up1(x_bottleneck)
        x = torch.cat([x, e3], dim=1)
        x = self.up_conv1(x)  # ✅ 用__init__中定义的层（已在GPU）

        x = self.up2(x)
        x = torch.cat([x, e2], dim=1)
        x = self.up_conv2(x)  # ✅ 无动态创建

        x = self.up3(x)
        x = torch.cat([x, e1], dim=1)
        x = self.up_conv3(x)  # ✅ 无动态创建

        x = self.up4(x)
        x = torch.cat([x, x0], dim=1)
        x = self.up_conv4(x)  # ✅ 无动态创建

        x = self.up5(x)

        # 输出层（不变）
        out = self.out(x)
        out = self.sigmoid(out)
        return out