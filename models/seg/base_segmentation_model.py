import torch.nn as nn


class BaseSegmentationModel(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(BaseSegmentationModel, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        raise NotImplementedError("子类必须实现forward方法")