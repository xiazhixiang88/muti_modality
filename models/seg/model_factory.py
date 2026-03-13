from .unet import UNet, UNet_ResNet
from .UTAnet import UTANet
from .csnet import CSNet, CSNet_ResNet


class ModelFactory:
    @staticmethod
    def create_model(model_name, **kwargs):
        if model_name.lower() == 'unet':
            return UNet(
                in_channels=kwargs.get('in_channels', 1),
                out_channels=kwargs.get('out_channels', 1)
            )
        elif model_name.lower() == 'unet_resnet':
            return UNet_ResNet(
                in_channels=kwargs.get('in_channels', 1),
                out_channels=kwargs.get('out_channels', 1)
            )
        elif model_name.lower() == 'utanet':
            return UTANet(
                n_channels=kwargs.get('n_channels', 1),
            )
        elif model_name.lower() == 'csnet':
            return CSNet(
                in_channels=kwargs.get('in_channels', 1),
                out_channels=kwargs.get('out_channels', 1)
            )
        elif model_name.lower() == 'csnet_resnet':
            return CSNet_ResNet(
                in_channels=kwargs.get('in_channels', 1),
                out_channels=kwargs.get('out_channels', 1)
            )
        else:
            raise ValueError(f"No valid model type: {model_name}")