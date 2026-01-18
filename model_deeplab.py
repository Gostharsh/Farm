import torch
import torch.nn as nn
# from torchvision import models
# from torchvision.models.segmentation import deeplabv3_resnet50
# from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights

# def get_deeplab_model(num_classes):
#     # Load pre-trained DeepLabV3 model
#     model = models.segmentation.deeplabv3_resnet50(pretrained=True)
    
#     # Replace the classifier with a new one for our number of classes
#     model.classifier = DeepLabHead(2048, num_classes)
    
#     return model

from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

def get_deeplab_model(num_classes):
    # Load pretrained DeepLabV3 model
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights)

    # Replace the classifier with a new one for custom number of classes
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)

    return model
class DeepLabHead(nn.Sequential):
    def __init__(self, in_channels, num_classes):
        super().__init__(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )
