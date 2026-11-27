import torch.nn as nn

from torchvision.models import (
    mobilenet_v2,
    MobileNet_V2_Weights
)


def build_model(num_classes=6, pretrained=True):

    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None

    model = mobilenet_v2(weights=weights)

    # Freeze feature extractor parameters
    for param in model.parameters():
        param.requires_grad = False

    # Replace classification layer
    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    return model