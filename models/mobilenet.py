import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def build_model(num_classes=6):

    # Load pretrained MobileNetV2
    weights = MobileNet_V2_Weights.DEFAULT
    model = mobilenet_v2(weights=weights)

    # Freeze pretrained parameters
    for param in model.parameters():
        param.requires_grad = False

    # Get input size of the original classifier
    in_features = model.classifier[1].in_features

    # Replace the final classification layer
    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    return model