
import torch
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from utils.transforms import eval_transform


def generate_gradcam(model, image, device, target_class=None):

    model.eval()

    image = image.convert("RGB")

    input_tensor = eval_transform(image)

    input_tensor = input_tensor.unsqueeze(0).to(device)

    # Required because our feature extractor is frozen
    input_tensor.requires_grad_(True)

    activations = []

    target_layer = model.features[-1]

    # Capture output of the target convolutional layer
    def forward_hook(module, inputs, output):

        activations.append(output)

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        with torch.enable_grad():

            # Forward pass
            outputs = model(input_tensor)

            if target_class is None:

                target_class = outputs.argmax(dim=1).item()

            # Score of the selected class
            class_score = outputs[0, target_class]

            # Calculate gradients with respect to feature maps
            gradients = torch.autograd.grad(
                outputs=class_score,
                inputs=activations[0]
            )[0]

            # Calculate importance of each feature channel
            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            # Weighted combination of feature maps
            cam = (
                weights * activations[0]
            ).sum(dim=1, keepdim=True)

            # Keep positive contributions
            cam = F.relu(cam)

            # Resize heatmap to original image dimensions
            cam = F.interpolate(
                cam,
                size=(image.height, image.width),
                mode="bilinear",
                align_corners=False
            )

            cam = cam.squeeze().detach().cpu().numpy()

            # Normalize heatmap between 0 and 1
            cam = cam - cam.min()

            cam = cam / (cam.max() + 1e-8)

    finally:

        # Remove hook after every prediction
        handle.remove()

    return cam

def create_heatmap(cam):

    # Apply color mapping
    colormap = plt.get_cmap("jet")

    heatmap = colormap(cam)

    # Remove alpha channel
    heatmap = heatmap[:, :, :3]

    # Convert to RGB image
    heatmap = (heatmap * 255).astype(np.uint8)

    return Image.fromarray(heatmap)


def create_overlay(image, heatmap, alpha=0.4):

    image = image.convert("RGB")

    heatmap = heatmap.convert("RGB")

    heatmap = heatmap.resize(image.size)

    overlay = Image.blend(
        image,
        heatmap,
        alpha
    )

    return overlay