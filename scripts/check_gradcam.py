
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from PIL import Image

from utils.model_loader import load_trained_model
from utils.predict import predict_image

from utils.gradcam import (
    generate_gradcam,
    create_heatmap,
    create_overlay
)


ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_DIR = ROOT_DIR / "data" / "processed" / "test"

RESULTS_DIR = ROOT_DIR / "results"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    model, checkpoint = load_trained_model(DEVICE)

    class_to_idx = checkpoint["class_to_idx"]

    image_path = next(
        path for path in sorted(TEST_DIR.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    # Generate normal prediction
    result = predict_image(
        model,
        image,
        class_to_idx,
        DEVICE
    )

    target_class = class_to_idx[
        result["predicted_class"]
    ]

    print("Image:", image_path.name)

    print("Actual class:", image_path.parent.name)

    print("Predicted class:", result["disease_name"])

    print(f"Confidence: {result['confidence'] * 100:.2f}%")

    # Generate Grad-CAM
    cam = generate_gradcam(
        model,
        image,
        DEVICE,
        target_class
    )

    heatmap = create_heatmap(cam)

    overlay = create_overlay(image, heatmap)

    print("CAM shape:", cam.shape)

    print("CAM minimum:", cam.min())

    print("CAM maximum:", cam.max())

    # Visualize results
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(heatmap)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay")

    for ax in axes:

        ax.axis("off")

    fig.suptitle(
        f"CropCare - {result['disease_name']}"
    )

    fig.tight_layout()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "gradcam_example.png"

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("Grad-CAM saved at:", output_path)

    plt.show()

    plt.close(fig)


if __name__ == "__main__":

    main()
