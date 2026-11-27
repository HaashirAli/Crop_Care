from pathlib import Path

import torch

from PIL import Image

from utils.model_loader import load_trained_model
from utils.predict import predict_image


ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_DIR = ROOT_DIR / "data" / "processed" / "test"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    model, checkpoint = load_trained_model(DEVICE)

    # Select one test image
    image_path = next(
        path for path in sorted(TEST_DIR.rglob("*"))
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    result = predict_image(
        model,
        image,
        checkpoint["class_to_idx"],
        DEVICE
    )

    print("Image:", image_path.name)

    print("Actual class:", image_path.parent.name)

    print("Predicted class:", result["predicted_class"])

    print(
        f"Confidence: "
        f"{result['confidence'] * 100:.2f}%"
    )

    print("\nClass probabilities:")

    for name, probability in result["class_probabilities"].items():

        print(f"{name}: {probability * 100:.2f}%")

    print(
        "\nProbability sum:",
        sum(result["class_probabilities"].values())
    )


if __name__ == "__main__":
    main()