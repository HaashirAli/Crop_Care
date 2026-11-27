from pathlib import Path

import torch

from models.mobilenet import build_model


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "best_model.pth"


def load_trained_model(device, model_path=MODEL_PATH):

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    class_to_idx = checkpoint["class_to_idx"]

    num_classes = len(class_to_idx)

    model = build_model(
        num_classes=num_classes,
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    return model, checkpoint