from pathlib import Path
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from utils.transforms import train_transform, eval_transform


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"

BATCH_SIZE = 16


def get_dataloaders(batch_size=BATCH_SIZE):

    train_dataset = ImageFolder(
        root=DATA_DIR / "train",
        transform=train_transform
    )

    val_dataset = ImageFolder(
        root=DATA_DIR / "val",
        transform=eval_transform
    )

    test_dataset = ImageFolder(
        root=DATA_DIR / "test",
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader