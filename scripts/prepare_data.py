from pathlib import Path
from PIL import Image
import hashlib
import random
import shutil
import argparse

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw" / "plantvillage"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___healthy"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def inspect_dataset():
    dataset = {}
    seen_hashes = set()

    for class_name in CLASSES:
        class_dir = RAW_DIR / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing category: {class_name}")

        valid_images = []
        corrupted = 0
        duplicates = 0

        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as image:
                    image.load()

                image_hash = hashlib.sha256(
                    image_path.read_bytes()
                ).hexdigest()

                if image_hash in seen_hashes:
                    duplicates += 1
                    continue

                seen_hashes.add(image_hash)
                valid_images.append(image_path)

            except (OSError, ValueError):
                corrupted += 1

        dataset[class_name] = valid_images

        print(f"\nCategory: {class_name}")
        print(f"Valid images: {len(valid_images)}")
        print(f"Corrupted images: {corrupted}")
        print(f"Duplicate images: {duplicates}")

    return dataset

def prepare_dataset(dataset, per_class=900, seed=42):
    rng = random.Random(seed)

    # Check that every class has enough images
    for class_name, images in dataset.items():
        if len(images) < per_class:
            raise ValueError(
                f"{class_name} has fewer than {per_class} images"
            )

    # Prevent mixing old and new dataset splits
    for split in ["train", "val", "test"]:
        split_dir = PROCESSED_DIR / split

        if split_dir.exists() and any(split_dir.iterdir()):
            raise RuntimeError(
                f"{split_dir} is not empty. Clear old splits first."
            )

    for class_name, images in dataset.items():

        # Randomly select images
        selected = rng.sample(images, per_class)

        # Calculate split boundaries
        train_end = int(per_class * 0.70)
        val_end = train_end + int(per_class * 0.15)

        splits = {
            "train": selected[:train_end],
            "val": selected[train_end:val_end],
            "test": selected[val_end:]
        }

        # Copy images into their respective directories
        for split_name, split_images in splits.items():

            destination = PROCESSED_DIR / split_name / class_name
            destination.mkdir(parents=True, exist_ok=True)

            for image_path in split_images:
                shutil.copy2(
                    image_path,
                    destination / image_path.name
                )

            print(
                f"{split_name} | {class_name}: "
                f"{len(split_images)} images"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--per-class",
        type=int,
        default=900
    )

    args = parser.parse_args()

    if args.per_class < 10:
        parser.error("--per-class must be at least 10")

    dataset = inspect_dataset()

    total = sum(len(images) for images in dataset.values())
    print(f"\nTotal valid unique images: {total}")

    prepare_dataset(dataset, per_class=args.per_class)

    print("\nDataset preparation completed successfully!")