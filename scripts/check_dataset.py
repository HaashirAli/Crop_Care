from utils.dataset import get_dataloaders


train_loader, val_loader, test_loader = get_dataloaders()

print("Classes:", train_loader.dataset.classes)
print("Class mapping:", train_loader.dataset.class_to_idx)

assert (
    train_loader.dataset.class_to_idx
    == val_loader.dataset.class_to_idx
    == test_loader.dataset.class_to_idx
), "Class mappings do not match"

print("\nTraining images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))
print("Testing images:", len(test_loader.dataset))

print("\nTraining batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

images, labels = next(iter(train_loader))

print("\nImage batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Batch labels:", labels)
print("Image data type:", images.dtype)
print("Label data type:", labels.dtype)