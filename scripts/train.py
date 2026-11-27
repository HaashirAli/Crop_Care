import torch
import torch.nn as nn
import torch.optim as optim
import time
import json
from pathlib import Path

from models.mobilenet import build_model
from utils.dataset import get_dataloaders


LEARNING_RATE = 0.001
NUM_CLASSES = 6

EPOCHS = 10
PATIENCE = 3

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "best_model.pth"
HISTORY_PATH = ROOT_DIR / "results" / "training_history.json"



DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    # Keep the frozen feature extractor in evaluation mode
    model.features.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(device)
        labels = labels.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        # Track loss
        running_loss += loss.item() * images.size(0)

        # Track correct predictions
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        # Display training progress
        if (batch_idx + 1) % 20 == 0 or batch_idx + 1 == len(loader):
            print(
                f"Batch {batch_idx + 1}/{len(loader)} | "
                f"Loss: {loss.item():.4f} | "
                f"Accuracy: {100 * correct / total:.2f}%",
                flush=True
            )

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy

def validate_one_epoch(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            # Forward propagation
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            # Calculate correct predictions
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy

def main():

    torch.manual_seed(42)

    train_loader, val_loader, test_loader = get_dataloaders()

    model = build_model(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    training_start = time.time()

    print("Device:", DEVICE)
    print("Maximum epochs:", EPOCHS)
    print("\nStarting training...\n")

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 45)

        # Training
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE
        )

        # Validation
        print("\nStarting validation...")

        val_loss, val_accuracy = validate_one_epoch(
            model,
            val_loader,
            criterion,
            DEVICE
        )

        epoch_time = time.time() - epoch_start

        # Store epoch metrics
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "epoch_time": epoch_time
        })

        print(f"\nTraining loss: {train_loss:.4f}")
        print(f"Training accuracy: {train_accuracy:.2f}%")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Validation accuracy: {val_accuracy:.2f}%")
        print(f"Epoch time: {epoch_time / 60:.2f} minutes")

        # Save the best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "class_to_idx": train_loader.dataset.class_to_idx,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, MODEL_PATH)

            print("Best model saved!")

        else:
            epochs_without_improvement += 1

            print(
                f"No improvement: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        # Save training history after every epoch
        with open(HISTORY_PATH, "w") as file:
            json.dump(history, file, indent=4)

        # Early stopping
        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered!")
            break

    total_time = time.time() - training_start

    print("\nTraining completed!")
    print("-" * 45)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Accuracy at best epoch: {best_val_accuracy:.2f}%")
    print(f"Total training time: {total_time / 60:.2f} minutes")

    print(f"\nModel saved at: {MODEL_PATH}")
    print(f"History saved at: {HISTORY_PATH}")

if __name__ == "__main__":
        main()