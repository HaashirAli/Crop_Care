import torch
import json
from pathlib import Path
from utils.model_loader import load_trained_model
import torch.nn as nn
from utils.dataset import get_dataloaders
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT_DIR / "results"

def evaluate_model(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for batch_idx, (images, labels) in enumerate(loader):

            images = images.to(device)
            labels = labels.to(device)

            # Forward propagation
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            # Generate predictions
            predictions = outputs.argmax(dim=1)

            # Track accuracy
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            # Store actual and predicted labels
            all_labels.extend(labels.cpu().tolist())

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            # Display evaluation progress
            if (batch_idx + 1) % 10 == 0 or batch_idx + 1 == len(loader):

                print(
                    f"Batch {batch_idx + 1}/{len(loader)} | "
                    f"Accuracy: {100 * correct / total:.2f}%",
                    flush=True
                )

    test_loss = running_loss / total
    test_accuracy = 100 * correct / total

    return test_loss, test_accuracy, all_labels, all_predictions

def calculate_metrics(all_labels, all_predictions):

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    return metrics

def generate_classification_report(
    all_labels,
    all_predictions,
    class_to_idx
):

    class_names = sorted(
        class_to_idx,
        key=class_to_idx.get
    )

    class_indices = [
        class_to_idx[name] for name in class_names
    ]

    class_names = [
        name.replace("Tomato___", "").replace("_", " ").title()
        for name in class_names
    ]

    # Human-readable report
    report_text = classification_report(
        all_labels,
        all_predictions,
        labels=class_indices,
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    # Machine-readable report
    report_dict = classification_report(
        all_labels,
        all_predictions,
        labels=class_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    return report_text, report_dict

def generate_confusion_matrix(
    all_labels,
    all_predictions,
    class_to_idx
):

    # Arrange class names according to their indices
    class_names = sorted(
        class_to_idx,
        key=class_to_idx.get
    )

    class_indices = [
        class_to_idx[name] for name in class_names
    ]

    # Format class names
    class_names = [
        name.replace("Tomato___", "").replace("_", " ").title()
        for name in class_names
    ]

    # Calculate confusion matrix
    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=class_indices
    )

    return matrix, class_names

def plot_confusion_matrix(matrix, class_names):

    fig, ax = plt.subplots(figsize=(10, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    display.plot(
        cmap="Greens",
        ax=ax,
        values_format="d",
        xticks_rotation=45,
        colorbar=True
    )

    ax.set_title(
        "CropCare - Confusion Matrix",
        fontsize=16,
        pad=20
    )

    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel("Actual Disease")

    fig.tight_layout()

    return fig

def save_evaluation_results(
    metrics,
    report_text,
    report_dict,
    matrix,
    class_names,
    fig,
    all_labels,
    all_predictions,
    checkpoint
):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save overall evaluation metrics
    with open(RESULTS_DIR / "test_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # Save classification report as JSON
    with open(RESULTS_DIR / "classification_report.json", "w") as file:
        json.dump(report_dict, file, indent=4)

    # Save classification report as text
    with open(RESULTS_DIR / "classification_report.txt", "w") as file:
        file.write(report_text)

    # Save numerical confusion matrix
    matrix_data = {
        "class_names": class_names,
        "matrix": matrix.tolist()
    }

    with open(RESULTS_DIR / "confusion_matrix.json", "w") as file:
        json.dump(matrix_data, file, indent=4)

    # Save confusion matrix visualization
    fig.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=150,
        bbox_inches="tight"
    )

    # Save individual predictions
    predictions_data = {
        "class_to_idx": checkpoint["class_to_idx"],
        "actual_labels": all_labels,
        "predicted_labels": all_predictions
    }

    with open(RESULTS_DIR / "test_predictions.json", "w") as file:
        json.dump(predictions_data, file, indent=4)

    print("\nEvaluation results saved successfully!")
    print("Results directory:", RESULTS_DIR)

def main():

    model, checkpoint = load_trained_model(DEVICE)

    _, _, test_loader = get_dataloaders()

    criterion = nn.CrossEntropyLoss()

    # Verify class mappings
    if test_loader.dataset.class_to_idx != checkpoint["class_to_idx"]:
        raise ValueError(
            "Test dataset and model class mappings do not match!"
        )

    print("Device:", DEVICE)
    print("Model loaded successfully!")
    print("Saved epoch:", checkpoint["epoch"])

    print(
        f"Validation accuracy: "
        f"{checkpoint['val_accuracy']:.2f}%"
    )

    print("Test images:", len(test_loader.dataset))
    print("Test batches:", len(test_loader))

    print("\nStarting test evaluation...\n")

    # Evaluate model
    test_loss, test_accuracy, all_labels, all_predictions = evaluate_model(
        model,
        test_loader,
        criterion,
        DEVICE
    )

    # Calculate overall metrics
    metrics = calculate_metrics(
        all_labels,
        all_predictions
    )

    correct_predictions = sum(
        actual == predicted
        for actual, predicted in zip(
            all_labels,
            all_predictions
        )
    )

    incorrect_predictions = len(all_labels) - correct_predictions

    # Add additional evaluation information
    metrics.update({
        "test_loss": test_loss,
        "total_samples": len(all_labels),
        "correct_predictions": correct_predictions,
        "incorrect_predictions": incorrect_predictions,
        "checkpoint_epoch": checkpoint["epoch"],
        "validation_loss": checkpoint["val_loss"],
        "validation_accuracy": checkpoint["val_accuracy"] / 100,
        "dataset": "PlantVillage",
        "split": "test",
        "averaging": "macro"
    })

    # Display evaluation metrics
    print("\nTest evaluation completed!")
    print("-" * 45)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro precision: {metrics['precision'] * 100:.2f}%")
    print(f"Macro recall: {metrics['recall'] * 100:.2f}%")
    print(f"Macro F1-score: {metrics['f1_score'] * 100:.2f}%")

    print("-" * 45)

    print("Total test images:", len(all_labels))
    print("Correct predictions:", correct_predictions)
    print("Incorrect predictions:", incorrect_predictions)

    # Generate classification report
    report_text, report_dict = generate_classification_report(
        all_labels,
        all_predictions,
        checkpoint["class_to_idx"]
    )

    print("\nClassification Report")
    print("-" * 65)
    print(report_text)

    # Generate confusion matrix
    matrix, class_names = generate_confusion_matrix(
        all_labels,
        all_predictions,
        checkpoint["class_to_idx"]
    )

    print("\nConfusion Matrix")
    print("-" * 45)
    print(matrix)

    # Visualize confusion matrix
    fig = plot_confusion_matrix(
        matrix,
        class_names
    )

    # Save all evaluation results
    save_evaluation_results(
        metrics,
        report_text,
        report_dict,
        matrix,
        class_names,
        fig,
        all_labels,
        all_predictions,
        checkpoint
    )

    plt.close(fig)


if __name__ == "__main__":
    main()
