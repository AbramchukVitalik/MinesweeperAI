
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.model_training.model import MinesweeperCNN
from src.model_training.dataset import (
    CLASSES,
    PROJECT_ROOT,
    MinesweeperDataset
)


MODEL_DIR = PROJECT_ROOT / "models" / "minesweeper_cnn"
MODEL_PATH = MODEL_DIR / "best_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    print("=" * 65)
    print("MINESWEEPER CNN EVALUATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    manifest_path = MODEL_DIR / "split_manifest.json"

    with open(
        manifest_path,
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    test_records = manifest["test"]

    dataset = MinesweeperDataset(test_records)

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = MinesweeperCNN(
        num_classes=len(classes)
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    y_true = []
    y_pred = []
    errors = []

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(loader):

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = probabilities.argmax(dim=1)

            y_true.extend(
                labels.numpy().tolist()
            )

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

            for i in range(len(labels)):

                true_label = labels[i].item()
                predicted_label = predictions[i].item()

                if true_label != predicted_label:

                    errors.append({
                        "true": classes[true_label],
                        "predicted": classes[predicted_label],
                        "confidence": float(
                            probabilities[i, predicted_label].item()
                        ),
                        "path": test_records[
                            batch_index * 64 + i
                        ]["path"]
                    })

    print("\nCLASSIFICATION REPORT")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0,
        digits=4
    )

    print(report)

    accuracy = np.mean(
        np.array(y_true) == np.array(y_pred)
    )

    print(f"\nTOTAL ACCURACY: {accuracy * 100:.2f}%")

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(classes)))
    )

    fig, ax = plt.subplots(
        figsize=(13, 11)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    plt.title("Minesweeper CNN Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / "confusion_matrix.png",
        dpi=180
    )

    plt.close()

    # --------------------------------------------------------
    # Save errors
    # --------------------------------------------------------

    with open(
        MODEL_DIR / "errors.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            errors,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"\nIncorrect predictions: {len(errors)}")
    print(f"Errors saved: {MODEL_DIR / 'errors.json'}")
    print(f"Matrix saved: {MODEL_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
