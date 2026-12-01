
import json
import random
import time

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.model_training.model import MinesweeperCNN
from src.model_training.dataset import (
    CLASSES,
    PROJECT_ROOT,
    MinesweeperDataset,
    split_groups
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = PROJECT_ROOT / "models" / "minesweeper_cnn"

EPOCHS = 60
BATCH_SIZE = 64

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

PATIENCE = 10
SEED = 42

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# TIME FORMATTING
# ============================================================

def format_time(seconds):

    seconds = max(0, int(seconds))

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


# ============================================================
# DATASET MANIFEST
# ============================================================

def save_manifest(train_records, val_records, test_records):

    def serialize(records):

        result = []

        for record in records:

            result.append({
                "path": str(record["path"]),
                "label": int(record["label"]),
                "group": str(record["group"]),
                "class_name": str(record["class_name"])
            })

        return result

    manifest = {
        "classes": list(CLASSES),

        "train": serialize(train_records),
        "val": serialize(val_records),
        "test": serialize(test_records)
    }

    path = MODEL_DIR / "split_manifest.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Dataset manifest saved: {path}")


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(records):

    labels = [
        int(record["label"])
        for record in records
    ]

    counts = np.bincount(
        labels,
        minlength=len(CLASSES)
    )

    weights = np.zeros(len(CLASSES), dtype=np.float32)

    for i, count in enumerate(counts):

        if count > 0:
            weights[i] = 1.0 / np.sqrt(count)

    weights /= weights.mean()

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    epoch
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc=f"Training  [{epoch}/{EPOCHS}]",
        unit="batch",
        dynamic_ncols=True,
        leave=True
    )

    for images, labels in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

        current_loss = total_loss / total
        current_accuracy = 100.0 * correct / total

        progress.set_postfix({
            "loss": f"{current_loss:.4f}",
            "acc": f"{current_accuracy:.2f}%",
            "img/s": f"{total / max(progress.format_dict['elapsed'], 0.001):.1f}"
        })

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    epoch
):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc=f"Validation [{epoch}/{EPOCHS}]",
        unit="batch",
        dynamic_ncols=True,
        leave=True
    )

    for images, labels in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        outputs = model(images)

        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

        current_loss = total_loss / total
        current_accuracy = 100.0 * correct / total

        progress.set_postfix({
            "loss": f"{current_loss:.4f}",
            "acc": f"{current_accuracy:.2f}%",
            "img/s": f"{total / max(progress.format_dict['elapsed'], 0.001):.1f}"
        })

    average_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    epoch,
    val_loss,
    val_accuracy
):

    checkpoint = {

        "model_state_dict": model.state_dict(),

        "classes": list(CLASSES),

        "image_size": 64,

        "epoch": epoch,

        "val_loss": val_loss,

        "val_accuracy": val_accuracy

    }

    path = MODEL_DIR / "best_model.pth"

    torch.save(checkpoint, path)

    return path


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(history):

    path = MODEL_DIR / "history.json"

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            history,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# SAVE GRAPHS
# ============================================================

def save_graphs(history):

    epochs = range(1, len(history["train_loss"]) + 1)

    # LOSS

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_loss"],
        label="Train Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Minesweeper CNN - Loss")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / "loss.png",
        dpi=150
    )

    plt.close()

    # ACCURACY

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history["train_accuracy"],
        label="Train Accuracy"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")

    plt.title("Minesweeper CNN - Accuracy")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / "accuracy.png",
        dpi=150
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    training_start = time.perf_counter()

    print()
    print("=" * 65)
    print("              MINESWEEPER CNN TRAINING")
    print("=" * 65)

    print(f"\nDEVICE: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    else:

        print("GPU: Not available, using CPU")

    print(f"\nEPOCHS: {EPOCHS}")
    print(f"BATCH SIZE: {BATCH_SIZE}")
    print(f"LEARNING RATE: {LEARNING_RATE}")
    print(f"WEIGHT DECAY: {WEIGHT_DECAY}")
    print(f"EARLY STOPPING PATIENCE: {PATIENCE}")

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("LOADING DATASET")
    print("=" * 65)

    train_records, val_records, test_records = split_groups(
        seed=SEED
    )

    train_dataset = MinesweeperDataset(train_records)
    val_dataset = MinesweeperDataset(val_records)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    print(f"\nCLASSES: {len(CLASSES)}")

    print(f"TRAIN IMAGES: {len(train_dataset):,}")
    print(f"VALIDATION IMAGES: {len(val_dataset):,}")
    print(f"TEST IMAGES: {len(test_records):,}")

    print(f"TRAIN BATCHES: {len(train_loader)}")
    print(f"VALIDATION BATCHES: {len(val_loader)}")

    print("\nCLASS DISTRIBUTION:")

    print("-" * 45)

    for class_index, class_name in enumerate(CLASSES):

        count = sum(
            1
            for record in train_records
            if int(record["label"]) == class_index
        )

        print(f"{class_name:<15} {count:>10,}")

    print("-" * 45)

    save_manifest(
        train_records,
        val_records,
        test_records
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INITIALIZING MODEL")
    print("=" * 65)

    model = MinesweeperCNN(
        num_classes=len(CLASSES)
    ).to(DEVICE)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")

    # --------------------------------------------------------
    # LOSS AND OPTIMIZER
    # --------------------------------------------------------

    class_weights = calculate_class_weights(
        train_records
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    history = {

        "train_loss": [],
        "val_loss": [],

        "train_accuracy": [],
        "val_accuracy": [],

        "learning_rate": [],
        "epoch_time": []

    }

    best_val_loss = float("inf")
    best_val_accuracy = 0.0

    best_epoch = 0
    epochs_without_improvement = 0

    epoch_times = []

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TRAINING STARTED")
    print("=" * 65)

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.perf_counter()

        print("\n")
        print("=" * 65)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("=" * 65)

        # TRAINING

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            epoch
        )

        # VALIDATION

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
            epoch
        )

        # SCHEDULER

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # TIME

        epoch_time = time.perf_counter() - epoch_start

        epoch_times.append(epoch_time)

        total_elapsed = time.perf_counter() - training_start

        average_epoch_time = sum(epoch_times) / len(epoch_times)

        remaining_epochs = EPOCHS - epoch

        estimated_remaining = (
            average_epoch_time * remaining_epochs
        )

        # HISTORY

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        history["learning_rate"].append(current_lr)
        history["epoch_time"].append(epoch_time)

        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        print("\n" + "-" * 65)
        print("EPOCH RESULTS")
        print("-" * 65)

        print(f"\nTrain Loss:       {train_loss:.4f}")
        print(f"Train Accuracy:   {train_accuracy:.2f}%")

        print(f"\nVal Loss:         {val_loss:.4f}")
        print(f"Val Accuracy:     {val_accuracy:.2f}%")

        print(f"\nLearning Rate:    {current_lr:.7f}")

        print("\n" + "-" * 65)
        print("TIME INFORMATION")
        print("-" * 65)

        print(f"\nEpoch Time:          {format_time(epoch_time)}")
        print(f"Total Time:          {format_time(total_elapsed)}")
        print(f"Average Epoch Time:  {format_time(average_epoch_time)}")
        print(f"Estimated Remaining: {format_time(estimated_remaining)}")

        # ----------------------------------------------------
        # BEST MODEL
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_val_accuracy = val_accuracy

            best_epoch = epoch

            epochs_without_improvement = 0

            checkpoint_path = save_checkpoint(
                model,
                epoch,
                val_loss,
                val_accuracy
            )

            print("\n" + "=" * 65)
            print("NEW BEST MODEL SAVED!")
            print("=" * 65)

            print(f"Epoch: {epoch}")
            print(f"Validation Loss: {val_loss:.4f}")
            print(f"Validation Accuracy: {val_accuracy:.2f}%")
            print(f"Path: {checkpoint_path}")

        else:

            epochs_without_improvement += 1

            print(
                f"\nNo improvement: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        save_history(history)

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if epochs_without_improvement >= PATIENCE:

            print("\n" + "=" * 65)
            print("EARLY STOPPING")
            print("=" * 65)

            print(
                f"No validation improvement for "
                f"{PATIENCE} consecutive epochs."
            )

            break

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    total_training_time = time.perf_counter() - training_start

    print("\n\n")
    print("=" * 65)
    print("TRAINING FINISHED")
    print("=" * 65)

    print(f"\nBest Epoch:          {best_epoch}")
    print(f"Best Val Loss:       {best_val_loss:.4f}")
    print(f"Best Val Accuracy:   {best_val_accuracy:.2f}%")

    print(f"\nTotal Training Time: {format_time(total_training_time)}")

    # --------------------------------------------------------
    # SAVE FINAL FILES
    # --------------------------------------------------------

    save_history(history)

    save_graphs(history)

    print("\n" + "=" * 65)
    print("OUTPUT FILES")
    print("=" * 65)

    print(f"\nModel:    {MODEL_DIR / 'best_model.pth'}")
    print(f"History:  {MODEL_DIR / 'history.json'}")
    print(f"Manifest: {MODEL_DIR / 'split_manifest.json'}")
    print(f"Loss:     {MODEL_DIR / 'loss.png'}")
    print(f"Accuracy: {MODEL_DIR / 'accuracy.png'}")

    print("\n" + "=" * 65)
    print("ALL DONE!")
    print("=" * 65)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
