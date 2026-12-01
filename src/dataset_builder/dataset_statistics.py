
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIRS = {
    "original": PROJECT_ROOT / "dataset" / "cells",
    "augmented": PROJECT_ROOT / "dataset" / "augmented",
}

CLASSES = [
    "1", "2", "3", "4", "5", "6", "7", "8",
    "closed", "empty", "exploded",
    "flag", "mine", "wrong_flag"
]

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def count_images(folder):
    if not folder.exists():
        return 0

    return sum(
        1 for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )


def main():
    totals = defaultdict(int)

    print("=" * 75)
    print("MINESWEEPER DATASET STATISTICS")
    print("=" * 75)

    print(f"{'CLASS':<15}{'ORIGINAL':>15}{'AUGMENTED':>15}{'TOTAL':>15}")
    print("-" * 75)

    for class_name in CLASSES:
        original = count_images(DATASET_DIRS["original"] / class_name)
        augmented = count_images(DATASET_DIRS["augmented"] / class_name)

        total = original + augmented

        totals["original"] += original
        totals["augmented"] += augmented
        totals["total"] += total

        print(
            f"{class_name:<15}"
            f"{original:>15}"
            f"{augmented:>15}"
            f"{total:>15}"
        )

    print("-" * 75)
    print(
        f"{'TOTAL':<15}"
        f"{totals['original']:>15}"
        f"{totals['augmented']:>15}"
        f"{totals['total']:>15}"
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
