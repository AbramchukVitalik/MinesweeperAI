
import re
import random
import cv2
import torch

from pathlib import Path
from collections import defaultdict
from torch.utils.data import Dataset


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CELLS_DIR = PROJECT_ROOT / "dataset" / "cells"
AUGMENTED_DIR = PROJECT_ROOT / "dataset" / "augmented"

IMAGE_SIZE = 64

CLASSES = [
    "1", "2", "3", "4", "5", "6", "7", "8",
    "closed", "empty", "exploded",
    "flag", "mine", "wrong_flag"
]

EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp"
}


# ============================================================
# FILE HELPERS
# ============================================================

def get_group_name(filename):
    """
    Получает имя исходного изображения.

    Примеры:
        000123.png          -> 000123
        000123_aug_001.png  -> 000123
        000123_original.png -> 000123
    """

    name = Path(filename).stem

    name = re.sub(
        r"_aug_\d+$",
        "",
        name
    )

    name = re.sub(
        r"_original$",
        "",
        name
    )

    return name


def get_image_files(directory):
    """
    Возвращает изображения из указанной папки.
    """

    if not directory.exists():
        return []

    return sorted(
        path
        for path in directory.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in EXTENSIONS
        )
    )


# ============================================================
# COLLECT SOURCE GROUPS
# ============================================================

def collect_groups():
    """
    Собирает исходные изображения и их аугментации.

    Важно:
    - оригиналы берутся из dataset/cells;
    - аугментации берутся из dataset/augmented;
    - копии *_original из augmented игнорируются;
    - аугментации без исходного изображения игнорируются.
    """

    groups_by_class = defaultdict(dict)

    orphan_augmentations = 0

    print("\nCOLLECTING DATASET GROUPS")
    print("-" * 75)

    for class_name in CLASSES:

        source_directory = CELLS_DIR / class_name
        augmented_directory = AUGMENTED_DIR / class_name

        source_files = get_image_files(
            source_directory
        )

        # ----------------------------------------------------
        # ORIGINAL IMAGES
        # ----------------------------------------------------

        for path in source_files:

            group_name = path.stem

            groups_by_class[class_name][group_name] = {
                "group": group_name,
                "original": str(path.resolve()),
                "augmentations": []
            }

        # ----------------------------------------------------
        # AUGMENTED IMAGES
        # ----------------------------------------------------

        augmented_files = get_image_files(
            augmented_directory
        )

        for path in augmented_files:

            # Не используем копии оригиналов.
            if path.stem.endswith("_original"):
                continue

            group_name = get_group_name(path.name)

            # Проверяем, существует ли оригинал.
            if group_name not in groups_by_class[class_name]:

                orphan_augmentations += 1

                continue

            groups_by_class[class_name][group_name][
                "augmentations"
            ].append(
                str(path.resolve())
            )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    total_groups = 0
    total_originals = 0
    total_augmentations = 0

    for class_name in CLASSES:

        class_groups = groups_by_class[class_name]

        originals = len(class_groups)

        augmentations = sum(
            len(group["augmentations"])
            for group in class_groups.values()
        )

        total_groups += len(class_groups)
        total_originals += originals
        total_augmentations += augmentations

        print(
            f"{class_name:<15}"
            f"originals={originals:<7}"
            f"augmentations={augmentations:<8}"
        )

    print("-" * 75)

    print(f"TOTAL GROUPS: {total_groups:,}")
    print(f"TOTAL ORIGINALS: {total_originals:,}")
    print(f"TOTAL AUGMENTATIONS: {total_augmentations:,}")
    print(f"ORPHAN AUGMENTATIONS IGNORED: {orphan_augmentations:,}")

    if total_groups == 0:
        raise RuntimeError(
            "Dataset is empty. Check dataset/cells directory."
        )

    return groups_by_class


# ============================================================
# DATASET SPLIT
# ============================================================

def split_groups(seed=42):
    """
    Разделяет исходные изображения на группы.

    TRAIN:
        оригиналы + все аугментации.

    VALIDATION:
        только оригиналы.

    TEST:
        только оригиналы.

    Группы одного исходного изображения
    никогда не разделяются между выборками.
    """

    random_generator = random.Random(seed)

    groups_by_class = collect_groups()

    train_records = []
    val_records = []
    test_records = []

    print("\nDATASET GROUP SPLIT")
    print("-" * 90)

    for class_index, class_name in enumerate(CLASSES):

        class_groups = list(
            groups_by_class[class_name].values()
        )

        random_generator.shuffle(class_groups)

        count = len(class_groups)

        if count < 3:
            raise RuntimeError(
                f"Class '{class_name}' has only {count} "
                f"source groups. At least 3 are required."
            )

        # ----------------------------------------------------
        # GROUP COUNTS
        # ----------------------------------------------------

        train_count = int(count * 0.70)
        val_count = int(count * 0.15)

        train_count = max(1, train_count)
        val_count = max(1, val_count)

        test_count = count - train_count - val_count

        if test_count < 1:

            test_count = 1

            train_count -= 1

        # ----------------------------------------------------
        # SPLIT GROUPS
        # ----------------------------------------------------

        train_groups = class_groups[:train_count]

        val_groups = class_groups[
            train_count:train_count + val_count
        ]

        test_groups = class_groups[
            train_count + val_count:
        ]

        # ----------------------------------------------------
        # EXPAND TRAIN
        # ----------------------------------------------------

        for group in train_groups:

            # Оригинал.
            train_records.append({

                "path": group["original"],

                "label": class_index,

                "group": group["group"],

                "class_name": class_name,

                "is_original": True

            })

            # Аугментации.
            for path in group["augmentations"]:

                train_records.append({

                    "path": path,

                    "label": class_index,

                    "group": group["group"],

                    "class_name": class_name,

                    "is_original": False

                })

        # ----------------------------------------------------
        # EXPAND VALIDATION
        # ----------------------------------------------------

        for group in val_groups:

            val_records.append({

                "path": group["original"],

                "label": class_index,

                "group": group["group"],

                "class_name": class_name,

                "is_original": True

            })

        # ----------------------------------------------------
        # EXPAND TEST
        # ----------------------------------------------------

        for group in test_groups:

            test_records.append({

                "path": group["original"],

                "label": class_index,

                "group": group["group"],

                "class_name": class_name,

                "is_original": True

            })

        train_originals = len(train_groups)

        train_augmentations = sum(
            len(group["augmentations"])
            for group in train_groups
        )

        print(
            f"{class_name:<12}"
            f"groups={count:<6}"
            f"train={train_originals:<5}"
            f"aug={train_augmentations:<7}"
            f"val={len(val_groups):<5}"
            f"test={len(test_groups):<5}"
        )

    # --------------------------------------------------------
    # SHUFFLE
    # --------------------------------------------------------

    random_generator.shuffle(train_records)
    random_generator.shuffle(val_records)
    random_generator.shuffle(test_records)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("-" * 90)

    print("\nFINAL DATASET")

    print(
        f"TRAIN:      {len(train_records):,} images "
        f"(originals + augmentations)"
    )

    print(
        f"VALIDATION: {len(val_records):,} original images"
    )

    print(
        f"TEST:       {len(test_records):,} original images"
    )

    # --------------------------------------------------------
    # CHECK GROUP LEAKAGE
    # --------------------------------------------------------

    train_groups = {
        (record["class_name"], record["group"])
        for record in train_records
    }

    val_groups = {
        (record["class_name"], record["group"])
        for record in val_records
    }

    test_groups = {
        (record["class_name"], record["group"])
        for record in test_records
    }

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    assert all(
        record["is_original"]
        for record in val_records
    )

    assert all(
        record["is_original"]
        for record in test_records
    )

    print("\nGROUP LEAKAGE CHECK: PASSED")
    print("VALIDATION ORIGINALS CHECK: PASSED")
    print("TEST ORIGINALS CHECK: PASSED")

    return (
        train_records,
        val_records,
        test_records
    )


# ============================================================
# PYTORCH DATASET
# ============================================================

class MinesweeperDataset(Dataset):

    def __init__(self, records):

        self.records = records

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image = cv2.imread(
            record["path"]
        )

        if image is None:

            raise RuntimeError(
                f"Cannot read image: {record['path']}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        image = image.astype(
            "float32"
        ) / 255.0

        # HWC -> CHW

        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        )

        # Normalize to [-1, 1]

        image = (image - 0.5) / 0.5

        label = torch.tensor(
            record["label"],
            dtype=torch.long
        )

        return image, label
