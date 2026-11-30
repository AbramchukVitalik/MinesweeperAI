
import cv2
import numpy as np
import random

from pathlib import Path
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = PROJECT_ROOT / "dataset" / "cells"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "augmented"

# Количество вариаций на одно исходное изображение
AUGMENTATIONS_PER_IMAGE = 15

# Поддерживаемые форматы
IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp"
}

# Сохранять исходное изображение в augmented
SAVE_ORIGINAL = True

# Случайное начальное значение
RANDOM_SEED = None


# ============================================================
# AUGMENTATION
# ============================================================

class ImageAugmenter:

    def __init__(self):
        if RANDOM_SEED is not None:
            random.seed(RANDOM_SEED)
            np.random.seed(RANDOM_SEED)

    # --------------------------------------------------------
    # Brightness and contrast
    # --------------------------------------------------------

    @staticmethod
    def brightness_contrast(image):
        alpha = random.uniform(0.75, 1.30)
        beta = random.randint(-30, 30)

        result = image.astype(np.float32) * alpha + beta

        return np.clip(result, 0, 255).astype(np.uint8)

    # --------------------------------------------------------
    # Gamma correction
    # --------------------------------------------------------

    @staticmethod
    def gamma(image):
        gamma_value = random.uniform(0.65, 1.45)

        table = np.array([
            ((i / 255.0) ** gamma_value) * 255
            for i in range(256)
        ]).astype(np.uint8)

        return cv2.LUT(image, table)

    # --------------------------------------------------------
    # Color variation
    # --------------------------------------------------------

    @staticmethod
    def color_variation(image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        hsv = hsv.astype(np.int16)

        hsv[:, :, 0] += random.randint(-8, 8)
        hsv[:, :, 1] = (
            hsv[:, :, 1] * random.uniform(0.75, 1.25)
        ).astype(np.int16)

        hsv[:, :, 2] = (
            hsv[:, :, 2] * random.uniform(0.85, 1.15)
        ).astype(np.int16)

        hsv[:, :, 0] %= 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)

        hsv = hsv.astype(np.uint8)

        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # --------------------------------------------------------
    # Rotation and scale
    # --------------------------------------------------------

    @staticmethod
    def geometric_transform(image):
        height, width = image.shape[:2]

        angle = random.uniform(-7, 7)
        scale = random.uniform(0.92, 1.08)

        tx = random.uniform(-0.04, 0.04) * width
        ty = random.uniform(-0.04, 0.04) * height

        center = (width / 2, height / 2)

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            scale
        )

        matrix[0, 2] += tx
        matrix[1, 2] += ty

        return cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )

    # --------------------------------------------------------
    # Blur
    # --------------------------------------------------------

    @staticmethod
    def blur(image):
        choice = random.choice([3, 5])

        return cv2.GaussianBlur(
            image,
            (choice, choice),
            random.uniform(0.3, 1.2)
        )

    # --------------------------------------------------------
    # Noise
    # --------------------------------------------------------

    @staticmethod
    def noise(image):
        noise = np.random.normal(
            0,
            random.uniform(2, 12),
            image.shape
        )

        result = image.astype(np.float32) + noise

        return np.clip(result, 0, 255).astype(np.uint8)

    # --------------------------------------------------------
    # JPEG compression
    # --------------------------------------------------------

    @staticmethod
    def jpeg_artifacts(image):
        quality = random.randint(35, 95)

        success, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, quality]
        )

        if not success:
            return image

        return cv2.imdecode(
            encoded,
            cv2.IMREAD_COLOR
        )

    # --------------------------------------------------------
    # Shadow / illumination
    # --------------------------------------------------------

    @staticmethod
    def illumination(image):
        height, width = image.shape[:2]

        mask = np.ones((height, width), dtype=np.float32)

        center_x = random.randint(0, width - 1)
        center_y = random.randint(0, height - 1)

        y, x = np.ogrid[:height, :width]

        distance = np.sqrt(
            ((x - center_x) / max(width, 1)) ** 2 +
            ((y - center_y) / max(height, 1)) ** 2
        )

        strength = random.uniform(0.15, 0.45)

        mask -= distance * strength
        mask = np.clip(mask, 0.55, 1.2)

        result = image.astype(np.float32)

        result *= mask[:, :, np.newaxis]

        return np.clip(result, 0, 255).astype(np.uint8)

    # --------------------------------------------------------
    # Random augmentation pipeline
    # --------------------------------------------------------

    def augment(self, image):

        result = image.copy()

        transformations = [
            self.brightness_contrast,
            self.gamma,
            self.color_variation,
            self.geometric_transform,
            self.blur,
            self.noise,
            self.jpeg_artifacts,
            self.illumination
        ]

        # Случайно выбираем 2-5 преобразований
        count = random.randint(2, 5)

        selected = random.sample(
            transformations,
            count
        )

        for transformation in selected:
            result = transformation(result)

        return result


# ============================================================
# DATASET PROCESSOR
# ============================================================

class DatasetAugmenter:

    def __init__(self):
        self.augmenter = ImageAugmenter()

        self.stats = {
            "source_images": 0,
            "generated_images": 0,
            "errors": 0
        }

    # --------------------------------------------------------
    # Get source images
    # --------------------------------------------------------

    def get_images(self):

        images = []

        for class_dir in SOURCE_DIR.iterdir():

            if not class_dir.is_dir():
                continue

            for file in class_dir.iterdir():

                if file.suffix.lower() in IMAGE_EXTENSIONS:
                    images.append(file)

        return images

    # --------------------------------------------------------
    # Save image
    # --------------------------------------------------------

    @staticmethod
    def save_image(path, image):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        return cv2.imwrite(
            str(path),
            image
        )

    # --------------------------------------------------------
    # Process one image
    # --------------------------------------------------------

    def process_image(self, image_path):

        class_name = image_path.parent.name

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"[ERROR] Cannot read: {image_path}")
            self.stats["errors"] += 1
            return

        output_class_dir = OUTPUT_DIR / class_name

        stem = image_path.stem

        if SAVE_ORIGINAL:

            original_output = (
                output_class_dir /
                f"{stem}_original.png"
            )

            if self.save_image(original_output, image):
                self.stats["generated_images"] += 1

        for index in range(AUGMENTATIONS_PER_IMAGE):

            try:

                augmented = self.augmenter.augment(image)

                output_path = (
                    output_class_dir /
                    f"{stem}_aug_{index + 1:03d}.png"
                )

                if self.save_image(output_path, augmented):
                    self.stats["generated_images"] += 1
                else:
                    self.stats["errors"] += 1

            except Exception as error:

                print(
                    f"[ERROR] {image_path.name}: {error}"
                )

                self.stats["errors"] += 1

    # --------------------------------------------------------
    # Run
    # --------------------------------------------------------

    def run(self):

        if not SOURCE_DIR.exists():

            print("[ERROR] Source directory not found:")
            print(SOURCE_DIR)

            return

        images = self.get_images()

        if not images:

            print("[ERROR] No images found!")
            return

        self.stats["source_images"] = len(images)

        print("=" * 60)
        print("MINESWEEPER DATASET AUGMENTER")
        print("=" * 60)

        print(f"Source: {SOURCE_DIR}")
        print(f"Output: {OUTPUT_DIR}")

        print(f"Source images: {len(images)}")
        print(
            f"Variations per image: "
            f"{AUGMENTATIONS_PER_IMAGE}"
        )

        print(
            f"Expected generated images: "
            f"{len(images) * (AUGMENTATIONS_PER_IMAGE + int(SAVE_ORIGINAL))}"
        )

        print("=" * 60)

        for image_path in tqdm(
            images,
            desc="Augmenting dataset"
        ):

            self.process_image(image_path)

        print("\n" + "=" * 60)
        print("FINISHED")
        print("=" * 60)

        print(
            f"Source images: "
            f"{self.stats['source_images']}"
        )

        print(
            f"Generated images: "
            f"{self.stats['generated_images']}"
        )

        print(
            f"Errors: "
            f"{self.stats['errors']}"
        )

        print("=" * 60)


# ============================================================
# MAIN
# ============================================================

def main():

    processor = DatasetAugmenter()
    processor.run()


if __name__ == "__main__":
    main()
