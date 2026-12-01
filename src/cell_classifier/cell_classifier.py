
import cv2
import torch
import numpy as np

from pathlib import Path

from src.cell_classifier.cell_labels import CELL_LABELS
from src.model_training.model import MinesweeperCNN


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "minesweeper_cnn"
    / "best_model.pth"
)

DEFAULT_IMAGE_SIZE = 64
DEFAULT_CONFIDENCE_THRESHOLD = 0.50

BATCH_SIZE = 256


# ============================================================
# CELL CLASSIFIER
# ============================================================

class CellClassifier:

    def __init__(
        self,
        model_path=MODEL_PATH,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        device=None
    ):

        self.labels = CELL_LABELS

        self.model_path = Path(model_path)

        self.confidence_threshold = float(
            confidence_threshold
        )

        self.device = (
            torch.device(device)
            if device is not None
            else torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.model = None
        self.classes = []
        self.image_size = DEFAULT_IMAGE_SIZE
        self.is_loaded = False

        self.load_model()

    # ========================================================
    # LOAD MODEL
    # ========================================================

    def load_model(self):

        if not self.model_path.exists():

            print(
                f"[CellClassifier] Model not found: "
                f"{self.model_path}"
            )

            self.is_loaded = False
            return False

        try:

            checkpoint = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True
            )

            self.classes = checkpoint["classes"]

            self.image_size = int(
                checkpoint.get(
                    "image_size",
                    DEFAULT_IMAGE_SIZE
                )
            )

            unknown_classes = [
                name for name in self.classes
                if name not in self.labels
            ]

            if unknown_classes:

                raise ValueError(
                    f"Unknown classes in model: "
                    f"{unknown_classes}"
                )

            self.model = MinesweeperCNN(
                num_classes=len(self.classes)
            ).to(self.device)

            self.model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            self.model.eval()

            # ------------------------------------------------
            # CPU OPTIMIZATION
            # ------------------------------------------------

            if self.device.type == "cpu":

                torch.set_num_threads(
                    min(
                        4,
                        max(
                            1,
                            torch.get_num_threads()
                        )
                    )
                )

            # ------------------------------------------------
            # CUDA OPTIMIZATION
            # ------------------------------------------------

            if self.device.type == "cuda":

                torch.backends.cudnn.benchmark = True

            self.is_loaded = True

            print("=" * 55)
            print("[CellClassifier] CNN loaded")
            print("=" * 55)

            print(f"Model: {self.model_path}")
            print(f"Device: {self.device}")
            print(f"Image size: {self.image_size}")
            print(f"Classes: {len(self.classes)}")
            print(
                f"Confidence threshold: "
                f"{self.confidence_threshold:.2f}"
            )

            print("-" * 55)

            for index, class_name in enumerate(self.classes):

                print(
                    f"{index:02d}: "
                    f"{class_name:<15}"
                    f"{self.labels[class_name]}"
                )

            print("=" * 55)

            return True

        except Exception as error:

            self.model = None
            self.is_loaded = False

            print(
                f"[CellClassifier] Loading error: "
                f"{error}"
            )

            return False

    # ========================================================
    # IMAGE PREPROCESSING
    # ========================================================

    def preprocess(self, cell_image):

        if (
            cell_image is None
            or not isinstance(cell_image, np.ndarray)
            or cell_image.size == 0
        ):
            return None

        # ----------------------------------------------------
        # COLOR CONVERSION
        # ----------------------------------------------------

        if cell_image.ndim == 2:

            image = cv2.cvtColor(
                cell_image,
                cv2.COLOR_GRAY2RGB
            )

        elif cell_image.ndim == 3:

            if cell_image.shape[2] == 3:

                image = cv2.cvtColor(
                    cell_image,
                    cv2.COLOR_BGR2RGB
                )

            elif cell_image.shape[2] == 4:

                image = cv2.cvtColor(
                    cell_image,
                    cv2.COLOR_BGRA2RGB
                )

            else:

                return None

        else:

            return None

        # ----------------------------------------------------
        # RESIZE
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            (
                self.image_size,
                self.image_size
            ),
            interpolation=cv2.INTER_AREA
        )

        # ----------------------------------------------------
        # NORMALIZATION
        # ----------------------------------------------------

        image = image.astype(
            np.float32
        )

        image *= (1.0 / 255.0)

        image -= 0.5
        image *= 2.0

        # HWC -> CHW
        image = np.transpose(
            image,
            (2, 0, 1)
        )

        return np.ascontiguousarray(
            image,
            dtype=np.float32
        )

    # ========================================================
    # PREPROCESS BATCH
    # ========================================================

    def preprocess_batch(self, images):

        tensors = []
        valid_indices = []

        for index, image in enumerate(images):

            try:

                processed = self.preprocess(
                    image
                )

                if processed is None:
                    continue

                tensors.append(
                    processed
                )

                valid_indices.append(
                    index
                )

            except Exception:
                continue

        if not tensors:

            return None, []

        batch = np.stack(
            tensors,
            axis=0
        )

        return batch, valid_indices

    # ========================================================
    # CLASSIFY BATCH
    # ========================================================

    def classify_batch(self, images):

        if not images:

            return []

        results = [
            self._result("unknown", 0.0)
            for _ in images
        ]

        if not self.is_loaded or self.model is None:

            return results

        # ----------------------------------------------------
        # PREPROCESS
        # ----------------------------------------------------

        batch_array, valid_indices = (
            self.preprocess_batch(images)
        )

        if batch_array is None:
            return results

        # ----------------------------------------------------
        # INFERENCE
        # ----------------------------------------------------

        try:

            for start in range(
                0,
                len(valid_indices),
                BATCH_SIZE
            ):

                end = start + BATCH_SIZE

                batch_numpy = batch_array[
                    start:end
                ]

                batch = torch.from_numpy(
                    batch_numpy
                ).to(self.device)

                with torch.inference_mode():

                    outputs = self.model(
                        batch
                    )

                    probabilities = torch.softmax(
                        outputs,
                        dim=1
                    )

                    confidences, predictions = (
                        probabilities.max(
                            dim=1
                        )
                    )

                confidences = (
                    confidences.cpu().numpy()
                )

                predictions = (
                    predictions.cpu().numpy()
                )

                # ------------------------------------------------
                # SAVE RESULTS
                # ------------------------------------------------

                for local_index in range(
                    len(predictions)
                ):

                    original_index = (
                        valid_indices[
                            start + local_index
                        ]
                    )

                    confidence = float(
                        confidences[local_index]
                    )

                    class_index = int(
                        predictions[local_index]
                    )

                    label = self.classes[
                        class_index
                    ]

                    if (
                        confidence
                        < self.confidence_threshold
                    ):

                        results[original_index] = (
                            self._result(
                                "unknown",
                                confidence
                            )
                        )

                    else:

                        results[original_index] = (
                            self._result(
                                label,
                                confidence
                            )
                        )

        except Exception as error:

            print(
                f"[CellClassifier] Batch error: "
                f"{error}"
            )

        return results

    # ========================================================
    # CLASSIFY ONE CELL
    # ========================================================

    def classify(self, cell_image):

        return self.classify_batch(
            [cell_image]
        )[0]

    # ========================================================
    # CLASSIFY GRID
    # ========================================================

    def classify_grid(self, extracted):

        if not extracted:
            return []

        images = [
            cell.get(
                "inner",
                cell.get("full")
            )
            for cell in extracted
        ]

        predictions = self.classify_batch(
            images
        )

        results = []

        for cell, prediction in zip(
            extracted,
            predictions
        ):

            prediction.update({

                "row": cell["row"],
                "col": cell["col"]

            })

            results.append(
                prediction
            )

        return results

    # ========================================================
    # BUILD MATRIX
    # ========================================================

    def build_matrix(
        self,
        predictions,
        rows=9,
        cols=9
    ):

        matrix = [
            ["unknown" for _ in range(cols)]
            for _ in range(rows)
        ]

        for prediction in predictions:

            row = prediction["row"]
            col = prediction["col"]

            if (
                0 <= row < rows
                and 0 <= col < cols
            ):

                matrix[row][col] = (
                    prediction["label"]
                )

        return matrix

    # ========================================================
    # TOP PREDICTIONS
    # ========================================================

    def classify_top_k(
        self,
        cell_image,
        top_k=3
    ):

        if (
            cell_image is None
            or not isinstance(cell_image, np.ndarray)
            or cell_image.size == 0
        ):

            return []

        if not self.is_loaded or self.model is None:
            return []

        try:

            batch_array, valid_indices = (
                self.preprocess_batch(
                    [cell_image]
                )
            )

            if batch_array is None:
                return []

            batch = torch.from_numpy(
                batch_array
            ).to(self.device)

            with torch.inference_mode():

                outputs = self.model(
                    batch
                )

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )

                count = min(
                    top_k,
                    len(self.classes)
                )

                values, indices = torch.topk(
                    probabilities,
                    count,
                    dim=1
                )

            results = []

            for probability, index in zip(
                values[0],
                indices[0]
            ):

                label = self.classes[
                    int(index.item())
                ]

                results.append({

                    "label": label,

                    "name": self.labels[label],

                    "confidence": float(
                        probability.item()
                    )

                })

            return results

        except Exception as error:

            print(
                f"[CellClassifier] Top-K error: "
                f"{error}"
            )

            return []

    # ========================================================
    # RELOAD MODEL
    # ========================================================

    def reload_model(self):

        self.model = None
        self.classes = []
        self.is_loaded = False

        return self.load_model()

    # ========================================================
    # RESULT
    # ========================================================

    def _result(
        self,
        label,
        confidence
    ):

        return {

            "label": label,

            "confidence": float(
                confidence
            )

        }
