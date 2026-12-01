# recognition_correction.py

import cv2
import numpy as np
import time
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QFileDialog
from PyQt6.QtGui import QGuiApplication

from src.board_detection.board_detector import BoardDetector
from src.grid_extractor.grid_extractor import GridExtractor
from src.cell_classifier.cell_classifier import CellClassifier


# ============================================================
# CONFIGURATION
# ============================================================

BOARD_ROWS = 9
BOARD_COLS = 9

CONFIDENCE_THRESHOLD = 0.50

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "cells"

IMAGE_SIZE = 64

WINDOW_NAME = "Minesweeper Recognition Correction"

# Display limits
MAX_WINDOW_WIDTH = 1600
MAX_WINDOW_HEIGHT = 1000

# Right panel
PANEL_WIDTH = 500

# Matrix
MATRIX_CELL_SIZE = 42
MATRIX_X = 30
MATRIX_Y = 170

# Colors (BGR)
COLOR_BG = (35, 35, 35)
COLOR_TEXT = (255, 255, 255)
COLOR_SELECTED = (0, 0, 255)
COLOR_BORDER = (80, 80, 80)

CLASS_COLORS = {
    "closed": (120, 120, 120),
    "empty": (210, 210, 210),
    "flag": (0, 165, 255),
    "mine": (0, 0, 0),
    "exploded": (0, 0, 255),
    "wrong_flag": (255, 0, 255),

    "1": (255, 255, 255),
    "2": (255, 255, 255),
    "3": (255, 255, 255),
    "4": (255, 255, 255),
    "5": (255, 255, 255),
    "6": (255, 255, 255),
    "7": (255, 255, 255),
    "8": (255, 255, 255),
}

LABEL_COLORS = {
    "1": (255, 0, 0),
    "2": (0, 180, 0),
    "3": (0, 0, 255),
    "4": (180, 0, 180),
    "5": (0, 100, 255),
    "6": (180, 180, 0),
    "7": (0, 0, 0),
    "8": (100, 100, 100),
    "closed": (80, 80, 80),
    "empty": (220, 220, 220),
    "flag": (0, 165, 255),
    "mine": (0, 0, 0),
    "exploded": (0, 0, 255),
    "wrong_flag": (255, 0, 255),
}


# ============================================================
# UTILITIES
# ============================================================

def select_image():

    app = QApplication.instance()

    if app is None:
        app = QApplication([])

    path, _ = QFileDialog.getOpenFileName(
        None,
        "Select Minesweeper screenshot",
        str(PROJECT_ROOT),
        "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
    )

    return path


def get_prediction_label(prediction):

    if isinstance(prediction, dict):

        label = prediction.get("label")

        if label is not None:
            return str(label)

        label = prediction.get("class_name")

        if label is not None:
            return str(label)

    return str(prediction)


def get_prediction_confidence(prediction):

    if isinstance(prediction, dict):

        try:
            return float(prediction.get("confidence", 0.0))

        except (TypeError, ValueError):
            return 0.0

    return 0.0


def get_cell_crop(cell):

    crop = cell.get("inner")

    if crop is None:
        crop = cell.get("full")

    if crop is None:
        raise ValueError("Cell crop is missing.")

    if not isinstance(crop, np.ndarray):
        raise TypeError("Cell crop is not a numpy array.")

    if crop.size == 0:
        raise ValueError("Cell crop is empty.")

    return crop


def prepare_crop(crop):

    if crop.ndim == 2:
        crop = cv2.cvtColor(
            crop,
            cv2.COLOR_GRAY2BGR
        )

    return cv2.resize(
        crop,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )


def save_cell(crop, label):

    folder = DATASET_DIR / label
    folder.mkdir(parents=True, exist_ok=True)

    filename = (
        f"real_{int(time.time() * 1000)}_"
        f"{np.random.randint(10000, 99999)}.png"
    )

    path = folder / filename

    crop = prepare_crop(crop)

    if not cv2.imwrite(str(path), crop):
        raise IOError(f"Failed to save image: {path}")

    return path


def draw_text(
    image,
    text,
    position,
    color=(255, 255, 255),
    scale=0.65,
    thickness=1
):

    cv2.putText(
        image,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def resize_to_fit(image, max_width, max_height):

    h, w = image.shape[:2]

    scale = min(
        max_width / w,
        max_height / h,
        1.0
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


def get_label_display(label):

    mapping = {
        "closed": "#",
        "empty": ".",
        "flag": "F",
        "mine": "M",
        "exploded": "X",
        "wrong_flag": "W",
    }

    return mapping.get(label, str(label))


def get_label_color(label):

    return LABEL_COLORS.get(
        label,
        (255, 255, 255)
    )


# ============================================================
# RECOGNITION CORRECTION
# ============================================================

class RecognitionCorrection:

    def __init__(self):

        self.detector = BoardDetector(
            board_rows=BOARD_ROWS,
            board_cols=BOARD_COLS
        )

        self.extractor = GridExtractor(
            margin_ratio=0.12
        )

        self.classifier = CellClassifier(
            confidence_threshold=CONFIDENCE_THRESHOLD
        )

        self.original_frame = None
        self.display_scale = 1.0

        self.extracted = []
        self.predictions = []
        self.matrix = []

        self.cells = []
        self.candidates = []

        self.current_index = 0
        self.candidate_lookup = {}

        self.reviewed = 0
        self.saved = 0
        self.skipped = 0
        self.corrected = 0

        self.quit_requested = False

        self.canvas = None
        self.source_width = 0
        self.source_height = 0

        self.matrix_rects = []

    # --------------------------------------------------------
    # ROI
    # --------------------------------------------------------

    def select_board(self, frame):

        print("\nSelect board ROI.")

        roi = cv2.selectROI(
            "Select Minesweeper board",
            frame,
            showCrosshair=True,
            fromCenter=False
        )

        cv2.destroyWindow(
            "Select Minesweeper board"
        )

        x, y, w, h = roi

        if w <= 0 or h <= 0:
            return False

        roi_corners = (
            int(x),
            int(y),
            int(x + w),
            int(y + h)
        )

        self.detector.set_manual_roi(
            roi_corners,
            frame.shape,
            rows=BOARD_ROWS,
            cols=BOARD_COLS
        )

        return True

    # --------------------------------------------------------
    # RECOGNITION
    # --------------------------------------------------------

    def recognize(self, frame):

        detection = self.detector.detect(
            frame,
            rows=BOARD_ROWS,
            cols=BOARD_COLS
        )

        if detection is None:
            raise RuntimeError("Board detection failed.")

        extracted = self.extractor.extract(
            frame,
            detection
        )

        predictions = self.classifier.classify_grid(
            extracted
        )

        if len(extracted) != BOARD_ROWS * BOARD_COLS:

            raise RuntimeError(
                f"Expected 81 cells, got {len(extracted)}"
            )

        if len(predictions) != len(extracted):

            raise RuntimeError(
                "Prediction count differs from extracted cells."
            )

        return detection, extracted, predictions

    # --------------------------------------------------------
    # BUILD CELL DATA
    # --------------------------------------------------------

    def build_cells(self, extracted, predictions):

        cells = []

        for index, (cell, prediction) in enumerate(
            zip(extracted, predictions)
        ):

            label = get_prediction_label(prediction)
            confidence = get_prediction_confidence(prediction)

            row = int(
                cell.get("row", index // BOARD_COLS)
            )

            col = int(
                cell.get("col", index % BOARD_COLS)
            )

            crop = get_cell_crop(cell)

            x = int(cell.get("x", 0))
            y = int(cell.get("y", 0))
            w = int(cell.get("w", 0))
            h = int(cell.get("h", 0))

            cells.append({
                "index": index,
                "row": row,
                "col": col,
                "label": label,
                "confidence": confidence,
                "crop": crop,
                "prediction": prediction,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "reviewed": False,
                "saved": False,
                "corrected_label": None,
                "skipped": False,
            })

        self.cells = cells

        self.matrix = [
            [
                cells[r * BOARD_COLS + c]["label"]
                for c in range(BOARD_COLS)
            ]
            for r in range(BOARD_ROWS)
        ]

        # Candidates only for closed/empty
        self.candidates = [
            cell for cell in cells
            if cell["label"] in ("closed", "empty")
        ]

        self.candidate_lookup = {
            cell["index"]: candidate_index
            for candidate_index, cell in enumerate(
                self.candidates
            )
        }

        if self.candidates:
            self.current_index = 0

        return cells

    # --------------------------------------------------------
    # MATRIX TEXT FOR CLIPBOARD
    # --------------------------------------------------------

    def matrix_to_text(self):

        lines = []

        for row in range(BOARD_ROWS):

            values = []

            for col in range(BOARD_COLS):

                label = self.matrix[row][col]

                values.append(
                    label
                )

            lines.append(
                " | ".join(values)
            )

        return "\n".join(lines)

    def copy_matrix(self):

        app = QApplication.instance()

        if app is None:
            app = QApplication([])

        text = self.matrix_to_text()

        QGuiApplication.clipboard().setText(text)

        print("\nMatrix copied to clipboard.")

    # --------------------------------------------------------
    # CURRENT CELL
    # --------------------------------------------------------

    def get_current_candidate(self):

        if not self.candidates:
            return None

        if self.current_index < 0:
            self.current_index = 0

        if self.current_index >= len(self.candidates):
            self.current_index = len(self.candidates) - 1

        return self.candidates[self.current_index]

    def select_candidate_by_cell(self, cell_index):

        if cell_index not in self.candidate_lookup:
            print(
                "This cell is not in the closed/empty review list."
            )
            return

        self.current_index = self.candidate_lookup[cell_index]

    def move_candidate(self, direction):

        if not self.candidates:
            return

        self.current_index = (
            self.current_index + direction
        ) % len(self.candidates)

    # --------------------------------------------------------
    # CANVAS
    # --------------------------------------------------------

    def create_canvas(self):

        source = self.original_frame.copy()

        source_resized, scale = resize_to_fit(
            source,
            MAX_WINDOW_WIDTH - PANEL_WIDTH,
            MAX_WINDOW_HEIGHT
        )

        self.display_scale = scale

        self.source_width = source_resized.shape[1]
        self.source_height = source_resized.shape[0]

        panel_height = max(
            source_resized.shape[0],
            850
        )

        source_canvas = np.zeros(
            (panel_height, self.source_width, 3),
            dtype=np.uint8
        )

        source_canvas[:] = COLOR_BG

        source_canvas[
            0:source_resized.shape[0],
            0:source_resized.shape[1]
        ] = source_resized

        panel = np.zeros(
            (panel_height, PANEL_WIDTH, 3),
            dtype=np.uint8
        )

        panel[:] = COLOR_BG

        self.matrix_rects = []

        draw_text(
            panel,
            "MINESWEEPER CORRECTION",
            (20, 35),
            (255, 255, 255),
            0.65
        )

        draw_text(
            panel,
            "Click matrix to select cell",
            (20, 70),
            (200, 200, 200),
            0.48
        )

        draw_text(
            panel,
            "Click screenshot to select cell",
            (20, 95),
            (200, 200, 200),
            0.48
        )

        draw_text(
            panel,
            "MATRIX",
            (20, 135),
            (0, 255, 255),
            0.65
        )

        cell_size = MATRIX_CELL_SIZE

        # --------------------------------------------
        # MATRIX
        # --------------------------------------------

        for row in range(BOARD_ROWS):

            for col in range(BOARD_COLS):

                x = MATRIX_X + col * cell_size
                y = MATRIX_Y + row * cell_size

                label = self.matrix[row][col]

                color = get_label_color(label)

                self.matrix_rects.append({
                    "rect": (
                        x,
                        y,
                        x + cell_size,
                        y + cell_size
                    ),
                    "index": row * BOARD_COLS + col
                })

                cv2.rectangle(
                    panel,
                    (x, y),
                    (x + cell_size, y + cell_size),
                    color,
                    -1
                )

                cv2.rectangle(
                    panel,
                    (x, y),
                    (x + cell_size, y + cell_size),
                    COLOR_BORDER,
                    1
                )

                text = get_label_display(label)

                text_color = (
                    (0, 0, 0)
                    if label == "empty"
                    else (255, 255, 255)
                )

                draw_text(
                    panel,
                    text,
                    (x + 11, y + 27),
                    text_color,
                    0.65,
                    2
                )

        # --------------------------------------------
        # CURRENT CANDIDATE
        # --------------------------------------------

        candidate = self.get_current_candidate()

        info_y = MATRIX_Y + BOARD_ROWS * cell_size + 35

        if candidate is not None:

            draw_text(
                panel,
                f"REVIEW {self.current_index + 1}/"
                f"{len(self.candidates)}",
                (20, info_y),
                (0, 255, 255),
                0.75
            )

            info_y += 35

            draw_text(
                panel,
                f"Row: {candidate['row'] + 1}",
                (20, info_y),
                COLOR_TEXT,
                0.65
            )

            info_y += 30

            draw_text(
                panel,
                f"Column: {candidate['col'] + 1}",
                (20, info_y),
                COLOR_TEXT,
                0.65
            )

            info_y += 30

            draw_text(
                panel,
                f"CNN: {candidate['label']}",
                (20, info_y),
                (0, 255, 255),
                0.7
            )

            info_y += 30

            draw_text(
                panel,
                f"Confidence: {candidate['confidence']:.4f}",
                (20, info_y),
                COLOR_TEXT,
                0.6
            )

            info_y += 30

            if candidate["saved"]:

                draw_text(
                    panel,
                    "ALREADY SAVED",
                    (20, info_y),
                    (0, 255, 0),
                    0.6
                )

                info_y += 30

            # ----------------------------------------
            # ENLARGED CELL
            # ----------------------------------------

            crop = prepare_crop(candidate["crop"])

            crop = cv2.resize(
                crop,
                (160, 160),
                interpolation=cv2.INTER_NEAREST
            )

            crop_x = 20
            crop_y = info_y + 10

            if crop_y + 160 < panel_height:

                panel[
                    crop_y:crop_y + 160,
                    crop_x:crop_x + 160
                ] = crop

                info_y = crop_y + 180

            # ----------------------------------------
            # CONTROLS
            # ----------------------------------------

            controls = [
                "C = CLOSED",
                "E = EMPTY",
                "ENTER = KEEP PREDICTION",
                "S = SKIP",
                "A / D = PREVIOUS / NEXT",
                "LEFT / RIGHT = PREVIOUS / NEXT",
                "B = COPY MATRIX",
                "Q = QUIT",
            ]

            for text in controls:

                if info_y + 25 >= panel_height:
                    break

                draw_text(
                    panel,
                    text,
                    (20, info_y),
                    (0, 255, 0),
                    0.50
                )

                info_y += 25

        else:

            draw_text(
                panel,
                "No closed/empty cells",
                (20, info_y),
                COLOR_TEXT,
                0.65
            )

        # --------------------------------------------
        # HIGHLIGHT CURRENT CELL
        # --------------------------------------------

        if candidate is not None:

            x = int(candidate["x"] * scale)
            y = int(candidate["y"] * scale)

            w = max(1, int(candidate["w"] * scale))
            h = max(1, int(candidate["h"] * scale))

            # Highlight on screenshot

            cv2.rectangle(
                source_canvas,
                (x, y),
                (x + w, y + h),
                COLOR_SELECTED,
                3
            )

            cv2.rectangle(
                source_canvas,
                (x - 3, y - 3),
                (x + w + 3, y + h + 3),
                (0, 255, 255),
                1
            )

            # Highlight on matrix

            row = candidate["row"]
            col = candidate["col"]

            mx = MATRIX_X + col * cell_size
            my = MATRIX_Y + row * cell_size

            cv2.rectangle(
                panel,
                (mx, my),
                (mx + cell_size, my + cell_size),
                (0, 0, 255),
                4
            )

        # --------------------------------------------
        # COMBINE
        # --------------------------------------------

        combined = np.zeros(
            (
                panel_height,
                self.source_width + PANEL_WIDTH,
                3
            ),
            dtype=np.uint8
        )

        combined[:] = COLOR_BG

        combined[:, :self.source_width] = source_canvas

        combined[:, self.source_width:] = panel

        # Save logical dimensions BEFORE resize

        self.logical_width = combined.shape[1]
        self.logical_height = combined.shape[0]

        combined, ui_scale = resize_to_fit(
            combined,
            MAX_WINDOW_WIDTH,
            MAX_WINDOW_HEIGHT
        )

        # IMPORTANT: Store the final UI scale

        self.ui_scale = ui_scale

        self.canvas = combined

        return combined

    # --------------------------------------------------------
    # MOUSE
    # --------------------------------------------------------

    def mouse_callback(self, event, x, y, flags, param):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if not hasattr(self, "ui_scale"):
            return

        if self.ui_scale <= 0:
            return

        # --------------------------------------------
        # CONVERT DISPLAY COORDINATES TO LOGICAL CANVAS
        # --------------------------------------------

        logical_x = int(x / self.ui_scale)
        logical_y = int(y / self.ui_scale)

        candidate = self.get_current_candidate()

        # --------------------------------------------
        # CLICK MATRIX
        # --------------------------------------------

        panel_x = logical_x - self.source_width

        for item in self.matrix_rects:

            x1, y1, x2, y2 = item["rect"]

            if (
                x1 <= panel_x <= x2
                and y1 <= logical_y <= y2
            ):

                self.select_candidate_by_cell(
                    item["index"]
                )

                return

        # --------------------------------------------
        # CLICK SCREENSHOT
        # --------------------------------------------

        if logical_x < self.source_width:

            # logical coordinates are already in
            # the resized source canvas coordinate system

            original_x = int(
                logical_x / self.display_scale
            )

            original_y = int(
                logical_y / self.display_scale
            )

            for cell in self.cells:

                cx = cell["x"]
                cy = cell["y"]
                cw = cell["w"]
                ch = cell["h"]

                if (
                    cx <= original_x <= cx + cw
                    and cy <= original_y <= cy + ch
                ):

                    self.select_candidate_by_cell(
                        cell["index"]
                    )

                    return

    # --------------------------------------------------------
    # SAVE / SKIP / CORRECT
    # --------------------------------------------------------

    def save_current(self, label):

        candidate = self.get_current_candidate()

        if candidate is None:
            return

        if candidate["saved"]:

            print(
                "This cell has already been saved. "
                "Skipping duplicate."
            )

            return

        try:

            path = save_cell(
                candidate["crop"],
                label
            )

            candidate["saved"] = True
            candidate["reviewed"] = True
            candidate["corrected_label"] = label

            self.saved += 1
            self.reviewed += 1

            if label != candidate["label"]:
                self.corrected += 1

            self.matrix[
                candidate["row"]
            ][
                candidate["col"]
            ] = label

            print(
                f"[SAVED] "
                f"Row={candidate['row'] + 1}, "
                f"Col={candidate['col'] + 1}, "
                f"{candidate['label']} -> {label}, "
                f"{path.name}"
            )

        except Exception as e:

            print(f"[SAVE ERROR] {e}")

    def skip_current(self):

        candidate = self.get_current_candidate()

        if candidate is None:
            return

        candidate["skipped"] = True
        candidate["reviewed"] = True

        self.skipped += 1

    # --------------------------------------------------------
    # MAIN UI LOOP
    # --------------------------------------------------------

    def run_review(self):

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.setMouseCallback(
            WINDOW_NAME,
            self.mouse_callback
        )

        print("\nControls:")
        print("C = closed")
        print("E = empty")
        print("ENTER = keep prediction")
        print("S = skip")
        print("LEFT / RIGHT = navigate")
        print("B = copy matrix")
        print("Q = quit")
        print("\nClick matrix cells to select them.")

        while True:

            canvas = self.create_canvas()

            cv2.imshow(
                WINDOW_NAME,
                canvas
            )

            key = cv2.waitKeyEx(30)

            if key == -1:
                continue

            # Q - quit
            if key in (ord("q"), ord("Q")):
                break

            # C - CLOSED
            if key in (ord("c"), ord("C")):
                self.save_current("closed")
                continue

            # E - EMPTY
            if key in (ord("e"), ord("E")):
                self.save_current("empty")
                continue

            # ENTER - keep prediction
            if key in (13, 10):

                candidate = self.get_current_candidate()

                if candidate is not None:
                    self.save_current(candidate["label"])

                self.move_candidate(1)
                continue

            # S - skip
            if key in (ord("s"), ord("S")):

                self.skip_current()
                self.move_candidate(1)
                continue

            # B - copy matrix
            if key in (ord("b"), ord("B")):

                self.copy_matrix()
                continue

            # A - previous
            if key in (ord("a"), ord("A"), 2424832, 81):

                self.move_candidate(-1)
                continue

            # D - next
            if key in (ord("d"), ord("D"), 2555904, 83):

                self.move_candidate(1)
                continue

        cv2.destroyAllWindows()

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    def print_summary(self):

        print("\n")
        print("=" * 60)
        print("CORRECTION SUMMARY")
        print("=" * 60)

        print(f"Saved:      {self.saved}")
        print(f"Corrected:  {self.corrected}")
        print(f"Skipped:     {self.skipped}")

        print(f"\nDataset: {DATASET_DIR}")

        print("=" * 60)

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    def run(self):

        path = select_image()

        if not path:
            print("No image selected.")
            return

        frame = cv2.imread(path)

        if frame is None:
            raise RuntimeError(
                f"Unable to load image: {path}"
            )

        self.original_frame = frame.copy()

        print(f"\nImage: {path}")

        if not self.select_board(frame):
            print("ROI selection cancelled.")
            return

        print("\nRecognizing board...")

        detection, extracted, predictions = self.recognize(
            frame
        )

        print(f"Extracted: {len(extracted)}")
        print(f"Predictions: {len(predictions)}")

        self.build_cells(
            extracted,
            predictions
        )

        print(
            f"Closed/empty candidates: "
            f"{len(self.candidates)}"
        )

        self.run_review()

        self.print_summary()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("MINESWEEPER RECOGNITION CORRECTION")
    print("=" * 60)

    correction = RecognitionCorrection()

    correction.run()


if __name__ == "__main__":
    main()