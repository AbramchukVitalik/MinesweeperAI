
import time
import cv2
import numpy as np

from PyQt6.QtWidgets import QMainWindow, QScrollArea
from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import QInputDialog

from config import (
    MONITOR_INDEX,
    CAPTURE_REGION,
    PREVIEW_FPS,
    WINDOW_NAME,
    WINDOW_WIDTH,
    WINDOW_HEIGHT
)

from src.screen_capture.screen_capture import ScreenCapture
from src.screen_capture.image_viewer import ImageViewer
from src.screen_capture.frame_processor import FrameProcessor

from src.board_detection.board_detector import BoardDetector

from src.grid_extractor.grid_extractor import GridExtractor
from src.grid_extractor.cell_viewer import CellViewer

from src.cell_classifier.cell_classifier import CellClassifier


class BoardDetectionWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            f"{WINDOW_NAME} - Board Detection"
        )

        self.resize(
            WINDOW_WIDTH,
            WINDOW_HEIGHT
        )

        # ----------------------------------------------------
        # BOARD
        # ----------------------------------------------------

        self.board_rows = 9
        self.board_cols = 9

        self.last_detection = None
        self.last_detection_time = 0.0
        self.detection_interval = 0.5

        self.latest_frame = None
        self.manual_selection_active = False

        self.cell_viewer = None

        # ----------------------------------------------------
        # CLASSIFICATION
        # ----------------------------------------------------

        self.last_classification_time = 0.0

        # Интервал проверки кадров
        self.classification_interval = 0.10

        # Допустимое изменение изображения клетки
        self.signature_threshold = 3.0

        self.last_extracted = []
        self.last_predictions = []
        self.last_matrix = []

        # Кэш:
        # {(row, col): {
        #     signature: np.ndarray,
        #     prediction: dict
        # }}
        self.cell_cache = {}

        # ----------------------------------------------------
        # SCREEN CAPTURE
        # ----------------------------------------------------

        self.capture = ScreenCapture(
            monitor_index=MONITOR_INDEX,
            region=CAPTURE_REGION
        )

        # ----------------------------------------------------
        # DETECTOR
        # ----------------------------------------------------

        self.board_detector = BoardDetector(
            board_rows=self.board_rows,
            board_cols=self.board_cols
        )

        # ----------------------------------------------------
        # GRID EXTRACTOR
        # ----------------------------------------------------

        self.grid_extractor = GridExtractor(
            margin_ratio=0.12
        )

        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        self.cell_classifier = CellClassifier()

        # ----------------------------------------------------
        # FRAME PROCESSOR
        # ----------------------------------------------------

        self.frame_processor = FrameProcessor()

        # ----------------------------------------------------
        # VIEW
        # ----------------------------------------------------

        self.scroll_area = QScrollArea()

        self.scroll_area.setWidgetResizable(
            False
        )

        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.image_viewer = ImageViewer(
            self.scroll_area
        )

        self.scroll_area.setWidget(
            self.image_viewer
        )

        self.image_viewer.selection_finished.connect(
            self.on_selection_finished
        )

        self.setCentralWidget(
            self.scroll_area
        )

        # ----------------------------------------------------
        # TIMER
        # ----------------------------------------------------

        self.timer = QTimer(self)

        self.timer.timeout.connect(
            self.update_frame
        )

        self.timer.start(
            max(1, int(1000 / PREVIEW_FPS))
        )

        self.setFocusPolicy(
            Qt.FocusPolicy.StrongFocus
        )

        self.statusBar().showMessage(
            "R: выделение | C: сброс | G: клетки | Esc: отмена"
        )

        print("Board Detection started.")
        print("R: manual grid selection")
        print("C: clear grid")
        print("G: cell viewer")
        print("Esc: cancel")

    # ========================================================
    # CLASSIFY CHANGED CELLS
    # ========================================================

    def classify_changed_cells(self, extracted):

        if not extracted:
            return []

        changed_cells = []
        changed_signatures = {}

        # ----------------------------------------------------
        # CHECK SIGNATURES
        # ----------------------------------------------------

        for cell in extracted:

            key = (
                cell["row"],
                cell["col"]
            )

            image = cell.get(
                "inner",
                cell.get("full")
            )

            signature = (
                self.grid_extractor.create_signature(
                    image
                )
            )

            if signature is None:
                continue

            cached = self.cell_cache.get(key)

            changed = True

            if cached is not None:

                old_signature = (
                    cached["signature"]
                )

                difference = cv2.absdiff(
                    signature,
                    old_signature
                )

                mean_difference = float(
                    difference.mean()
                )

                # ------------------------------------------------
                # IMAGE UNCHANGED
                # ------------------------------------------------

                if (
                    mean_difference
                    <= self.signature_threshold
                    and cached["prediction"]["label"]
                    != "unknown"
                ):

                    changed = False

            if changed:

                changed_cells.append(
                    cell
                )

                changed_signatures[key] = (
                    signature
                )

        # ----------------------------------------------------
        # CLASSIFY ONLY CHANGED CELLS
        # ----------------------------------------------------

        if changed_cells:

            new_predictions = (
                self.cell_classifier.classify_grid(
                    changed_cells
                )
            )

            for cell, prediction in zip(
                changed_cells,
                new_predictions
            ):

                key = (
                    cell["row"],
                    cell["col"]
                )

                self.cell_cache[key] = {

                    "signature": (
                        changed_signatures[key]
                    ),

                    "prediction": (
                        prediction.copy()
                    )

                }

            print(
                f"[Recognition] "
                f"{len(changed_cells)} changed cells "
                f"classified"
            )

        # ----------------------------------------------------
        # BUILD COMPLETE PREDICTIONS FROM CACHE
        # ----------------------------------------------------

        predictions = []

        for cell in extracted:

            key = (
                cell["row"],
                cell["col"]
            )

            cached = self.cell_cache.get(key)

            if cached is None:

                predictions.append({

                    "row": cell["row"],
                    "col": cell["col"],
                    "label": "unknown",
                    "confidence": 0.0

                })

            else:

                prediction = (
                    cached["prediction"].copy()
                )

                prediction["row"] = (
                    cell["row"]
                )

                prediction["col"] = (
                    cell["col"]
                )

                predictions.append(
                    prediction
                )

        return predictions

    # ========================================================
    # UPDATE FRAME
    # ========================================================

    def update_frame(self):

        frame = self.capture.capture()

        if frame is None:
            return

        self.latest_frame = frame.copy()

        # ----------------------------------------------------
        # AUTO DETECTION
        # ----------------------------------------------------

        if (
            self.last_detection is None
            and not self.manual_selection_active
        ):

            now = time.time()

            if (
                now - self.last_detection_time
                >= self.detection_interval
            ):

                detection = (
                    self.board_detector.detect(
                        frame
                    )
                )

                self.last_detection_time = now

                if detection is not None:

                    self.set_detection(
                        detection
                    )

                    self.statusBar().showMessage(
                        f"Сетка найдена: "
                        f"{self.board_rows}x{self.board_cols} | "
                        "R: выделить | C: сброс | G: клетки"
                    )

        # ----------------------------------------------------
        # GRID
        # ----------------------------------------------------

        extracted = []

        if self.last_detection is not None:

            extracted = (
                self.grid_extractor.extract(
                    frame,
                    self.last_detection
                )
            )

            self.last_extracted = extracted

            self.board_detector.draw_detection(
                frame,
                self.last_detection
            )

            self.grid_extractor.draw_extracted(
                frame,
                extracted
            )

            # ------------------------------------------------
            # CLASSIFICATION
            # ------------------------------------------------

            now = time.time()

            if (
                now - self.last_classification_time
                >= self.classification_interval
            ):

                self.last_predictions = (
                    self.classify_changed_cells(
                        extracted
                    )
                )

                self.last_matrix = (
                    self.cell_classifier.build_matrix(
                        self.last_predictions,
                        rows=self.board_rows,
                        cols=self.board_cols
                    )
                )

                self.last_classification_time = now

            # ------------------------------------------------
            # CELL VIEWER
            # ------------------------------------------------

            if (
                self.cell_viewer is not None
                and self.cell_viewer.isVisible()
            ):

                self.cell_viewer.update_cells(
                    extracted,
                    predictions=self.last_predictions,
                    use_inner=True
                )

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        image = self.frame_processor.process(
            frame
        )

        pixmap = QPixmap.fromImage(
            image
        )

        self.image_viewer.set_image(
            pixmap
        )

    # ========================================================
    # SET DETECTION
    # ========================================================

    def set_detection(self, detection):

        self.last_detection = detection

        self.board_rows = detection["rows"]
        self.board_cols = detection["cols"]

        self.last_classification_time = 0.0

        self.last_extracted = []
        self.last_predictions = []
        self.last_matrix = []

        # Reset recognition cache
        self.cell_cache.clear()

        if (
            self.cell_viewer is not None
            and self.cell_viewer.isVisible()
        ):

            if (
                self.cell_viewer.rows
                != self.board_rows
                or self.cell_viewer.cols
                != self.board_cols
            ):

                self.cell_viewer.close()
                self.cell_viewer = None

    # ========================================================
    # MANUAL SELECTION FINISHED
    # ========================================================

    def on_selection_finished(self, roi):

        self.manual_selection_active = False

        if self.latest_frame is None:
            return

        rows, ok = QInputDialog.getInt(
            self,
            "Размер поля",
            "Количество строк:",
            self.board_rows,
            1,
            100,
            1
        )

        if not ok:

            self.statusBar().showMessage(
                "Выделение отменено"
            )

            return

        cols, ok = QInputDialog.getInt(
            self,
            "Размер поля",
            "Количество столбцов:",
            self.board_cols,
            1,
            100,
            1
        )

        if not ok:

            self.statusBar().showMessage(
                "Выделение отменено"
            )

            return

        detection = (
            self.board_detector.set_manual_roi(
                roi,
                self.latest_frame.shape,
                rows=rows,
                cols=cols
            )
        )

        if detection is None:

            self.statusBar().showMessage(
                "Не удалось построить сетку"
            )

            return

        self.set_detection(
            detection
        )

        self.statusBar().showMessage(
            f"Сетка установлена: "
            f"{rows}x{cols} | G: клетки"
        )

        print(
            f"Manual grid: {rows}x{cols}",
            detection["bbox"]
        )

    # ========================================================
    # MANUAL SELECTION
    # ========================================================

    def start_manual_selection(self):

        self.manual_selection_active = True

        self.image_viewer.set_selection_mode(
            True
        )

        self.statusBar().showMessage(
            "Выдели поле мышью | Esc: отмена"
        )

    # ========================================================
    # CLEAR DETECTION
    # ========================================================

    def clear_detection(self):

        self.last_detection = None

        self.board_rows = 9
        self.board_cols = 9

        self.board_detector.clear()

        self.manual_selection_active = False

        self.image_viewer.cancel_selection()

        self.last_detection_time = 0.0
        self.last_classification_time = 0.0

        self.last_extracted = []
        self.last_predictions = []
        self.last_matrix = []

        self.cell_cache.clear()

        if (
            self.cell_viewer is not None
            and self.cell_viewer.isVisible()
        ):

            self.cell_viewer.close()

        self.cell_viewer = None

        self.statusBar().showMessage(
            "Сетка сброшена"
        )

        print("Grid cleared.")

    # ========================================================
    # CANCEL SELECTION
    # ========================================================

    def cancel_manual_selection(self):

        self.manual_selection_active = False

        self.image_viewer.cancel_selection()

        self.statusBar().showMessage(
            "Выделение отменено"
        )

    # ========================================================
    # CELL VIEWER
    # ========================================================

    def toggle_cell_viewer(self):

        if (
            self.cell_viewer is not None
            and self.cell_viewer.isVisible()
        ):

            self.cell_viewer.close()
            self.cell_viewer = None

            return

        if self.last_detection is None:

            self.statusBar().showMessage(
                "Сначала обнаружи или выдели игровое поле"
            )

            return

        self.cell_viewer = CellViewer(
            rows=self.board_rows,
            cols=self.board_cols
        )

        self.cell_viewer.show()

        if (
            self.last_extracted
            and self.last_predictions
        ):

            self.cell_viewer.update_cells(
                self.last_extracted,
                predictions=self.last_predictions,
                use_inner=True
            )

    # ========================================================
    # KEYBOARD
    # ========================================================

    def keyPressEvent(self, event):

        key = event.key()

        if key == Qt.Key.Key_R:

            self.start_manual_selection()
            return

        if key == Qt.Key.Key_C:

            self.clear_detection()
            return

        if key == Qt.Key.Key_G:

            self.toggle_cell_viewer()
            return

        if key == Qt.Key.Key_Escape:

            if self.manual_selection_active:

                self.cancel_manual_selection()
                return

        super().keyPressEvent(event)

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(self, event):

        self.timer.stop()

        if self.cell_viewer is not None:
            self.cell_viewer.close()

        self.capture.close()

        event.accept()
