# src/board_detection/board_detection_window.py

import time

from PyQt6.QtWidgets import (
    QMainWindow,
    QScrollArea
)

from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import QTimer, Qt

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

        self.last_detection = None
        self.last_detection_time = 0.0
        self.detection_interval = 0.5

        self.latest_frame = None
        self.manual_selection_active = False

        self.cell_viewer = None

        self.capture = ScreenCapture(
            monitor_index=MONITOR_INDEX,
            region=CAPTURE_REGION
        )

        self.board_detector = BoardDetector(
            board_rows=9,
            board_cols=9
        )

        self.grid_extractor = GridExtractor(
            margin_ratio=0.12
        )

        self.frame_processor = FrameProcessor()

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(False)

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

    def update_frame(self):

        frame = self.capture.capture()

        if frame is None:
            return

        self.latest_frame = frame.copy()

        # Автоматическое обнаружение
        if (
            self.last_detection is None
            and not self.manual_selection_active
        ):

            now = time.time()

            if (
                now - self.last_detection_time
                >= self.detection_interval
            ):

                detection = self.board_detector.detect(
                    frame
                )

                self.last_detection_time = now

                if detection is not None:

                    self.last_detection = detection

                    self.statusBar().showMessage(
                        "Сетка найдена | R: выделить | C: сброс | G: клетки"
                    )

        extracted = []

        # Извлечение клеток по зафиксированной сетке
        if self.last_detection is not None:

            extracted = self.grid_extractor.extract(
                frame,
                self.last_detection
            )

            self.board_detector.draw_detection(
                frame,
                self.last_detection
            )

            # Отображение границ извлечения
            self.grid_extractor.draw_extracted(
                frame,
                extracted
            )

            # Обновляем отдельное окно
            if (
                self.cell_viewer is not None
                and self.cell_viewer.isVisible()
            ):

                self.cell_viewer.update_cells(
                    extracted,
                    use_inner=True
                )

        image = self.frame_processor.process(
            frame
        )

        pixmap = QPixmap.fromImage(
            image
        )

        self.image_viewer.set_image(
            pixmap
        )

    def on_selection_finished(self, roi):

        self.manual_selection_active = False

        if self.latest_frame is None:
            return

        detection = self.board_detector.set_manual_roi(
            roi,
            self.latest_frame.shape
        )

        if detection is None:

            self.statusBar().showMessage(
                "Не удалось построить сетку"
            )

            return

        self.last_detection = detection

        self.statusBar().showMessage(
            "Ручная сетка установлена | G: клетки"
        )

        print(
            "Manual grid:",
            detection["bbox"]
        )

    def start_manual_selection(self):

        self.manual_selection_active = True

        self.image_viewer.set_selection_mode(
            True
        )

        self.statusBar().showMessage(
            "Выдели поле мышью | Esc: отмена"
        )

    def clear_detection(self):

        self.last_detection = None

        self.board_detector.clear()

        self.manual_selection_active = False

        self.image_viewer.cancel_selection()

        self.last_detection_time = 0.0

        self.statusBar().showMessage(
            "Сетка сброшена"
        )

        print("Grid cleared.")

    def cancel_manual_selection(self):

        self.manual_selection_active = False

        self.image_viewer.cancel_selection()

        self.statusBar().showMessage(
            "Выделение отменено"
        )

    def toggle_cell_viewer(self):

        if (
            self.cell_viewer is not None
            and self.cell_viewer.isVisible()
        ):

            self.cell_viewer.close()
            return

        self.cell_viewer = CellViewer(
            rows=9,
            cols=9
        )

        self.cell_viewer.show()

        if (
            self.latest_frame is not None
            and self.last_detection is not None
        ):

            extracted = self.grid_extractor.extract(
                self.latest_frame,
                self.last_detection
            )

            self.cell_viewer.update_cells(
                extracted,
                use_inner=True
            )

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

    def closeEvent(self, event):

        self.timer.stop()

        if self.cell_viewer is not None:
            self.cell_viewer.close()

        self.capture.close()

        event.accept()
        