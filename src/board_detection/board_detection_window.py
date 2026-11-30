# src/board_detection/board_detection_window.py

import time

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

        # Геометрия текущего поля
        self.board_rows = 9
        self.board_cols = 9

        self.last_detection = None
        self.last_detection_time = 0.0
        self.detection_interval = 0.5

        self.latest_frame = None
        self.manual_selection_active = False

        self.cell_viewer = None

        self.last_classification_time = 0.0
        self.classification_interval = 0.25

        self.last_extracted = []
        self.last_predictions = []
        self.last_matrix = []

        # Захват экрана
        self.capture = ScreenCapture(
            monitor_index=MONITOR_INDEX,
            region=CAPTURE_REGION
        )

        # Детектор
        self.board_detector = BoardDetector(
            board_rows=self.board_rows,
            board_cols=self.board_cols
        )

        # Извлечение клеток
        self.grid_extractor = GridExtractor(
            margin_ratio=0.12
        )

        # Классификатор
        self.cell_classifier = CellClassifier()

        # Обработка кадров
        self.frame_processor = FrameProcessor()

        # Область просмотра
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

        # Таймер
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

    # Обновление кадра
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

                    self.set_detection(
                        detection
                    )

                    self.statusBar().showMessage(
                        f"Сетка найдена: "
                        f"{self.board_rows}x{self.board_cols} | "
                        "R: выделить | C: сброс | G: клетки"
                    )

        extracted = []

        if self.last_detection is not None:

            # Извлекаем клетки
            extracted = self.grid_extractor.extract(
                frame,
                self.last_detection
            )

            self.last_extracted = extracted

            # Рисуем сетку
            self.board_detector.draw_detection(
                frame,
                self.last_detection
            )

            self.grid_extractor.draw_extracted(
                frame,
                extracted
            )

            # Классификация
            now = time.time()

            if (
                now - self.last_classification_time
                >= self.classification_interval
            ):

                self.last_predictions = (
                    self.cell_classifier.classify_grid(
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

            # Обновление Cell Viewer
            if (
                self.cell_viewer is not None
                and self.cell_viewer.isVisible()
            ):

                self.cell_viewer.update_cells(
                    extracted,
                    predictions=self.last_predictions,
                    use_inner=True
                )

        # Отображение
        image = self.frame_processor.process(
            frame
        )

        pixmap = QPixmap.fromImage(
            image
        )

        self.image_viewer.set_image(
            pixmap
        )

    # Установка новой геометрии поля
    def set_detection(self, detection):

        self.last_detection = detection

        self.board_rows = detection["rows"]
        self.board_cols = detection["cols"]

        self.last_classification_time = 0.0

        self.last_extracted = []
        self.last_predictions = []
        self.last_matrix = []

        # Если Viewer открыт, пересоздаём его,
        # когда размер сетки изменился
        if (
            self.cell_viewer is not None
            and self.cell_viewer.isVisible()
        ):

            if (
                self.cell_viewer.rows != self.board_rows
                or self.cell_viewer.cols != self.board_cols
            ):

                self.cell_viewer.close()
                self.cell_viewer = None

    # Завершение ручного выделения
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

        detection = self.board_detector.set_manual_roi(
            roi,
            self.latest_frame.shape,
            rows=rows,
            cols=cols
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
            f"Сетка установлена: {rows}x{cols} | G: клетки"
        )

        print(
            f"Manual grid: {rows}x{cols}",
            detection["bbox"]
        )

    # Ручное выделение
    def start_manual_selection(self):

        self.manual_selection_active = True

        self.image_viewer.set_selection_mode(
            True
        )

        self.statusBar().showMessage(
            "Выдели поле мышью | Esc: отмена"
        )

    # Сброс сетки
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

    # Отмена выделения
    def cancel_manual_selection(self):

        self.manual_selection_active = False

        self.image_viewer.cancel_selection()

        self.statusBar().showMessage(
            "Выделение отменено"
        )

    # Открытие Cell Viewer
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

    # Горячие клавиши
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

    # Закрытие
    def closeEvent(self, event):

        self.timer.stop()

        if self.cell_viewer is not None:
            self.cell_viewer.close()

        self.capture.close()

        event.accept()
