# src/grid_extractor/cell_viewer.py

import cv2
import os
import time

from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QLabel,
    QGridLayout,
    QScrollArea,
    QVBoxLayout
)

from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt


class ClickableLabel(QLabel):

    def __init__(self, row, col, parent=None):
        super().__init__(parent)

        self.row = row
        self.col = col

        self.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.setFixedSize(64, 64)

        self.setStyleSheet(
            "background-color: #252525;"
            "border: 1px solid #666;"
        )

    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            window = self.window()

            if hasattr(window, "select_cell"):
                window.select_cell(
                    self.row,
                    self.col
                )


class CellViewer(QMainWindow):

    LABEL_KEYS = {
        Qt.Key.Key_C: "closed",
        Qt.Key.Key_E: "empty",
        Qt.Key.Key_1: "1",
        Qt.Key.Key_2: "2",
        Qt.Key.Key_3: "3",
        Qt.Key.Key_4: "4",
        Qt.Key.Key_5: "5",
        Qt.Key.Key_6: "6",
        Qt.Key.Key_7: "7",
        Qt.Key.Key_8: "8",
        Qt.Key.Key_F: "flag",
        Qt.Key.Key_M: "mine",
        Qt.Key.Key_X: "exploded",
        Qt.Key.Key_W: "wrong_flag",
        Qt.Key.Key_Q: "question"
    }

    def __init__(self, rows=9, cols=9):
        super().__init__()

        self.rows = rows
        self.cols = cols

        self.setWindowTitle(
            "Minesweeper AI - Dataset Collector"
        )

        self.resize(900, 900)

        self.setFocusPolicy(
            Qt.FocusPolicy.StrongFocus
        )

        self.cells = {}
        self.text_labels = {}

        self.current_images = {}
        self.selected_cell = None

        self.dataset_dir = os.path.join(
            "data",
            "cell_dataset"
        )

        central = QWidget()
        main_layout = QVBoxLayout(central)

        self.info_label = QLabel(
            "Выбери клетку мышью"
        )

        main_layout.addWidget(
            self.info_label
        )

        self.help_label = QLabel(
            "C: closed | E: empty | 1-8: цифры | "
            "F: flag | M: mine | X: exploded | "
            "W: wrong flag | Q: question"
        )

        main_layout.addWidget(
            self.help_label
        )

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        grid_widget = QWidget()
        grid_layout = QGridLayout(grid_widget)

        grid_layout.setSpacing(3)

        for row in range(rows):
            for col in range(cols):

                cell_widget = QWidget()
                cell_layout = QVBoxLayout(cell_widget)

                cell_layout.setContentsMargins(
                    2, 2, 2, 2
                )

                image_label = ClickableLabel(
                    row,
                    col
                )

                text_label = QLabel(
                    f"{row},{col}: ?"
                )

                text_label.setAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                cell_layout.addWidget(
                    image_label
                )

                cell_layout.addWidget(
                    text_label
                )

                grid_layout.addWidget(
                    cell_widget,
                    row,
                    col
                )

                self.cells[(row, col)] = image_label
                self.text_labels[(row, col)] = text_label

        scroll_area.setWidget(
            grid_widget
        )

        main_layout.addWidget(
            scroll_area
        )

        self.setCentralWidget(central)

    def select_cell(self, row, col):

        previous = self.selected_cell

        self.selected_cell = (row, col)
        self.setFocus()

        if previous is not None:
            self._update_border(previous)

        self._update_border(
            self.selected_cell
        )

        self.info_label.setText(
            f"Выбрана клетка ({row}, {col}) | "
            "Нажми клавишу класса"
        )

    def _update_border(self, key):

        label = self.cells.get(key)

        if label is None:
            return

        if key == self.selected_cell:

            label.setStyleSheet(
                "background-color: #252525;"
                "border: 3px solid #00ff00;"
            )

        else:

            label.setStyleSheet(
                "background-color: #252525;"
                "border: 1px solid #666;"
            )

    def update_cells(
        self,
        extracted,
        predictions=None,
        use_inner=True
    ):

        prediction_map = {}

        if predictions is not None:

            prediction_map = {
                (p["row"], p["col"]): p
                for p in predictions
            }

        self.current_images.clear()

        count = 0

        for cell in extracted:

            row = cell["row"]
            col = cell["col"]

            image = (
                cell["inner"]
                if use_inner
                else cell["full"]
            )

            if image is None or image.size == 0:
                continue

            self.current_images[
                (row, col)
            ] = image.copy()

            height, width = image.shape[:2]

            rgb = image[:, :, ::-1].copy()

            qimage = QImage(
                rgb.data,
                width,
                height,
                width * 3,
                QImage.Format.Format_RGB888
            ).copy()

            pixmap = QPixmap.fromImage(
                qimage
            )

            pixmap = pixmap.scaled(
                64,
                64,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )

            label = self.cells.get(
                (row, col)
            )

            if label is not None:
                label.setPixmap(pixmap)

            prediction = prediction_map.get(
                (row, col)
            )

            if prediction is not None:

                text = (
                    f"{row},{col}: "
                    f"{prediction['label']} "
                    f"({prediction['confidence']:.0%})"
                )

            else:

                text = f"{row},{col}: ?"

            text_label = self.text_labels.get(
                (row, col)
            )

            if text_label is not None:
                text_label.setText(text)

            count += 1

        if self.selected_cell is not None:
            self._update_border(
                self.selected_cell
            )

        self.info_label.setText(
            f"Клеток: {count} | "
            f"Матрица: {self.rows}x{self.cols} | "
            f"Выбор: {self.selected_cell}"
        )

    def save_selected_cell(self, label):

        if self.selected_cell is None:

            self.info_label.setText(
                "Сначала выбери клетку мышью"
            )

            return

        image = self.current_images.get(
            self.selected_cell
        )

        if image is None:

            self.info_label.setText(
                "Изображение выбранной клетки отсутствует"
            )

            return

        class_dir = os.path.join(
            self.dataset_dir,
            label
        )

        os.makedirs(
            class_dir,
            exist_ok=True
        )

        filename = (
            f"{time.time_ns()}.png"
        )

        path = os.path.join(
            class_dir,
            filename
        )

        success = cv2.imwrite(
            path,
            image
        )

        if success:

            self.info_label.setText(
                f"Сохранено: {label} | "
                f"{self.selected_cell} | {path}"
            )

            print(
                f"[DATASET] {label}: {path}"
            )

        else:

            self.info_label.setText(
                "Ошибка сохранения изображения"
            )

    def keyPressEvent(self, event):

        label = self.LABEL_KEYS.get(
            event.key()
        )

        if label is not None:

            self.save_selected_cell(
                label
            )

            return

        super().keyPressEvent(event)
