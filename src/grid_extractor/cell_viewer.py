# src/grid_extractor/cell_viewer.py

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


class CellViewer(QMainWindow):

    def __init__(self, rows=9, cols=9):
        super().__init__()

        self.rows = rows
        self.cols = cols

        self.setWindowTitle("Minesweeper AI - Cell Viewer")
        self.resize(800, 800)

        self.labels = []
        self.cells = {}

        central = QWidget()
        main_layout = QVBoxLayout(central)

        self.info_label = QLabel(
            "Ожидание извлечённых клеток"
        )

        main_layout.addWidget(self.info_label)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        grid_widget = QWidget()
        grid_layout = QGridLayout(grid_widget)

        grid_layout.setSpacing(3)

        for row in range(rows):
            for col in range(cols):

                cell_widget = QWidget()
                cell_layout = QVBoxLayout(cell_widget)
                cell_layout.setContentsMargins(2, 2, 2, 2)

                image_label = QLabel()
                image_label.setFixedSize(64, 64)
                image_label.setAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                image_label.setStyleSheet(
                    "background-color: #252525;"
                    "border: 1px solid #666;"
                )

                text_label = QLabel(
                    f"{row},{col}"
                )

                text_label.setAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                cell_layout.addWidget(image_label)
                cell_layout.addWidget(text_label)

                grid_layout.addWidget(
                    cell_widget,
                    row,
                    col
                )

                self.cells[(row, col)] = image_label

        scroll_area.setWidget(grid_widget)
        main_layout.addWidget(scroll_area)

        self.setCentralWidget(central)

    def update_cells(self, extracted, use_inner=True):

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

            height, width = image.shape[:2]

            if width <= 0 or height <= 0:
                continue

            rgb = image[:, :, ::-1].copy()

            qimage = QImage(
                rgb.data,
                width,
                height,
                width * 3,
                QImage.Format.Format_RGB888
            ).copy()

            pixmap = QPixmap.fromImage(qimage)

            pixmap = pixmap.scaled(
                64,
                64,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )

            label = self.cells.get((row, col))

            if label is not None:
                label.setPixmap(pixmap)

            count += 1

        self.info_label.setText(
            f"Извлечено клеток: {count} | "
            f"Матрица: {self.rows}x{self.cols}"
        )
        