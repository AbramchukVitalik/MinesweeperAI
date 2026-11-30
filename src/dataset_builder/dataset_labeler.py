import sys
from pathlib import Path

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QFileDialog,
    QMessageBox,
    QInputDialog,
    QGridLayout,
    QScrollArea,
)
from PyQt6.QtGui import QPixmap, QImage, QShortcut, QKeySequence
from PyQt6.QtCore import Qt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset" / "cells"

CLASSES = [
    "closed", "empty",
    "1", "2", "3", "4", "5", "6", "7", "8",
    "flag", "mine", "exploded", "wrong_flag", "question",
]

CLASS_SHORTCUTS = {
    "closed": "Q",
    "empty": "E",
    "1": "1", "2": "2", "3": "3", "4": "4",
    "5": "5", "6": "6", "7": "7", "8": "8",
    "flag": "F",
    "mine": "M",
    "exploded": "X",
    "wrong_flag": "W",
    "question": "P",
}


class DatasetLabeler(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Minesweeper AI — Dataset Labeler")
        self.resize(1250, 850)

        self.images = []
        self.image_index = 0

        self.cells = []
        self.cell_index = 0

        self.current_board = None
        self.board_rows = 9
        self.board_cols = 9

        # История действий для каждой клетки:
        # {"path": Path или None, "class": str или None}
        self.cell_history = []

        self.saved_count = 0
        self.skipped_count = 0

        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)

        self.status_label = QLabel()
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Центральная область: текущая клетка и целое поле
        previews_layout = QHBoxLayout()

        self.cell_preview = QLabel("Текущая клетка")
        self.cell_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cell_preview.setMinimumSize(300, 300)

        self.board_preview = QLabel("Игровое поле")
        self.board_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.board_preview.setMinimumSize(0, 0)
        # Изображение целиком подстраивается под доступную область ScrollArea.
        self.board_preview.setScaledContents(True)

        cell_scroll = QScrollArea()
        cell_scroll.setWidget(self.cell_preview)
        cell_scroll.setWidgetResizable(True)

        board_scroll = QScrollArea()
        board_scroll.setWidget(self.board_preview)
        board_scroll.setWidgetResizable(True)

        previews_layout.addWidget(cell_scroll, 1)
        previews_layout.addWidget(board_scroll, 2)

        main_layout.addLayout(previews_layout, 1)
        main_layout.addWidget(self.status_label)

        top_buttons = QHBoxLayout()

        self.load_button = QPushButton("Загрузить изображения")
        self.load_button.clicked.connect(self.load_images)

        self.paste_button = QPushButton("Вставить изображение (Ctrl+V)")
        self.paste_button.clicked.connect(self.paste_image)

        self.select_button = QPushButton("Выделить поле")
        self.select_button.clicked.connect(self.select_board)

        top_buttons.addWidget(self.load_button)
        top_buttons.addWidget(self.paste_button)
        top_buttons.addWidget(self.select_button)

        main_layout.addLayout(top_buttons)

        class_layout = QGridLayout()

        for index, class_name in enumerate(CLASSES):
            button = QPushButton(
                f"{class_name} [{CLASS_SHORTCUTS[class_name]}]"
            )

            button.clicked.connect(
                lambda checked=False, name=class_name:
                self.label_cell(name)
            )

            class_layout.addWidget(button, index // 5, index % 5)

        main_layout.addLayout(class_layout)

        bottom_layout = QHBoxLayout()

        self.back_button = QPushButton("Назад (удалить предыдущую метку)")
        self.back_button.clicked.connect(self.previous_cell)

        self.skip_button = QPushButton("Пропустить клетку")
        self.skip_button.clicked.connect(self.skip_cell)

        bottom_layout.addWidget(self.back_button)
        bottom_layout.addWidget(self.skip_button)

        main_layout.addLayout(bottom_layout)

        # Ctrl+V работает независимо от фокуса
        self.paste_shortcut = QShortcut(QKeySequence("Ctrl+V"), self)
        self.paste_shortcut.activated.connect(self.paste_image)

        self.update_status()

    # --------------------------------------------------
    # Загрузка
    # --------------------------------------------------

    def load_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите изображения",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )

        if not paths:
            return

        loaded = []

        for path in paths:
            image = cv2.imread(path)

            if image is not None:
                loaded.append({
                    "name": Path(path).name,
                    "image": image,
                })

        if not loaded:
            QMessageBox.warning(
                self,
                "Ошибка",
                "Не удалось загрузить изображения.",
            )
            return

        self.images = loaded
        self.image_index = 0

        self.select_board()

    # --------------------------------------------------
    # Ctrl+V
    # --------------------------------------------------

    def paste_image(self):
        clipboard_image = QApplication.clipboard().image()

        if clipboard_image.isNull():
            QMessageBox.warning(
                self,
                "Буфер обмена",
                "В буфере обмена нет изображения.\n\n"
                "Скопируй скриншот и нажми Ctrl+V.",
            )
            return

        clipboard_image = clipboard_image.convertToFormat(
            QImage.Format.Format_RGB888
        )

        width = clipboard_image.width()
        height = clipboard_image.height()
        stride = clipboard_image.bytesPerLine()

        ptr = clipboard_image.bits()
        ptr.setsize(clipboard_image.sizeInBytes())

        rgb = np.frombuffer(
            ptr,
            dtype=np.uint8,
        ).reshape(height, stride)[:, :width * 3]

        rgb = rgb.reshape(height, width, 3).copy()

        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        self.images = [{
            "name": "clipboard",
            "image": image,
        }]

        self.image_index = 0

        self.select_board()

    # --------------------------------------------------
    # Выделение поля
    # --------------------------------------------------

    def select_board(self):
        if not self.images:
            return

        if self.image_index >= len(self.images):
            return

        image = self.images[self.image_index]["image"]

        original_height, original_width = image.shape[:2]

        scale = min(
            1600 / original_width,
            1000 / original_height,
            1.0,
        )

        preview = image.copy()

        if scale < 1.0:
            preview = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )

        roi = cv2.selectROI(
            "Select board",
            preview,
            showCrosshair=True,
            fromCenter=False,
        )

        cv2.destroyWindow("Select board")

        x, y, w, h = roi

        if w <= 0 or h <= 0:
            return

        if scale < 1.0:
            x = int(x / scale)
            y = int(y / scale)
            w = int(w / scale)
            h = int(h / scale)

        rows, ok = QInputDialog.getInt(
            self,
            "Размер поля",
            "Количество строк:",
            9,
            1,
            100,
        )

        if not ok:
            return

        cols, ok = QInputDialog.getInt(
            self,
            "Размер поля",
            "Количество столбцов:",
            9,
            1,
            100,
        )

        if not ok:
            return

        self.board_rows = rows
        self.board_cols = cols

        self.current_board = image[
            y:y + h,
            x:x + w,
        ].copy()

        if self.current_board.size == 0:
            QMessageBox.warning(
                self,
                "Ошибка",
                "Не удалось выделить поле.",
            )
            return

        self.extract_cells()

    # --------------------------------------------------
    # Нарезка
    # --------------------------------------------------

    def extract_cells(self):
        board_h, board_w = self.current_board.shape[:2]

        cell_w = board_w / self.board_cols
        cell_h = board_h / self.board_rows

        self.cells = []
        self.cell_history = []

        for row in range(self.board_rows):
            for col in range(self.board_cols):
                x1 = int(col * cell_w)
                y1 = int(row * cell_h)

                x2 = int((col + 1) * cell_w)
                y2 = int((row + 1) * cell_h)

                cell = self.current_board[
                    y1:y2,
                    x1:x2,
                ].copy()

                if cell.size == 0:
                    continue

                margin_x = int(cell.shape[1] * 0.08)
                margin_y = int(cell.shape[0] * 0.08)

                inner = cell[
                    margin_y:cell.shape[0] - margin_y,
                    margin_x:cell.shape[1] - margin_x,
                ].copy()

                if inner.size == 0:
                    inner = cell

                self.cells.append({
                    "image": inner,
                    "row": row,
                    "col": col,
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                })

                self.cell_history.append({
                    "path": None,
                    "class": None,
                    "skipped": False,
                })

        self.cell_index = 0
        self.display_cell()

    # --------------------------------------------------
    # Конвертация OpenCV -> Qt
    # --------------------------------------------------

    def cv_to_pixmap(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        height, width = rgb.shape[:2]

        qimage = QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()

        return QPixmap.fromImage(qimage)

    # --------------------------------------------------
    # Отображение текущей клетки и поля
    # --------------------------------------------------

    def display_cell(self):
        if not self.cells:
            self.finish_image()
            return

        if self.cell_index >= len(self.cells):
            self.finish_image()
            return

        cell_info = self.cells[self.cell_index]
        cell = cell_info["image"]

        # Отображение увеличенной клетки
        cell_pixmap = self.cv_to_pixmap(cell)

        cell_pixmap = cell_pixmap.scaled(
            500,
            500,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.cell_preview.setPixmap(cell_pixmap)

        # Отображение всего поля с рамкой
        self.update_board_preview()

        self.update_status()

    def update_board_preview(self):
        if self.current_board is None or not self.cells:
            return

        preview = self.current_board.copy()

        cell_info = self.cells[self.cell_index]

        x = cell_info["x"]
        y = cell_info["y"]
        w = cell_info["w"]
        h = cell_info["h"]

        # Затемняем поле, кроме текущей клетки
        overlay = preview.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (preview.shape[1], preview.shape[0]),
            (0, 0, 0),
            -1,
        )

        # Возвращаем оригинальную область текущей клетки
        overlay[y:y + h, x:x + w] = preview[y:y + h, x:x + w]

        preview = cv2.addWeighted(
            overlay,
            0.55,
            preview,
            0.45,
            0,
        )

        # Выделяем клетку рамкой
        cv2.rectangle(
            preview,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0),
            max(2, min(w, h) // 10),
        )

        # Внутри клетки рисуем номер
        cv2.putText(
            preview,
            f"{cell_info['row'] + 1},{cell_info['col'] + 1}",
            (x + 4, y + min(h - 4, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.4, min(w, h) / 60),
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        pixmap = self.cv_to_pixmap(preview)
        # QLabel внутри ScrollArea подстроит картинку под доступный размер.
        self.board_preview.setPixmap(pixmap)

    # --------------------------------------------------
    # Разметка
    # --------------------------------------------------

    def label_cell(self, class_name):
        if not self.cells:
            return

        if self.cell_index >= len(self.cells):
            return

        history = self.cell_history[self.cell_index]

        # Если клетка уже была размечена, удаляем старую метку
        # перед повторным сохранением.
        if history["path"] is not None:
            try:
                history["path"].unlink(missing_ok=True)
            except OSError as e:
                QMessageBox.warning(
                    self,
                    "Ошибка удаления",
                    str(e),
                )
                return

            self.saved_count -= 1

        cell = self.cells[self.cell_index]["image"]

        class_dir = DATASET_ROOT / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        filename = self.get_next_filename(class_dir)
        save_path = class_dir / filename

        if not cv2.imwrite(str(save_path), cell):
            QMessageBox.warning(
                self,
                "Ошибка",
                f"Не удалось сохранить:\n{save_path}",
            )
            return

        history["path"] = save_path
        history["class"] = class_name
        history["skipped"] = False

        self.saved_count += 1
        self.cell_index += 1

        self.display_cell()

    def get_next_filename(self, folder):
        existing = list(folder.glob("*.png"))

        numbers = []

        for file in existing:
            try:
                numbers.append(int(file.stem))
            except ValueError:
                pass

        next_number = max(numbers, default=0) + 1

        return f"{next_number:06d}.png"

    # --------------------------------------------------
    # Пропуск
    # --------------------------------------------------

    def skip_cell(self):
        if not self.cells:
            return

        if self.cell_index >= len(self.cells):
            return

        history = self.cell_history[self.cell_index]

        history["skipped"] = True
        history["path"] = None
        history["class"] = None

        self.skipped_count += 1
        self.cell_index += 1

        self.display_cell()

    # --------------------------------------------------
    # Назад: удаление ранее сохранённого файла
    # --------------------------------------------------

    def previous_cell(self):
        if not self.cells:
            return

        if self.cell_index <= 0:
            return

        # Возвращаемся к предыдущей клетке
        self.cell_index -= 1

        history = self.cell_history[self.cell_index]

        # Если она была сохранена, удаляем именно её файл
        if history["path"] is not None:
            path = history["path"]

            try:
                if path.exists():
                    path.unlink()

                self.saved_count -= 1

            except OSError as e:
                QMessageBox.warning(
                    self,
                    "Ошибка удаления",
                    f"Не удалось удалить файл:\n{path}\n\n{e}",
                )

                self.cell_index += 1
                return

            history["path"] = None
            history["class"] = None

        elif history["skipped"]:
            self.skipped_count -= 1
            history["skipped"] = False

        self.display_cell()

    # --------------------------------------------------
    # Следующее изображение
    # --------------------------------------------------

    def finish_image(self):
        self.cells = []
        self.cell_history = []
        self.cell_index = 0

        self.image_index += 1

        if self.image_index >= len(self.images):
            self.cell_preview.clear()
            self.board_preview.clear()

            QMessageBox.information(
                self,
                "Завершено",
                f"Обработка завершена.\n\n"
                f"Сохранено: {self.saved_count}\n"
                f"Пропущено: {self.skipped_count}",
            )

            self.update_status()
            return

        self.update_status()
        self.select_board()

    # --------------------------------------------------
    # Статус
    # --------------------------------------------------

    def update_status(self):
        if self.images:
            image_text = (
                f"Изображение "
                f"{min(self.image_index + 1, len(self.images))}"
                f"/{len(self.images)}"
            )
        else:
            image_text = "Изображения не загружены"

        if self.cells:
            cell_text = (
                f"Клетка {min(self.cell_index + 1, len(self.cells))}"
                f"/{len(self.cells)}"
            )
        else:
            cell_text = "Клетки не извлечены"

        self.status_label.setText(
            f"{image_text} | {cell_text} | "
            f"Сохранено: {self.saved_count} | "
            f"Пропущено: {self.skipped_count}"
        )

    # --------------------------------------------------
    # Горячие клавиши
    # --------------------------------------------------

    def keyPressEvent(self, event):
        key = event.text().upper()

        for class_name, shortcut in CLASS_SHORTCUTS.items():
            if key == shortcut:
                self.label_cell(class_name)
                return

        if event.key() == Qt.Key.Key_Space:
            self.skip_cell()
            return

        if event.key() == Qt.Key.Key_Backspace:
            self.previous_cell()
            return

        super().keyPressEvent(event)


def main():
    app = QApplication(sys.argv)

    window = DatasetLabeler()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
    