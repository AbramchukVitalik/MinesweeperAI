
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


class MinesweeperWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        # --------------------------------------------------
        # Настройки окна
        # --------------------------------------------------

        self.setWindowTitle(WINDOW_NAME)

        self.resize(
            WINDOW_WIDTH,
            WINDOW_HEIGHT
        )

        # --------------------------------------------------
        # Захват экрана
        # --------------------------------------------------

        self.capture = ScreenCapture(
            monitor_index=MONITOR_INDEX,
            region=CAPTURE_REGION
        )

        # --------------------------------------------------
        # Обработчик кадров
        # --------------------------------------------------

        self.frame_processor = FrameProcessor()

        # --------------------------------------------------
        # Область просмотра
        # --------------------------------------------------

        self.scroll_area = QScrollArea()

        self.scroll_area.setWidgetResizable(False)

        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        self.scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

        # --------------------------------------------------
        # Просмотрщик изображения
        # --------------------------------------------------

        self.image_viewer = ImageViewer(
            self.scroll_area
        )

        self.scroll_area.setWidget(
            self.image_viewer
        )

        self.setCentralWidget(
            self.scroll_area
        )

        # --------------------------------------------------
        # Таймер обновления
        # --------------------------------------------------

        self.timer = QTimer(self)

        self.timer.timeout.connect(
            self.update_frame
        )

        self.timer.start(
            max(
                1,
                int(1000 / PREVIEW_FPS)
            )
        )

        # --------------------------------------------------
        # Информация
        # --------------------------------------------------

        print("Screen capture started.")
        print("Mouse wheel: zoom")
        print("Left mouse button: drag")
        print("Close window: exit")

    # --------------------------------------------------
    # Обновление кадра
    # --------------------------------------------------

    def update_frame(self):

        # Получение кадра
        frame = self.capture.capture()

        # Обработка
        image = self.frame_processor.process(frame)

        # QImage -> QPixmap
        pixmap = QPixmap.fromImage(image)

        # Отображение
        self.image_viewer.set_image(pixmap)

    # --------------------------------------------------
    # Закрытие приложения
    # --------------------------------------------------

    def closeEvent(self, event):

        self.timer.stop()

        self.capture.close()

        event.accept()
