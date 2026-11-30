
import time

import cv2

from PyQt6.QtGui import QImage


class FrameProcessor:

    def __init__(self):

        self.last_frame_time = time.perf_counter()

        self.fps = 0.0

    # --------------------------------------------------
    # Обработка кадра
    # --------------------------------------------------

    def process(self, frame):

        current_time = time.perf_counter()

        elapsed = current_time - self.last_frame_time

        self.fps = (
            1.0 / elapsed
            if elapsed > 0
            else 0.0
        )

        self.last_frame_time = current_time

        # Добавляем FPS
        cv2.putText(
            frame,
            f"FPS: {self.fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        height, width = frame.shape[:2]

        # BGR -> RGB
        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Создание QImage
        image = QImage(
            frame_rgb.data,
            width,
            height,
            frame_rgb.strides[0],
            QImage.Format.Format_RGB888
        ).copy()

        return image
