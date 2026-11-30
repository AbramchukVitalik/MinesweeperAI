
from PyQt6.QtWidgets import QLabel, QScrollArea
from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import Qt


from config import (
    ZOOM_MIN,
    ZOOM_MAX,
    ZOOM_STEP
)


class ImageViewer(QLabel):

    def __init__(self, scroll_area: QScrollArea):
        super().__init__()

        self.scroll_area = scroll_area

        self.original_pixmap = None
        self.zoom = 1.0

        self.dragging = False
        self.last_mouse_pos = None

        self.setAlignment(
            Qt.AlignmentFlag.AlignLeft |
            Qt.AlignmentFlag.AlignTop
        )

        self.setMouseTracking(True)

        self.setCursor(
            Qt.CursorShape.OpenHandCursor
        )

    # --------------------------------------------------
    # Установка изображения
    # --------------------------------------------------

    def set_image(self, pixmap: QPixmap):

        self.original_pixmap = pixmap

        self.update_scaled_image()

    # --------------------------------------------------
    # Масштабирование
    # --------------------------------------------------

    def update_scaled_image(self):

        if self.original_pixmap is None:
            return

        scaled_width = max(
            1,
            int(self.original_pixmap.width() * self.zoom)
        )

        scaled_height = max(
            1,
            int(self.original_pixmap.height() * self.zoom)
        )

        scaled_pixmap = self.original_pixmap.scaled(
            scaled_width,
            scaled_height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation
        )

        self.setPixmap(scaled_pixmap)

        self.resize(
            scaled_width,
            scaled_height
        )

    # --------------------------------------------------
    # Масштабирование колёсиком
    # --------------------------------------------------

    def wheelEvent(self, event):

        if self.original_pixmap is None:
            return

        cursor_pos = event.position().toPoint()

        old_zoom = self.zoom

        # Координаты точки относительно исходного изображения
        image_x = cursor_pos.x() / old_zoom
        image_y = cursor_pos.y() / old_zoom

        # Положение курсора относительно viewport
        viewport_pos = self.mapTo(
            self.scroll_area.viewport(),
            cursor_pos
        )

        # Направление масштабирования
        if event.angleDelta().y() > 0:

            new_zoom = old_zoom * ZOOM_STEP

        else:

            new_zoom = old_zoom / ZOOM_STEP

        new_zoom = max(
            ZOOM_MIN,
            min(ZOOM_MAX, new_zoom)
        )

        if new_zoom == old_zoom:
            return

        self.zoom = new_zoom

        self.update_scaled_image()

        # Сохраняем точку изображения под курсором
        new_scroll_x = int(
            image_x * new_zoom - viewport_pos.x()
        )

        new_scroll_y = int(
            image_y * new_zoom - viewport_pos.y()
        )

        self.scroll_area.horizontalScrollBar().setValue(
            new_scroll_x
        )

        self.scroll_area.verticalScrollBar().setValue(
            new_scroll_y
        )

        event.accept()

    # --------------------------------------------------
    # Начало перемещения
    # --------------------------------------------------

    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            self.dragging = True

            self.last_mouse_pos = (
                event.globalPosition().toPoint()
            )

            self.setCursor(
                Qt.CursorShape.ClosedHandCursor
            )

            event.accept()

    # --------------------------------------------------
    # Перемещение изображения
    # --------------------------------------------------

    def mouseMoveEvent(self, event):

        if not self.dragging:
            return

        current_pos = (
            event.globalPosition().toPoint()
        )

        delta = current_pos - self.last_mouse_pos

        self.last_mouse_pos = current_pos

        horizontal_bar = (
            self.scroll_area.horizontalScrollBar()
        )

        vertical_bar = (
            self.scroll_area.verticalScrollBar()
        )

        horizontal_bar.setValue(
            horizontal_bar.value() - delta.x()
        )

        vertical_bar.setValue(
            vertical_bar.value() - delta.y()
        )

        event.accept()

    # --------------------------------------------------
    # Завершение перемещения
    # --------------------------------------------------

    def mouseReleaseEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            self.dragging = False

            self.last_mouse_pos = None

            self.setCursor(
                Qt.CursorShape.OpenHandCursor
            )

            event.accept()

    # --------------------------------------------------
    # Сброс масштаба
    # --------------------------------------------------

    def reset_zoom(self):

        self.zoom = 1.0

        self.update_scaled_image()
