# src/screen_capture/image_viewer.py

from PyQt6.QtWidgets import QLabel
from PyQt6.QtGui import (
    QPixmap,
    QPainter,
    QPen
)
from PyQt6.QtCore import (
    Qt,
    QRect,
    QPoint,
    pyqtSignal
)


class ImageViewer(QLabel):

    selection_finished = pyqtSignal(object)

    def __init__(self, scroll_area=None):
        super().__init__()

        self.scroll_area = scroll_area

        self.original_pixmap = None
        self.zoom = 1.0

        self.selecting = False
        self.selection_mode = False

        self.selection_start = QPoint()
        self.selection_end = QPoint()
        self.selection_rect = QRect()

        self.dragging = False
        self.drag_start = QPoint()
        self.scroll_start = None

        self.setAlignment(
            Qt.AlignmentFlag.AlignLeft |
            Qt.AlignmentFlag.AlignTop
        )

        self.setMouseTracking(True)

    def set_image(self, pixmap):
        if pixmap is None or pixmap.isNull():
            return

        self.original_pixmap = pixmap
        self.update_scaled_image()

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

        scaled = self.original_pixmap.scaled(
            scaled_width,
            scaled_height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation
        )

        self.setPixmap(scaled)

        self.setFixedSize(
            scaled.width(),
            scaled.height()
        )

        self.update()

    def set_selection_mode(self, enabled):
        self.selection_mode = enabled
        self.selecting = False
        self.selection_rect = QRect()
        self.update()

        if enabled:
            self.setCursor(
                Qt.CursorShape.CrossCursor
            )
        else:
            self.setCursor(
                Qt.CursorShape.ArrowCursor
            )

    def cancel_selection(self):
        self.selection_mode = False
        self.selecting = False
        self.selection_rect = QRect()

        self.setCursor(
            Qt.CursorShape.ArrowCursor
        )

        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)

        if not self.selection_rect.isNull():

            painter = QPainter(self)

            pen = QPen(
                Qt.GlobalColor.red,
                2,
                Qt.PenStyle.DashLine
            )

            painter.setPen(pen)

            painter.drawRect(
                self.selection_rect
            )

            painter.end()

    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            if self.selection_mode:

                self.selecting = True

                self.selection_start = (
                    event.position().toPoint()
                )

                self.selection_end = (
                    self.selection_start
                )

                self.selection_rect = QRect(
                    self.selection_start,
                    self.selection_end
                )

                self.update()
                return

            if self.scroll_area is not None:

                self.dragging = True

                self.drag_start = (
                    event.globalPosition().toPoint()
                )

                self.scroll_start = (
                    self.scroll_area.horizontalScrollBar().value(),
                    self.scroll_area.verticalScrollBar().value()
                )

                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):

        if self.selecting:

            self.selection_end = (
                event.position().toPoint()
            )

            self.selection_rect = QRect(
                self.selection_start,
                self.selection_end
            ).normalized()

            self.update()
            return

        if self.dragging and self.scroll_area is not None:

            current = (
                event.globalPosition().toPoint()
            )

            delta = current - self.drag_start

            self.scroll_area.horizontalScrollBar().setValue(
                self.scroll_start[0] - delta.x()
            )

            self.scroll_area.verticalScrollBar().setValue(
                self.scroll_start[1] - delta.y()
            )

            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.selecting
        ):

            self.selecting = False

            rect = self.selection_rect.normalized()

            if rect.width() >= 10 and rect.height() >= 10:

                if self.original_pixmap is not None:

                    sx = (
                        self.original_pixmap.width()
                        / max(1, self.width())
                    )

                    sy = (
                        self.original_pixmap.height()
                        / max(1, self.height())
                    )

                    x1 = round(rect.left() * sx)
                    y1 = round(rect.top() * sy)

                    x2 = round(rect.right() * sx)
                    y2 = round(rect.bottom() * sy)

                    self.selection_finished.emit(
                        (x1, y1, x2, y2)
                    )

            self.selection_rect = QRect()
            self.selection_mode = False

            self.setCursor(
                Qt.CursorShape.ArrowCursor
            )

            self.update()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = False

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):

        if self.selection_mode:
            event.accept()
            return

        delta = event.angleDelta().y()

        if delta > 0:
            self.zoom *= 1.15
        elif delta < 0:
            self.zoom /= 1.15

        self.zoom = max(
            0.1,
            min(5.0, self.zoom)
        )

        self.update_scaled_image()

    def reset_zoom(self):
        self.zoom = 1.0
        self.update_scaled_image()
        