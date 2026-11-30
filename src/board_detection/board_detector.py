# src/board_detection/board_detector.py

import cv2
import numpy as np


class BoardDetector:

    def __init__(self, board_rows=9, board_cols=9):

        self.board_rows = board_rows
        self.board_cols = board_cols

        self.last_detection = None
        self.manual_detection = None

    # --------------------------------------------------
    # Настройка размеров
    # --------------------------------------------------

    def set_board_size(self, rows, cols):

        if rows <= 0 or cols <= 0:
            raise ValueError("Размеры поля должны быть положительными")

        self.board_rows = int(rows)
        self.board_cols = int(cols)

    # --------------------------------------------------
    # Ручное выделение сетки
    # --------------------------------------------------

    def set_manual_roi(
        self,
        roi,
        frame_shape,
        rows=None,
        cols=None
    ):
        """
        roi: (x1, y1, x2, y2)
        frame_shape: frame.shape
        rows: количество строк
        cols: количество столбцов
        """

        if rows is not None and cols is not None:
            self.set_board_size(rows, cols)

        frame_h, frame_w = frame_shape[:2]

        x1, y1, x2, y2 = map(int, roi)

        # Нормализация координат
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))

        # Ограничение кадром
        x1 = max(0, min(x1, frame_w))
        y1 = max(0, min(y1, frame_h))
        x2 = max(0, min(x2, frame_w))
        y2 = max(0, min(y2, frame_h))

        if x2 <= x1 or y2 <= y1:
            return None

        width = x2 - x1
        height = y2 - y1

        if width < self.board_cols or height < self.board_rows:
            return None

        return self._build_detection(
            x1,
            y1,
            width,
            height,
            frame_shape,
            manual=True
        )

    # --------------------------------------------------
    # Автоматическое обнаружение
    # --------------------------------------------------

    def detect(self, frame, rows=None, cols=None):

        if frame is None or frame.size == 0:
            return None

        if rows is not None and cols is not None:
            self.set_board_size(rows, cols)

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        scale = 0.5

        small = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

        gx = cv2.Sobel(
            small,
            cv2.CV_32F,
            1,
            0,
            ksize=3
        )

        gy = cv2.Sobel(
            small,
            cv2.CV_32F,
            0,
            1,
            ksize=3
        )

        vertical_projection = self._smooth(
            np.sum(np.abs(gx), axis=0)
        )

        horizontal_projection = self._smooth(
            np.sum(np.abs(gy), axis=1)
        )

        best = self._search_grid(
            vertical_projection,
            horizontal_projection,
            small.shape[1],
            small.shape[0]
        )

        if best is None:
            return None

        x, y, pitch = best

        x = round(x / scale)
        y = round(y / scale)
        pitch = round(pitch / scale)

        return self._build_detection(
            x,
            y,
            pitch * self.board_cols,
            pitch * self.board_rows,
            frame.shape,
            manual=False
        )

    # --------------------------------------------------
    # Построение сетки
    # --------------------------------------------------

    def _build_detection(
        self,
        x,
        y,
        width,
        height,
        frame_shape,
        manual=False
    ):

        frame_h, frame_w = frame_shape[:2]

        x = int(x)
        y = int(y)
        width = int(width)
        height = int(height)

        # Проверка границ
        if (
            x < 0
            or y < 0
            or x + width > frame_w
            or y + height > frame_h
        ):

            # Автоматическое обнаружение может выходить
            # за границы кадра, поэтому корректируем
            x = max(0, min(x, frame_w - 1))
            y = max(0, min(y, frame_h - 1))

            width = min(width, frame_w - x)
            height = min(height, frame_h - y)

        if width <= 0 or height <= 0:
            return None

        if (
            width < self.board_cols
            or height < self.board_rows
        ):
            return None

        cells = []

        # Равномерное распределение границ
        x_edges = [
            round(x + i * width / self.board_cols)
            for i in range(self.board_cols + 1)
        ]

        y_edges = [
            round(y + i * height / self.board_rows)
            for i in range(self.board_rows + 1)
        ]

        for row in range(self.board_rows):

            for col in range(self.board_cols):

                x1 = x_edges[col]
                x2 = x_edges[col + 1]

                y1 = y_edges[row]
                y2 = y_edges[row + 1]

                cells.append({
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "cx": (x1 + x2) / 2,
                    "cy": (y1 + y2) / 2,
                    "row": row,
                    "col": col
                })

        detection = {
            "bbox": (
                x,
                y,
                width,
                height
            ),
            "cells": cells,
            "rows": self.board_rows,
            "cols": self.board_cols,
            "score": len(cells),
            "manual": manual
        }

        self.last_detection = detection

        if manual:
            self.manual_detection = detection

        return detection

    # --------------------------------------------------
    # Сглаживание проекций
    # --------------------------------------------------

    def _smooth(self, projection):

        projection = projection.astype(
            np.float32
        )

        kernel = np.ones(
            5,
            dtype=np.float32
        ) / 5

        return np.convolve(
            projection,
            kernel,
            mode="same"
        )

    # --------------------------------------------------
    # Поиск сетки
    # --------------------------------------------------

    def _search_grid(
        self,
        vertical_projection,
        horizontal_projection,
        width,
        height
    ):

        max_pitch = min(
            60,
            width // self.board_cols,
            height // self.board_rows
        )

        min_pitch = 8

        best_score = -1
        best_result = None

        for pitch in range(
            min_pitch,
            max_pitch + 1
        ):

            board_w = pitch * self.board_cols
            board_h = pitch * self.board_rows

            if board_w >= width or board_h >= height:
                continue

            x_result = self._axis_scores(
                vertical_projection,
                pitch,
                self.board_cols,
                width
            )

            y_result = self._axis_scores(
                horizontal_projection,
                pitch,
                self.board_rows,
                height
            )

            if (
                x_result is None
                or y_result is None
            ):
                continue

            x, score_x = x_result
            y, score_y = y_result

            score = score_x + score_y

            if score > best_score:

                best_score = score

                best_result = (
                    x,
                    y,
                    pitch
                )

        return best_result

    # --------------------------------------------------
    # Оценка одной оси
    # --------------------------------------------------

    def _axis_scores(
        self,
        projection,
        pitch,
        cells,
        axis_length
    ):

        board_length = pitch * cells

        max_start = axis_length - board_length

        if max_start <= 0:
            return None

        starts = np.arange(
            0,
            max_start,
            2,
            dtype=np.int32
        )

        if len(starts) == 0:
            return None

        scores = np.zeros(
            len(starts),
            dtype=np.float32
        )

        # Проверяем все линии сетки
        for i in range(cells + 1):

            positions = starts + i * pitch

            positions = np.clip(
                positions,
                0,
                len(projection) - 1
            )

            scores += projection[positions]

        scores /= cells + 1

        index = int(
            np.argmax(scores)
        )

        return (
            int(starts[index]),
            float(scores[index])
        )

    # --------------------------------------------------
    # Отрисовка
    # --------------------------------------------------

    def draw_detection(
        self,
        frame,
        detection=None
    ):

        if detection is None:
            detection = self.last_detection

        if detection is None:
            return frame

        x, y, w, h = detection["bbox"]

        # Внешняя рамка
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        # Отрисовка клеток
        for cell in detection["cells"]:

            cv2.rectangle(
                frame,
                (cell["x"], cell["y"]),
                (
                    cell["x"] + cell["w"],
                    cell["y"] + cell["h"]
                ),
                (0, 255, 255),
                1
            )

        label = (
            f"BOARD: {detection['rows']}x"
            f"{detection['cols']}"
        )

        if detection.get("manual"):
            label += " MANUAL"

        cv2.putText(
            frame,
            label,
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        return frame

    # --------------------------------------------------
    # Сброс
    # --------------------------------------------------

    def clear(self):

        self.last_detection = None
        self.manual_detection = None
        