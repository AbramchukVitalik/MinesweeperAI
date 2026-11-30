# src/board_detection/board_detector.py

import cv2
import numpy as np


class BoardDetector:

    def __init__(self, board_rows=9, board_cols=9):
        self.board_rows = board_rows
        self.board_cols = board_cols
        self.last_detection = None
        self.manual_detection = None

    def set_manual_roi(self, roi, frame_shape):
        """
        roi: (x1, y1, x2, y2)
        frame_shape: frame.shape
        """

        frame_h, frame_w = frame_shape[:2]

        x1, y1, x2, y2 = map(int, roi)

        x1 = max(0, min(x1, frame_w - 1))
        y1 = max(0, min(y1, frame_h - 1))
        x2 = max(1, min(x2, frame_w))
        y2 = max(1, min(y2, frame_h))

        if x2 <= x1 or y2 <= y1:
            return None

        width = x2 - x1
        height = y2 - y1

        cells = []

        for row in range(self.board_rows):
            for col in range(self.board_cols):

                cx1 = x1 + round(col * width / self.board_cols)
                cx2 = x1 + round((col + 1) * width / self.board_cols)

                cy1 = y1 + round(row * height / self.board_rows)
                cy2 = y1 + round((row + 1) * height / self.board_rows)

                cells.append({
                    "x": cx1,
                    "y": cy1,
                    "w": cx2 - cx1,
                    "h": cy2 - cy1,
                    "cx": (cx1 + cx2) / 2,
                    "cy": (cy1 + cy2) / 2,
                    "row": row,
                    "col": col
                })

        detection = {
            "bbox": (x1, y1, width, height),
            "cells": cells,
            "rows": self.board_rows,
            "cols": self.board_cols,
            "score": len(cells),
            "manual": True
        }

        self.manual_detection = detection
        self.last_detection = detection

        return detection

    def detect(self, frame):
        """
        Автоматическое обнаружение.
        Пока используется облегчённый поиск периодической сетки.
        """

        if frame is None or frame.size == 0:
            return None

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

        x = int(x / scale)
        y = int(y / scale)
        pitch = int(pitch / scale)

        return self._build_detection(
            x,
            y,
            pitch * self.board_cols,
            pitch * self.board_rows,
            frame.shape,
            manual=False
        )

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

        x = max(0, min(int(x), frame_w - 1))
        y = max(0, min(int(y), frame_h - 1))

        width = min(int(width), frame_w - x)
        height = min(int(height), frame_h - y)

        if width <= 0 or height <= 0:
            return None

        cells = []

        for row in range(self.board_rows):
            for col in range(self.board_cols):

                x1 = x + round(col * width / self.board_cols)
                x2 = x + round((col + 1) * width / self.board_cols)

                y1 = y + round(row * height / self.board_rows)
                y2 = y + round((row + 1) * height / self.board_rows)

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
            "bbox": (x, y, width, height),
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

    def _smooth(self, projection):
        projection = projection.astype(np.float32)

        kernel = np.ones(
            5,
            dtype=np.float32
        ) / 5

        return np.convolve(
            projection,
            kernel,
            mode="same"
        )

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

        for pitch in range(min_pitch, max_pitch + 1):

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

            if x_result is None or y_result is None:
                continue

            x, score_x = x_result
            y, score_y = y_result

            score = score_x + score_y

            if score > best_score:
                best_score = score
                best_result = (x, y, pitch)

        return best_result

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

        for i in range(cells + 1):

            positions = starts + i * pitch

            positions = np.clip(
                positions,
                0,
                len(projection) - 1
            )

            scores += projection[positions]

        scores /= cells + 1

        index = int(np.argmax(scores))

        return (
            int(starts[index]),
            float(scores[index])
        )

    def draw_detection(self, frame, detection=None):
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

        # Клетки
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

    def clear(self):
        self.last_detection = None
        self.manual_detection = None
        