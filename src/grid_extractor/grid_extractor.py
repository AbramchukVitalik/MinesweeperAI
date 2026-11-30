# src/grid_extractor/grid_extractor.py

import cv2


class GridExtractor:

    def __init__(self, margin_ratio=0.12):

        self.margin_ratio = max(
            0.0,
            min(
                margin_ratio,
                0.45
            )
        )

    def extract(
        self,
        frame,
        detection
    ):

        if frame is None or detection is None:
            return []

        frame_height, frame_width = frame.shape[:2]

        extracted = []

        for cell in detection["cells"]:

            x = int(cell["x"])
            y = int(cell["y"])
            w = int(cell["w"])
            h = int(cell["h"])

            # Ограничиваем клетку границами кадра
            x1 = max(0, x)
            y1 = max(0, y)

            x2 = min(frame_width, x + w)
            y2 = min(frame_height, y + h)

            if x2 <= x1 or y2 <= y1:
                continue

            full = frame[
                y1:y2,
                x1:x2
            ].copy()

            if full.size == 0:
                continue

            # Внутренний crop без части границ
            margin_x = int(
                full.shape[1] * self.margin_ratio
            )

            margin_y = int(
                full.shape[0] * self.margin_ratio
            )

            inner_x1 = margin_x
            inner_y1 = margin_y

            inner_x2 = full.shape[1] - margin_x
            inner_y2 = full.shape[0] - margin_y

            inner = full[
                inner_y1:inner_y2,
                inner_x1:inner_x2
            ].copy()

            if inner.size == 0:
                inner = full.copy()

            extracted.append({
                "row": cell["row"],
                "col": cell["col"],
                "x": x1,
                "y": y1,
                "w": x2 - x1,
                "h": y2 - y1,
                "full": full,
                "inner": inner
            })

        return extracted

    def draw_extracted(
        self,
        frame,
        extracted
    ):

        for cell in extracted:

            x = cell["x"]
            y = cell["y"]
            w = cell["w"]
            h = cell["h"]

            # Магenta
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 0, 255),
                1
            )

        return frame
    