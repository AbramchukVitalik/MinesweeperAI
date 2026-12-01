import cv2
import numpy as np


class GridExtractor:

    def __init__(self, margin_ratio=0.12):

        self.margin_ratio = max(
            0.0,
            min(
                margin_ratio,
                0.45
            )
        )

    # ========================================================
    # EXTRACT
    # ========================================================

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

    # ========================================================
    # COMPACT IMAGE FOR COMPARISON
    # ========================================================

    def create_signature(self, image):

        if (
            image is None
            or not isinstance(image, np.ndarray)
            or image.size == 0
        ):
            return None

        if image.ndim == 3:

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        else:

            gray = image

        # Сжатое изображение для сравнения
        signature = cv2.resize(
            gray,
            (16, 16),
            interpolation=cv2.INTER_AREA
        )

        return signature

    # ========================================================
    # DRAW
    # ========================================================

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

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 0, 255),
                1
            )

        return frame