# src/grid_extractor/grid_extractor.py

import cv2


class GridExtractor:

    def __init__(self, margin_ratio=0.12):
        self.margin_ratio = margin_ratio

    def extract(self, frame, detection):
        if frame is None or detection is None:
            return []

        frame_h, frame_w = frame.shape[:2]

        result = []

        for cell in detection["cells"]:

            x = int(cell["x"])
            y = int(cell["y"])
            w = int(cell["w"])
            h = int(cell["h"])

            # Ограничиваем координаты кадром
            x1 = max(0, min(x, frame_w))
            y1 = max(0, min(y, frame_h))
            x2 = max(0, min(x + w, frame_w))
            y2 = max(0, min(y + h, frame_h))

            if x2 <= x1 or y2 <= y1:
                continue

            full_crop = frame[
                y1:y2,
                x1:x2
            ].copy()

            # Убираем внутреннюю часть границ клетки
            margin_x = round(
                full_crop.shape[1] * self.margin_ratio
            )

            margin_y = round(
                full_crop.shape[0] * self.margin_ratio
            )

            crop_h, crop_w = full_crop.shape[:2]

            inner_x1 = min(margin_x, crop_w // 3)
            inner_y1 = min(margin_y, crop_h // 3)

            inner_x2 = max(
                inner_x1 + 1,
                crop_w - inner_x1
            )

            inner_y2 = max(
                inner_y1 + 1,
                crop_h - inner_y1
            )

            inner_crop = full_crop[
                inner_y1:inner_y2,
                inner_x1:inner_x2
            ].copy()

            result.append({
                "row": cell["row"],
                "col": cell["col"],
                "x": x1,
                "y": y1,
                "w": x2 - x1,
                "h": y2 - y1,
                "full": full_crop,
                "inner": inner_crop
            })

        return result

    def draw_extracted(self, frame, extracted):
        if frame is None:
            return frame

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
    