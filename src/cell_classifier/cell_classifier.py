# src/cell_classifier/cell_classifier.py

import cv2
import numpy as np

from src.cell_classifier.cell_labels import CELL_LABELS


class CellClassifier:

    def __init__(self):
        self.labels = CELL_LABELS

    def classify(self, cell_image):

        if (
            cell_image is None
            or cell_image.size == 0
        ):
            return self._result(
                "unknown",
                0.0
            )

        hsv = cv2.cvtColor(
            cell_image,
            cv2.COLOR_BGR2HSV
        )

        bgr = cell_image.astype(np.int16)

        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        # Маски цветных пикселей
        saturated = s > 65

        blue = (
            (h >= 90)
            & (h <= 135)
            & saturated
        )

        green = (
            (h >= 35)
            & (h <= 85)
            & saturated
        )

        red = (
            ((h <= 10) | (h >= 170))
            & saturated
        )

        yellow = (
            (h >= 15)
            & (h <= 35)
            & saturated
        )

        white = (
            (s < 60)
            & (v > 160)
        )

        total = max(
            1,
            cell_image.shape[0] * cell_image.shape[1]
        )

        blue_ratio = np.count_nonzero(blue) / total
        green_ratio = np.count_nonzero(green) / total
        red_ratio = np.count_nonzero(red) / total
        yellow_ratio = np.count_nonzero(yellow) / total
        white_ratio = np.count_nonzero(white) / total

        colored_ratio = np.count_nonzero(
            saturated
        ) / total

        # Флаг: красный элемент и белая ножка
        if (
            red_ratio > 0.04
            and white_ratio > 0.03
        ):

            confidence = min(
                0.95,
                0.55 + red_ratio + white_ratio
            )

            return self._result(
                "flag",
                confidence
            )

        # Предварительное распознавание чисел по цветам
        if blue_ratio > 0.08:

            return self._result(
                "1",
                min(0.85, 0.5 + blue_ratio)
            )

        if green_ratio > 0.08:

            return self._result(
                "2",
                min(0.85, 0.5 + green_ratio)
            )

        if red_ratio > 0.08:

            return self._result(
                "3",
                min(0.85, 0.5 + red_ratio)
            )

        if yellow_ratio > 0.08:

            return self._result(
                "6",
                min(0.75, 0.5 + yellow_ratio)
            )

        # Закрытая клетка: анализ текстуры
        gray = cv2.cvtColor(
            cell_image,
            cv2.COLOR_BGR2GRAY
        )

        edges = cv2.Canny(
            gray,
            60,
            120
        )

        edge_ratio = np.count_nonzero(edges) / total

        brightness = float(
            np.mean(gray)
        )

        # Открытые пустые клетки обычно более плоские,
        # закрытые имеют выраженные границы и рельеф
        if (
            edge_ratio > 0.08
            and brightness > 35
        ):

            return self._result(
                "closed",
                min(
                    0.85,
                    0.5 + edge_ratio
                )
            )

        if edge_ratio < 0.08:

            return self._result(
                "empty",
                0.65
            )

        return self._result(
            "unknown",
            0.3
        )

    def classify_grid(self, extracted):

        results = []

        for cell in extracted:

            image = cell.get(
                "inner",
                cell.get("full")
            )

            prediction = self.classify(
                image
            )

            prediction.update({
                "row": cell["row"],
                "col": cell["col"]
            })

            results.append(prediction)

        return results

    def build_matrix(self, predictions, rows=9, cols=9):

        matrix = [
            ["unknown" for _ in range(cols)]
            for _ in range(rows)
        ]

        for prediction in predictions:

            row = prediction["row"]
            col = prediction["col"]

            if (
                0 <= row < rows
                and 0 <= col < cols
            ):

                matrix[row][col] = prediction["label"]

        return matrix

    def _result(self, label, confidence):

        return {
            "label": label,
            "confidence": float(confidence)
        }
    