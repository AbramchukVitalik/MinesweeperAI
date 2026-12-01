# src/recognition/board_recognition.py

import cv2
import numpy as np

from src.board_detection.board_detector import BoardDetector
from src.grid_extractor.grid_extractor import GridExtractor
from src.cell_classifier.cell_classifier import CellClassifier


class BoardRecognition:

    def __init__(
        self,
        board_rows=9,
        board_cols=9,
        margin_ratio=0.12,
        confidence_threshold=0.50
    ):
        self.board_rows = board_rows
        self.board_cols = board_cols

        self.detector = BoardDetector(
            board_rows=board_rows,
            board_cols=board_cols
        )

        self.extractor = GridExtractor(
            margin_ratio=margin_ratio
        )

        self.classifier = CellClassifier(
            confidence_threshold=confidence_threshold
        )

        self.last_result = None

    # =========================================================
    # MAIN RECOGNITION
    # =========================================================

    def process(self, frame):

        if frame is None:
            raise ValueError("Frame is None")

        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be numpy.ndarray")

        if frame.ndim != 3:
            raise ValueError(
                f"Expected BGR image with 3 dimensions, got {frame.ndim}"
            )

        # -----------------------------------------------------
        # 1. DETECT BOARD
        # -----------------------------------------------------

        detection = self.detector.detect(frame)

        if detection is None:
            self.last_result = None

            return {
                "success": False,
                "error": "Board not detected",
                "matrix": None,
                "detection": None,
                "cells": None,
                "predictions": None,
                "visualization": frame.copy()
            }

        # -----------------------------------------------------
        # 2. EXTRACT CELLS
        # -----------------------------------------------------

        extracted = self.extractor.extract(
            frame,
            detection
        )

        if not extracted:
            return {
                "success": False,
                "error": "No cells extracted",
                "matrix": None,
                "detection": detection,
                "cells": extracted,
                "predictions": None,
                "visualization": frame.copy()
            }

        # -----------------------------------------------------
        # 3. CLASSIFY CELLS
        # -----------------------------------------------------

        predictions = self.classifier.classify_grid(
            extracted
        )

        # -----------------------------------------------------
        # 4. BUILD MATRIX
        # -----------------------------------------------------

        matrix = self.classifier.build_matrix(
            predictions,
            rows=self.board_rows,
            cols=self.board_cols
        )

        # -----------------------------------------------------
        # 5. BUILD VISUALIZATION
        # -----------------------------------------------------

        visualization = self.draw(
            frame,
            detection,
            predictions
        )

        # -----------------------------------------------------
        # 6. BUILD RESULT
        # -----------------------------------------------------

        result = {
            "success": True,
            "error": None,
            "matrix": matrix,
            "detection": detection,
            "cells": extracted,
            "predictions": predictions,
            "visualization": visualization
        }

        self.last_result = result

        return result

    # =========================================================
    # VISUALIZATION
    # =========================================================

    def draw(
        self,
        frame,
        detection,
        predictions
    ):

        image = frame.copy()

        # -----------------------------------------------------
        # BOARD DETECTION
        # -----------------------------------------------------

        image = self.detector.draw_detection(
            image,
            detection
        )

        # -----------------------------------------------------
        # CLASSIFIED CELLS
        # -----------------------------------------------------

        for prediction in predictions:

            row = prediction["row"]
            col = prediction["col"]

            label = prediction["label"]
            confidence = prediction["confidence"]

            cell = detection["cells"][row * self.board_cols + col]

            x = cell["x"]
            y = cell["y"]
            w = cell["w"]
            h = cell["h"]

            # Confidence color
            if confidence >= 0.90:
                color = (0, 255, 0)

            elif confidence >= 0.70:
                color = (0, 255, 255)

            else:
                color = (0, 0, 255)

            # Cell border
            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                color,
                1
            )

            # Label
            text = f"{label} {confidence:.2f}"

            text_y = y + h // 2

            cv2.putText(
                image,
                text,
                (x + 3, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA
            )

        return image

    # =========================================================
    # MATRIX PRINTING
    # =========================================================

    @staticmethod
    def print_matrix(matrix):

        if matrix is None:
            print("Matrix is None")
            return

        print()
        print("=" * 80)
        print("RECOGNIZED MINESWEEPER MATRIX")
        print("=" * 80)

        for row in matrix:

            print(
                " | ".join(
                    str(cell).ljust(10)
                    for cell in row
                )
            )

        print("=" * 80)

    # =========================================================
    # STATISTICS
    # =========================================================

    @staticmethod
    def get_statistics(predictions):

        if not predictions:
            return {}

        total = len(predictions)

        confidence_sum = sum(
            prediction["confidence"]
            for prediction in predictions
        )

        low_confidence = [
            prediction
            for prediction in predictions
            if prediction["confidence"] < 0.70
        ]

        class_counts = {}

        for prediction in predictions:

            label = prediction["label"]

            class_counts[label] = (
                class_counts.get(label, 0) + 1
            )

        return {
            "total_cells": total,
            "average_confidence": confidence_sum / total,
            "low_confidence_cells": len(low_confidence),
            "class_counts": class_counts
        }

    # =========================================================
    # MANUAL ROI
    # =========================================================

    def set_manual_roi(self, roi, frame_shape):

        self.detector.set_manual_roi(
            roi,
            frame_shape
        )

    # =========================================================
    # RESET
    # =========================================================

    def reset(self):

        self.detector.clear()

        self.last_result = None
