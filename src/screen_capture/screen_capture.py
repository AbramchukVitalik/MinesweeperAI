# src/screen_capture.py

import mss
import cv2
import numpy as np


class ScreenCapture:
    def __init__(self, monitor_index=1, region=None):
        self.sct = mss.mss()

        self.monitor_index = monitor_index
        self.region = region

        self.monitor = self._get_monitor()

    def _get_monitor(self):
        monitors = self.sct.monitors

        if self.monitor_index < 0 or self.monitor_index >= len(monitors):
            raise ValueError(
                f"Invalid monitor index: {self.monitor_index}. "
                f"Available monitors: {len(monitors) - 1}"
            )

        monitor = monitors[self.monitor_index]

        if self.region is not None:
            monitor = {
                "left": monitor["left"] + self.region["left"],
                "top": monitor["top"] + self.region["top"],
                "width": self.region["width"],
                "height": self.region["height"],
            }

        return monitor

    def capture(self):
        screenshot = self.sct.grab(self.monitor)

        frame = np.array(screenshot)

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGRA2BGR
        )

        return frame

    def get_monitor_info(self):
        return self.monitor.copy()

    def get_all_monitors(self):
        return [
            monitor.copy()
            for monitor in self.sct.monitors
        ]

    def close(self):
        self.sct.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        