import sys
from PyQt6.QtWidgets import QApplication
from src.board_detection.board_detection_window import BoardDetectionWindow

def main():
    app = QApplication(sys.argv)
    window = BoardDetectionWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()