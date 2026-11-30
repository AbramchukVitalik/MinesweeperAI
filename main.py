import sys

from PyQt6.QtWidgets import QApplication
from src.main_window import MinesweeperWindow


def main():
    app = QApplication(sys.argv)
    
    window = MinesweeperWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
