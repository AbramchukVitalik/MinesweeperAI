# src/mouse_controller/mouse_controller.py

import time

import pyautogui


# ============================================================
# CONFIGURATION
# ============================================================

CLICK_DELAY = 0.15

MOVE_DURATION = 0.05

# Emergency stop if mouse reaches screen corner
pyautogui.FAILSAFE = True

pyautogui.PAUSE = 0.02


# ============================================================
# MOUSE CONTROLLER
# ============================================================

class MouseController:

    def __init__(
        self,
        click_delay=CLICK_DELAY,
        move_duration=MOVE_DURATION
    ):

        self.click_delay = click_delay
        self.move_duration = move_duration

        self.clicks = 0

    # --------------------------------------------------------
    # SCREEN POSITION
    # --------------------------------------------------------

    def get_cell_center(self, cell):

        x = int(cell["x"])
        y = int(cell["y"])

        w = int(cell["w"])
        h = int(cell["h"])

        if w <= 0 or h <= 0:

            raise ValueError(
                "Invalid cell dimensions."
            )

        center_x = x + w // 2
        center_y = y + h // 2

        return center_x, center_y

    # --------------------------------------------------------
    # MOVE
    # --------------------------------------------------------

    def move_to(self, x, y):

        pyautogui.moveTo(
            x,
            y,
            duration=self.move_duration
        )

    # --------------------------------------------------------
    # LEFT CLICK
    # --------------------------------------------------------

    def left_click(self, x, y):

        self.move_to(x, y)

        time.sleep(self.click_delay)

        pyautogui.click(
            x=x,
            y=y,
            button="left"
        )

        self.clicks += 1

    # --------------------------------------------------------
    # RIGHT CLICK
    # --------------------------------------------------------

    def right_click(self, x, y):

        self.move_to(x, y)

        time.sleep(self.click_delay)

        pyautogui.click(
            x=x,
            y=y,
            button="right"
        )

        self.clicks += 1

    # --------------------------------------------------------
    # CLICK CELL
    # --------------------------------------------------------

    def click_cell(
        self,
        cell,
        button="left"
    ):

        x, y = self.get_cell_center(cell)

        print(
            f"[MOUSE] "
            f"X={x}, Y={y}, "
            f"button={button}"
        )

        if button == "left":

            self.left_click(x, y)

        elif button == "right":

            self.right_click(x, y)

        else:

            raise ValueError(
                f"Unsupported mouse button: {button}"
            )

    # --------------------------------------------------------
    # CLICK BY ROW AND COLUMN
    # --------------------------------------------------------

    def click_grid_cell(
        self,
        extracted,
        row,
        col,
        cols=9,
        button="left"
    ):

        index = row * cols + col

        if index < 0 or index >= len(extracted):

            raise IndexError(
                f"Invalid cell index: {index}"
            )

        cell = extracted[index]

        self.click_cell(
            cell,
            button=button
        )

    # --------------------------------------------------------
    # CLICK SAFE CELLS
    # --------------------------------------------------------

    def click_safe_cells(
        self,
        extracted,
        safe_cells,
        cols=9,
        delay_between=0.3
    ):

        safe_cells = sorted(
            safe_cells
        )

        if not safe_cells:

            print(
                "[MOUSE] No safe cells to click."
            )

            return 0

        clicked = 0

        for row, col in safe_cells:

            index = row * cols + col

            if index < 0 or index >= len(extracted):

                print(
                    f"[MOUSE] Invalid cell: "
                    f"({row}, {col})"
                )

                continue

            cell = extracted[index]

            self.click_cell(
                cell,
                button="left"
            )

            clicked += 1

            time.sleep(delay_between)

        print(
            f"[MOUSE] Clicked {clicked} cells."
        )

        return clicked

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    def print_statistics(self):

        print("\nMOUSE STATISTICS")

        print(
            f"Total clicks: {self.clicks}"
        )
        