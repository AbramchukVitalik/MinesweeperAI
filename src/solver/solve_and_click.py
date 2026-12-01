# src/solver/solve_and_click.py

import time

from src.solver.solver import MinesweeperSolver
from src.mouse_controller.mouse_controller import MouseController


# ============================================================
# CONFIGURATION
# ============================================================

BOARD_COLS = 9

CLICK_DELAY_BETWEEN_CELLS = 0.3


# ============================================================
# SOLVE AND CLICK
# ============================================================

class SolveAndClick:

    def __init__(self):

        self.solver = MinesweeperSolver()

        self.mouse = MouseController()

        self.moves = 0

    # --------------------------------------------------------
    # ANALYZE
    # --------------------------------------------------------

    def analyze(self, matrix):

        result = self.solver.solve(
            matrix
        )

        return result

    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    def print_result(self, result):

        print("\n")
        print("=" * 50)
        print("SOLVER RESULT")
        print("=" * 50)

        print("\nSAFE CELLS:")

        for row, col in sorted(result["safe"]):

            print(
                f"Row={row + 1}, "
                f"Col={col + 1}"
            )

        print("\nCONFIRMED MINES:")

        for row, col in sorted(result["mines"]):

            print(
                f"Row={row + 1}, "
                f"Col={col + 1}"
            )

        print("\nCONTRADICTIONS:")

        for item in result["contradictions"]:

            print(item)

        if not result["contradictions"]:

            print("None")

        print("=" * 50)

    # --------------------------------------------------------
    # EXECUTE SAFE MOVES
    # --------------------------------------------------------

    def execute_safe_moves(
        self,
        extracted,
        safe_cells,
        delay=CLICK_DELAY_BETWEEN_CELLS
    ):

        if not safe_cells:

            print(
                "[AI] No guaranteed safe moves."
            )

            return 0

        print(
            f"\n[AI] Safe moves found: "
            f"{len(safe_cells)}"
        )

        print(
            "[AI] Waiting 3 seconds before clicking."
        )

        time.sleep(3)

        clicked = self.mouse.click_safe_cells(
            extracted,
            safe_cells,
            cols=BOARD_COLS,
            delay_between=delay
        )

        self.moves += clicked

        return clicked

    # --------------------------------------------------------
    # SINGLE CYCLE
    # --------------------------------------------------------

    def run_once(
        self,
        matrix,
        extracted,
        auto_click=False
    ):

        result = self.analyze(
            matrix
        )

        self.print_result(
            result
        )

        if not auto_click:

            print(
                "\n[AI] Auto-click is disabled."
            )

            return result

        if result["contradictions"]:

            print(
                "\n[AI] Contradictions detected. "
                "Clicks cancelled."
            )

            return result

        if not result["safe"]:

            print(
                "\n[AI] No safe cells found. "
                "Clicks cancelled."
            )

            return result

        self.execute_safe_moves(
            extracted,
            result["safe"]
        )

        return result

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    def print_statistics(self):

        print("\n")
        print("=" * 50)
        print("AI STATISTICS")
        print("=" * 50)

        print(
            f"Executed moves: {self.moves}"
        )

        self.mouse.print_statistics()

        print("=" * 50)