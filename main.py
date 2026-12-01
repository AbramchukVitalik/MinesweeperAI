
import sys
import time
import random
import traceback

import pyautogui

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer, Qt

from src.board_detection.board_detection_window import BoardDetectionWindow
from src.solver.solve_and_click import SolveAndClick


# ============================================================
# CONFIGURATION
# ============================================================

AUTO_SOLVE_INTERVAL = 1000
POST_BATCH_DELAY = 1200

ACTION_DELAY = 0.08                # seconds between clicks
PENDING_TIMEOUT = 8.0              # recognition timeout
BATCH_TIMEOUT = 30.0               # maximum batch duration
RECOVERY_COOLDOWN = 2.0             # recovery cooldown
CONTRADICTION_LIMIT = 5              # repeated contradictions

CLOSED_LABELS = {
    "closed",
    "unknown",
    "?",
}

FLAG_LABELS = {
    "flag",
    "f",
}


# ============================================================
# MINESWEEPER AI WINDOW
# ============================================================

class MinesweeperAIWindow(BoardDetectionWindow):

    def __init__(self):

        super().__init__()

        self.solve_and_click = SolveAndClick()

        self.auto_solve_enabled = False

        # {(row, col): "flag" or "open"}
        self.pending_actions = {}

        # {(row, col): timestamp}
        self.pending_action_times = {}

        # Cells with uncertain action outcomes
        self.blocked_cells = set()

        # Queue: (row, col, action)
        self.action_queue = []

        self.batch_running = False
        self.batch_started_at = 0.0

        self.last_progress_time = time.monotonic()
        self.last_cycle_time = 0.0
        self.last_recovery_time = 0.0

        self.consecutive_contradictions = 0

        # ----------------------------------------------------
        # ACTION TIMER
        # ----------------------------------------------------

        self.action_timer = QTimer(self)

        self.action_timer.setSingleShot(True)

        self.action_timer.timeout.connect(
            self.execute_next_action
        )

        # ----------------------------------------------------
        # AI TIMER
        # ----------------------------------------------------

        self.ai_timer = QTimer(self)

        self.ai_timer.timeout.connect(
            self.auto_solve_cycle
        )

        self.ai_timer.start(
            AUTO_SOLVE_INTERVAL
        )

        self.statusBar().showMessage(
            "R: выделение | C: сброс | G: клетки | A: AI"
        )

        print("=" * 60)
        print("MINESWEEPER AI WITH WATCHDOG")
        print("=" * 60)
        print("R - Select board")
        print("C - Clear board")
        print("G - Cell viewer")
        print("A - Toggle automatic solving")
        print("ESC - Cancel selection")
        print("=" * 60)

    # ========================================================
    # RESET AI STATE
    # ========================================================

    def reset_ai_state(self, clear_blocked=True):

        self.action_timer.stop()

        self.action_queue.clear()

        self.pending_actions.clear()
        self.pending_action_times.clear()

        self.batch_running = False
        self.batch_started_at = 0.0

        self.last_progress_time = time.monotonic()

        self.consecutive_contradictions = 0

        if clear_blocked:

            self.blocked_cells.clear()

    # ========================================================
    # TOGGLE AI
    # ========================================================

    def toggle_ai(self):

        self.auto_solve_enabled = (
            not self.auto_solve_enabled
        )

        if self.auto_solve_enabled:

            self.reset_ai_state()

            print("\n[AI] ENABLED")

            self.statusBar().showMessage(
                "AI ВКЛЮЧЕН"
            )

        else:

            print("\n[AI] DISABLED")

            self.reset_ai_state()

            self.statusBar().showMessage(
                "AI ВЫКЛЮЧЕН"
            )

    # ========================================================
    # CELL COORDINATES
    # ========================================================

    def get_cell_map(self, extracted):

        monitor_info = self.capture.get_monitor_info()

        offset_x = monitor_info["left"]
        offset_y = monitor_info["top"]

        cell_map = {}

        for cell in extracted:

            row = cell["row"]
            col = cell["col"]

            screen_cell = cell.copy()

            screen_cell["x"] += offset_x
            screen_cell["y"] += offset_y

            cell_map[(row, col)] = screen_cell

        return cell_map

    # ========================================================
    # UPDATE PENDING ACTIONS
    # ========================================================

    def update_pending_actions(self, matrix):

        resolved = []

        for (row, col), action in list(
            self.pending_actions.items()
        ):

            if (
                row >= len(matrix)
                or col >= len(matrix[row])
            ):
                continue

            label = str(
                matrix[row][col]
            ).lower().strip()

            # ------------------------------------------------
            # FLAG CONFIRMATION
            # ------------------------------------------------

            if action == "flag":

                if label in FLAG_LABELS:

                    resolved.append(
                        (row, col)
                    )

            # ------------------------------------------------
            # OPEN CONFIRMATION
            # ------------------------------------------------

            elif action == "open":

                if label not in CLOSED_LABELS:

                    resolved.append(
                        (row, col)
                    )

        # ----------------------------------------------------
        # REMOVE CONFIRMED ACTIONS
        # ----------------------------------------------------

        for cell in resolved:

            self.pending_actions.pop(
                cell,
                None
            )

            self.pending_action_times.pop(
                cell,
                None
            )

            self.blocked_cells.discard(
                cell
            )

            self.last_progress_time = time.monotonic()

            print(
                f"[AI] CONFIRMED: "
                f"Row={cell[0] + 1}, "
                f"Col={cell[1] + 1}"
            )

        return resolved

    # ========================================================
    # WATCHDOG: PENDING ACTIONS
    # ========================================================

    def check_pending_watchdog(self, matrix):

        now = time.monotonic()

        expired = []

        for cell, action in list(
            self.pending_actions.items()
        ):

            start_time = self.pending_action_times.get(
                cell,
                now
            )

            if (
                now - start_time
                < PENDING_TIMEOUT
            ):
                continue

            row, col = cell

            label = "unknown"

            if (
                row < len(matrix)
                and col < len(matrix[row])
            ):

                label = str(
                    matrix[row][col]
                ).lower().strip()

            print(
                f"[WATCHDOG] TIMEOUT: "
                f"{action} at "
                f"Row={row + 1}, Col={col + 1}, "
                f"recognized={label}"
            )

            expired.append(
                cell
            )

        # ----------------------------------------------------
        # BLOCK UNCERTAIN CELLS
        # ----------------------------------------------------

        for cell in expired:

            self.pending_actions.pop(
                cell,
                None
            )

            self.pending_action_times.pop(
                cell,
                None
            )

            self.blocked_cells.add(
                cell
            )

        if expired:

            print(
                f"[WATCHDOG] Blocked "
                f"{len(expired)} uncertain cells."
            )

            self.last_progress_time = now

            self.last_recovery_time = now

    # ========================================================
    # WATCHDOG: BATCH
    # ========================================================

    def check_batch_watchdog(self):

        if not self.batch_running:
            return

        now = time.monotonic()

        elapsed = (
            now - self.batch_started_at
        )

        if elapsed > BATCH_TIMEOUT:

            print(
                "[WATCHDOG] BATCH TIMEOUT!"
            )

            self.recover(
                "Batch timeout"
            )

    # ========================================================
    # WATCHDOG: RECOVERY
    # ========================================================

    def recover(self, reason):

        now = time.monotonic()

        if (
            now - self.last_recovery_time
            < RECOVERY_COOLDOWN
        ):
            return

        self.last_recovery_time = now

        print("=" * 60)
        print(
            f"[WATCHDOG] RECOVERY: {reason}"
        )
        print("=" * 60)

        self.action_timer.stop()

        self.action_queue.clear()

        # Preserve uncertain cells
        for cell in list(
            self.pending_actions
        ):

            self.blocked_cells.add(
                cell
            )

        self.pending_actions.clear()
        self.pending_action_times.clear()

        self.batch_running = False
        self.batch_started_at = 0.0

        self.last_progress_time = now

        if self.auto_solve_enabled:

            self.ai_timer.stop()

            self.ai_timer.start(
                int(RECOVERY_COOLDOWN * 1000)
            )

    # ========================================================
    # FILTER MOVES
    # ========================================================

    def filter_moves(
        self,
        matrix,
        result,
        cell_map
    ):

        safe_cells = set()
        mine_cells = set()

        # ----------------------------------------------------
        # SAFE
        # ----------------------------------------------------

        for row, col in result["safe"]:

            if not (
                0 <= row < self.board_rows
                and 0 <= col < self.board_cols
            ):
                continue

            label = str(
                matrix[row][col]
            ).lower().strip()

            if label not in CLOSED_LABELS:
                continue

            if (row, col) in self.pending_actions:
                continue

            if (row, col) in self.blocked_cells:
                continue

            if (row, col) not in cell_map:
                continue

            safe_cells.add(
                (row, col)
            )

        # ----------------------------------------------------
        # MINES
        # ----------------------------------------------------

        for row, col in result["mines"]:

            if not (
                0 <= row < self.board_rows
                and 0 <= col < self.board_cols
            ):
                continue

            label = str(
                matrix[row][col]
            ).lower().strip()

            if label not in CLOSED_LABELS:
                continue

            if (row, col) in self.pending_actions:
                continue

            if (row, col) in self.blocked_cells:
                continue

            if (row, col) not in cell_map:
                continue

            mine_cells.add(
                (row, col)
            )

        # Avoid overlapping moves
        safe_cells -= mine_cells

        return safe_cells, mine_cells

    # ========================================================
    # BUILD ACTION QUEUE
    # ========================================================

    def build_action_queue(
        self,
        safe_cells,
        mine_cells
    ):

        queue = []

        # Flags first
        for row, col in sorted(
            mine_cells
        ):

            queue.append(
                (row, col, "flag")
            )

        # Safe cells
        for row, col in sorted(
            safe_cells
        ):

            queue.append(
                (row, col, "open")
            )

        return queue

    # ========================================================
    # START BATCH
    # ========================================================

    def start_batch(self, queue):

        if not queue:
            return

        if self.batch_running:

            print(
                "[AI] Batch already running."
            )

            return

        self.action_timer.stop()

        self.action_queue = list(queue)

        self.batch_running = True

        self.batch_started_at = time.monotonic()

        self.last_progress_time = (
            self.batch_started_at
        )

        print("\n" + "=" * 60)

        print(
            f"[AI] BATCH STARTED: "
            f"{len(self.action_queue)} actions"
        )

        print("=" * 60)

        self.execute_next_action()

    # ========================================================
    # EXECUTE NEXT ACTION
    # ========================================================

    def execute_next_action(self):

        if not self.auto_solve_enabled:

            self.action_queue.clear()

            self.batch_running = False

            return

        # ----------------------------------------------------
        # BATCH FINISHED
        # ----------------------------------------------------

        if not self.action_queue:

            self.batch_running = False

            self.batch_started_at = 0.0

            print(
                "[AI] BATCH FINISHED."
            )

            print(
                "[AI] Waiting for recognition."
            )

            self.ai_timer.stop()

            self.ai_timer.start(
                POST_BATCH_DELAY
            )

            return

        # ----------------------------------------------------
        # EXECUTION
        # ----------------------------------------------------

        try:

            monitor_info = (
                self.capture.get_monitor_info()
            )

            offset_x = monitor_info["left"]
            offset_y = monitor_info["top"]

            while self.action_queue:

                if not self.auto_solve_enabled:
                    break

                row, col, action = (
                    self.action_queue.pop(0)
                )

                # Find cell
                cell = next(
                    (
                        item
                        for item in self.last_extracted
                        if item["row"] == row
                        and item["col"] == col
                    ),
                    None
                )

                if cell is None:

                    print(
                        f"[AI ERROR] Missing cell: "
                        f"{row + 1}, {col + 1}"
                    )

                    self.blocked_cells.add(
                        (row, col)
                    )

                    continue

                x = (
                    cell["x"]
                    + offset_x
                    + cell["w"] // 2
                )

                y = (
                    cell["y"]
                    + offset_y
                    + cell["h"] // 2
                )

                # ------------------------------------------------
                # CLICK
                # ------------------------------------------------

                if action == "flag":

                    pyautogui.click(
                        x,
                        y,
                        button="right"
                    )

                elif action == "open":

                    pyautogui.click(
                        x,
                        y,
                        button="left"
                    )

                else:

                    print(
                        f"[AI ERROR] Unknown action: {action}"
                    )

                    continue

                # ------------------------------------------------
                # REGISTER PENDING
                # ------------------------------------------------

                cell_key = (
                    row,
                    col
                )

                self.pending_actions[
                    cell_key
                ] = action

                self.pending_action_times[
                    cell_key
                ] = time.monotonic()

                print(
                    f"[AI] {action.upper()} "
                    f"Row={row + 1}, Col={col + 1}"
                )

                self.last_progress_time = (
                    time.monotonic()
                )

                time.sleep(
                    ACTION_DELAY
                )

            # ----------------------------------------------------
            # BATCH FINISHED
            # ----------------------------------------------------

            self.action_queue.clear()

            self.batch_running = False

            self.batch_started_at = 0.0

            print(
                "[AI] BATCH FINISHED."
            )

            print(
                "[AI] Waiting for recognition."
            )

            self.ai_timer.stop()

            self.ai_timer.start(
                POST_BATCH_DELAY
            )

        except Exception as error:

            print(
                f"[AI ERROR] Click execution failed: "
                f"{error}"
            )

            traceback.print_exc()

            self.recover(
                "Click execution exception"
            )

    # ========================================================
    # AUTOMATIC SOLVING
    # ========================================================

    def auto_solve_cycle(self):

        if not self.auto_solve_enabled:
            return

        # ----------------------------------------------------
        # WATCHDOG
        # ----------------------------------------------------

        self.check_batch_watchdog()

        if self.batch_running:
            return

        if self.last_detection is None:
            return

        if (
            self.last_matrix is None
            or not self.last_extracted
            or not self.last_predictions
        ):
            return

        try:

            now = time.monotonic()

            self.last_cycle_time = now

            matrix = self.last_matrix

            extracted = self.last_extracted

            # ------------------------------------------------
            # CONFIRM ACTIONS
            # ------------------------------------------------

            self.update_pending_actions(
                matrix
            )

            # ------------------------------------------------
            # PENDING WATCHDOG
            # ------------------------------------------------

            self.check_pending_watchdog(
                matrix
            )

            if self.pending_actions:

                return

            # ------------------------------------------------
            # SOLVER
            # ------------------------------------------------

            result = (
                self.solve_and_click.analyze(
                    matrix
                )
            )

            # ------------------------------------------------
            # CONTRADICTIONS
            # ------------------------------------------------

            if result["contradictions"]:

                self.consecutive_contradictions += 1

                print(
                    f"[AI] Contradictions: "
                    f"{self.consecutive_contradictions}/"
                    f"{CONTRADICTION_LIMIT}"
                )

                if (
                    self.consecutive_contradictions
                    >= CONTRADICTION_LIMIT
                ):

                    self.recover(
                        "Repeated solver contradictions"
                    )

                    self.consecutive_contradictions = 0

                return

            self.consecutive_contradictions = 0

            # ------------------------------------------------
            # CELL MAP
            # ------------------------------------------------

            cell_map = self.get_cell_map(
                extracted
            )

            # ------------------------------------------------
            # FILTER
            # ------------------------------------------------

            safe_cells, mine_cells = (
                self.filter_moves(
                    matrix,
                    result,
                    cell_map
                )
            )

            # ------------------------------------------------
            # RANDOM MOVE
            # ------------------------------------------------

            if (
                not safe_cells
                and not mine_cells
            ):

                closed_cells = []

                for (row, col) in cell_map:

                    if not (
                        0 <= row < self.board_rows
                        and 0 <= col < self.board_cols
                    ):
                        continue

                    label = str(
                        matrix[row][col]
                    ).lower().strip()

                    if label not in CLOSED_LABELS:
                        continue

                    if (
                        row,
                        col
                    ) in self.pending_actions:
                        continue

                    if (
                        row,
                        col
                    ) in self.blocked_cells:
                        continue

                    closed_cells.append(
                        (row, col)
                    )

                if closed_cells:

                    random_cell = random.choice(
                        closed_cells
                    )

                    safe_cells.add(
                        random_cell
                    )

                    print(
                        f"[AI] No logical moves. "
                        f"Random opening: "
                        f"Row={random_cell[0] + 1}, "
                        f"Col={random_cell[1] + 1}"
                    )

                else:

                    print(
                        "[AI] No available cells."
                    )

                    return

            # ------------------------------------------------
            # BUILD QUEUE
            # ------------------------------------------------

            queue = self.build_action_queue(
                safe_cells,
                mine_cells
            )

            if not queue:

                print(
                    "[AI] No new moves."
                )

                return

            # ------------------------------------------------
            # STATISTICS
            # ------------------------------------------------

            print(
                f"\n[AI] Safe cells: "
                f"{len(safe_cells)}"
            )

            print(
                f"[AI] Mines: "
                f"{len(mine_cells)}"
            )

            # ------------------------------------------------
            # EXECUTION
            # ------------------------------------------------

            self.start_batch(
                queue
            )

        except Exception as error:

            print(
                f"[AI ERROR] Analysis cycle failed: "
                f"{error}"
            )

            traceback.print_exc()

            self.recover(
                "Analysis cycle exception"
            )

    # ========================================================
    # BOARD RESET
    # ========================================================

    def set_detection(self, detection):

        self.reset_ai_state(
            clear_blocked=True
        )

        super().set_detection(
            detection
        )

    def clear_detection(self):

        self.reset_ai_state(
            clear_blocked=True
        )

        super().clear_detection()

    # ========================================================
    # KEYBOARD
    # ========================================================

    def keyPressEvent(self, event):

        key = event.key()

        if key == Qt.Key.Key_A:

            self.toggle_ai()

            return

        super().keyPressEvent(
            event
        )

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(self, event):

        self.ai_timer.stop()

        self.action_timer.stop()

        self.action_queue.clear()

        self.pending_actions.clear()

        self.pending_action_times.clear()

        print(
            "\n[AI] FINAL STATISTICS"
        )

        self.solve_and_click.print_statistics()

        super().closeEvent(
            event
        )


# ============================================================
# MAIN
# ============================================================

def main():

    app = QApplication(
        sys.argv
    )

    window = MinesweeperAIWindow()

    window.show()

    sys.exit(
        app.exec()
    )


if __name__ == "__main__":

    main()
