# src/solver/solver.py

from collections import deque


# ============================================================
# CONFIGURATION
# ============================================================

BOARD_ROWS = 9
BOARD_COLS = 9

UNKNOWN_LABELS = {
    "closed",
    "unknown",
    "?",
}

FLAG_LABELS = {
    "flag",
    "F",
}

ZERO_LABELS = {
    "empty",
    "0",
}


# ============================================================
# UTILITIES
# ============================================================

def normalize_label(label):

    if label is None:
        return "unknown"

    return str(label).strip().lower()


def get_neighbors(row, col, rows, cols):

    neighbors = []

    for dr in (-1, 0, 1):

        for dc in (-1, 0, 1):

            if dr == 0 and dc == 0:
                continue

            nr = row + dr
            nc = col + dc

            if (
                0 <= nr < rows
                and 0 <= nc < cols
            ):
                neighbors.append((nr, nc))

    return neighbors


def is_unknown(label):

    return normalize_label(label) in UNKNOWN_LABELS


def is_flag(label):

    return normalize_label(label) in FLAG_LABELS


def is_number(label):

    label = normalize_label(label)

    return label in {
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
    }


def get_number(label):

    label = normalize_label(label)

    if label in ZERO_LABELS:
        return 0

    if label.isdigit():
        return int(label)

    return None


# ============================================================
# SOLVER
# ============================================================

class MinesweeperSolver:

    def __init__(self):

        self.rows = 0
        self.cols = 0

        self.board = []

        self.safe_cells = set()
        self.mine_cells = set()

        self.constraints = []

        self.contradictions = []

    # --------------------------------------------------------
    # LOAD BOARD
    # --------------------------------------------------------

    def load_board(self, matrix):

        if not matrix:
            raise ValueError("Matrix is empty.")

        rows = len(matrix)
        cols = len(matrix[0])

        if any(len(row) != cols for row in matrix):
            raise ValueError("Matrix has inconsistent row lengths.")

        self.rows = rows
        self.cols = cols

        self.board = [
            [
                normalize_label(cell)
                for cell in row
            ]
            for row in matrix
        ]

        self.safe_cells = set()
        self.mine_cells = set()
        self.constraints = []
        self.contradictions = []

    # --------------------------------------------------------
    # BOARD ACCESS
    # --------------------------------------------------------

    def neighbors(self, row, col):

        return get_neighbors(
            row,
            col,
            self.rows,
            self.cols
        )

    # --------------------------------------------------------
    # CONSTRAINT GENERATION
    # --------------------------------------------------------

    def build_constraints(self):

        constraints = []
        self.contradictions = []

        for row in range(self.rows):

            for col in range(self.cols):

                number = get_number(
                    self.board[row][col]
                )

                if number is None:
                    continue

                neighbors = self.neighbors(row, col)

                flags = {
                    (r, c)
                    for r, c in neighbors
                    if is_flag(self.board[r][c])
                }

                # Previously confirmed mines
                flags.update(
                    cell
                    for cell in self.mine_cells
                    if cell in neighbors
                )

                unknown = {
                    (r, c)
                    for r, c in neighbors
                    if is_unknown(self.board[r][c])
                    and (r, c) not in self.safe_cells
                    and (r, c) not in self.mine_cells
                }

                remaining_mines = number - len(flags)

                if remaining_mines < 0:

                    self.contradictions.append(
                        f"Too many flags near ({row + 1}, {col + 1})"
                    )

                    continue

                if remaining_mines > len(unknown):

                    self.contradictions.append(
                        f"Impossible clue at ({row + 1}, {col + 1})"
                    )

                    continue

                if not unknown:
                    continue

                constraints.append({
                    "cells": unknown,
                    "mines": remaining_mines,
                    "source": (row, col),
                })

        self.constraints = constraints

        return constraints

    # --------------------------------------------------------
    # DETERMINISTIC RULES
    # --------------------------------------------------------

    def apply_rules(self):

        changed = True

        while changed:

            changed = False

            self.build_constraints()

            for constraint in self.constraints:

                cells = constraint["cells"]
                mines = constraint["mines"]

                # RULE 1:
                # Zero remaining mines means safe cells

                if mines == 0:

                    for cell in cells:

                        if cell not in self.safe_cells:

                            self.safe_cells.add(cell)
                            changed = True

                # RULE 2:
                # All remaining cells are mines

                elif mines == len(cells):

                    for cell in cells:

                        if cell not in self.mine_cells:

                            self.mine_cells.add(cell)
                            changed = True

        self.build_constraints()

        return {
            "safe": set(self.safe_cells),
            "mines": set(self.mine_cells),
            "contradictions": list(self.contradictions),
        }

    # --------------------------------------------------------
    # SOLVE
    # --------------------------------------------------------

    def solve(self, matrix):

        self.load_board(matrix)

        result = self.apply_rules()

        return result

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    def print_results(self):

        print("\n" + "=" * 50)
        print("MINESWEEPER SOLVER")
        print("=" * 50)

        print("\nSAFE CELLS:")

        for row, col in sorted(self.safe_cells):

            print(
                f"Row {row + 1}, "
                f"Col {col + 1}"
            )

        print("\nCONFIRMED MINES:")

        for row, col in sorted(self.mine_cells):

            print(
                f"Row {row + 1}, "
                f"Col {col + 1}"
            )

        print("\nCONTRADICTIONS:")

        if not self.contradictions:

            print("None")

        else:

            for contradiction in self.contradictions:

                print(contradiction)

        print("=" * 50)
