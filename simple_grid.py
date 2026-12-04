"""Stand-in occupancy grid, used only when the Assignment 2 code is not found.

It provides just what this project uses: cell values stored as log-odds in a
flat array (row-major, row 0 at the south edge), the clamp and threshold
values, and conversions between points and cells. It has no ray casting and
no mapper, so campus_grid.py skips its mapping demo when this is in use.
"""

import math

import numpy as np


class Point:
    """A position in meters."""

    def __init__(self, x=0.0, y=0.0):
        self.x = float(x)
        self.y = float(y)

    def __add__(self, other):
        if isinstance(other, Point):
            return Point(self.x + other.x, self.y + other.y)
        return Point(self.x + other, self.y + other)

    def __sub__(self, other):
        if isinstance(other, Point):
            return Point(self.x - other.x, self.y - other.y)
        return Point(self.x - other, self.y - other)

    def __eq__(self, other):
        return isinstance(other, Point) and self.x == other.x and self.y == other.y

    def __repr__(self):
        return f'Point({self.x}, {self.y})'


class Cell:
    """A grid cell: row (from the south edge) and column (from the west edge)."""

    def __init__(self, row=0, col=0):
        self.row = int(row)
        self.col = int(col)

    def __eq__(self, other):
        return isinstance(other, Cell) and self.row == other.row and self.col == other.col

    def __repr__(self):
        return f'Cell({self.row}, {self.col})'


def logodds(p):
    return math.log(p / (1.0 - p))


class SimpleGrid:
    """Occupancy grid of width x height cells of size res meters.

    Clamp and threshold values are given as probabilities and stored as
    log-odds, like the cell values in data.
    """

    def __init__(self, res, W, H, min_clamp, max_clamp, free_thres=0.13, occ_thres=0.7):
        self.resolution = res
        self.width = int(W)
        self.height = int(H)
        self.N = self.width * self.height
        self.min_clamp = logodds(min_clamp)
        self.max_clamp = logodds(max_clamp)
        self.free_thres = logodds(free_thres)
        self.occ_thres = logodds(occ_thres)
        self.data = np.zeros(self.N)

    def point_to_cell(self, point):
        return Cell(math.floor(point.y / self.resolution),
                    math.floor(point.x / self.resolution))

    def cell_to_point_row_col(self, row, col):
        return Point(col * self.resolution, row * self.resolution)

    def inQ(self, cell):
        return 0 <= cell.row < self.height and 0 <= cell.col < self.width

    def get_cell(self, cell):
        return self.data[cell.row * self.width + cell.col]

    def freeQ(self, cell):
        return bool(self.get_cell(cell) < self.free_thres)

    def occupiedQ(self, cell):
        return bool(self.get_cell(cell) > self.occ_thres)
