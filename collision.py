import numpy as np
import campus_grid as cg

from robot_model import ROBOT_RADIUS
from pedestrians import PED_RADIUS

class CollisionChecker:

    def __init__(self, grid):
        self.free = cg.free_mask(grid)
        self.resolution = grid.resolution
        self.height, self.width = self.free.shape

    #check if robot collision with blocked cells
    def is_collision(self, x, y, radius=ROBOT_RADIUS):
        return self.overlap(x, y, radius) > 0

    #Count blocked grid cells in the box containing robot
    def overlap(self, x, y, radius=ROBOT_RADIUS):
        res = self.resolution
        col_min = int(np.floor((x - radius) / res))
        col_max = int(np.floor((x + radius) / res))
        row_min = int(np.floor((y - radius) / res))
        row_max = int(np.floor((y + radius) / res))
        if (col_min < 0 or row_min < 0 or col_max >= self.width or row_max >= self.height):
            return 10 ** 6
        region = self.free[row_min:row_max + 1, col_min:col_max + 1]
        cols = np.arange(col_min, col_max + 1)
        rows = np.arange(row_min, row_max + 1)
        dx = np.maximum(np.abs((cols + 0.5) * res - x) - res / 2, 0)
        dy = np.maximum(np.abs((rows + 0.5) * res - y) - res / 2, 0)
        footprint = (dx[None, :] ** 2 + dy[:, None] ** 2) <= radius ** 2
        return int(np.count_nonzero(footprint & ~region))

    # Calculate distances to pedestrians and check if circular radius overlap
    def is_pedestrian_collision(self, x, y, pedestrians):
        if len(pedestrians) == 0:
            return False
        robot_pos = np.array([x, y])
        distances = np.linalg.norm(pedestrians - robot_pos, axis=1)
        return bool(np.any(distances <= ROBOT_RADIUS + PED_RADIUS))