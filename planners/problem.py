# Define the route planning problem, movement constraints, and path costs

import numpy as np
import campus_grid as cg

PEOPLE_COST = 6.0
PEOPLE_COST_SCALE = 0.7
PEOPLE_COST_RANGE = 3.0


class PlanningProblem:

    def __init__(self, grid, start_xy, goal_xy, elevation=None, elev_res=1.0,
                 obstacles=None, obstacle_radius=0.8, step_m=0.5,
                 climb_weight=cg.CLIMB_WEIGHT, descent_weight=cg.DESCENT_WEIGHT,
                 max_grade=cg.MAX_GRADE, smooth_m=cg.SMOOTH_M, agent_radius=cg.ROBOT_RADIUS,
                 people=None, people_contact=0.75):
        
        # Prepare the planning grid and elevation data
        prep = cg._prepare(grid, step_m, elevation, elev_res, smooth_m, max_grade, agent_radius=agent_radius)
        self.grid = grid
        self.res = prep['res_c']
        self.drivable = prep['main']
        self.z = prep['z']
        self.edge = prep['edge']
        self.people = np.empty((0, 2)) if people is None else np.atleast_2d(people)
        if len(self.people):
            self.edge = self.edge + self._people_cost(self.people, people_contact)
        self.uses_elevation = elevation is not None
        self.climb_weight = climb_weight if self.uses_elevation else 0.0
        self.descent_weight = descent_weight if self.uses_elevation else 0.0
        self.max_grade = max_grade
        self.obstacles = np.empty((0, 2)) if obstacles is None else np.atleast_2d(obstacles)
        self.obstacle_radius = obstacle_radius
        self.requested_start_xy = np.asarray(start_xy, dtype=float)
        self.requested_goal_xy = np.asarray(goal_xy, dtype=float)

        self.start = self._nearest_drivable(start_xy)
        self.goal = self._nearest_drivable(goal_xy)
        # Block cells that overlap obstacles or pedestrians
        self.blocked = self._block(self.obstacles, obstacle_radius)
        if len(self.people):
            self.blocked |= self._block(self.people, people_contact)
        # Keep the start and goal cells unblocked
        self.blocked[self.start] = self.blocked[self.goal] = False
        self.start_xy = self.xy_of(self.start)
        self.goal_xy = self.xy_of(self.goal)

    # Create a delivery planning problem between two campus buildings
    @classmethod
    def between_buildings(cls, pickup, dropoff, floor=None, from_floor=None,
                          png_path=cg.DEFAULT_MAP, obstacles=None, obstacle_radius=0.8):
        grid, _ = cg.load_campus_grid(png_path)
        entrances = cg.load_entrances(png_path)
        elev, elev_res = cg.load_elevation(png_path)
        chosen = cg.plan_delivery(grid, entrances, elev, elev_res, pickup, dropoff,
                                  floor=floor, from_floor=from_floor, verbose=False)
        problem = cls(grid, chosen['start']['delivery_xy'], chosen['goal']['delivery_xy'],
                      elevation=elev, elev_res=elev_res, obstacles=obstacles,
                      obstacle_radius=obstacle_radius)
        problem.pickup, problem.dropoff = chosen['start'], chosen['goal']
        problem.elevation, problem.elev_res = elev, elev_res
        return problem


    def cell_of(self, xy):
        return int(xy[1] // self.res), int(xy[0] // self.res)

    def xy_of(self, cell):
        return np.array([(cell[1] + 0.5) * self.res, (cell[0] + 0.5) * self.res])

    def in_bounds(self, cell):
        return 0 <= cell[0] < self.drivable.shape[0] and 0 <= cell[1] < self.drivable.shape[1]

    def is_free(self, cell):
        return self.in_bounds(cell) and self.drivable[cell] and not self.blocked[cell]

    def random_free_xy(self, rng):
        if not hasattr(self, '_free_cells'):
            self._free_cells = np.argwhere(self.drivable & ~self.blocked)
        r, c = self._free_cells[rng.integers(len(self._free_cells))]
        return self.xy_of((r, c)) + rng.uniform(-0.5, 0.5, 2) * self.res

    # Calculate the movement cost between two grid cells
    def move_cost(self, a, b):
        if not (self.is_free(a) and self.is_free(b)):
            return np.inf
        L = np.hypot(a[0] - b[0], a[1] - b[1]) * self.res
        if L == 0:
            return 0.0
        dz = self.z[b] - self.z[a]
        grade = abs(dz) / L
        if grade > self.max_grade:
            return np.inf
        steep = L * cg.STEEP_WEIGHT * max(0.0, grade - cg.RAMP_GRADE) if self.uses_elevation else 0.0
        return (L * (1.0 + self.edge[b]) + steep
                + self.climb_weight * max(dz, 0.0) + self.descent_weight * max(-dz, 0.0))
    
    # Calculate the total movement cost along a straight segment
    def segment_cost(self, a_xy, b_xy):
        a_xy, b_xy = np.asarray(a_xy, float), np.asarray(b_xy, float)
        n = max(2, int(np.ceil(np.linalg.norm(b_xy - a_xy) / (self.res / 4))) + 1)
        cells = []
        for p in np.linspace(a_xy, b_xy, n):
            c = self.cell_of(p)
            if not cells or c != cells[-1]:
                if (len(cells) >= 2 and abs(c[0] - cells[-2][0]) == 1
                        and abs(c[1] - cells[-2][1]) == 1):
                    cells.pop()
                cells.append(c)
        if len(cells) == 1:
            return 0.0 if self.is_free(cells[0]) else np.inf
        total = 0.0
        for c1, c2 in zip(cells[:-1], cells[1:]):
            total += self.move_cost(c1, c2)
            if total == np.inf:
                return np.inf
        return total

    # Estimate the remaining cost using octile distance and uphill elevation change
    def heuristic(self, cell):
        dr, dc = abs(self.goal[0] - cell[0]), abs(self.goal[1] - cell[1])
        octile = (max(dr, dc) + (np.sqrt(2.0) - 1.0) * min(dr, dc)) * self.res
        return octile + self.climb_weight * max(0.0, self.z[self.goal] - self.z[cell])


    def path_cost(self, path):
        path = np.asarray(path, dtype=float)
        return float(sum(self.segment_cost(a, b) for a, b in zip(path[:-1], path[1:])))
    
    # Evaluate route validity and performance metrics
    def evaluate(self, path):
        """Numbers to compare planners: validity, length, cost, climbing, steepest grade."""
        path = np.asarray(path, dtype=float)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cost = self.path_cost(path)
        z = np.array([self.z[self.cell_of(p)] if self.in_bounds(self.cell_of(p)) else np.nan
                      for p in path])
        dz = np.diff(z)
        grades = np.abs(dz) / np.maximum(seg, 1e-9)
        return {
            'valid': bool(np.isfinite(cost)),
            'length_m': float(seg.sum()),
            'cost': cost,
            'climb_m': float(dz[dz > 0].sum()),
            'descent_m': float(-dz[dz < 0].sum()),
            'max_grade': float(grades[seg > 0.2].max()) if (seg > 0.2).any() else 0.0,
            'points': len(path),
            'start_error_m': float(np.linalg.norm(path[0] - self.start_xy)),
            'goal_error_m': float(np.linalg.norm(path[-1] - self.goal_xy)),
        }

    # Find the closest drivable cell to a requested position
    def _nearest_drivable(self, xy):
        rr, cc = np.nonzero(self.drivable)
        d = ((cc + 0.5) * self.res - xy[0]) ** 2 + ((rr + 0.5) * self.res - xy[1]) ** 2
        i = int(np.argmin(d))
        return int(rr[i]), int(cc[i])

    # Calculate additional movement costs near pedestrians
    def _people_cost(self, people, contact):
        cost = np.zeros(self.drivable.shape)
        H, W = cost.shape
        reach = int(np.ceil(PEOPLE_COST_RANGE / self.res))
        offs = np.arange(-reach, reach + 1)
        for ox, oy in people:
            c0, r0 = int(ox / self.res), int(oy / self.res)
            rows = np.clip(r0 + offs, 0, H - 1)
            cols = np.clip(c0 + offs, 0, W - 1)
            d = np.hypot((cols[None, :] + 0.5) * self.res - ox,
                         (rows[:, None] + 0.5) * self.res - oy)
            near = PEOPLE_COST * np.exp(-np.maximum(d - contact, 0.0) / PEOPLE_COST_SCALE)
            near[d > PEOPLE_COST_RANGE] = 0.0
            block = cost[np.ix_(rows, cols)]
            cost[np.ix_(rows, cols)] = np.maximum(block, near)
        return cost
    
    # Mark cells within the obstacle clearance radius as blocked
    def _block(self, obstacles, radius):
        blocked = np.zeros(self.drivable.shape, dtype=bool)
        H, W = blocked.shape
        reach = int(np.ceil(radius / self.res))
        for ox, oy in obstacles:
            c0, r0 = int(ox / self.res), int(oy / self.res)
            for r in range(max(r0 - reach, 0), min(r0 + reach + 1, H)):
                for c in range(max(c0 - reach, 0), min(c0 + reach + 1, W)):
                    if np.hypot((c + 0.5) * self.res - ox, (r + 0.5) * self.res - oy) < radius:
                        blocked[r, c] = True
        return blocked


