# A* global path planning with distance, slope, and elevation costs

import heapq
import numpy as np

# Find the lowest-cost route between the start and goal cells
def astar(problem):
    # Retrieve map information and planning constraints
    start, goal = problem.start, problem.goal
    H, W = problem.drivable.shape
    free = problem.drivable & ~problem.blocked
    z, edge, res = problem.z, problem.edge, problem.res
    climb_w, descent_w, max_grade = problem.climb_weight, problem.descent_weight, problem.max_grade
    from campus_grid import RAMP_GRADE, STEEP_WEIGHT
    steep_w = STEEP_WEIGHT if problem.uses_elevation else 0.0
    sqrt2 = np.sqrt(2.0)
    # Initialize path costs, parent cells, and priority queue
    cost = {start: 0.0}
    came = {start: None}
    queue = [(problem.heuristic(start), start)]
    closed = set()
    while queue:
        # Expand the cell with the lowest estimated total cost
        _, cur = heapq.heappop(queue)
        if cur == goal:
            break
        if cur in closed:
            continue
        closed.add(cur)
        # Explore the eight neighboring cells
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nb = (cur[0] + dr, cur[1] + dc)
                if not ((dr or dc) and 0 <= nb[0] < H and 0 <= nb[1] < W and free[nb]):
                    continue
                L = (sqrt2 if dr and dc else 1.0) * res
                dz = z[nb] - z[cur]
                grade = abs(dz) / L
                if grade > max_grade:
                    continue
                step = (L * (1.0 + edge[nb]) + L * steep_w * max(0.0, grade - RAMP_GRADE)
                        + climb_w * max(dz, 0.0) + descent_w * max(-dz, 0.0))
                g = cost[cur] + step
                if g < cost.get(nb, np.inf):
                    cost[nb] = g
                    came[nb] = cur
                    heapq.heappush(queue, (g + problem.heuristic(nb), nb))
    # Report failure if no valid route exists
    if goal not in came:
        raise RuntimeError('No sidewalk route between start and goal')
    # Reconstruct the route by tracing parent cells
    cells = [goal]
    while came[cells[-1]] is not None:
        cells.append(came[cells[-1]])
    # Convert grid cells to map coordinates in start-to-goal order
    return np.array([problem.xy_of(c) for c in reversed(cells)])
