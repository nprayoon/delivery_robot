# Simulate standing and walking pedestrians using the social force model

import cv2
import numpy as np
import campus_grid as cg

PED_RADIUS = 0.25

# Pedestrian movement and interaction parameters
RELAX_TIME = 0.5
PEOPLE_A = 2.0
PEOPLE_B = 0.3

# Pedestrian interactions with the robot
ROBOT_A = 5.0
ROBOT_B = 1.0
ROBOT_RANGE = 5.0
ROBOT_LOOKAHEAD = 1.5
SIDESTEP_A = 3.0
ROBOT_BEHIND = 0.5
ROBOT_BEHIND_SIDESTEP = 0.4

# Wall avoidance and pedestrian spacing
WALL_A = 3.0
WALL_B = 0.2
BODY_K = 60.0
ANISOTROPY = 0.35
NEIGHBOR_RANGE = 3.0
MAX_SPEED_FACTOR = 1.3

# Route following and replanning parameters
LOOKAHEAD_POINTS = 4
ARRIVE_M = 0.75
OFF_ROUTE_M = 3.0
STUCK_S = 4.0
STUCK_SPEED = 0.1
WALL_FIELD_RES = 0.2

# Create a separate grid that allows pedestrians to use stairs
def walking_grid(grid, png_path=cg.DEFAULT_MAP):
    walk = cg.empty_like(grid)
    walk.data = np.asarray(grid.data).copy()
    stairs = cg.load_layer(png_path, 'stairs')
    if stairs is not None:
        walk.data[stairs.ravel()] = grid.min_clamp
    return walk

# Manage pedestrian positions, velocities, and walking routes
class Crowd:


    def __init__(self, grid, route, n, speed=(0.0, 0.0), spread_m=20.0,
                 keep_clear_m=4.0, trip_m=(30.0, 150.0), seed=0, png_path=cg.DEFAULT_MAP):
        # Initialize pedestrian grid and random generator
        self.rng = np.random.default_rng(seed)
        self.grid = walking_grid(grid, png_path)
        self.trip_m = trip_m

        # Identify walkable areas near the robot's route
        prep = cg._prepare(self.grid, 0.5, None, 1.0, cg.SMOOTH_M, cg.MAX_GRADE, agent_radius=PED_RADIUS)
        main, res_c = prep['main'], prep['res_c']
        near = np.zeros(main.shape, dtype=np.uint8)
        cells = (np.asarray(route) / res_c).astype(int)
        cv2.polylines(near, [cells.reshape(-1, 1, 2)], False, 1, 1)
        # Expand the spawning area around the route
        k = int(spread_m / res_c)
        near = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
        rr, cc = np.nonzero(main & (near > 0))
        xy = np.c_[cc * res_c + res_c / 2, rr * res_c + res_c / 2]
        # Keep pedestrians away from the pickup and drop-off points
        ends = np.asarray(route)[[0, -1]]
        far_from_ends = np.min(np.linalg.norm(xy[:, None] - ends[None], axis=2), axis=1)
        self.candidates = xy[far_from_ends > keep_clear_m]
        if len(self.candidates) == 0:
            raise RuntimeError('No sidewalk near the route to place pedestrians on')

        # Randomly generate pedestrian starting positions
        self.walkable = cg.free_mask(self.grid)
        pick = self.rng.choice(len(self.candidates), size=n, replace=len(self.candidates) < n)
        self.pos = self.candidates[pick] + self.rng.uniform(-0.15, 0.15, (n, 2))
        for i in range(n):
            if not self.valid_position(self.pos[i]):
                self.pos[i] = self.candidates[pick[i]]
        self.vel = np.zeros((n, 2))
        self.speed = self.rng.uniform(speed[0], speed[1], n)
        self.paths = [None] * n
        self.along = np.zeros(n)
        self.stuck_s = np.zeros(n)

        step = max(1, int(round(WALL_FIELD_RES / self.grid.resolution)))
        coarse = self.walkable[::step, ::step].astype(np.uint8)
        self.wall_res = step * self.grid.resolution
        self.wall_dist = (cv2.distanceTransform(coarse, cv2.DIST_L2, 5)
                          * self.wall_res).astype(np.float32)
    
    # Return the number of pedestrians
    def __len__(self):
        return len(self.pos)

    # Add a pedestrian and initialize its movement state
    def add_pedestrian(self, position, speed=0.0):
        self.pos = np.vstack([self.pos, position])
        self.vel = np.vstack([self.vel, [0.0, 0.0]])
        self.speed = np.append(self.speed, speed)
        self.paths.append(None)
        self.along = np.append(self.along, 0.0)
        self.stuck_s = np.append(self.stuck_s, 0.0)

    def remove_pedestrian(self, index):
        self.pos = np.delete(self.pos, index, axis=0)
        self.vel = np.delete(self.vel, index, axis=0)
        self.speed = np.delete(self.speed, index)
        self.paths.pop(index)
        self.along = np.delete(self.along, index)
        self.stuck_s = np.delete(self.stuck_s, index)

    def move_pedestrian(self, index, position):
        self.pos[index] = position
        self.vel[index] = [0.0, 0.0]
        self.paths[index] = None
        self.along[index] = 0.0
        self.stuck_s[index] = 0.0

    # Generate a new walking route for a pedestrian
    def _new_trip(self, i):
        """Send pedestrian i along the sidewalks to a random point trip_m away."""
        d = np.linalg.norm(self.candidates - self.pos[i], axis=1)
        options = np.flatnonzero((d >= self.trip_m[0]) & (d <= self.trip_m[1]))
        if len(options) == 0:
            options = np.arange(len(self.candidates))
        for _ in range(3):
            goal = self.candidates[self.rng.choice(options)]
            try:
                path = cg.plan_route(self.grid, self.pos[i], goal, agent_radius=PED_RADIUS)
            except RuntimeError:
                continue
            self.paths[i] = np.vstack([self.pos[i], path])
            self.along[i] = 0.0
            self.stuck_s[i] = 0.0
            return
        self.paths[i] = None

    # Find the next target along the pedestrian's route
    def _target(self, i):
        path = self.paths[i]
        # Generate a route if none exists
        if path is None:
            self._new_trip(i)
            path = self.paths[i]
            if path is None:
                return None
        # Start a new trip after reaching the destination
        if np.linalg.norm(path[-1] - self.pos[i]) < ARRIVE_M:
            self._new_trip(i)
            path = self.paths[i]
            if path is None:
                return None
        # Find the closest upcoming point on the route
        k = int(self.along[i])
        window = path[k:k + 30]
        j = int(np.argmin(np.linalg.norm(window - self.pos[i], axis=1)))
        # Replan if the pedestrian moves too far from the route
        if np.linalg.norm(window[j] - self.pos[i]) > OFF_ROUTE_M:
            self._new_trip(i)
            return self._target(i) if self.paths[i] is not None else None
        # Update route progress and return the lookahead point
        self.along[i] = k + j
        return path[min(k + j + LOOKAHEAD_POINTS, len(path) - 1)]

    # Calculate the repulsive force from nearby walls
    # Push (m/s^2) away from the nearest walls for points p (m, 2)
    def _wall_push(self, p):
        r = np.clip((p[:, 1] / self.wall_res).astype(int), 1, self.wall_dist.shape[0] - 2)
        c = np.clip((p[:, 0] / self.wall_res).astype(int), 1, self.wall_dist.shape[1] - 2)
        d = self.wall_dist[r, c]
        gx = self.wall_dist[r, c + 1] - self.wall_dist[r, c - 1]
        gy = self.wall_dist[r + 1, c] - self.wall_dist[r - 1, c]
        g = np.c_[gx, gy]
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        away = np.where(norm > 1e-9, g / np.maximum(norm, 1e-9), 0.0)
        return (WALL_A * np.exp((PED_RADIUS - d) / WALL_B))[:, None] * away
    
    # Calculate repulsive forces between pedestrians
    @staticmethod
    def _repulsion(diff, dist, reach, a, b, heading):
        n = diff / np.maximum(dist, 1e-9)[..., None]
        strength = a * np.exp((reach - dist) / b)
        cos_phi = -np.einsum('mkd,md->mk', n, heading)
        weight = ANISOTROPY + (1 - ANISOTROPY) * (1 + cos_phi) / 2
        strength = np.where(dist < NEIGHBOR_RANGE, strength * weight, 0.0)
        strength = strength + BODY_K * np.maximum(reach - dist, 0.0)
        return np.einsum('mk,mkd->md', strength, n)

    # Calculate pedestrian repulsion from the moving robot
    def _robot_push(self, p, v, heading, robot_pos, robot_vel, reach):
        rel = p - robot_pos
        dv = v - robot_vel
        dv2 = np.sum(dv * dv, axis=1)
        t = np.where(dv2 > 1e-9, -np.sum(rel * dv, axis=1) / np.maximum(dv2, 1e-9), 0.0)
        t = np.clip(t, 0.0, ROBOT_LOOKAHEAD)
        closest = rel + dv * t[:, None]
        d_now = np.linalg.norm(rel, axis=1)
        d_min = np.maximum(np.linalg.norm(closest, axis=1), 1e-9)
        n = closest / d_min[:, None]

        to_robot = -rel / np.maximum(d_now, 1e-9)[:, None]
        cos_phi = np.sum(to_robot * heading, axis=1)
        weight = ROBOT_BEHIND + (1 - ROBOT_BEHIND) * (1 + cos_phi) / 2

        strength = ROBOT_A * np.exp((reach - d_min) / ROBOT_B) * weight
        strength = np.where(d_now < ROBOT_RANGE, strength, 0.0)
        push = strength[:, None] * n

        push += ((BODY_K * np.maximum(reach - d_now, 0.0))[:, None]
                 * rel / np.maximum(d_now, 1e-9)[:, None])

        approaching = (np.sum(rel * dv, axis=1) < 0) & (d_now < ROBOT_RANGE)
        side = np.c_[-heading[:, 1], heading[:, 0]]
        lean = np.sign(np.sum(rel * side, axis=1))
        lean = np.where(lean == 0, 1.0, lean)
        facing = np.where(cos_phi > 0, cos_phi, ROBOT_BEHIND_SIDESTEP * -cos_phi)
        aside = SIDESTEP_A * np.exp((reach - d_min) / ROBOT_B) * facing
        push += np.where(approaching, aside, 0.0)[:, None] * lean[:, None] * side
        return push

    # Update pedestrian positions and velocities for each time step
    def step(self, dt, robot_pos=None, robot_radius=0.35, robot_vel=None):
        # Skip updates if there are no pedestrians or no elapsed time
        if dt <= 0 or len(self) == 0:
            return
        walking = np.flatnonzero(self.speed > 0)
        self.vel[self.speed <= 0] = 0.0
        if len(walking) == 0:
            return
        force = np.zeros((len(walking), 2))
        heading = np.zeros((len(walking), 2))
        for m, i in enumerate(walking):
            target = self._target(i)
            if target is None:
                force[m] = -self.vel[i] / RELAX_TIME
                continue
            to_target = target - self.pos[i]
            e = to_target / max(np.linalg.norm(to_target), 1e-9)
            heading[m] = e
            force[m] = (self.speed[i] * e - self.vel[i]) / RELAX_TIME

        p = self.pos[walking]
        diff = p[:, None, :] - self.pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        dist[np.arange(len(walking)), walking] = np.inf
        force += self._repulsion(diff, dist, 2 * PED_RADIUS, PEOPLE_A, PEOPLE_B, heading)

        if robot_pos is not None:
            force += self._robot_push(p, self.vel[walking], heading,
                                      np.asarray(robot_pos, dtype=float),
                                      np.zeros(2) if robot_vel is None
                                      else np.asarray(robot_vel, dtype=float),
                                      PED_RADIUS + robot_radius)

        force += self._wall_push(p)

        # Update pedestrian velocity and position
        for m, i in enumerate(walking):
            v = self.vel[i] + force[m] * dt
            vmax = MAX_SPEED_FACTOR * self.speed[i]
            s = np.linalg.norm(v)
            if s > vmax:
                v = v * (vmax / s)
            new = self.pos[i] + v * dt
            if self._overlaps_more(i, new, robot_pos, robot_radius):
                new, v = self._sidestep(i, v, dt, robot_pos, robot_radius)
            elif not self.valid_position(new):
                slide_x = self.pos[i] + np.array([v[0] * dt, 0.0])
                slide_y = self.pos[i] + np.array([0.0, v[1] * dt])
                if self.valid_position(slide_x):
                    new, v = slide_x, np.array([v[0], 0.0])
                elif self.valid_position(slide_y):
                    new, v = slide_y, np.array([0.0, v[1]])
                else:
                    new, v = self.pos[i].copy(), np.zeros(2)
            self.pos[i] = new
            self.vel[i] = v

            self.stuck_s[i] = self.stuck_s[i] + dt if np.linalg.norm(v) < STUCK_SPEED else 0.0
            if self.stuck_s[i] > STUCK_S:
                self._new_trip(i)

    # Find an alternative sideways movement when blocked
    def _sidestep(self, i, v, dt, robot_pos, robot_radius):
        s = max(np.linalg.norm(v), 0.5 * self.speed[i])
        if s < 1e-6:
            return self.pos[i].copy(), np.zeros(2)
        e = v / max(np.linalg.norm(v), 1e-9) if np.linalg.norm(v) > 1e-6 else np.array([1.0, 0.0])
        options = []
        for side in (1.0, -1.0):
            sv = 0.5 * s * side * np.array([-e[1], e[0]])
            new = self.pos[i] + sv * dt
            if self.valid_position(new) and not self._overlaps_more(i, new, robot_pos, robot_radius):
                room = self.wall_dist[min(int(new[1] / self.wall_res), self.wall_dist.shape[0] - 1),
                                      min(int(new[0] / self.wall_res), self.wall_dist.shape[1] - 1)]
                options.append((room, new, sv))
        if not options:
            return self.pos[i].copy(), np.zeros(2)
        _, new, sv = max(options, key=lambda o: o[0])
        return new, sv

    # Check whether movement increases overlap with another body
    def _overlaps_more(self, i, new, robot_pos, robot_radius):
        others = np.delete(self.pos, i, axis=0)
        reach = np.full(len(others), 2 * PED_RADIUS)
        if robot_pos is not None:
            others = np.vstack([others, robot_pos])
            reach = np.append(reach, PED_RADIUS + robot_radius)
        if len(others) == 0:
            return False
        d_new = np.linalg.norm(others - new, axis=1)
        d_old = np.linalg.norm(others - self.pos[i], axis=1)
        return bool(np.any((d_new < reach) & (d_new < d_old)))

   # True if a person at position is fully on walkable ground.
    def valid_position(self, position):
        res = self.grid.resolution
        x, y = position
        c0 = int(np.floor((x - PED_RADIUS) / res))
        c1 = int(np.floor((x + PED_RADIUS) / res))
        r0 = int(np.floor((y - PED_RADIUS) / res))
        r1 = int(np.floor((y + PED_RADIUS) / res))
        height, width = self.walkable.shape
        if r0 < 0 or c0 < 0 or r1 >= height or c1 >= width:
            return False
        return bool(np.all(self.walkable[r0:r1 + 1, c0:c1 + 1]))
