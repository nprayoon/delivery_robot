"""Simulated pedestrians on CMU's sidewalks.

Pedestrians are placed on sidewalks near the robot's route. With speed 0 they
stand still. With a speed they walk trips: each picks a sidewalk point 30-150 m
away, plans an A* route there along the sidewalks, walks it, and starts a new
trip on arrival.

How they walk is the social force model (Helbing & Molnar, 1995): each person
is pulled toward the next point of their route at their own preferred speed and
pushed away from other people, from the robot and from walls. Unlike the robot,
pedestrians may use stairs.
"""

import cv2
import numpy as np

import campus_grid as cg

PED_RADIUS = 0.25       # meters (a person seen from above)

# --- Social force parameters -------------------------------------------------
RELAX_TIME = 0.5        # s: how quickly a person gets back to their preferred velocity
PEOPLE_A = 2.0          # m/s^2: push between two people when they touch
PEOPLE_B = 0.3          # m: how quickly that push fades with distance
ROBOT_A = 5.0           # m/s^2: push away from the robot at contact
ROBOT_B = 1.0           # m: how quickly it fades; people start reacting ~3 m away
ROBOT_RANGE = 5.0       # m: people farther from the robot than this ignore it
ROBOT_LOOKAHEAD = 1.5   # s: people avoid where the robot will be within this time
SIDESTEP_A = 3.0        # m/s^2: sideways push when the robot comes toward someone
ROBOT_BEHIND = 0.5      # a robot behind someone pushes 50% as hard as one ahead
                        # (other people behind: ANISOTROPY = 35%)
ROBOT_BEHIND_SIDESTEP = 0.4   # catching up from behind: 40% of the head-on sidestep
WALL_A = 3.0            # m/s^2: push away from a wall at contact
WALL_B = 0.2            # m
BODY_K = 60.0           # 1/s^2: extra push per meter that two bodies overlap (contact)
ANISOTROPY = 0.35       # someone behind you pushes only 35% as hard as someone ahead
NEIGHBOR_RANGE = 3.0    # m: people farther apart than this ignore each other
MAX_SPEED_FACTOR = 1.3  # nobody walks faster than 1.3 x their preferred speed

# --- Route following ---------------------------------------------------------
LOOKAHEAD_POINTS = 4    # aim this many route points (about 2 m) ahead
ARRIVE_M = 0.75         # trip done within this distance of its end
OFF_ROUTE_M = 3.0       # pushed this far off the route: plan a new trip
STUCK_S = 4.0           # walking slower than STUCK_SPEED this long: plan a new trip
STUCK_SPEED = 0.1
WALL_FIELD_RES = 0.2    # m: cell size of the distance-to-wall field


def walking_grid(grid, png_path=cg.DEFAULT_MAP):
    """A copy of the campus grid where stairs are walkable too (for people)."""
    walk = cg.empty_like(grid)
    walk.data = np.asarray(grid.data).copy()
    stairs = cg.load_layer(png_path, 'stairs')
    if stairs is not None:
        walk.data[stairs.ravel()] = grid.min_clamp
    return walk


class Crowd:
    """A group of pedestrians near a route.

    Attributes:
        pos: (n, 2) positions in meters (map coordinates)
        vel: (n, 2) velocities in m/s
        speed: (n,) preferred walking speed of each pedestrian, m/s (0 = standing)
        paths: each walking pedestrian's current trip, an (N, 2) route, or None
        along: index of the route point each pedestrian has reached
    """

    def __init__(self, grid, route, n, speed=(0.0, 0.0), spread_m=20.0,
                 keep_clear_m=4.0, trip_m=(30.0, 150.0), seed=0, png_path=cg.DEFAULT_MAP):
        """Place n pedestrians on sidewalks within spread_m of the route.

        Args:
            grid: the robot's campus Grid2D
            route: (N, 2) robot route; pedestrians spawn near it so they meet
            n: number of pedestrians
            speed: (low, high) walking speed range in m/s; (0, 0) = all standing
            keep_clear_m: no pedestrian starts this close to the route's ends
            trip_m: (shortest, longest) straight-line length of a walking trip
            seed: random seed, so a run can be repeated exactly
        """
        self.rng = np.random.default_rng(seed)
        self.grid = walking_grid(grid, png_path)
        self.trip_m = trip_m

        # Walkable coarse cells near the route (the same cells plan_route uses)
        prep = cg._prepare(self.grid, 0.5, None, 1.0, cg.SMOOTH_M, cg.MAX_GRADE,
                           agent_radius=PED_RADIUS)
        main, res_c = prep['main'], prep['res_c']
        near = np.zeros(main.shape, dtype=np.uint8)
        cells = (np.asarray(route) / res_c).astype(int)
        cv2.polylines(near, [cells.reshape(-1, 1, 2)], False, 1, 1)
        k = int(spread_m / res_c)
        near = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
        rr, cc = np.nonzero(main & (near > 0))
        xy = np.c_[cc * res_c + res_c / 2, rr * res_c + res_c / 2]
        ends = np.asarray(route)[[0, -1]]
        far_from_ends = np.min(np.linalg.norm(xy[:, None] - ends[None], axis=2), axis=1)
        self.candidates = xy[far_from_ends > keep_clear_m]
        if len(self.candidates) == 0:
            raise RuntimeError('No sidewalk near the route to place pedestrians on')

        self.walkable = cg.free_mask(self.grid)
        pick = self.rng.choice(len(self.candidates), size=n, replace=len(self.candidates) < n)
        self.pos = self.candidates[pick] + self.rng.uniform(-0.15, 0.15, (n, 2))
        for i in range(n):              # a nudge must not put anyone into a wall
            if not self.valid_position(self.pos[i]):
                self.pos[i] = self.candidates[pick[i]]
        self.vel = np.zeros((n, 2))
        self.speed = self.rng.uniform(speed[0], speed[1], n)
        self.paths = [None] * n          # current trip of each walking pedestrian
        self.along = np.zeros(n)         # route point each pedestrian has reached
        self.stuck_s = np.zeros(n)       # how long each has been (nearly) stopped

        # Distance from every point to the nearest wall, for the wall push
        step = max(1, int(round(WALL_FIELD_RES / self.grid.resolution)))
        coarse = self.walkable[::step, ::step].astype(np.uint8)
        self.wall_res = step * self.grid.resolution
        self.wall_dist = (cv2.distanceTransform(coarse, cv2.DIST_L2, 5)
                          * self.wall_res).astype(np.float32)

    def __len__(self):
        return len(self.pos)

    # --- Adding, removing and moving people (used by the Pygame window) -------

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

    # --- Trips ---------------------------------------------------------------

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
        self.paths[i] = None            # nowhere to go from here: stand this step

    def _target(self, i):
        """The point about 2 m ahead on pedestrian i's route, or None after a new trip
        could not be planned. Starts a new trip on arrival or when far off course."""
        path = self.paths[i]
        if path is None:
            self._new_trip(i)
            path = self.paths[i]
            if path is None:
                return None
        if np.linalg.norm(path[-1] - self.pos[i]) < ARRIVE_M:
            self._new_trip(i)
            path = self.paths[i]
            if path is None:
                return None
        # Progress: the closest route point a little ahead of the last one reached
        k = int(self.along[i])
        window = path[k:k + 30]
        j = int(np.argmin(np.linalg.norm(window - self.pos[i], axis=1)))
        if np.linalg.norm(window[j] - self.pos[i]) > OFF_ROUTE_M:
            self._new_trip(i)
            return self._target(i) if self.paths[i] is not None else None
        self.along[i] = k + j
        return path[min(k + j + LOOKAHEAD_POINTS, len(path) - 1)]

    # --- Forces --------------------------------------------------------------

    def _wall_push(self, p):
        """Push (m/s^2) away from the nearest walls for points p (m, 2)."""
        r = np.clip((p[:, 1] / self.wall_res).astype(int), 1, self.wall_dist.shape[0] - 2)
        c = np.clip((p[:, 0] / self.wall_res).astype(int), 1, self.wall_dist.shape[1] - 2)
        d = self.wall_dist[r, c]
        # Direction in which the distance to the wall grows (central differences)
        gx = self.wall_dist[r, c + 1] - self.wall_dist[r, c - 1]
        gy = self.wall_dist[r + 1, c] - self.wall_dist[r - 1, c]
        g = np.c_[gx, gy]
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        away = np.where(norm > 1e-9, g / np.maximum(norm, 1e-9), 0.0)
        return (WALL_A * np.exp((PED_RADIUS - d) / WALL_B))[:, None] * away

    @staticmethod
    def _repulsion(diff, dist, reach, a, b, heading):
        """Push on each walker from a set of others (people or the robot).

        diff: (m, k, 2) vectors from each other to each walker; dist: (m, k)
        reach: sum of radii; heading: (m, 2) unit walking directions. Someone in
        front pushes harder than someone behind (anisotropy)."""
        n = diff / np.maximum(dist, 1e-9)[..., None]
        strength = a * np.exp((reach - dist) / b)
        cos_phi = -np.einsum('mkd,md->mk', n, heading)        # 1 = other is straight ahead
        weight = ANISOTROPY + (1 - ANISOTROPY) * (1 + cos_phi) / 2
        strength = np.where(dist < NEIGHBOR_RANGE, strength * weight, 0.0)
        # Bodies in contact push back hard, whatever the direction
        strength = strength + BODY_K * np.maximum(reach - dist, 0.0)
        return np.einsum('mk,mkd->md', strength, n)

    # --- One time step ---------------------------------------------------------

    def _robot_push(self, p, v, heading, robot_pos, robot_vel, reach):
        """Push (m/s^2) on walkers at p (velocities v, walking directions
        heading) from a robot at robot_pos moving at robot_vel.

        People react to the closest the robot will come within ROBOT_LOOKAHEAD
        seconds if both keep going (not just where it is now), with a wide
        personal space, and step to the side when it comes toward them, so they
        are out of its way before it gets there."""
        rel = p - robot_pos                       # robot -> person, now
        dv = v - robot_vel                        # how that vector changes per second
        dv2 = np.sum(dv * dv, axis=1)
        # Time of closest approach in the next ROBOT_LOOKAHEAD seconds
        t = np.where(dv2 > 1e-9, -np.sum(rel * dv, axis=1) / np.maximum(dv2, 1e-9), 0.0)
        t = np.clip(t, 0.0, ROBOT_LOOKAHEAD)
        closest = rel + dv * t[:, None]
        d_now = np.linalg.norm(rel, axis=1)
        d_min = np.maximum(np.linalg.norm(closest, axis=1), 1e-9)
        n = closest / d_min[:, None]              # away from the robot at closest approach

        # Robot ahead of the person counts fully, behind partly (more than
        # another person behind would: people hear a robot coming)
        to_robot = -rel / np.maximum(d_now, 1e-9)[:, None]
        cos_phi = np.sum(to_robot * heading, axis=1)
        weight = ROBOT_BEHIND + (1 - ROBOT_BEHIND) * (1 + cos_phi) / 2

        strength = ROBOT_A * np.exp((reach - d_min) / ROBOT_B) * weight
        strength = np.where(d_now < ROBOT_RANGE, strength, 0.0)
        push = strength[:, None] * n

        # Bodies in contact push back hard
        push += ((BODY_K * np.maximum(reach - d_now, 0.0))[:, None]
                 * rel / np.maximum(d_now, 1e-9)[:, None])

        # Step aside: if the robot is getting closer, push the person sideways
        # (perpendicular to their walking direction), away from the robot's
        # side; if it is dead ahead or dead behind, to their left. Fully when
        # it comes toward them, more gently when it catches up from behind,
        # so they let it pass
        approaching = (np.sum(rel * dv, axis=1) < 0) & (d_now < ROBOT_RANGE)
        side = np.c_[-heading[:, 1], heading[:, 0]]            # their left
        lean = np.sign(np.sum(rel * side, axis=1))             # +1: robot is to their right
        lean = np.where(lean == 0, 1.0, lean)
        facing = np.where(cos_phi > 0, cos_phi, ROBOT_BEHIND_SIDESTEP * -cos_phi)
        aside = SIDESTEP_A * np.exp((reach - d_min) / ROBOT_B) * facing
        push += np.where(approaching, aside, 0.0)[:, None] * lean[:, None] * side
        return push

    def step(self, dt, robot_pos=None, robot_radius=0.35, robot_vel=None):
        """Move every walking pedestrian dt seconds.

        Args:
            dt: time step (s)
            robot_pos: the robot's (x, y), so people step around it (None = ignore)
            robot_radius: the robot's radius (m)
            robot_vel: the robot's velocity (vx, vy) in m/s, so people react to
                where it is going, not only where it is (None = standing still)
        """
        if dt <= 0 or len(self) == 0:
            return
        walking = np.flatnonzero(self.speed > 0)
        self.vel[self.speed <= 0] = 0.0
        if len(walking) == 0:
            return

        # 1. Pull toward the next point on each person's route
        force = np.zeros((len(walking), 2))
        heading = np.zeros((len(walking), 2))
        for m, i in enumerate(walking):
            target = self._target(i)
            if target is None:
                force[m] = -self.vel[i] / RELAX_TIME          # nowhere to go: slow down
                continue
            to_target = target - self.pos[i]
            e = to_target / max(np.linalg.norm(to_target), 1e-9)
            heading[m] = e
            force[m] = (self.speed[i] * e - self.vel[i]) / RELAX_TIME

        # 2. Push away from other people (walking or standing)
        p = self.pos[walking]
        diff = p[:, None, :] - self.pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        dist[np.arange(len(walking)), walking] = np.inf      # nobody pushes themselves
        force += self._repulsion(diff, dist, 2 * PED_RADIUS, PEOPLE_A, PEOPLE_B, heading)

        # ... and away from the robot, anticipating where it is going
        if robot_pos is not None:
            force += self._robot_push(p, self.vel[walking], heading,
                                      np.asarray(robot_pos, dtype=float),
                                      np.zeros(2) if robot_vel is None
                                      else np.asarray(robot_vel, dtype=float),
                                      PED_RADIUS + robot_radius)

        # 3. Push away from walls and buildings
        force += self._wall_push(p)

        # Update velocities and positions
        for m, i in enumerate(walking):
            v = self.vel[i] + force[m] * dt
            vmax = MAX_SPEED_FACTOR * self.speed[i]
            s = np.linalg.norm(v)
            if s > vmax:
                v = v * (vmax / s)
            new = self.pos[i] + v * dt
            if self._overlaps_more(i, new, robot_pos, robot_radius):
                # Someone is in the way: step sideways around them if there is
                # room, otherwise wait
                new, v = self._sidestep(i, v, dt, robot_pos, robot_radius)
            elif not self.valid_position(new):
                # Slide along the wall instead of walking into it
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

            # Stuck for a while (e.g. in a jam): try a different trip
            self.stuck_s[i] = self.stuck_s[i] + dt if np.linalg.norm(v) < STUCK_SPEED else 0.0
            if self.stuck_s[i] > STUCK_S:
                self._new_trip(i)

    def _sidestep(self, i, v, dt, robot_pos, robot_radius):
        """Pedestrian i's walk is blocked by a body: try half speed to the left
        or right of where they were heading, toward the side that keeps more
        room. Returns the new (position, velocity); standing still if neither
        side is free."""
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

    def _overlaps_more(self, i, new, robot_pos, robot_radius):
        """True if moving pedestrian i to new would push their body further into
        another person or the robot (moving apart is always allowed)."""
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

    def valid_position(self, position):
        """True if a person at position is fully on walkable ground."""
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
