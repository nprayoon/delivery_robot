import numpy as np

from robot_model import (
    Robot,
    ROBOT_RADIUS,
    V_MAX,
    OMEGA_MAX
)

from pedestrians import PED_RADIUS


PREDICTION_TIME = 2.0
PREDICTION_DT = 0.1

PED_BUFFER = 0.1

SMOOTHNESS_WEIGHT = 0.6

PEOPLE_WEIGHT = 3.0
PEOPLE_SCALE = 0.7

FOLLOW_SCALES = (1.0, 0.75, 0.5, 0.25)

MIN_SAFE_TIME = 0.5
CREEP_SAFE_TIME = 1.0
REVERSE_SPEED = -1.0
REVERSE_TIME = 2.0
BACKUP_MIN_SAFE = 0.3
BACKING_COOLDOWN = 2.0
BACKUP_WALL_GAP = 0.5
REVERSE_MAX_TIME = 6.0
FALLBACK_SPEED = 0.5
TURN_GAIN = 2.0
WAIT_FOR_PEOPLE_M = 3.0
MIN_TURN = 0.6


class LocalPlanner:

    def __init__(self, collision_checker):

        self.collision_checker = collision_checker
        self.trajectories = []
        self.best_trajectory = None

        self.backing = False
        self.backing_time = 0.0
        self.backing_cooldown = 0.0

    def _copy(self, robot):
        predicted = Robot(robot.x, robot.y, robot.theta)
        predicted.v = robot.v
        predicted.omega = robot.omega
        return predicted

    def predict_trajectory(self, robot, v_cmd, omega_cmd):
        """Where the robot goes if it holds one speed and turn rate."""

        predicted = self._copy(robot)
        trajectory = [predicted.pos]

        steps = int(round(PREDICTION_TIME / PREDICTION_DT))

        for _ in range(steps):

            predicted.step(
                v_cmd,
                omega_cmd,
                PREDICTION_DT
            )

            trajectory.append(predicted.pos)

        return np.asarray(trajectory)

    def predict_following(self, robot, follower, scale):
        """Where the robot goes if it keeps following the route with the path
        follower (Pure Pursuit), at `scale` times the follower's speed. Unlike
        a fixed turn rate, this candidate turns and straightens with the
        sidewalk. Returns the trajectory and its first command (v, omega)."""

        predicted = self._copy(robot)
        trajectory = [predicted.pos]
        first = None

        steps = int(round(PREDICTION_TIME / PREDICTION_DT))

        for _ in range(steps):

            v, omega = follower.steer(predicted)
            v, omega = scale * v, scale * omega
            if first is None:
                first = (v, omega)

            predicted.step(v, omega, PREDICTION_DT)
            trajectory.append(predicted.pos)

        return np.asarray(trajectory), first

    def safe_steps(self, trajectory, pedestrians,
                   pedestrian_velocities):
        """How many points of the trajectory are safe before the first unsafe one
        (len(trajectory) = safe all the way).

        A point is unsafe only if it is worse than where the robot already is:
        deeper into a wall than the least it has been so far, or closer to a
        person it is already touching. So if the robot starts out touching a
        wall or a person, moving away from them still counts as safe. Coming
        close to people without touching is allowed here; people_cost makes
        it expensive instead."""

        min_clearance = ROBOT_RADIUS + PED_RADIUS

        best_overlap = self.collision_checker.overlap(*trajectory[0])
        best_gap = None

        for i, point in enumerate(trajectory):

            overlap = self.collision_checker.overlap(point[0], point[1])
            if i > 0 and overlap > 0 and overlap >= best_overlap:
                return i
            best_overlap = min(best_overlap, overlap)

            if len(pedestrians) > 0:

                t = i * PREDICTION_DT
                predicted_pedestrians = pedestrians + pedestrian_velocities * t
                gap = np.linalg.norm(predicted_pedestrians - point, axis=1)

                if best_gap is None:
                    best_gap = gap
                too_close = gap <= min_clearance
                if i > 0 and np.any(too_close & (gap <= best_gap)):
                    return i
                best_gap = np.maximum(best_gap, gap)

        return len(trajectory)

    def people_cost(self, trajectory, pedestrians, pedestrian_velocities):
        """Cost of how close a trajectory comes to people (where they will be at
        each moment): averaged over time, PEOPLE_WEIGHT per person at touching
        distance, fading over PEOPLE_SCALE meters beyond it."""
        if len(pedestrians) == 0:
            return 0.0
        t = np.arange(len(trajectory))[:, None, None] * PREDICTION_DT
        predicted = pedestrians[None, :, :] + pedestrian_velocities[None, :, :] * t
        gap = np.linalg.norm(predicted - trajectory[:, None, :], axis=2)
        gap -= ROBOT_RADIUS + PED_RADIUS
        closeness = np.exp(-np.maximum(gap, 0.0) / PEOPLE_SCALE)
        return float(PEOPLE_WEIGHT * closeness.sum(axis=1).mean())

    def _wall_gap_ok(self, point):
        """True if the robot at point is at least BACKUP_WALL_GAP from every wall
        (edge of the robot to the wall)."""
        return self.collision_checker.overlap(point[0], point[1],
                                              ROBOT_RADIUS + BACKUP_WALL_GAP) == 0

    def _back_off(self, robot, pedestrians, pedestrian_velocities, follower=None):
        """Back up in a straight line (no steering), or None if that isn't safe
        for at least BACKUP_MIN_SAFE seconds (a wall or person behind)."""
        trajectory = self.predict_trajectory(robot, REVERSE_SPEED, 0.0)
        trajectory = trajectory[:int(round(REVERSE_TIME / PREDICTION_DT)) + 1]
        n_safe = self.safe_steps(trajectory, pedestrians, pedestrian_velocities)
        if n_safe * PREDICTION_DT < BACKUP_MIN_SAFE:
            return None
        self.best_trajectory = trajectory[:n_safe]
        return REVERSE_SPEED, 0.0

    def is_safe(self, trajectory, pedestrians, pedestrian_velocities):

        return self.safe_steps(trajectory, pedestrians,
                               pedestrian_velocities) == len(trajectory)

    def control(self, robot, target,
                v_ref, omega_ref,
                pedestrians, pedestrian_velocities,
                follower=None):
        """Pick a (v, omega) command for the next moment.

        follower: the path follower (PurePursuit). If given, candidates that
        keep following the route are tried too, alongside fixed commands.
        """

        self.trajectories = []
        self.best_trajectory = None

        velocities = np.unique([
            0.0,
            0.3 * v_ref,
            0.5 * v_ref,
            0.75 * v_ref,
            0.9 * v_ref,
            v_ref
        ])

        angular_velocities = np.unique(
            np.r_[
                np.linspace(
                    -OMEGA_MAX,
                    OMEGA_MAX,
                    9
                ),
                omega_ref
            ]
        )

        candidates = [
            (self.predict_trajectory(robot, v_cmd, omega_cmd), v_cmd, omega_cmd)
            for v_cmd in velocities
            for omega_cmd in angular_velocities
        ]
        if follower is not None:
            for scale in FOLLOW_SCALES:
                trajectory, (v_cmd, omega_cmd) = self.predict_following(
                    robot, follower, scale)
                if v_cmd > 0:
                    candidates.append((trajectory, v_cmd, omega_cmd))

        best_cost = np.inf
        best_v = 0.0
        best_omega = 0.0

        longest = (-1, np.inf, 0.0, 0.0, None)

        for trajectory, v_cmd, omega_cmd in candidates:

            n_safe = self.safe_steps(
                trajectory,
                pedestrians,
                pedestrian_velocities
            )
            safe = n_safe == len(trajectory)

            self.trajectories.append(
                (trajectory, safe)
            )

            end = trajectory[max(n_safe - 1, 0)]
            target_cost = np.linalg.norm(
                end - target
            )

            speed_cost = V_MAX - v_cmd

            steering_cost = abs(
                omega_cmd - omega_ref
            )

            smoothness_cost = abs(
                omega_cmd - robot.omega
            )

            people_cost = self.people_cost(
                trajectory[:max(n_safe, 1)],
                pedestrians,
                pedestrian_velocities
            )

            cost = (
                2.0 * target_cost
                + 1.0 * speed_cost
                + 0.3 * steering_cost
                + SMOOTHNESS_WEIGHT * smoothness_cost
                + people_cost
            )

            if v_cmd > 0 and (n_safe > longest[0]
                              or (n_safe == longest[0] and cost < longest[1])):
                longest = (n_safe, cost, v_cmd, omega_cmd, trajectory)

            if not safe:
                continue

            if cost < best_cost:

                best_cost = cost
                best_v = v_cmd
                best_omega = omega_cmd

                self.best_trajectory = trajectory

        forward_ok = self.best_trajectory is not None and best_v > 0

        if self.backing:
            clear = self._wall_gap_ok(robot.pos)
            done = clear or self.backing_time >= REVERSE_MAX_TIME
            if not done:
                saved = self.best_trajectory
                backing = self._back_off(robot, pedestrians, pedestrian_velocities, follower)
                if backing is not None:
                    self.backing_time += PREDICTION_DT
                    return backing
                self.best_trajectory = saved
            self.backing = False
            self.backing_cooldown = BACKING_COOLDOWN
        self.backing_cooldown = max(0.0, self.backing_cooldown - PREDICTION_DT)

        if forward_ok:
            return best_v, best_omega

        if self.best_trajectory is not None and len(pedestrians) > 0:
            nearest = np.min(np.linalg.norm(pedestrians - robot.pos, axis=1))
            if nearest < WAIT_FOR_PEOPLE_M:
                return 0.0, 0.0

        n_safe, _, v_cmd, omega_cmd, trajectory = longest
        if n_safe * PREDICTION_DT >= CREEP_SAFE_TIME:
            self.best_trajectory = trajectory
            return FALLBACK_SPEED * v_cmd, omega_cmd

        backing = None
        if self.backing_cooldown <= 0:
            backing = self._back_off(robot, pedestrians, pedestrian_velocities, follower)
        if backing is not None:
            self.backing = True
            self.backing_time = PREDICTION_DT
            return backing

        if n_safe * PREDICTION_DT >= MIN_SAFE_TIME:
            self.best_trajectory = trajectory
            return FALLBACK_SPEED * v_cmd, omega_cmd

        if abs(omega_ref) > 0.05:
            omega = omega_ref
        else:
            dx, dy = np.asarray(target) - robot.pos
            error = (np.arctan2(dy, dx) - robot.theta + np.pi) % (2 * np.pi) - np.pi
            omega = TURN_GAIN * error
        if abs(omega) < MIN_TURN:
            omega = MIN_TURN if omega >= 0 else -MIN_TURN
        self.best_trajectory = None
        return 0.0, float(np.clip(omega, -OMEGA_MAX, OMEGA_MAX))
