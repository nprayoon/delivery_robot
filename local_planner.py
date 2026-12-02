import numpy as np

from robot_model import (
    Robot,
    ROBOT_RADIUS,
    V_MAX,
    OMEGA_MAX
)

from pedestrians import PED_RADIUS


# Motion primitive settings
PREDICTION_TIME = 2.0    # s: how far ahead each candidate is simulated. Short
                         # enough that a candidate fits on a bending sidewalk
PREDICTION_DT = 0.1

PED_BUFFER = 0.1         # extra room used when replanning around people

SMOOTHNESS_WEIGHT = 0.6  # cost per rad/s of change from the current turn rate

# People are a cost, not walls: only actually touching someone is forbidden.
# Passing close costs PEOPLE_WEIGHT at touching distance, fading over
# PEOPLE_SCALE meters, so the robot leaves room when it can and squeezes past
# when it must.
PEOPLE_WEIGHT = 3.0
PEOPLE_SCALE = 0.7       # m

# Route-following candidates: simulate the path follower itself at these
# fractions of its speed, so at least some candidates bend with the sidewalk
FOLLOW_SCALES = (1.0, 0.75, 0.5, 0.25)

# When no candidate is safe for the whole horizon
MIN_SAFE_TIME = 0.5      # s: below this, don't drive at all; turn toward the target
CREEP_SAFE_TIME = 1.0    # s: creep forward if some move stays safe this long...
REVERSE_SPEED = -0.3     # m/s: ...otherwise try backing away from the wall at this speed
REVERSE_TIME = 1.0       # s: length of the reverse moves tried
ROOM_RADIUS = ROBOT_RADIUS + 0.6   # m: how far around the robot "room" is measured
FALLBACK_SPEED = 0.5     # drive the longest-safe candidate at this fraction of its speed
TURN_GAIN = 2.0          # turn-in-place rate per radian of heading error
WAIT_FOR_PEOPLE_M = 3.0  # m: with someone this close, wait instead of creeping
MIN_TURN = 0.6           # rad/s: slowest turn when turning on the spot to get free


class LocalPlanner:

    def __init__(self, collision_checker):

        self.collision_checker = collision_checker
        self.trajectories = []
        self.best_trajectory = None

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
            # Same path at a lower speed: scale the turn rate with the speed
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

        min_clearance = ROBOT_RADIUS + PED_RADIUS          # touching

        best_overlap = self.collision_checker.overlap(*trajectory[0])
        best_gap = None

        for i, point in enumerate(trajectory):

            # Walls and buildings: never get deeper in than the robot has been
            overlap = self.collision_checker.overlap(point[0], point[1])
            if i > 0 and overlap > 0 and overlap >= best_overlap:
                return i
            best_overlap = min(best_overlap, overlap)

            # Pedestrians, where they will be at this time (constant velocity)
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
        gap -= ROBOT_RADIUS + PED_RADIUS                       # 0 = touching
        closeness = np.exp(-np.maximum(gap, 0.0) / PEOPLE_SCALE)
        return float(PEOPLE_WEIGHT * closeness.sum(axis=1).mean())

    def _back_off(self, robot, pedestrians, pedestrian_velocities):
        """A short reverse move that stays safe and ends with the most room
        around the robot, or None if no reverse move is safe.

        "Room" is measured as how many blocked cells lie within ROOM_RADIUS of
        the end point (fewer = more open)."""
        best = None
        for omega_cmd in np.linspace(-OMEGA_MAX, OMEGA_MAX, 7):
            trajectory = self.predict_trajectory(robot, REVERSE_SPEED, omega_cmd)
            trajectory = trajectory[:int(round(REVERSE_TIME / PREDICTION_DT)) + 1]
            if self.safe_steps(trajectory, pedestrians,
                               pedestrian_velocities) < len(trajectory):
                continue
            end = trajectory[-1]
            crowding = self.collision_checker.overlap(end[0], end[1], ROOM_RADIUS)
            key = (crowding, abs(omega_cmd))          # most room, then least turning
            if best is None or key < best[0]:
                best = (key, omega_cmd, trajectory)
        if best is None:
            return None
        self.best_trajectory = best[2]
        return REVERSE_SPEED, best[1]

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

        # Candidate linear velocities: finer near Pure Pursuit's speed, so
        # a small slowdown stays small instead of dropping to 60%
        velocities = np.unique([
            0.0,
            0.3 * v_ref,
            0.5 * v_ref,
            0.75 * v_ref,
            0.9 * v_ref,
            v_ref
        ])

        # Candidate angular velocities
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

        # Every candidate: (trajectory, the command to send now)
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

        # Fallback if nothing is safe for the whole horizon: the candidate that
        # stays safe longest (ties broken by cost)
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

            # Distance from final point (or the last safe point) to target
            end = trajectory[max(n_safe - 1, 0)]
            target_cost = np.linalg.norm(
                end - target
            )

            # Prefer forward movement
            speed_cost = V_MAX - v_cmd

            # Prefer steering like the path follower...
            steering_cost = abs(
                omega_cmd - omega_ref
            )

            # ...and close to the current turn rate, so the robot doesn't
            # flick between hard left and hard right
            smoothness_cost = abs(
                omega_cmd - robot.omega
            )

            # Keep a comfortable distance from people (not a wall: a cost)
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

        # A path safe for the whole horizon that actually moves: take it
        if self.best_trajectory is not None and best_v > 0:
            return best_v, best_omega

        # Standing still is safe and a person is close: they are probably
        # crossing in front, so wait for them (the stuck timer replans if they
        # never move)
        if self.best_trajectory is not None and len(pedestrians) > 0:
            nearest = np.min(np.linalg.norm(pedestrians - robot.pos, axis=1))
            if nearest < WAIT_FOR_PEOPLE_M:
                return 0.0, 0.0

        # Otherwise don't freeze. Drive slowly along the candidate that stays
        # safe longest, if it stays safe for a good while...
        n_safe, _, v_cmd, omega_cmd, trajectory = longest
        if n_safe * PREDICTION_DT >= CREEP_SAFE_TIME:
            self.best_trajectory = trajectory
            return FALLBACK_SPEED * v_cmd, omega_cmd

        # ...or back away: pressed against a wall or corner, every forward move
        # scrapes it, so reverse a little into the open, toward the most room
        backing = self._back_off(robot, pedestrians, pedestrian_velocities)
        if backing is not None:
            return backing

        # ...or creep forward along a shorter safe stretch
        if n_safe * PREDICTION_DT >= MIN_SAFE_TIME:
            self.best_trajectory = trajectory
            return FALLBACK_SPEED * v_cmd, omega_cmd

        # ...or turn on the spot, so the next try starts facing a direction the
        # robot can actually go. Turn the way Pure Pursuit is steering: its
        # target is checked to be reachable in a straight line, while this
        # planner's target can be around a corner, straight through a wall.
        if abs(omega_ref) > 0.05:
            omega = omega_ref
        else:
            dx, dy = np.asarray(target) - robot.pos
            error = (np.arctan2(dy, dx) - robot.theta + np.pi) % (2 * np.pi) - np.pi
            omega = TURN_GAIN * error
        # Always actually turn: facing straight at a wall, a tiny turn rate
        # would leave the robot stuck forever
        if abs(omega) < MIN_TURN:
            omega = MIN_TURN if omega >= 0 else -MIN_TURN
        self.best_trajectory = None
        return 0.0, float(np.clip(omega, -OMEGA_MAX, OMEGA_MAX))
