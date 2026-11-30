import numpy as np

from robot_model import V_MAX, A_MAX, OMEGA_MAX


LOOKAHEAD = 0.8          # m: steer toward the route point this far ahead when stopped...
LOOKAHEAD_GAIN = 0.6     # ...plus this many seconds of driving (about 1.9 m at 1.8 m/s),
                         # so the robot doesn't weave at speed
MIN_LOOKAHEAD = 0.4      # m: shortest lookahead when pulled back from a wall
PROGRESS_BACK_M = 1.0    # m: route behind the robot's progress still searched
PROGRESS_WINDOW_M = 15.0 # m: route ahead of its progress searched for the nearest point
LOOKAHEAD_BACKOFF = 0.2  # m: step used to pull the target back
GOAL_TOLERANCE = 0.15
HEADING_GAIN = 2.0

# Speed in turns: slow only for real corners, the way a car does
A_LAT_MAX = 0.8          # m/s^2: comfortable sideways acceleration in a turn
CURVE_SPAN_M = 2.0       # m: measure how much the route bends over this length
CORNER_LOOK_M = 10.0     # m: look this far ahead for corners to brake for
SLIGHT_TURN = np.radians(25)   # heading errors below this cost no speed
TURN_IN_PLACE = np.radians(75) # above this, stop and turn on the spot
MIN_TURN_FACTOR = 0.3          # speed fraction kept just below TURN_IN_PLACE


class PurePursuit:

    def __init__(self, route, line_clear=None):
        """route: (N, 2) points to follow. line_clear(a, b), if given, says
        whether the robot can drive straight from a to b; the controller then
        never steers at a point it can't reach in a straight line (so it
        doesn't cut corners into walls)."""

        self.route = np.asarray(route, dtype=float)
        self.line_clear = line_clear
        self.goal = self.route[-1]

        self.arc = np.r_[
            0.0,
            np.cumsum(
                np.linalg.norm(
                    np.diff(self.route, axis=0),
                    axis=1
                )
            )
        ]

        self.target = self.route[0]
        self.arrived = False

        # How far along the route the robot has got (index of a route point).
        # It only moves forward, so where the route passes close to itself the
        # robot never jumps back to an earlier part of it.
        self.progress = 0
        self._predicting = False

        # Speed limit at each route point from how sharply the route bends there
        self.curve_speed = self._curve_speed_limits()

    def _point_at(self, s):
        s = np.clip(s, 0.0, self.arc[-1])
        return np.c_[np.interp(s, self.arc, self.route[:, 0]),
                     np.interp(s, self.arc, self.route[:, 1])]

    def _curve_speed_limits(self):
        """v <= sqrt(A_LAT_MAX / curvature) at every route point.

        Curvature is the change of direction across CURVE_SPAN_M of route,
        divided by that length, so a gentle bend gives a limit far above top
        speed and only sharp corners slow the robot down."""
        half = CURVE_SPAN_M / 2
        s = self.arc
        before = self._point_at(s - half)
        here = self._point_at(s)
        after = self._point_at(s + half)
        d_in = here - before
        d_out = after - here
        h_in = np.arctan2(d_in[:, 1], d_in[:, 0])
        h_out = np.arctan2(d_out[:, 1], d_out[:, 0])
        turn = np.abs((h_out - h_in + np.pi) % (2 * np.pi) - np.pi)
        # Near the ends there is less than a full span of route to measure over
        span = (np.linalg.norm(d_in, axis=1) + np.linalg.norm(d_out, axis=1))
        curvature = turn / np.maximum(span, 1e-6)
        return np.sqrt(A_LAT_MAX / np.maximum(curvature, 1e-6))

    def speed_limit(self, s_robot, goal_distance):
        """Fastest speed allowed now: top speed, slow enough to take every corner
        in the next CORNER_LOOK_M at its own limit (braking at A_MAX), and able to
        stop at the goal."""
        ahead = (self.arc >= s_robot) & (self.arc <= s_robot + CORNER_LOOK_M)
        d = self.arc[ahead] - s_robot
        corner = np.sqrt(self.curve_speed[ahead] ** 2 + 2 * A_MAX * d)
        v = min(V_MAX, corner.min() if len(corner) else V_MAX)
        stop = np.sqrt(2 * A_MAX * max(goal_distance - GOAL_TOLERANCE, 0.0))
        return min(v, stop)

    def points_at(self, s):
        """Route points at distances s (array, meters) along the route."""
        return self._point_at(np.asarray(s, dtype=float))

    def progress_arc(self):
        """Meters along the route the robot has got."""
        return float(self.arc[self.progress])

    def _nearest(self, pos):
        """Closest route point to pos, searching only a window from a little
        behind the robot's progress to PROGRESS_WINDOW_M ahead of it."""
        s = self.arc[self.progress]
        window = np.flatnonzero((self.arc >= s - PROGRESS_BACK_M)
                                & (self.arc <= s + PROGRESS_WINDOW_M))
        distances = np.linalg.norm(self.route[window] - pos, axis=1)
        return int(window[np.argmin(distances)])

    def get_target(self, robot):

        nearest = self._nearest(robot.pos)
        if not self._predicting:
            self.progress = max(self.progress, nearest)    # never moves back
            nearest = self.progress

        lookahead = LOOKAHEAD + LOOKAHEAD_GAIN * abs(robot.v)

        target_distance = min(
            self.arc[nearest] + lookahead,
            self.arc[-1]
        )

        self.target = self._point_at(target_distance)[0]

        # Around a corner the straight line to the target can cross a wall:
        # pull the target back along the route until the robot can drive there
        if self.line_clear is not None:
            while (target_distance - self.arc[nearest] > MIN_LOOKAHEAD
                   and not self.line_clear(robot.pos, self.target)):
                target_distance -= LOOKAHEAD_BACKOFF
                self.target = self._point_at(target_distance)[0]

        return self.target, self.arc[nearest]

    def control(self, robot):

        goal_distance = np.linalg.norm(
            self.goal - robot.pos
        )

        # Stop at destination
        if goal_distance <= GOAL_TOLERANCE:
            self.arrived = abs(robot.v) < 0.01
            return 0.0, 0.0

        self.arrived = False

        return self._command(robot, goal_distance)

    def steer(self, robot):
        """The command control() would give for this robot state, without
        changing the controller. The local planner uses it to predict where
        following the route will take the robot."""

        goal_distance = np.linalg.norm(self.goal - robot.pos)
        if goal_distance <= GOAL_TOLERANCE:
            return 0.0, 0.0
        saved_target = self.target
        self._predicting = True
        try:
            command = self._command(robot, goal_distance)
        finally:
            self._predicting = False
        self.target = saved_target
        return command

    def _command(self, robot, goal_distance):

        # Find lookahead target
        target, s_robot = self.get_target(robot)

        dx, dy = target - robot.pos

        target_heading = np.arctan2(dy, dx)

        heading_error = target_heading - robot.theta

        # Normalize heading error
        heading_error = (
            heading_error + np.pi
        ) % (2 * np.pi) - np.pi

        # Turn on the spot only when facing well away from the route
        if abs(heading_error) > TURN_IN_PLACE:

            omega_cmd = np.clip(
                HEADING_GAIN * heading_error,
                -OMEGA_MAX,
                OMEGA_MAX
            )

            return 0.0, omega_cmd

        # Speed from the corners ahead and the goal
        v_cmd = self.speed_limit(s_robot, goal_distance)

        # Small heading errors cost nothing; larger ones slow the robot smoothly
        # down to MIN_TURN_FACTOR just before it would turn in place
        err = abs(heading_error)
        if err > SLIGHT_TURN:
            frac = (err - SLIGHT_TURN) / (TURN_IN_PLACE - SLIGHT_TURN)
            v_cmd *= 1.0 - (1.0 - MIN_TURN_FACTOR) * frac

        # Pure Pursuit curvature
        distance = max(np.hypot(dx, dy), 1e-6)

        curvature = (
            2 * np.sin(heading_error) / distance
        )

        omega_cmd = np.clip(
            v_cmd * curvature,
            -OMEGA_MAX,
            OMEGA_MAX
        )

        return v_cmd, omega_cmd
