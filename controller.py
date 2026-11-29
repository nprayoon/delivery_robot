import numpy as np

from robot_model import V_MAX, A_MAX, OMEGA_MAX


LOOKAHEAD = 0.8
GOAL_TOLERANCE = 0.15
HEADING_GAIN = 2.0


class PurePursuit:

    def __init__(self, route):

        self.route = np.asarray(route, dtype=float)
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

    def get_target(self, robot):

        distances = np.linalg.norm(
            self.route - robot.pos,
            axis=1
        )

        nearest = np.argmin(distances)

        target_distance = min(
            self.arc[nearest] + LOOKAHEAD,
            self.arc[-1]
        )

        self.target = np.array([
            np.interp(
                target_distance,
                self.arc,
                self.route[:, 0]
            ),
            np.interp(
                target_distance,
                self.arc,
                self.route[:, 1]
            )
        ])

        return self.target

    def control(self, robot):

        goal_distance = np.linalg.norm(
            self.goal - robot.pos
        )

        # Stop at destination
        if goal_distance <= GOAL_TOLERANCE:
            self.arrived = abs(robot.v) < 0.01
            return 0.0, 0.0

        self.arrived = False

        # Find lookahead target
        target = self.get_target(robot)

        dx, dy = target - robot.pos

        target_heading = np.arctan2(dy, dx)

        heading_error = target_heading - robot.theta

        # Normalize heading error
        heading_error = (
            heading_error + np.pi
        ) % (2 * np.pi) - np.pi

        # Rotate before moving if facing away
        if abs(heading_error) > np.pi / 4:

            omega_cmd = np.clip(
                HEADING_GAIN * heading_error,
                -OMEGA_MAX,
                OMEGA_MAX
            )

            return 0.0, omega_cmd

        # Slow down near destination
        v_cmd = min(
            V_MAX,
            np.sqrt(
                2 * A_MAX *
                max(goal_distance - GOAL_TOLERANCE, 0.0)
            )
        )

        # Reduce speed when turning
        v_cmd *= np.cos(heading_error)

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