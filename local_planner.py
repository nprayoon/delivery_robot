import numpy as np

from robot_model import (
    Robot,
    ROBOT_RADIUS,
    V_MAX,
    OMEGA_MAX
)

from pedestrians import PED_RADIUS


# Motion primitive settings
PREDICTION_TIME = 3.0
PREDICTION_DT = 0.1

PED_BUFFER = 0.1


class LocalPlanner:

    def __init__(self, collision_checker):

        self.collision_checker = collision_checker
        self.trajectories = []
        self.best_trajectory = None

    def predict_trajectory(self, robot, v_cmd, omega_cmd):

        # Copy current robot state
        predicted = Robot(
            robot.x,
            robot.y,
            robot.theta
        )

        predicted.v = robot.v
        predicted.omega = robot.omega

        trajectory = [predicted.pos]

        steps = int(PREDICTION_TIME / PREDICTION_DT)

        for _ in range(steps):

            predicted.step(
                v_cmd,
                omega_cmd,
                PREDICTION_DT
            )

            trajectory.append(predicted.pos)

        return np.asarray(trajectory)

    def is_safe(self, trajectory, pedestrians,
                pedestrian_velocities):

        for i, point in enumerate(trajectory):

            # Static obstacle checking
            if self.collision_checker.is_collision(
                point[0],
                point[1]
            ):
                return False

            # Predict pedestrian positions
            t = i * PREDICTION_DT

            predicted_pedestrians = (
                pedestrians
                + pedestrian_velocities * t
            )

            if len(predicted_pedestrians) > 0:

                distances = np.linalg.norm(
                    predicted_pedestrians - point,
                    axis=1
                )

                min_clearance = (
                    ROBOT_RADIUS
                    + PED_RADIUS
                    + PED_BUFFER
                )

                if np.any(distances <= min_clearance):
                    return False

        return True

    def control(self, robot, target,
                v_ref, omega_ref,
                pedestrians, pedestrian_velocities):

        self.trajectories = []
        self.best_trajectory = None

        best_cost = np.inf
        best_v = 0.0
        best_omega = 0.0

        # Candidate linear velocities
        velocities = np.unique([
            0.0,
            0.3 * v_ref,
            0.6 * v_ref,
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

        for v_cmd in velocities:

            for omega_cmd in angular_velocities:

                trajectory = self.predict_trajectory(
                    robot,
                    v_cmd,
                    omega_cmd
                )

                safe = self.is_safe(
                    trajectory,
                    pedestrians,
                    pedestrian_velocities
                )

                self.trajectories.append(
                    (trajectory, safe)
                )

                if not safe:
                    continue

                # Distance from final point to target
                target_cost = np.linalg.norm(
                    trajectory[-1] - target
                )

                # Prefer forward movement
                speed_cost = V_MAX - v_cmd

                # Prefer smooth steering
                steering_cost = abs(
                    omega_cmd - omega_ref
                )

                cost = (
                    2.0 * target_cost
                    + 1.0 * speed_cost
                    + 0.3 * steering_cost
                )

                if cost < best_cost:

                    best_cost = cost
                    best_v = v_cmd
                    best_omega = omega_cmd

                    self.best_trajectory = trajectory

        return best_v, best_omega