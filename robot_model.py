import numpy as np

DT = 0.1

ROBOT_RADIUS = 0.35

V_MAX = 1.2
A_MAX = 0.5

OMEGA_MAX = 1.5
ALPHA_MAX = 2.0

class Robot:

    def __init__(self, x, y, theta=0.0):

        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)

        self.v = 0.0
        self.omega = 0.0


    @property
    def pos(self):
        return np.array([self.x, self.y])

    @property
    def heading(self):
        return np.array([
            np.cos(self.theta),
            np.sin(self.theta)
        ])


if __name__ == "__main__":
    robot = Robot(10, 20, np.pi / 2)
    print("Position:", robot.pos)
    print("Heading:", robot.heading)
    print("Orientation:", robot.theta)
    print("Linear velocity:", robot.v)
    print("Angular velocity:", robot.omega)