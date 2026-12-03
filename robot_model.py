import numpy as np

DT = 0.1

ROBOT_RADIUS = 0.5

V_MAX = 1.6
A_MAX = 1.0
D_MAX = 1.0

REVERSE_A_MAX = 0.4

OMEGA_MAX = 1.5
ALPHA_MAX = 1.0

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

    def step(self, v_cmd, omega_cmd, dt=DT):

        v_cmd = np.clip(v_cmd, -V_MAX, V_MAX)

        omega_cmd = np.clip(
            omega_cmd,
            -OMEGA_MAX,
            OMEGA_MAX
        )

        if v_cmd < 0 or self.v < 0:
            a_max = REVERSE_A_MAX
        elif v_cmd < self.v:
            a_max = D_MAX
        else:
            a_max = A_MAX
        dv = np.clip(
            v_cmd - self.v,
            -a_max * dt,
            a_max * dt
        )

        domega = np.clip(
            omega_cmd - self.omega,
            -ALPHA_MAX * dt,
            ALPHA_MAX * dt
        )

        self.v += dv
        self.omega += domega

        self.x += self.v * np.cos(self.theta) * dt
        self.y += self.v * np.sin(self.theta) * dt
        self.theta += self.omega * dt

        self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi


if __name__ == "__main__":

    robot = Robot(0, 0, 0)

    for i in range(30):
        robot.step(1.2, 0.0)

    print("Starting braking test")
    print("Initial position:", robot.pos)
    print("Initial speed:", robot.v)

    for i in range(30):

        robot.step(0.0, 0.0)

        print(
            f"Time: {(i + 1) * DT:.1f}s | "
            f"Position: {robot.pos.round(3)} | "
            f"Speed: {robot.v:.2f} m/s"
        )