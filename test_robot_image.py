import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Load campus map and robot image
campus_map = plt.imread(HERE / "maps" / "cmu_campus.png")
robot_img = plt.imread(HERE / "assets" / "robot.png")

fig, ax = plt.subplots(figsize=(10, 8))

# Display campus map
ax.imshow(
    campus_map,
    extent=[0, 605, 0, 570],
    origin="upper",
    cmap="gray"
)

# Robot position and orientation
x = 250
y = 270
theta = np.pi / 2

# Robot display size
size = 8

# Display robot
robot = ax.imshow(
    robot_img,
    extent=[-size/2, size/2, -size/2, size/2],
    origin="upper",
    zorder=10
)

# Rotate and position robot
transform = (
    Affine2D()
    .rotate(theta)
    .translate(x, y)
    + ax.transData
)

robot.set_transform(transform)

# Zoom in around the robot
ax.set_xlim(x - 25, x + 25)
ax.set_ylim(y - 25, y + 25)
ax.set_aspect("equal")

ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Robot on CMU Campus Map")

plt.show()

