import pygame
import numpy as np
import campus_grid as cg
from pathlib import Path

from simulate import _background
HERE = Path(__file__).resolve().parent

pygame.init()

WIDTH = 1200
HEIGHT = 900

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("CMU Delivery Robot Simulation")

clock = pygame.time.Clock()

# Load campus map
gt, meta = cg.load_campus_grid()

rgb, cell = _background(gt, cg.DEFAULT_MAP, step=1)

# Convert to Pygame coordinates
rgb = np.flipud(rgb)
rgb = np.transpose(rgb, (1, 0, 2))

campus_map = pygame.surfarray.make_surface(rgb)

# Scale map to fit window
map_width = campus_map.get_width()
map_height = campus_map.get_height()

scale = min(
    WIDTH / map_width,
    HEIGHT / map_height
)

display_width = int(map_width * scale)
display_height = int(map_height * scale)

scaled_map = pygame.transform.smoothscale(
    campus_map,
    (display_width, display_height)
)

# Center map in window
offset_x = (WIDTH - display_width) // 2
offset_y = (HEIGHT - display_height) // 2

# Camera settings
zoom = 1.0
MIN_ZOOM = 1.0
MAX_ZOOM = 20.0
camera_x = 605 / 2
camera_y = 570 / 2
dragging = False
follow_robot = False
BASE_SCALE = scale
MAP_WIDTH_M = map_width * cell
MAP_HEIGHT_M = map_height * cell



# Load robot image
robot_img = pygame.image.load(
    str(HERE / "assets" / "robot.png")
).convert_alpha()

# Resize robot for visibility
robot_size = 50

robot_img = pygame.transform.smoothscale(
    robot_img,
    (robot_size, robot_size)
)

def world_to_screen(x, y):
    pixels_per_meter = BASE_SCALE * zoom / cell
    px = WIDTH / 2 + (x - camera_x) * pixels_per_meter
    py = HEIGHT / 2 - (y - camera_y) * pixels_per_meter
    return int(px), int(py)

def draw_map():

    pixels_per_meter = BASE_SCALE * zoom / cell

    # Visible world boundaries
    left = camera_x - WIDTH / (2 * pixels_per_meter)
    right = camera_x + WIDTH / (2 * pixels_per_meter)

    bottom = camera_y - HEIGHT / (2 * pixels_per_meter)
    top = camera_y + HEIGHT / (2 * pixels_per_meter)

    # Convert world boundaries to map pixels
    x0 = max(0, int(np.floor(left / cell)))
    x1 = min(map_width, int(np.ceil(right / cell)))

    y0 = max(0, int(np.floor(map_height - top / cell)))
    y1 = min(map_height, int(np.ceil(map_height - bottom / cell)))

    if x1 <= x0 or y1 <= y0:
        return

    # Crop the original high-resolution map
    region = pygame.Rect(
        x0,
        y0,
        x1 - x0,
        y1 - y0
    )

    cropped_map = campus_map.subsurface(region)

    # Scale only the visible portion
    new_width = max(1, round((x1 - x0) * BASE_SCALE * zoom))
    new_height = max(1, round((y1 - y0) * BASE_SCALE * zoom))

    visible_map = pygame.transform.smoothscale(
        cropped_map,
        (new_width, new_height)
    )

    # Calculate screen position
    world_x = x0 * cell
    world_y = MAP_HEIGHT_M - y0 * cell

    screen_pos = world_to_screen(world_x, world_y)

    screen.blit(visible_map, screen_pos)


# Load building entrances
entrances = cg.load_entrances()

# Use a building entrance as the starting position
start = entrances[0]

x, y = start["delivery_xy"]
theta = np.pi / 2

v = 0.0
omega = 0.0
V_MAX = 1.2
OMEGA_MAX = 1.5

print("Starting building:", start["building"])
print("Robot position:", x, y)


# Main simulation loop
running = True

while running:
    dt = clock.tick(60) / 1000.0

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        # Mouse wheel zoom
        elif event.type == pygame.MOUSEWHEEL:

            zoom *= 1.2 ** event.y

            zoom = np.clip(
                zoom,
                MIN_ZOOM,
                MAX_ZOOM
            )

        # Start dragging
        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:
                dragging = True
                follow_robot = False

        # Stop dragging
        elif event.type == pygame.MOUSEBUTTONUP:

            if event.button == 1:
                dragging = False

        # Pan camera
        elif event.type == pygame.MOUSEMOTION:

            if dragging:

                dx, dy = event.rel

                pixels_per_meter = BASE_SCALE * zoom / cell

                camera_x -= dx / pixels_per_meter
                camera_y += dy / pixels_per_meter

        # Keyboard camera controls
        elif event.type == pygame.KEYDOWN:

            if event.key == pygame.K_f:
                follow_robot = not follow_robot

            if event.key == pygame.K_r:
                zoom = 1.0
                camera_x = MAP_WIDTH_M / 2
                camera_y = MAP_HEIGHT_M / 2
                follow_robot = False

    # Keyboard controls
    keys = pygame.key.get_pressed()
    v = 0.0
    omega = 0.0
    if keys[pygame.K_UP]:
        v = V_MAX
    if keys[pygame.K_DOWN]:
        v = -V_MAX
    if keys[pygame.K_LEFT]:
        omega = OMEGA_MAX
    if keys[pygame.K_RIGHT]:
        omega = -OMEGA_MAX

    
    # Differential-drive motion
    x += v * np.cos(theta) * dt
    y += v * np.sin(theta) * dt
    theta += omega * dt
    # Keep theta between -pi and pi
    theta = (theta + np.pi) % (2 * np.pi) - np.pi

    # Follow robot
    if follow_robot:
        camera_x = x
        camera_y = y

    screen.fill((38, 52, 44))
    draw_map()

    # Convert robot position to screen coordinates
    robot_px = world_to_screen(x, y)
    # Draw sensor range
    sensor_radius = int((8.0 / cell) * BASE_SCALE * zoom)
    pygame.draw.circle(
        screen,
        (232, 131, 58),
        robot_px,
        sensor_radius,
        1
    )

    # Rotate robot according to heading
    rotated_robot = pygame.transform.rotate(
        robot_img,
        np.degrees(theta)
    )

    # Center robot image at its position
    robot_rect = rotated_robot.get_rect(
        center=robot_px
    )

    # Draw robot
    screen.blit(rotated_robot, robot_rect)

    pygame.display.flip()

    

pygame.quit()