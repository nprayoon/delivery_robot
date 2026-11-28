import pygame
import numpy as np
import campus_grid as cg
from pathlib import Path

from simulate import _background
HERE = Path(__file__).resolve().parent

pygame.init()

# Detect laptop screen resolution
display_info = pygame.display.Info()

WIDTH = display_info.current_w
HEIGHT = display_info.current_h

# Fullscreen display
screen = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.FULLSCREEN
)

# Layout settings
MARGIN = 15
GAP = 15
TITLE_HEIGHT = 35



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


# Original map dimensions
map_width = campus_map.get_width()
map_height = campus_map.get_height()
# Available display space
available_width = WIDTH - 2 * MARGIN - GAP
available_height = HEIGHT - 2 * MARGIN - TITLE_HEIGHT
# Preserve campus map aspect ratio
map_aspect = map_width / map_height
# Allocate space for both views
MAIN_HEIGHT = min(
    available_height,
    int(available_width / (map_aspect + 0.6))
)

MAIN_WIDTH = int(MAIN_HEIGHT * map_aspect)
# Square robot-following panel
FOLLOW_SIZE = min(
    available_width - MAIN_WIDTH,
    available_height
)

# Panel positions
MAIN_X = MARGIN
MAIN_Y = MARGIN + TITLE_HEIGHT

FOLLOW_X = MAIN_X + MAIN_WIDTH + GAP
FOLLOW_Y = MAIN_Y

# Base map scale
scale = min(
    MAIN_WIDTH / map_width,
    MAIN_HEIGHT / map_height
)

# Camera settings
zoom = 1.0

MIN_ZOOM = 1.0
MAX_ZOOM = 20.0

BASE_SCALE = scale

MAP_WIDTH_M = map_width * cell
MAP_HEIGHT_M = map_height * cell

# Main camera starts at center of campus
camera_x = MAP_WIDTH_M / 2
camera_y = MAP_HEIGHT_M / 2

dragging = False
follow_robot = False

# Local camera field of view
FOLLOW_VIEW_M = 30.0

follow_zoom = FOLLOW_SIZE * cell / (
    FOLLOW_VIEW_M * BASE_SCALE
)


# Load original robot image
robot_img = pygame.image.load(
    str(HERE / "assets" / "robot.png")
).convert_alpha()

# Robot visualization settings

FOLLOW_ROBOT_SIZE = 30
MAIN_ROBOT_SIZE = 0.8 * FOLLOW_ROBOT_SIZE
ROBOT_DIAMETER = 0.7
ROBOT_RADIUS = 1.1 

def world_to_screen(
    x, y,
    cam_x, cam_y,
    cam_zoom,
    panel_width,
    panel_height
):

    pixels_per_meter = BASE_SCALE * cam_zoom / cell

    px = panel_width / 2 + (x - cam_x) * pixels_per_meter

    py = panel_height / 2 - (y - cam_y) * pixels_per_meter

    return int(px), int(py)

def draw_map(surface, cam_x, cam_y, cam_zoom):

    panel_width = surface.get_width()
    panel_height = surface.get_height()

    pixels_per_meter = BASE_SCALE * cam_zoom / cell

    # Visible world boundaries
    left = cam_x - panel_width / (2 * pixels_per_meter)
    right = cam_x + panel_width / (2 * pixels_per_meter)

    bottom = cam_y - panel_height / (2 * pixels_per_meter)
    top = cam_y + panel_height / (2 * pixels_per_meter)

    # Convert world boundaries to map pixels
    x0 = max(0, int(np.floor(left / cell)))
    x1 = min(map_width, int(np.ceil(right / cell)))

    y0 = max(0, int(np.floor(map_height - top / cell)))
    y1 = min(map_height, int(np.ceil(map_height - bottom / cell)))

    if x1 <= x0 or y1 <= y0:
        return

    # Crop original high-resolution map
    region = pygame.Rect(
        x0,
        y0,
        x1 - x0,
        y1 - y0
    )

    cropped_map = campus_map.subsurface(region)

    # Scale only the visible portion
    new_width = max(
        1, round((x1 - x0) * BASE_SCALE * cam_zoom)
    )

    new_height = max(
        1, round((y1 - y0) * BASE_SCALE * cam_zoom)
    )

    visible_map = pygame.transform.smoothscale(
        cropped_map,
        (new_width, new_height)
    )

    # Calculate world position of cropped map
    world_x = x0 * cell
    world_y = MAP_HEIGHT_M - y0 * cell

    # Convert to panel coordinates
    screen_pos = world_to_screen(
        world_x,
        world_y,
        cam_x,
        cam_y,
        cam_zoom,
        panel_width,
        panel_height
    )

    surface.blit(visible_map, screen_pos)

def draw_robot(surface, cam_x, cam_y, cam_zoom):

    panel_width = surface.get_width()
    panel_height = surface.get_height()

    pixels_per_meter = BASE_SCALE * cam_zoom / cell

    # Convert robot position to panel coordinates
    robot_px = world_to_screen(
        x, y,
        cam_x, cam_y,
        cam_zoom,
        panel_width,
        panel_height
    )

    # Draw sensor range
    sensor_radius = max(
        1, int(8.0 * pixels_per_meter)
    )

    pygame.draw.circle(
        surface,
        (232, 131, 58),
        robot_px,
        sensor_radius,
        1
    )

     # Determine robot display size
    if surface is main_panel:
        robot_size = MAIN_ROBOT_SIZE
    else:
        robot_size = FOLLOW_ROBOT_SIZE


    # Resize robot image
    scaled_robot = pygame.transform.smoothscale(
        robot_img,
        (robot_size, robot_size)
    )

    # Rotate robot according to heading
    rotated_robot = pygame.transform.rotate(
        scaled_robot,
        np.degrees(theta)
    )

    robot_rect = rotated_robot.get_rect(
        center=robot_px
    )

    # Draw collision footprint only in robot-following view
    if surface is follow_panel:

        collision_radius = max(
            1, round(ROBOT_RADIUS * pixels_per_meter)
        )

        pygame.draw.circle(
            surface,
            (255, 60, 60),
            robot_px,
            collision_radius,
            2
        )

    # Draw robot on top of collision footprint
    surface.blit(rotated_robot, robot_rect)


def draw_button(rect, label):

    mouse_pos = pygame.mouse.get_pos()

    # Highlight button when hovered over
    if rect.collidepoint(mouse_pos):
        color = (85, 105, 92)
    else:
        color = (55, 70, 61)

    pygame.draw.rect(
        screen,
        color,
        rect,
        border_radius=5
    )

    text = info_value_font.render(
        label,
        True,
        (255, 255, 255)
    )

    text_rect = text.get_rect(
        center=rect.center
    )

    screen.blit(text, text_rect)

def draw_information():

    white = (255, 255, 255)
    gray = (170, 185, 175)
    orange = (232, 131, 58)
    divider_color = (70, 85, 77)

    # Simulation information title
    title = info_title_font.render(
        "Simulation Information",
        True,
        white
    )

    screen.blit(title, (INFO_X, INFO_Y))

    # Divider
    pygame.draw.line(
        screen,
        divider_color,
        (INFO_X, INFO_Y + 28),
        (INFO_X + INFO_WIDTH, INFO_Y + 28),
        1
    )

    # Format elapsed time
    minutes = int(elapsed_time) // 60
    seconds = int(elapsed_time) % 60

    # Simulation metrics
    metrics = [
        ("Elapsed Time", f"{minutes:02d}:{seconds:02d}"),
        ("Robot Speed", f"{abs(v):.2f} m/s"),
        ("Distance Traveled", f"{distance_traveled:.2f} m"),
        ("Heading", f"{np.degrees(theta) % 360:.1f}°")
    ]

    # Two-column layout
    column_width = INFO_WIDTH // 2
    row_height = 55

    for i, (label, value) in enumerate(metrics):

        column = i % 2
        row = i // 2

        text_x = INFO_X + column * column_width
        text_y = INFO_Y + 38 + row * row_height

        label_text = info_label_font.render(
            label,
            True,
            gray
        )

        value_text = info_value_font.render(
            value,
            True,
            orange if label == "Robot Speed" else white
        )

        screen.blit(label_text, (text_x, text_y))
        screen.blit(value_text, (text_x, text_y + 18))

    # Divider before simulation controls
    pygame.draw.line(
        screen,
        divider_color,
        (INFO_X, INFO_Y + 150),
        (INFO_X + INFO_WIDTH, INFO_Y + 150),
        1
    )

    # Simulation controls title
    controls_title = info_title_font.render(
        "Simulation Controls",
        True,
        white
    )

    screen.blit(
        controls_title,
        (INFO_X, INFO_Y + 160)
    )

    # Pedestrian count label
    pedestrian_label = info_label_font.render(
        "Number of Pedestrians",
        True,
        gray
    )

    screen.blit(
        pedestrian_label,
        (INFO_X, INFO_Y + 202)
    )

    # Pedestrian count buttons
    draw_button(minus_button, "-")
    draw_button(plus_button, "+")

    # Display selected pedestrian count
    count_text = info_value_font.render(
        str(NUM_PEDESTRIANS),
        True,
        white
    )

    count_rect = count_text.get_rect(
        center=(
            (minus_button.right + plus_button.left) // 2,
            minus_button.centery
        )
    )

    screen.blit(count_text, count_rect)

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

# Simulation metrics
elapsed_time = 0.0
distance_traveled = 0.0
# Pedestrian settings
NUM_PEDESTRIANS = 20
MIN_PEDESTRIANS = 0
MAX_PEDESTRIANS = 100
PEDESTRIAN_STEP = 5
PEDESTRIAN_SPEED = 0.0

# Simulation metrics
elapsed_time = 0.0
distance_traveled = 0.0
robot_status = "Idle"

print("Starting building:", start["building"])
print("Robot position:", x, y)

# Main campus map panel
main_panel = pygame.Surface(
    (MAIN_WIDTH, MAIN_HEIGHT)
).convert()

# Square robot-following panel
follow_panel = pygame.Surface(
    (FOLLOW_SIZE, FOLLOW_SIZE)
).convert()

# Main panel interaction boundaries
main_rect = pygame.Rect(
    MAIN_X,
    MAIN_Y,
    MAIN_WIDTH,
    MAIN_HEIGHT
)

# Font for panel titles
font = pygame.font.SysFont("Arial", 20)
# Information panel fonts
info_title_font = pygame.font.SysFont("Arial", 20, bold=True)
info_label_font = pygame.font.SysFont("Arial", 15)
info_value_font = pygame.font.SysFont("Arial", 22, bold=True)

# Information panel position
INFO_X = FOLLOW_X
INFO_Y = FOLLOW_Y + FOLLOW_SIZE + 15
INFO_WIDTH = FOLLOW_SIZE

# Pedestrian control buttons
BUTTON_SIZE = 30
button_y = INFO_Y + 195

minus_button = pygame.Rect(
    INFO_X + INFO_WIDTH - 120,
    button_y,
    BUTTON_SIZE,
    BUTTON_SIZE
)

plus_button = pygame.Rect(
    INFO_X + INFO_WIDTH - 30,
    button_y,
    BUTTON_SIZE,
    BUTTON_SIZE
)


# Main simulation loop
running = True

while running:
    dt = clock.tick(60) / 1000.0
    elapsed_time += dt

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        # Mouse wheel zoom
        elif event.type == pygame.MOUSEWHEEL:

            if main_rect.collidepoint(
                pygame.mouse.get_pos()
            ):

                zoom *= 1.2 ** event.y

                zoom = np.clip(
                    zoom,
                    MIN_ZOOM,
                    MAX_ZOOM
                )

        # Start dragging
        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:

                # Decrease pedestrian count
                if minus_button.collidepoint(event.pos):

                    NUM_PEDESTRIANS = max(
                        MIN_PEDESTRIANS,
                        NUM_PEDESTRIANS - PEDESTRIAN_STEP
                    )

                # Increase pedestrian count
                elif plus_button.collidepoint(event.pos):

                    NUM_PEDESTRIANS = min(
                        MAX_PEDESTRIANS,
                        NUM_PEDESTRIANS + PEDESTRIAN_STEP
                    )

                # Drag campus map
                elif main_rect.collidepoint(event.pos):

                    dragging = True
                    follow_robot = False
                    
        # Stop dragging
        elif event.type == pygame.MOUSEBUTTONUP:

            if event.button == 1:
                dragging = False

        # Pan main camera
        elif event.type == pygame.MOUSEMOTION:

            if dragging:

                dx, dy = event.rel

                pixels_per_meter = BASE_SCALE * zoom / cell

                camera_x -= dx / pixels_per_meter
                camera_y += dy / pixels_per_meter

        # Keyboard camera controls
        elif event.type == pygame.KEYDOWN:

            # Exit fullscreen
            if event.key == pygame.K_ESCAPE:
                running = False

            # Toggle main camera following
            if event.key == pygame.K_f:
                follow_robot = not follow_robot

            # Reset main camera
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

    
    # Store previous robot position
    previous_x = x
    previous_y = y

    # Differential-drive motion
    x += v * np.cos(theta) * dt
    y += v * np.sin(theta) * dt
    theta += omega * dt

    # Track distance traveled
    distance_traveled += np.hypot(
        x - previous_x,
        y - previous_y
    )


    # Keep theta between -pi and pi
    theta = (theta + np.pi) % (2 * np.pi) - np.pi

    # Update robot status
    if v > 0:
        robot_status = "Moving forward"
    elif v < 0:
        robot_status = "Reversing"
    elif omega != 0:
        robot_status = "Rotating"
    else:
        robot_status = "Idle"

    # Follow robot
    if follow_robot:
        camera_x = x
        camera_y = y

    # Clear both panels
    main_panel.fill((38, 52, 44))
    follow_panel.fill((38, 52, 44))

    # Draw main campus map
    draw_map(
        main_panel,
        camera_x,
        camera_y,
        zoom
    )

    draw_robot(
        main_panel,
        camera_x,
        camera_y,
        zoom
    )

    # Draw robot-following camera
    draw_map(
        follow_panel,
        x,
        y,
        follow_zoom
    )

    draw_robot(
        follow_panel,
        x,
        y,
        follow_zoom
    )

    # Clear entire screen
    screen.fill((23, 31, 27))

    # Display both panels
    screen.blit(
        main_panel,
        (MAIN_X, MAIN_Y)
    )

    screen.blit(
        follow_panel,
        (FOLLOW_X, FOLLOW_Y)
    )

    # Panel titles
    main_title = font.render(
        "Campus Map",
        True,
        (255, 255, 255)
    )

    follow_title = font.render(
        "Robot Following View",
        True,
        (255, 255, 255)
    )

    screen.blit(
        main_title,
        (MAIN_X, MARGIN)
    )

    screen.blit(
        follow_title,
        (FOLLOW_X, MARGIN)
    )
   
    # Draw information and controls
    draw_information()
    pygame.display.flip()

    

pygame.quit()