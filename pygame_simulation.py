import pygame
import numpy as np
import campus_grid as cg
from pathlib import Path

from simulate import _background
from robot_model import Robot, V_MAX, OMEGA_MAX, ROBOT_RADIUS
from collision import CollisionChecker
from controller import PurePursuit
from route_smoothing import RouteSmoother
from pedestrians import Crowd, PED_RADIUS
from local_planner import LocalPlanner, PED_BUFFER, PREDICTION_TIME

import csv
import matplotlib.pyplot as plt
from datetime import datetime
import sys
import os

HERE = Path(__file__).resolve().parent

# Command line:
#   python pygame_simulation.py --from "Cohon University Center" --to "Warner Hall"
#   python pygame_simulation.py --batch            (7 scenarios, no window)
import argparse
_parser = argparse.ArgumentParser(description="CMU delivery robot simulation")
_parser.add_argument("--from", dest="pickup", default=None,
                     help='pickup building (default: "Cohon University Center")')
_parser.add_argument("--to", dest="dropoff", default=None,
                     help='drop-off building (default: "Baker Hall"; '
                          '"Warner Hall" in batch mode)')
_parser.add_argument("--batch", action="store_true",
                     help="run the 7 evaluation scenarios without a window")
_parser.add_argument("--standing", action="store_true",
                     help="pedestrians start standing still (default: walking; P toggles)")
ARGS = _parser.parse_args()

# Batch evaluation settings
BATCH_MODE = ARGS.batch
BATCH_DT = 0.05
BATCH_TIMEOUT = 400.0

BATCH_OUTPUT_DIR = HERE / "results" / (
    "batch_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

BATCH_PICKUP = ARGS.pickup or "Cohon University Center"
BATCH_DROPOFF = ARGS.dropoff or "Warner Hall"

BATCH_SCENARIOS = [
    (0, False),
    (10, False),
    (20, False),
    (50, False),
    (10, True),
    (20, True),
    (50, True)
]

batch_index = 0

if BATCH_MODE:
    os.environ["SDL_VIDEODRIVER"] = "dummy"

pygame.init()

# Detect laptop screen resolution
if BATCH_MODE:
    WIDTH, HEIGHT = 1920, 1080
else:
    display_info = pygame.display.Info()
    WIDTH = display_info.current_w
    HEIGHT = display_info.current_h

# Fullscreen display
if BATCH_MODE:
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
else:
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.FULLSCREEN)

# Layout settings
MARGIN = 15
GAP = 15
TITLE_HEIGHT = 35




pygame.display.set_caption("CMU Delivery Robot Simulation")

clock = pygame.time.Clock()

# Load campus map
gt, meta = cg.load_campus_grid()
collision_checker = CollisionChecker(gt)
route_smoother = RouteSmoother(gt)          # straightens A*'s grid staircase
# Load campus elevation data
elev, elev_res = cg.load_elevation()

rgb, cell = _background(gt, cg.DEFAULT_MAP, step=1)
map_rgb = rgb       # map picture with row 0 = south, for the saved path images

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
FOLLOW_SIZE = min(FOLLOW_SIZE, HEIGHT - 470)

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
selected_pedestrian = None

# Local camera field of view
FOLLOW_VIEW_M = 12.0     # meters across; close enough to see the robot at true size

follow_zoom = FOLLOW_SIZE * cell / (
    FOLLOW_VIEW_M * BASE_SCALE
)


# Load original robot image
robot_img = pygame.image.load(
    str(HERE / "assets" / "robot.png")
).convert_alpha()

# Robot visualization settings

FOLLOW_ROBOT_SIZE = 30
MAIN_ROBOT_SIZE = round(0.8 * FOLLOW_ROBOT_SIZE)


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

def screen_to_world(
    px, py,
    cam_x, cam_y,
    cam_zoom,
    panel_width,
    panel_height
):

    pixels_per_meter = BASE_SCALE * cam_zoom / cell

    world_x = cam_x + (
        px - panel_width / 2
    ) / pixels_per_meter

    world_y = cam_y - (
        py - panel_height / 2
    ) / pixels_per_meter

    return np.array([world_x, world_y])

def mouse_to_world(position):
    if main_rect.collidepoint(position):
        return screen_to_world(
            position[0] - MAIN_X, position[1] - MAIN_Y,
            camera_x, camera_y, zoom, MAIN_WIDTH, MAIN_HEIGHT
        )

    elif follow_rect.collidepoint(position):
        return screen_to_world(
            position[0] - FOLLOW_X, position[1] - FOLLOW_Y,
            x, y, follow_zoom, FOLLOW_SIZE, FOLLOW_SIZE
        )

    return None

def find_pedestrian(position, selection_radius):

    if len(crowd) == 0:
        return None

    distances = np.linalg.norm(
        crowd.pos - position,
        axis=1
    )

    nearest = np.argmin(distances)

    if distances[nearest] <= selection_radius:
        return int(nearest)

    return None

def valid_pedestrian_position(position):

    # Check walkable ground
    if pedestrian_collision_checker.is_collision(
        position[0],
        position[1],
        radius=PED_RADIUS
    ):
        return False

    # Prevent placement inside the robot
    distance = np.linalg.norm(
        position - robot.pos
    )

    if distance <= ROBOT_RADIUS + PED_RADIUS:
        return False

    return True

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

def draw_route(surface, cam_x, cam_y, cam_zoom):

    panel_width = surface.get_width()
    panel_height = surface.get_height()

    points = []

    # Convert route waypoints to screen coordinates
    for point in route:

        point_px = world_to_screen(
            point[0],
            point[1],
            cam_x,
            cam_y,
            cam_zoom,
            panel_width,
            panel_height
        )

        points.append(point_px)

    # Different line widths for each view
    if surface is main_panel:
        line_width = 4
    else:
        line_width = 2

    # Draw planned route
    if len(points) > 1:

        pygame.draw.lines(
            surface,
            (65, 160, 255),
            False,
            points,
            line_width
        )

    # Draw start and destination
    if points:

        pygame.draw.circle(
            surface,
            (50, 200, 100),
            points[0],
            6
        )

        pygame.draw.circle(
            surface,
            (255, 70, 70),
            points[-1],
            6
        )

def print_performance_summary():
    efficiency = initial_route_length / distance_traveled * 100 if delivery_completed and distance_traveled > 0 else None
    final_error = np.linalg.norm(robot.pos - destination)
    entrance_error = np.linalg.norm(robot.pos - goal["delivery_xy"])

    print("\n========== DELIVERY PERFORMANCE ==========")
    print(f"Pickup: {start['building']}")
    print(f"Drop-off: {goal['building']}")
    print(f"Delivery successful: {delivery_completed}")
    print(f"Trial duration: {delivery_time:.2f} s")
    print(f"Initial planned distance: {initial_route_length:.2f} m")
    print(f"Actual distance traveled: {distance_traveled:.2f} m")
    
    if efficiency is not None:
        print(f"Path efficiency: {efficiency:.2f}%")
    else:
        print("Path efficiency: N/A")


    print(f"Collision attempts: {collision_attempts}")
    print(f"Near misses: {near_misses}")

    if np.isfinite(min_pedestrian_clearance):
        print(f"Minimum pedestrian clearance: {min_pedestrian_clearance:.3f} m")
    else:
        print("Minimum pedestrian clearance: N/A")

    print(f"Stopped time: {stopped_time:.2f} s")
    print(f"Successful replans: {replan_count}")
    print(f"Failed replans: {replan_failures}")
    print(f"Final position error: {final_error:.3f} m")
    print(f"Building entrance error: {entrance_error:.3f} m")
    print("==========================================\n")

def save_path_image(out_path):
    """Save a picture of the delivery: the route A* first planned, the route
    being followed at the end (if it was replanned), where the robot actually
    drove, and where the pedestrians are."""

    driven = np.asarray(path_history) if len(path_history) else robot.pos[None]
    shown = np.vstack([initial_route, route, driven])
    lo = np.maximum(shown.min(axis=0) - 20.0, 0.0)
    hi = shown.max(axis=0) + 20.0

    # Crop the map picture to that area (row 0 = south)
    H, W = map_rgb.shape[:2]
    c0, c1 = int(lo[0] / cell), min(W, int(np.ceil(hi[0] / cell)))
    r0, r1 = int(lo[1] / cell), min(H, int(np.ceil(hi[1] / cell)))
    crop = map_rgb[r0:r1, c0:c1]

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(crop, origin="lower", interpolation="nearest",
              extent=[c0 * cell, c1 * cell, r0 * cell, r1 * cell])

    # Driven path wide underneath, planned routes thin on top, so both show
    # even where the robot followed the route closely
    ax.plot(*driven.T, color="#E8833A", lw=5, alpha=0.85, label="path the robot drove")
    ax.plot(*initial_route.T, color="#2F6FB0", lw=1.6, ls="--", label="route as first planned")
    if len(route) != len(initial_route) or not np.allclose(route, initial_route):
        ax.plot(*route.T, color="#14213D", lw=1.6, ls=":", label="route at the end (replanned)")

    if len(crowd):
        ax.scatter(*crowd.pos.T, s=14, color="#9B41D2", edgecolors="black",
                   linewidths=0.5, zorder=4, label=f"pedestrians ({len(crowd)}) at the end")

    ax.plot(*initial_route[0], "o", color="#2BB673", ms=11, mec="white", mew=1.5,
            label=f"pickup: {start['building']}")
    ax.plot(*destination, "*", color="#E63946", ms=18, mec="white", mew=1,
            label=f"drop-off: {goal['building']}")
    ax.plot(*robot.pos, "s", color="#E8833A", ms=8, mec="black", mew=1, label="robot at the end")

    outcome = (f"delivered in {delivery_time:.0f} s" if delivery_completed
               else f"not delivered ({elapsed_time:.0f} s)")
    ax.set_title(f"{start['building']} to {goal['building']}: {outcome}, "
                 f"{distance_traveled:.0f} m driven")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False,
              fontsize=9)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_performance_results():
    global results_saved
    
    if results_saved:
        return
    
    if BATCH_MODE:
        output_dir = BATCH_OUTPUT_DIR
    else:
        output_dir = HERE / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save simulation history
    csv_path = output_dir / f"delivery_{timestamp}.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Time (s)", "Distance Traveled (m)", "Speed (m/s)", "Remaining Distance (m)"])
        writer.writerows(zip(time_history, distance_history, speed_history, remaining_distance_history))

    # Generate performance graphs
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    axes[0].plot(time_history, remaining_distance_history, color="royalblue")
    axes[0].set_title("Remaining Distance vs. Time")
    axes[0].set_ylabel("Remaining Distance (m)")

    axes[1].plot(time_history, speed_history, color="darkorange")
    axes[1].set_title("Robot Speed vs. Time")
    axes[1].set_ylabel("Speed (m/s)")

    axes[2].plot(time_history, distance_history, color="seagreen")
    axes[2].set_title("Distance Traveled vs. Time")
    axes[2].set_ylabel("Distance Traveled (m)")

    for ax in axes:
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"{start['building']} to {goal['building']}", fontsize=14)
    fig.tight_layout()

    graph_path = output_dir / f"delivery_{timestamp}.png"
    fig.savefig(graph_path, dpi=200)
    plt.close(fig)

    # Picture of the route and the path driven
    path_image = output_dir / f"delivery_{timestamp}_path.png"
    save_path_image(path_image)

    print("Performance data saved:", csv_path)
    print("Performance graphs saved:", graph_path)
    print("Path picture saved:", path_image)

    # Save overall delivery performance
    summary_path = output_dir / "delivery_summary.csv"
    write_header = not summary_path.exists()

    efficiency = initial_route_length / distance_traveled * 100 if delivery_completed and distance_traveled > 0 else None
    final_error = np.linalg.norm(robot.pos - destination)
    entrance_error = np.linalg.norm(robot.pos - goal["delivery_xy"])
    min_clearance = min_pedestrian_clearance if np.isfinite(min_pedestrian_clearance) else None

    with open(summary_path, "a", newline="") as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow([
                "Timestamp", "Pickup", "Drop-off", "Pedestrians",
                "Moving Pedestrians", "Success", "Delivery Time (s)",
                "Planned Distance (m)", "Actual Distance (m)",
                "Path Efficiency (%)", "Collision Attempts", "Near Misses",
                "Minimum Clearance (m)", "Stopped Time (s)",
                "Successful Replans", "Failed Replans",
                "Final Error (m)", "Entrance Error (m)"
            ])

        writer.writerow([
            timestamp, start["building"], goal["building"], len(crowd),
            moving_pedestrians, delivery_completed, delivery_time,
            initial_route_length, distance_traveled,
            efficiency, collision_attempts, near_misses,
            min_clearance, stopped_time,
            replan_count, replan_failures,
            final_error, entrance_error
        ])
    results_saved = True
    print("Performance summary saved:", summary_path)

def start_delivery(pickup, dropoff):
    global paused
    global route, route_length, robot, controller, crowd
    global start, goal, destination, autonomous
    global elapsed_time, distance_traveled, robot_status
    global stuck_time, last_replan_time, replan_count, replan_failures
    global cached_v_cmd, cached_omega_cmd, local_plan_timer
    global pedestrian_collision_checker, selected_pedestrian
    global x, y, theta, v, omega, blocked
    global NUM_PEDESTRIANS
    global pedestrian_blocked, static_blocked
    global initial_route_length, collision_attempts, near_misses
    global min_pedestrian_clearance, stopped_time
    global previous_blocked, previous_near_miss
    global delivery_completed, delivery_time
    global time_history, distance_history, speed_history, remaining_distance_history
    global path_history, initial_route
    global results_saved

    if pickup == dropoff:
        print("Pickup and drop-off must be different buildings.")
        return False

    # Generate new delivery route
    try:
        new_start = cg.find_entrance(entrances, pickup)
        new_goal = cg.find_entrance(entrances, dropoff, near_xy=new_start["delivery_xy"])

        new_route = cg.plan_route(
            gt, new_start["delivery_xy"], new_goal["delivery_xy"],
            step_m=PLANNING_STEP, elevation=elev, elev_res=elev_res
        )

        if new_route is None or len(new_route) < 2:
            print("No valid delivery route found.")
            return False

        if collision_checker.is_collision(*new_route[0]):
            print("Starting position is blocked.")
            return False

        # Prepare pedestrians for the new route
        speed_range = (PEDESTRIAN_MIN_SPEED, PEDESTRIAN_MAX_SPEED) if moving_pedestrians else (0.0, 0.0)
        new_crowd = Crowd(gt, new_route, NUM_PEDESTRIANS, speed=speed_range, seed=0)

    except (RuntimeError, ValueError) as error:
        print("Delivery planning failed:", error)
        return False

    # Update delivery route
    start, goal = new_start, new_goal
    route = route_smoother.smooth(new_route)
    destination = route[-1].copy()
    route_length = np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1))

    # Initialize robot
    direction = route[1] - route[0]
    initial_theta = np.arctan2(direction[1], direction[0])

    robot = Robot(route[0][0], route[0][1], initial_theta)
    controller = PurePursuit(route, line_clear=route_smoother.body_clear)

    # Clear previous motion trajectories
    local_planner.trajectories = []
    local_planner.best_trajectory = None

    # Update robot visualization state
    x, y = robot.pos
    theta, v, omega = robot.theta, robot.v, robot.omega

    # Reset pedestrians
    crowd = new_crowd
    pedestrian_collision_checker = CollisionChecker(crowd.grid)
    selected_pedestrian = None
    NUM_PEDESTRIANS = len(crowd)

    # Reset simulation metrics
    elapsed_time = 0.0
    distance_traveled = 0.0
    stuck_time = 0.0
    last_replan_time = -REPLAN_INTERVAL
    replan_count = 0
    replan_failures = 0

    # Reset performance evaluation
    initial_route_length = route_length
    collision_attempts = 0
    near_misses = 0
    min_pedestrian_clearance = np.inf
    stopped_time = 0.0

    previous_blocked = False
    previous_near_miss = False

    delivery_completed = False
    delivery_time = None
    results_saved = False

    time_history = []
    distance_history = []
    speed_history = []
    remaining_distance_history = []
    path_history = []                 # where the robot actually drove
    initial_route = route.copy()      # the route as first planned

    # Reset motion commands
    cached_v_cmd = 0.0
    cached_omega_cmd = 0.0
    local_plan_timer = LOCAL_PLAN_INTERVAL

    blocked = False
    pedestrian_blocked = False
    static_blocked = False

    autonomous = True
    paused = False
    robot_status = "Autonomous"


    print("New delivery:", pickup, "->", dropoff)
    print("Route length:", round(route_length, 2), "meters")

    return True
paused = False

def start_batch_trial(index):
    global NUM_PEDESTRIANS, moving_pedestrians

    NUM_PEDESTRIANS, moving_pedestrians = BATCH_SCENARIOS[index]

    print(f"\n========== EXPERIMENT {index + 1}/{len(BATCH_SCENARIOS)} ==========")
    print(f"Pedestrians: {NUM_PEDESTRIANS}")
    print(f"Moving pedestrians: {moving_pedestrians}")

    return start_delivery(BATCH_PICKUP, BATCH_DROPOFF)

NO_BACKTRACK_M = 15.0      # m of sidewalk just driven that a replan may not use
BACKTRACK_ANGLE = np.radians(100)   # a new route starting this far from "ahead" turns back


def route_behind(robot):
    """Points covering the sidewalk the robot just drove along (from 1.5 m to
    NO_BACKTRACK_M behind it on the current route), across the path's width,
    so A* treats it as blocked and can't plan a route back the way it came."""
    s = controller.progress_arc()
    behind = np.arange(max(s - NO_BACKTRACK_M, 0.0), s - 1.5, 0.5)
    if len(behind) == 0:
        return np.empty((0, 2))
    pts = controller.points_at(behind)
    # Direction of the route at each point, to spread points across the path
    ahead = controller.points_at(behind + 0.5)
    d = ahead - pts
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    side = np.c_[-d[:, 1], d[:, 0]]
    return np.vstack([pts + k * side for k in (-1.6, -0.8, 0.0, 0.8, 1.6)])


def turns_back(robot, new_route):
    """True if new_route starts by heading back the way the robot came."""
    s = controller.progress_arc()
    forward = controller.points_at(np.array([s + 2.0]))[0] - controller.points_at(np.array([s]))[0]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(new_route, axis=0), axis=1))]
    k = min(np.searchsorted(arc, 3.0), len(new_route) - 1)
    first = new_route[k] - robot.pos
    if np.linalg.norm(forward) < 1e-6 or np.linalg.norm(first) < 1e-6:
        return False
    cos = forward @ first / (np.linalg.norm(forward) * np.linalg.norm(first))
    return cos < np.cos(BACKTRACK_ANGLE)


def replan_route(robot, obstacles):
    """New route to the destination around the people seen (obstacles).

    People are a cost, not walls: the route avoids them when there is room
    and squeezes past when there isn't, so a crowd never closes the sidewalk.
    Only the stretch just driven is a wall, so the route never turns back."""
    obstacle_radius = ROBOT_RADIUS + PED_RADIUS + PED_BUFFER

    try:
        new_route = cg.plan_route(
            gt, robot.pos, destination,
            step_m=PLANNING_STEP,
            elevation=elev, elev_res=elev_res,
            obstacles=route_behind(robot),
            obstacle_radius=obstacle_radius,
            people=np.asarray(obstacles).reshape(-1, 2)
        )

        if new_route is None or len(new_route) < 2:
            return None

        # Ensure the destination has not changed
        if np.linalg.norm(new_route[-1] - destination) > PLANNING_STEP:
            return None

        # Still heads back the way it came (e.g. around the blocked stretch):
        # don't take it; the robot waits and tries again instead
        if turns_back(robot, new_route):
            print("Replan rejected: it would turn back")
            return None

        return new_route

    except RuntimeError:
        return None
    

def draw_trajectories(surface, cam_x, cam_y, cam_zoom):

    if not autonomous:
        return

    panel_width = surface.get_width()
    panel_height = surface.get_height()

    for trajectory, safe in local_planner.trajectories:

        points = [
            world_to_screen(
                point[0],
                point[1],
                cam_x,
                cam_y,
                cam_zoom,
                panel_width,
                panel_height
            )
            for point in trajectory
        ]

        if safe:
            color = (150, 150, 150)
        else:
            color = (220, 70, 70)

        if len(points) > 1:
            pygame.draw.lines(
                surface,
                color,
                False,
                points,
                1
            )

    # Highlight selected trajectory
    if local_planner.best_trajectory is not None:

        points = [
            world_to_screen(
                point[0],
                point[1],
                cam_x,
                cam_y,
                cam_zoom,
                panel_width,
                panel_height
            )
            for point in local_planner.best_trajectory
        ]

        if len(points) > 1:
            pygame.draw.lines(
                surface,
                (40, 200, 100),
                False,
                points,
                3
            )



def draw_pedestrians(surface, cam_x, cam_y, cam_zoom):

    panel_width = surface.get_width()
    panel_height = surface.get_height()

    pixels_per_meter = BASE_SCALE * cam_zoom / cell

    # Pedestrians drawn at their real size, with a small minimum so they stay
    # visible when zoomed out
    if surface is main_panel:
        radius = max(2, round(PED_RADIUS * pixels_per_meter))
    else:
        radius = max(3, round(PED_RADIUS * pixels_per_meter))
    

    for ped_x, ped_y in crowd.pos:

        ped_px = world_to_screen(
            ped_x,
            ped_y,
            cam_x,
            cam_y,
            cam_zoom,
            panel_width,
            panel_height
        )

        outline_color = (0, 0, 0)
        fill_color = (155, 65, 210)

        pygame.draw.circle(surface, fill_color, ped_px, radius)
        pygame.draw.circle(surface, outline_color, ped_px, radius, 1 if radius < 6 else 2)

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

    # Robot drawn at its real size: the picture's longer side = the robot's
    # diameter, with a minimum so it stays visible (on the zoomed-out campus
    # map it's an icon, bigger than true size, until you zoom in)
    min_px = 14 if surface is main_panel else 10
    robot_length = max(min_px, round(2 * ROBOT_RADIUS * pixels_per_meter))
    img_w, img_h = robot_img.get_size()
    robot_width = max(1, round(robot_length * img_h / img_w))

    # Resize robot image
    scaled_robot = pygame.transform.smoothscale(
        robot_img,
        (robot_length, robot_width)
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

def draw_delivery_controls():
    white = (255, 255, 255)
    gray = (170, 185, 175)
    background = (55, 70, 61)

    # Section title
    title = info_title_font.render("Delivery Settings", True, white)
    screen.blit(title, (INFO_X, DELIVERY_Y))

    # Pickup dropdown
    pygame.draw.rect(screen, background, pickup_rect, border_radius=5)
    pickup_text = info_label_font.render(selected_pickup, True, white)
    screen.blit(pickup_text, (pickup_rect.x + 10, pickup_rect.y + 7))

    # Drop-off label
    label = info_label_font.render("Drop-off Location", True, gray)
    screen.blit(label, (INFO_X, DELIVERY_Y + 60))

    # Drop-off dropdown
    pygame.draw.rect(screen, background, dropoff_rect, border_radius=5)
    dropoff_text = info_label_font.render(selected_dropoff, True, white)
    screen.blit(dropoff_text, (dropoff_rect.x + 10, dropoff_rect.y + 7))

    # Dropdown arrows
    for rect in [pickup_rect, dropoff_rect]:
        cx, cy = rect.right - 15, rect.centery
        pygame.draw.polygon(screen, white, [
            (cx - 5, cy - 3), (cx + 5, cy - 3), (cx, cy + 3)
        ])

    # Delivery buttons
    draw_button(start_button, "Start Delivery")
    draw_button(pause_button, "Resume" if paused else "Pause")
    draw_button(reset_button, "Reset")

def dropdown_rect():
    rect = pickup_rect if active_dropdown == "pickup" else dropoff_rect
    rows = min(DROPDOWN_VISIBLE_ROWS, len(building_names))
    height = rows * DROPDOWN_ROW_HEIGHT

    return pygame.Rect(rect.x, rect.y - height, rect.width, height)


def draw_dropdown_menu():
    if active_dropdown is None:
        return

    menu = dropdown_rect()
    pygame.draw.rect(screen, (45, 58, 50), menu)

    visible_buildings = building_names[
        dropdown_scroll:dropdown_scroll + DROPDOWN_VISIBLE_ROWS
    ]

    for i, building in enumerate(visible_buildings):
        row = pygame.Rect(menu.x, menu.y + i * DROPDOWN_ROW_HEIGHT,
                          menu.width, DROPDOWN_ROW_HEIGHT)

        # Highlight hovered building
        if row.collidepoint(pygame.mouse.get_pos()):
            pygame.draw.rect(screen, (85, 105, 92), row)

        text = info_label_font.render(building, True, (255, 255, 255))
        screen.blit(text, (row.x + 10, row.y + 6))

    # Menu outline
    pygame.draw.rect(screen, (120, 140, 130), menu, 1)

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

    # Display robot status
    status_text = info_label_font.render(
        robot_status,
        True,
        (255, 60, 60) if blocked else (170, 185, 175)
    )

    screen.blit(
        status_text,
        (
            INFO_X + INFO_WIDTH - status_text.get_width(),
            INFO_Y
        )
    )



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
building_names = sorted(set(entrance["building"] for entrance in entrances))

# Delivery locations: from --from/--to, else these defaults
PICKUP = ARGS.pickup or "Cohon University Center"
DROPOFF = ARGS.dropoff or "Baker Hall"

# Select delivery locations
selected_pickup = PICKUP
selected_dropoff = DROPOFF

active_dropdown = None
dropdown_scroll = 0
DROPDOWN_ROW_HEIGHT = 28
DROPDOWN_VISIBLE_ROWS = 8

start = cg.find_entrance(
    entrances,
    PICKUP
)

goal = cg.find_entrance(
    entrances,
    DROPOFF,
    near_xy=start["delivery_xy"]
)

# Generate global A* route
route = cg.plan_route(
    gt,
    start["delivery_xy"],
    goal["delivery_xy"],
    step_m=0.2,
    elevation=elev,
    elev_res=elev_res
)
route = route_smoother.smooth(route)

# Calculate total planned route distance
route_length = np.sum(
    np.linalg.norm(
        np.diff(route, axis=0),
        axis=1
    )
)

print("Pickup:", start["building"])
print("Drop-off:", goal["building"])
print("Route points:", len(route))
print("Route length:", round(route_length, 2), "meters")

print(
    "Distance from requested destination:",
    np.linalg.norm(
        route[-1] - np.array(goal["delivery_xy"])
    )
)





# Initial heading along the planned route
if len(route) > 1:
    direction = route[1] - route[0]

    initial_theta = np.arctan2(
        direction[1],
        direction[0]
    )
else:
    initial_theta = 0.0

# Initialize robot at first planned waypoint
robot = Robot(
    route[0][0],
    route[0][1],
    initial_theta
)
print(
    "Starting position collision:",
    collision_checker.is_collision(robot.x, robot.y)
)

controller = PurePursuit(route, line_clear=route_smoother.body_clear)
local_planner = LocalPlanner(collision_checker)
# Local planner update settings
LOCAL_PLAN_INTERVAL = 0.1
local_plan_timer = LOCAL_PLAN_INTERVAL

cached_v_cmd = 0.0
cached_omega_cmd = 0.0

autonomous = True

# Dynamic replanning settings
PLANNING_STEP = 0.2
STUCK_TIMEOUT = 3.0
REPLAN_INTERVAL = 2.0

stuck_time = 0.0
last_replan_time = -REPLAN_INTERVAL

replan_count = 0
replan_failures = 0

destination = route[-1].copy()

# Robot state for visualization
x, y = robot.pos
theta = robot.theta

v = robot.v
omega = robot.omega

# Simulation metrics
# elapsed_time = 0.0
# distance_traveled = 0.0

# Pedestrian settings
NUM_PEDESTRIANS = 20
MIN_PEDESTRIANS = 0
MAX_PEDESTRIANS = 100
PEDESTRIAN_STEP = 5
PEDESTRIAN_MIN_SPEED = 0.8
PEDESTRIAN_MAX_SPEED = 1.5
moving_pedestrians = not ARGS.standing     # walking unless --standing (P toggles)

speed_range = (PEDESTRIAN_MIN_SPEED, PEDESTRIAN_MAX_SPEED) if moving_pedestrians else (0.0, 0.0)
crowd = Crowd(gt, route, NUM_PEDESTRIANS, speed=speed_range, seed=0)
pedestrian_collision_checker = CollisionChecker(crowd.grid)

# Simulation metrics
elapsed_time = 0.0
distance_traveled = 0.0
robot_status = "Idle"

# Performance evaluation
initial_route_length = route_length
collision_attempts = 0
near_misses = 0
min_pedestrian_clearance = np.inf
stopped_time = 0.0

previous_blocked = False
previous_near_miss = False

delivery_completed = False
delivery_time = None
results_saved = False

time_history = []
distance_history = []
speed_history = []
remaining_distance_history = []
path_history = []                 # where the robot actually drove
initial_route = route.copy()      # the route as first planned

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
follow_rect = pygame.Rect(FOLLOW_X, FOLLOW_Y, FOLLOW_SIZE, FOLLOW_SIZE)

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

# Delivery control layout
DELIVERY_Y = INFO_Y + 240
DROPDOWN_HEIGHT = 30


pickup_rect = pygame.Rect(INFO_X, DELIVERY_Y + 25, INFO_WIDTH, DROPDOWN_HEIGHT)
dropoff_rect = pygame.Rect(INFO_X, DELIVERY_Y + 80, INFO_WIDTH, DROPDOWN_HEIGHT)

BUTTON_WIDTH = (INFO_WIDTH - 20) // 3

start_button = pygame.Rect(INFO_X, DELIVERY_Y + 125, BUTTON_WIDTH, 35)
pause_button = pygame.Rect(INFO_X + BUTTON_WIDTH + 10, DELIVERY_Y + 125, BUTTON_WIDTH, 35)
reset_button = pygame.Rect(INFO_X + 2 * (BUTTON_WIDTH + 10), DELIVERY_Y + 125, BUTTON_WIDTH, 35)

# Main simulation loop
running = True

if BATCH_MODE:
    running = start_batch_trial(batch_index)

while running:
    if BATCH_MODE:
        dt = BATCH_DT
    else:
        dt = clock.tick(60) / 1000.0
    

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        # Mouse wheel controls
        elif event.type == pygame.MOUSEWHEEL:
            if active_dropdown is not None:
                max_scroll = max(0, len(building_names) - DROPDOWN_VISIBLE_ROWS)
                dropdown_scroll = int(np.clip(dropdown_scroll - event.y, 0, max_scroll))

            elif main_rect.collidepoint(pygame.mouse.get_pos()):
                zoom *= 1.2 ** event.y
                zoom = np.clip(zoom, MIN_ZOOM, MAX_ZOOM)

        # Mouse click controls
        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:
                # Select a building from the open menu
                if active_dropdown is not None:
                    menu = dropdown_rect()

                    if menu.collidepoint(event.pos):
                        index = dropdown_scroll + (event.pos[1] - menu.y) // DROPDOWN_ROW_HEIGHT

                        if index < len(building_names):
                            if active_dropdown == "pickup":
                                selected_pickup = building_names[index]
                            else:
                                selected_dropoff = building_names[index]

                        active_dropdown = None
                        continue

                # Open or close pickup dropdown
                if pickup_rect.collidepoint(event.pos):
                    active_dropdown = None if active_dropdown == "pickup" else "pickup"
                    dropdown_scroll = 0
                    continue

                # Open or close drop-off dropdown
                if dropoff_rect.collidepoint(event.pos):
                    active_dropdown = None if active_dropdown == "dropoff" else "dropoff"
                    dropdown_scroll = 0
                    continue

                # Close menu when clicking outside
                if active_dropdown is not None:
                    active_dropdown = None
                    continue

                # Start a new delivery
                if start_button.collidepoint(event.pos):
                    start_delivery(selected_pickup, selected_dropoff)
                    continue

                # Pause or resume simulation
                if pause_button.collidepoint(event.pos):
                    paused = not paused
                    continue
                    
                # Reset current delivery
                if reset_button.collidepoint(event.pos):
                    selected_pickup = start["building"]
                    selected_dropoff = goal["building"]
                    start_delivery(selected_pickup, selected_dropoff)
                    continue

            click_pos = mouse_to_world(event.pos)

            if click_pos is not None:
                if main_rect.collidepoint(event.pos):
                    selection_radius = max(PED_RADIUS, 6 * cell / (BASE_SCALE * zoom))
                else:
                    selection_radius = max(PED_RADIUS, 8 * cell / (BASE_SCALE * follow_zoom))

                ped_index = find_pedestrian(click_pos, selection_radius)

                if event.button == 1:
                    # Add pedestrian
                    if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                        if len(crowd) < MAX_PEDESTRIANS and valid_pedestrian_position(click_pos):
                            speed = crowd.rng.uniform(PEDESTRIAN_MIN_SPEED, PEDESTRIAN_MAX_SPEED) if moving_pedestrians else 0.0
                            crowd.add_pedestrian(click_pos, speed=speed)

                    # Select pedestrian
                    elif ped_index is not None:
                        selected_pedestrian = ped_index

                    # Pan main map only
                    elif main_rect.collidepoint(event.pos):
                        dragging = True
                        follow_robot = False

                # Remove pedestrian
                elif event.button == 3:
                    if ped_index is not None:
                        crowd.remove_pedestrian(ped_index)
                        selected_pedestrian = None

            elif event.button == 1:
                # Decrease pedestrian count
                if minus_button.collidepoint(event.pos):
                    selected_pedestrian = None

                    for _ in range(min(PEDESTRIAN_STEP, len(crowd))):
                        crowd.remove_pedestrian(len(crowd) - 1)

                # Increase pedestrian count
                elif plus_button.collidepoint(event.pos):
                    added = 0

                    for _ in range(100):
                        if added >= PEDESTRIAN_STEP or len(crowd) >= MAX_PEDESTRIANS:
                            break

                        position = crowd.candidates[crowd.rng.integers(len(crowd.candidates))]

                        if valid_pedestrian_position(position):
                            speed = crowd.rng.uniform(PEDESTRIAN_MIN_SPEED, PEDESTRIAN_MAX_SPEED) if moving_pedestrians else 0.0
                            crowd.add_pedestrian(position, speed=speed)
                            added += 1

            NUM_PEDESTRIANS = len(crowd)
                    
        # Stop dragging
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                dragging = False
                selected_pedestrian = None

        # Move pedestrian or pan map
        elif event.type == pygame.MOUSEMOTION:

            if selected_pedestrian is not None:
                new_position = mouse_to_world(event.pos)

                if new_position is not None and valid_pedestrian_position(new_position):
                    crowd.move_pedestrian(selected_pedestrian, new_position)

            elif dragging:
                dx, dy = event.rel
                pixels_per_meter = BASE_SCALE * zoom / cell

                camera_x -= dx / pixels_per_meter
                camera_y += dy / pixels_per_meter

        # Keyboard camera controls
        elif event.type == pygame.KEYDOWN:
            # Pause or resume simulation
            if event.key == pygame.K_TAB:
                paused = not paused

            # Exit fullscreen
            if event.key == pygame.K_ESCAPE:
                if active_dropdown is not None:
                    active_dropdown = None
                else:
                    running = False

            # Toggle autonomous/manual driving
            if event.key == pygame.K_SPACE:
                autonomous = not autonomous
                local_plan_timer = LOCAL_PLAN_INTERVAL
                cached_v_cmd = 0.0
                cached_omega_cmd = 0.0

            # Toggle pedestrian movement
            if event.key == pygame.K_p:
                moving_pedestrians = not moving_pedestrians

                if moving_pedestrians:
                    crowd.speed = crowd.rng.uniform(PEDESTRIAN_MIN_SPEED, PEDESTRIAN_MAX_SPEED, len(crowd))
                else:
                    crowd.speed[:] = 0.0
                    crowd.vel[:] = 0.0

            # Toggle main camera following
            if event.key == pygame.K_f:
                follow_robot = not follow_robot

            # Reset main camera
            if event.key == pygame.K_r:
                zoom = 1.0
                camera_x = MAP_WIDTH_M / 2
                camera_y = MAP_HEIGHT_M / 2
                follow_robot = False

            # End delivery and save results
            if event.key == pygame.K_e:
                if not results_saved and len(time_history) > 0:
                    paused = True
                    delivery_time = elapsed_time

                    print_performance_summary()
                    save_performance_results()

    if not paused and not results_saved:
        motion_dt = min(dt, 0.05)
        elapsed_time += dt

        # Robot motion commands
        if autonomous:
            local_plan_timer += motion_dt

            # Reference commands from Pure Pursuit
            v_ref, omega_ref = controller.control(robot)

            if controller.arrived or v_ref == 0.0:
                local_planner.trajectories = []
                local_planner.best_trajectory = None

                cached_v_cmd = v_ref
                cached_omega_cmd = omega_ref
                local_plan_timer = LOCAL_PLAN_INTERVAL

            elif local_plan_timer >= LOCAL_PLAN_INTERVAL:
                local_plan_timer = 0.0

                # Detect nearby pedestrians
                distances = np.linalg.norm(crowd.pos - robot.pos, axis=1)
                detected = distances <= 8.0

                # Select local planning target
                nearest = controller.progress      # forward-only progress along the route
                # As far ahead as the robot could drive within the planner's horizon,
                # so full speed scores best on a clear sidewalk
                target_distance = min(controller.arc[nearest] + max(3.0, v_ref * PREDICTION_TIME),
                                      controller.arc[-1])

                local_target = np.array([
                    np.interp(target_distance, controller.arc, route[:, 0]),
                    np.interp(target_distance, controller.arc, route[:, 1])
                ])

                cached_v_cmd, cached_omega_cmd = local_planner.control(
                    robot, local_target, v_ref, omega_ref,
                    crowd.pos[detected], crowd.vel[detected],
                    follower=controller
                )

            v_cmd = cached_v_cmd
            omega_cmd = cached_omega_cmd

        else:

            keys = pygame.key.get_pressed()

            v_cmd = 0.0
            omega_cmd = 0.0

            if keys[pygame.K_UP]:
                v_cmd = V_MAX

            if keys[pygame.K_DOWN]:
                v_cmd = -V_MAX

            if keys[pygame.K_LEFT]:
                omega_cmd = OMEGA_MAX

            if keys[pygame.K_RIGHT]:
                omega_cmd = -OMEGA_MAX

        
        # Store previous robot state
        previous_pos = robot.pos
        previous_theta = robot.theta

        

        # Store previous pedestrian positions and progress
        previous_ped_positions = crowd.pos.copy()
        previous_ped_along = crowd.along.copy()
        previous_ped_paths = crowd.paths.copy()

        # Temporarily pause selected pedestrian
        if selected_pedestrian is not None:
            saved_speed = crowd.speed[selected_pedestrian]
            crowd.speed[selected_pedestrian] = 0.0
            crowd.vel[selected_pedestrian] = 0.0

        # Update pedestrian movement
        if motion_dt > 0:
            crowd.step(motion_dt, robot_pos=robot.pos, robot_radius=ROBOT_RADIUS,
                       robot_vel=robot.v * robot.heading)

        # Restore selected pedestrian's walking speed
        if selected_pedestrian is not None:
            crowd.speed[selected_pedestrian] = saved_speed

        # Prevent pedestrians from walking into the robot
        distances = np.linalg.norm(crowd.pos - robot.pos, axis=1)
        ped_blocked = distances <= ROBOT_RADIUS + PED_RADIUS
        crowd.pos[ped_blocked] = previous_ped_positions[ped_blocked]
        crowd.vel[ped_blocked] = 0.0
        crowd.along[ped_blocked] = previous_ped_along[ped_blocked]
        for i in np.flatnonzero(ped_blocked):
            crowd.paths[i] = previous_ped_paths[i]

        # Update robot motion model
        robot.step(v_cmd, omega_cmd, motion_dt)

        # Check static obstacle collision: a move into a wall is blocked, but
        # a move that gets the robot further out of one is allowed
        new_overlap = collision_checker.overlap(robot.x, robot.y)
        static_blocked = (
            new_overlap > 0
            and new_overlap >= collision_checker.overlap(*previous_pos)
        )

        # Check pedestrian collision: blocked only if the robot gets closer to
        # someone it is touching (moving away from them is allowed)
        pedestrian_blocked = False
        if len(crowd.pos) > 0:
            touch = ROBOT_RADIUS + PED_RADIUS
            d_new = np.linalg.norm(crowd.pos - robot.pos, axis=1)
            d_old = np.linalg.norm(crowd.pos - previous_pos, axis=1)
            pedestrian_blocked = bool(np.any((d_new <= touch) & (d_new < d_old)))

        blocked = static_blocked or pedestrian_blocked

        # Reject movement if collision occurs
        if blocked:

            # Undo the move but keep the turn: the robot's footprint is a
            # circle, so turning on the spot can't hit anything, and it lets a
            # blocked robot turn away instead of repeating the same move
            robot.x = previous_pos[0]
            robot.y = previous_pos[1]

            robot.v = 0.0

        # Retrieve updated robot state
        x, y = robot.pos
        theta = robot.theta
        v = robot.v
        omega = robot.omega



        # Track distance traveled
        distance_traveled += np.linalg.norm(robot.pos - previous_pos)

        # Record performance metrics
        if not delivery_completed:

            # Count distinct collision attempts
            if blocked and not previous_blocked:
                collision_attempts += 1

            previous_blocked = blocked

            # Measure pedestrian clearance
            if len(crowd) > 0:
                distances = np.linalg.norm(crowd.pos - robot.pos, axis=1)
                clearance = np.min(distances) - ROBOT_RADIUS - PED_RADIUS

                min_pedestrian_clearance = min(min_pedestrian_clearance, clearance)

                # Count distinct near-miss episodes
                near_miss = 0.0 < clearance <= 0.2

                if near_miss and not previous_near_miss:
                    near_misses += 1

                previous_near_miss = near_miss
            else:
                previous_near_miss = False

            # Track stopped time
            if abs(robot.v) < 0.05:
                stopped_time += motion_dt

            # Calculate remaining route distance
            nearest = controller.progress      # forward-only progress along the route
            remaining_distance = controller.arc[-1] - controller.arc[nearest]
            remaining_distance += np.linalg.norm(route[nearest] - robot.pos)

            # Record history for evaluation graphs
            time_history.append(elapsed_time)
            distance_history.append(distance_traveled)
            speed_history.append(abs(robot.v))
            remaining_distance_history.append(remaining_distance)
            path_history.append(robot.pos.copy())

            # Record successful delivery
            if autonomous and controller.arrived:
                delivery_completed = True
                delivery_time = elapsed_time
                print_performance_summary()
                save_performance_results()

        # Detect if the robot is stuck
        if autonomous and not controller.arrived:
            if abs(robot.v) < 0.05:
                stuck_time += motion_dt
            else:
                stuck_time = 0.0
        else:
            stuck_time = 0.0

        # Replan when the robot is stuck
        if stuck_time >= STUCK_TIMEOUT and elapsed_time - last_replan_time >= REPLAN_INTERVAL:
            last_replan_time = elapsed_time

            # Detect nearby pedestrians
            distances = np.linalg.norm(crowd.pos - robot.pos, axis=1)
            detected = distances <= 8.0
            obstacles = crowd.pos[detected]

            print("Robot stuck. Replanning route...")

            new_route = replan_route(robot, obstacles)

            if new_route is not None:
                route = route_smoother.smooth(new_route)
                controller = PurePursuit(route, line_clear=route_smoother.body_clear)

                local_plan_timer = LOCAL_PLAN_INTERVAL
                cached_v_cmd = 0.0
                cached_omega_cmd = 0.0

                local_planner.trajectories = []
                local_planner.best_trajectory = None

                replan_count += 1
                print("Replanning successful:", replan_count)

            else:
                replan_failures += 1
                print("Replanning failed:", replan_failures)

            stuck_time = 0.0




        # Update robot status
        if pedestrian_blocked:
            robot_status = "Pedestrian blocking"
        elif static_blocked:
            robot_status = "Blocked by obstacle"
        elif autonomous and controller.arrived:
            robot_status = "Delivered"
        elif autonomous and stuck_time > 0.5:
            robot_status = "Waiting / Replanning"
        elif autonomous:
            robot_status = "Autonomous"
        elif v > 0:
            robot_status = "Moving forward"
        elif v < 0:
            robot_status = "Reversing"
        elif omega != 0:
            robot_status = "Rotating"
        else:
            robot_status = "Idle"
    else:
        if results_saved:
            robot_status = "Delivered" if delivery_completed else "Trial ended"
        else:
            robot_status = "Paused"

    # Automated batch evaluation
    if BATCH_MODE:

        # End unsuccessful trial after timeout
        if not results_saved and elapsed_time >= BATCH_TIMEOUT:
            delivery_time = elapsed_time
            print_performance_summary()
            save_performance_results()

        # Advance to next experiment
        if results_saved:
            batch_index += 1

            if batch_index >= len(BATCH_SCENARIOS):
                print("\nAll batch experiments completed.")
                running = False
            else:
                running = start_batch_trial(batch_index)

        # Skip visualization in batch mode
        continue
    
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

    # Draw planned route
    draw_route(
        main_panel,
        camera_x,
        camera_y,
        zoom
    )

    draw_pedestrians(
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

    # Draw planned route
    draw_route(
        follow_panel,
        x,
        y,
        follow_zoom
    )

    # Draw candidate motion trajectories
    draw_trajectories(
        follow_panel,
        x,
        y,
        follow_zoom
    )

    draw_pedestrians(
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
    draw_delivery_controls()
    draw_dropdown_menu()
    pygame.display.flip()

    

pygame.quit()