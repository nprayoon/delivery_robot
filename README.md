# Campus Delivery Robot (16-362 project)

A simulated two-wheeled robot that delivers between CMU buildings. The campus map comes from OpenStreetMap (sidewalks, buildings, doors) and USGS 3DEP (ground elevation). The robot plans an A* route to the right door that avoids stairs and steep slopes, follows it with Pure Pursuit, and uses a local planner to get around walls and pedestrians. The pedestrians walk their own routes and move out of each other's way and the robot's.

![Demo delivery](docs/campus_grid_demo.png)

## How to run

# Launch the interactive simulator with default delivery settings
python pygame_simulation.py


These commands are for Windows PowerShell. Run them one line at a time.

The first time, after cloning:

```powershell
cd C:\path\to\mral\delivery_robot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The campus map is already in `maps/`, so you don't need to build it.

Each time you open a new terminal:

```powershell
cd C:\path\to\mral\delivery_robot
.\.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`. Then run whatever you need:

```powershell
# interactive simulator (opens fullscreen; Esc quits)
python pygame_simulation.py --from "Cohon University Center" --to "Warner Hall"

# same delivery with no pedestrians, or with 50 standing still
python pygame_simulation.py --from "Cohon University Center" --to "Warner Hall" --pedestrians 0
python pygame_simulation.py --from "Cohon University Center" --to "Warner Hall" --pedestrians 50 --standing

# the 7 evaluation runs, no window (results go to results/batch_<date_time>/)
python pygame_simulation.py --batch

# list the building names you can use with --from / --to
python campus_grid.py --list

# rebuild the map from OpenStreetMap and USGS (optional, a few minutes)
python make_campus_map.py

# tests
python test_campus_grid.py
python planners/test_planners.py
```

Building names have to match the map, for example `"Gates and Hillman Centers"`,
`"Tepper School of Business"` or `"Hall of the Arts"`. If a name is wrong, the
program prints the list. Type `deactivate` to leave the environment.

## Files

| File | What it does |
|---|---|
| `make_campus_map.py` | Builds the map in `maps/`: downloads OpenStreetMap paths, buildings and doors and the USGS elevation, blocks stairs, sets bridges to deck height, and finds each building's delivery points and floors. |
| `campus_grid.py` | Loads the map as an occupancy grid, plans routes with A* (`plan_route`, `plan_delivery`), and runs a demo delivery. |
| `simple_grid.py` | Grid class used when the Assignment 2 code isn't present (see Setup). |
| `planners/problem.py` | `PlanningProblem`: the map, start, goal, driving rules and costs. |
| `planners/astar.py` | Implements slope-aware A* search on a configurable planning grid. |
| `route_smoothing.py` | Simplifies grid-based routes using straight-line shortcuts and corner rounding. |
| `robot_model.py` | The two-wheeled (differential-drive) robot and its size, speed, acceleration and turning limits. |
| `controller.py` | Pure Pursuit path following, slowing for corners and stopping at the door. |
| `local_planner.py` | Picks the speed and turn rate every 0.1 s, avoids walls and people, and backs up when stuck. |
| `collision.py` | Checks the robot's circular footprint against occupied grid cells. |
| `pedestrians.py` | Pedestrians that walk trips along the sidewalks (social force model). |
| `pygame_simulation.py` | The main simulator: interactive window, batch runs, saved results and path pictures. |
| `simulate.py` | Older simulator without a window that saves GIFs. Its robot is a simple point model. |
| `test_campus_grid.py`, `test_campus_map.py`, `test_simulate.py`, `planners/test_planners.py` | Tests for the map, doors, stairs, slopes, routes, A* and `simulate.py`. |
| `maps/floor_overrides.json` | Door floors set by hand. These override everything else. |
| `results/` | Output from simulator runs. |

## Setup

Python 3 and the packages in `requirements.txt`. That includes `pygame-ce`,
which installs on Python 3.14 (the original `pygame` package doesn't yet). On
macOS or Linux, activate the environment with `source .venv/bin/activate`. If
PowerShell won't run the activate script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

The Assignment 2 mapping code is optional. If your own `assignment2-handout`
folder sits next to this one, `campus_grid.py` uses its `Grid2D` and the demo
also shows the map your Assignment 2 mapper builds while driving:

```
mral/
  assignment2-handout/   <- optional (mapper_py/...)
  delivery_robot/        <- this repo
```

Without it, the code uses `simple_grid.py` instead and gives the same grid and
routes. Everything runs except the mapping part of the `campus_grid.py` demo,
and the tests that compare against Assignment 2 skip those checks.

## Running in more detail

### Building the map

The map files are already in `maps/`. Rebuild them only if you want a
different area or settings, or newer OpenStreetMap data:

```powershell
python make_campus_map.py
```

The first run downloads the data, which takes a few minutes; after that it
uses `cache/`. Options: `--width-m`, `--height-m`, `--res` (cell size,
default 0.1 m) and `--sidewalk-m` (path width, default 4 m).

Door floors use CMU's floor names when `maps/cmu_floor_plans.json` is
present. That file isn't in the repo because getting it needs a CMU login;
without it, floors are numbered from the terrain instead.

### Interactive simulator

```powershell
python pygame_simulation.py --from "Cohon University Center" --to "Warner Hall"
```

| Option | Meaning |
|---|---|
| `--from`, `--to` | Pickup and drop-off buildings. Default: Cohon University Center to Baker Hall. |
| `--pedestrians N` | Number of pedestrians at the start (default 20, `0` for none). |
| `--standing` | Pedestrians start standing still instead of walking. |
| `--batch` | Run the evaluation experiments instead (below). |

| Key / mouse | Action |
|---|---|
| Space | Switch between self-driving and driving with the arrow keys |
| Arrow keys | Drive by hand |
| P | Pedestrians walk / stand still |
| Tab | Pause / resume |
| E | End the delivery and save its results |
| F | Make the big map follow the robot |
| R | Reset the big map's zoom and position |
| Mouse wheel, drag | Zoom and pan the big map |
| Shift + click | Add a pedestrian |
| Right-click a pedestrian | Remove them |
| Drag a pedestrian | Move them |
| + / − buttons | Add or remove 5 pedestrians |
| Delivery Settings, Start Delivery, Pause, Reset | Pick buildings, start a new delivery, pause, or restart |
| Esc | Close a dropdown, or quit |

The left panel shows the whole campus. The right panel follows the robot,
12 m across, with the robot and pedestrians at real size. It also draws the
robot's collision circle (red), its 8 m sensing range (orange), the planned
route (blue), and the local planner's candidate paths (gray if safe, red if
rejected). Results are saved when the robot arrives or when you press E.

### Batch experiments

```powershell
python pygame_simulation.py --batch
```

This runs 7 deliveries from Cohon University Center to Warner Hall without a
window: 0 pedestrians, then 10, 20 and 50 standing, then 10, 20 and 50
walking. Use `--from` and `--to` for a different route. Each run ends when the
robot arrives or after 400 s of simulated time, and everything is saved to
`results/batch_<date_time>/`.

### Other tools

```powershell
python campus_grid.py                       # asks for buildings and (optional) floors
python campus_grid.py --list                # buildings and their floors
python campus_grid.py --from "ANSYS Hall" --from-floor C --to "Tepper" --floor 1
python simulate.py --from "Hunt Library" --to "Wean Hall" --pedestrians 30 --ped-speed 1.2
python test_campus_grid.py                  # also test_campus_map.py, test_simulate.py
python planners/test_planners.py
```

`simulate.py` saves `docs/simulation.png`, a GIF that follows the robot
(`docs/simulation_follow.gif`) and one of the whole campus
(`docs/simulation_map.gif`). Add `--no-gif` to skip the GIFs.

## Results

Every saved delivery writes these files to `results/` (or the batch folder):

| File | Contents |
|---|---|
| `delivery_<time>.csv` | Time, distance traveled, speed and remaining distance at every step |
| `delivery_<time>.png` | Graphs of remaining distance, speed and distance traveled |
| `delivery_<time>_path.png` | Map with the planned route, the final route if it replanned, the path driven, and the pedestrians |
| `delivery_summary.csv` | One row per delivery: success, time, planned and actual distance, path efficiency, collision attempts, near misses (under 0.2 m), closest gap to a person, time stopped, replans, and how far from the door it stopped |

### Evaluation metrics

The simulator evaluates delivery performance using the following metrics:

- Delivery success: whether the robot reaches its planned destination.
- Delivery time: total simulated time required to complete the delivery.
- Planned distance: length of the initial planned route.
- Actual distance: total distance traveled by the robot.
- Path efficiency: planned distance divided by actual distance, multiplied by 100.
- Collision attempts: number of attempted movements rejected by collision checking.
- Near misses: pedestrian interactions with clearance below 0.2 m.
- Minimum clearance: minimum distance between the robot and pedestrian footprints.
- Stopped time: total time the robot remains nearly stationary.
- Successful and failed replans: outcomes of global replanning attempts.
- Final error: distance between the final robot position and planned destination.
- Entrance error: distance between the final robot position and the selected building entrance or delivery point.

Path efficiency is calculated as:

Path Efficiency (%) = (Initial Planned Distance / Actual Distance Traveled) × 100

This metric may exceed 100% if the robot takes a shorter route than the original planned route.

## How it works

### The map

`make_campus_map.py` draws the OpenStreetMap paths 4 m wide on a grid of
0.1 m cells (6,050 × 5,700 cells for a 605 × 570 m area) and marks buildings
as obstacles. The map and the elevation data cover the same rectangle in the
same UTM coordinates, so every cell has a ground height. Stairs are blocked
across their whole width, but ramps next to them stay open. Bridges get the
height of the deck rather than the ground under them. Small gaps between
sidewalks are joined, and each door gets a short connection to the nearest
sidewalk. Floors come from OpenStreetMap door tags, the hand overrides, and
CMU's floor lists; a `~` means the floor is an estimate.

All coordinates are meters from the south-west corner of the map, with x
pointing east and y north.

### Route planning

`PlanningProblem` (`planners/problem.py`) works on a coarser 0.5 m grid and
only lets the robot use cells that

- are at least its radius + 0.15 m from a wall (`CLEARANCE_MARGIN`), so the
  robot can be planned as a single point,
- aren't stairs and are part of the connected sidewalk network it can reach,
- don't need a slope steeper than 20 %.

Driving a straight piece of length L that changes height by dz costs

```
L * (1 + edge penalty)              1.0 at a wall, falling to 0 at 2 m from it
+ L * 20 * (grade - 8.3 %)          only on slopes steeper than a legal ramp
+ 10 * meters climbed
+ 2 * meters descended
```

with the constants in `campus_grid.py`. Pedestrians can be passed in as
`people=`. Cells near a person then cost up to 6 more per meter, fading out
over about 3 m, and only the cells where the robot would touch someone are
blocked. A* searches the 8 neighbors of each cell. Its heuristic is the octile
distance plus 10 × the height still left to climb, which never overestimates,
so the route it finds is the cheapest one on the grid.

To use the planner from Python:

```python
from planners.problem import PlanningProblem
from planners.astar import astar

problem = PlanningProblem.between_buildings('Cohon University Center', 'Doherty Hall')
path = astar(problem)                  # (N, 2) points in meters
print(problem.evaluate(path))          # valid, length_m, cost, climb_m, max_grade, ...
```

`problem` also has `start_xy`, `goal_xy`, `cell_of(xy)`, `xy_of(cell)`,
`is_free(cell)`, `random_free_xy(rng)`, `segment_cost(a, b)` (the cost of
driving straight from a to b, or `inf` if that isn't allowed) and
`path_cost(path)`.

### Following the route

`route_smoothing.py` replaces runs of A* cells with straight lines wherever
the robot fits with 0.6 m to spare, then rounds off the corners.
`controller.py` uses Pure Pursuit: it steers toward a point 0.8 m + 0.6 ×
speed ahead on the route, and moves that point closer if a wall is in the way.
Speed is capped so the robot can take every corner ahead with at most
0.8 m/s² of sideways acceleration and can still stop at the door. Heading
errors under 25° don't slow it down; above 75° it turns on the spot. Its
progress along the route only ever moves forward.

### The robot

The robot (`robot_model.py`) is a differential-drive robot 1.0 m across. Top
speed is 1.6 m/s, acceleration and braking are 1.0 m/s², and it turns at up to
1.5 rad/s with 1.0 rad/s² of turning acceleration. Reversing accelerates at
0.4 m/s².

### Local planner

Every 0.1 s, `local_planner.py` simulates about 60 fixed combinations of speed
and turn rate, plus Pure Pursuit itself at 100, 75, 50 and 25 % speed, each 2 s
ahead. Any candidate that pushes into a wall or touches a person is thrown
out, using where each person will be if they keep walking. The others are
scored on how close they end to a point ahead on the route, how fast they go,
how much they steer like Pure Pursuit, how close they stay to the current turn
rate, and how near they pass to people.

When nothing is safe, the robot waits if someone is close in front of it.
Otherwise it creeps along the candidate that stays safe the longest, backs up
in a straight line at up to 1 m/s until it is 0.5 m from any wall, or turns on
the spot.

### Replanning

If the robot barely moves for 3 s, it runs A* again with the people within
8 m added as a cost. The 15 m of sidewalk it just drove is blocked for that
search, and any new route that starts by turning back is rejected, so the
robot waits instead of backtracking.

### Pedestrians

Each pedestrian walks an A* route to a random point 30 to 150 m away at
0.8 to 1.5 m/s, then picks a new one. They move with a social force model:
pulled along their route and pushed away from each other, from walls and from
the robot. The push from the robot starts about 3 m out and takes into account
where the robot will be over the next 1.5 s, so people step sideways out of its
way, including when it comes up behind them. Pedestrians can use stairs.

## Main settings

| Setting | File | Value |
|---|---|---|
| Robot radius, top speed, acceleration, braking | `robot_model.py` | 0.5 m, 1.6 m/s, 1.0 m/s², 1.0 m/s² |
| Wall clearance for planning | `campus_grid.py` (`CLEARANCE_MARGIN`) | radius + 0.15 m |
| Preference for the middle of paths | `campus_grid.py` (`CENTER_WEIGHT`, `CENTER_M`) | 1.0, 2 m |
| Corner speed | `controller.py` (`A_LAT_MAX`) | 0.8 m/s² |
| Local planner look-ahead | `local_planner.py` (`PREDICTION_TIME`) | 2 s |
| Backing up | `local_planner.py` (`REVERSE_SPEED`, `BACKUP_WALL_GAP`) | 1 m/s, until 0.5 m from walls |
| Pedestrian speed and count | `pygame_simulation.py` | 0.8–1.5 m/s, 20 |

## Known limitations

- People standing still can block the robot completely; some batch runs time
  out because of this.
- In walking crowds the robot sometimes passes very close to people.
- `simulate.py` has its own robot settings (0.35 m radius, no two-wheel
  model), so its numbers can't be compared directly with the Pygame simulator.
- OpenStreetMap positions are only accurate to about 1 to 3 m, every path is
  drawn 4 m wide because the data has no real widths, and small obstacles like
  benches, curbs and trees aren't on the map.

## Data

Map data © OpenStreetMap contributors (ODbL). Elevation: USGS 3D Elevation
Program (public domain).
