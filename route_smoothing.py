# Smooth A* routes by removing unnecessary turns and rounding corners

import cv2
import numpy as np
import campus_grid as cg
from robot_model import ROBOT_RADIUS

# Route smoothing parameters
SAMPLE_M = 0.1
MAX_SHORTCUT_M = 20.0
MARGIN_M = 0.6
CORNER_CUTS = (2.0, 1.0, 0.5)


class RouteSmoother:

    def __init__(self, grid, radius=ROBOT_RADIUS, margin=MARGIN_M):
        # Calculate distance from obstacles
        free = cg.free_mask(grid).astype(np.uint8)
        clearance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        clearance *= grid.resolution
        # Create clearance masks for route smoothing and robot movement
        self.fits_route = clearance > radius + margin
        self.fits_body = clearance >= radius
        del clearance
        self.res = grid.resolution

    # Check whether a straight segment satisfies clearance requirements
    def _line_ok(self, mask, a, b, skip_m=0.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = np.linalg.norm(b - a)
        n = max(2, int(np.ceil(length / SAMPLE_M)) + 1)
        pts = np.linspace(a, b, n)
        if skip_m > 0:
            pts = pts[np.linalg.norm(pts - a, axis=1) >= skip_m]
            if len(pts) == 0:
                return True
        r = (pts[:, 1] / self.res).astype(int)
        c = (pts[:, 0] / self.res).astype(int)
        H, W = mask.shape
        if r.min() < 0 or c.min() < 0 or r.max() >= H or c.max() >= W:
            return False
        return bool(mask[r, c].all())

    # Check whether a shortcut maintains sufficient wall clearance
    def clear(self, a, b):
        return self._line_ok(self.fits_route, a, b)
    # Check whether the robot fits along a straight segment
    def body_clear(self, a, b):
        return self._line_ok(self.fits_body, a, b, skip_m=0.2)

    # Smooth the route by taking valid straight shortcuts
    def smooth(self, route):
        route = np.asarray(route, dtype=float)
        if len(route) < 3:
            return route
        keep = [0]
        i = 0
        # Find the farthest reachable point within the shortcut distance
        while i < len(route) - 1:
            j = i + 1
            while (j + 1 < len(route)
                   and np.linalg.norm(route[j + 1] - route[i]) <= MAX_SHORTCUT_M
                   and self.clear(route[i], route[j + 1])):
                j += 1
            keep.append(j)
            i = j
        smoothed = self.round_corners(route[keep])
        return densify(smoothed, 0.5)

    # Round sharp corners using Chaikin's corner-cutting method
    def round_corners(self, pts):
        pts = np.asarray(pts, dtype=float)
        for cut in CORNER_CUTS:
            if len(pts) < 3:
                break
            out = [pts[0]]
            for a, v, b in zip(pts[:-2], pts[1:-1], pts[2:]):
                la, lb = np.linalg.norm(a - v), np.linalg.norm(b - v)
                if la < 1e-6 or lb < 1e-6:
                    out.append(v)
                    continue
                p1 = v + (a - v) * min(cut / la, 0.5)
                p2 = v + (b - v) * min(cut / lb, 0.5)
                if self.clear(p1, p2) and self.clear(out[-1], p1):
                    out.extend([p1, p2])
                else:
                    out.append(v)
            out.append(pts[-1])
            pts = _drop_duplicates(np.asarray(out))
        return pts

# Remove route points that are too close together
def _drop_duplicates(pts, min_gap=0.05):
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) >= min_gap:
            keep.append(i)
    if keep[-1] != len(pts) - 1:
        keep[-1] = len(pts) - 1
    return pts[keep]

# Add intermediate points to maintain the desired route spacing
def densify(route, spacing):
    """Points along the polyline at most spacing meters apart (corners kept)."""
    route = _drop_duplicates(np.asarray(route, dtype=float))
    out = [route[0]]
    for a, b in zip(route[:-1], route[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        out.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
    return np.asarray(out)
