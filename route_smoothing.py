"""Straighten A* routes by shortcutting.

A* moves between 0.5 m grid cells, so a route that is straight overall but
diagonal comes out as a staircase. Followed literally, every step looks like a
turn. RouteSmoother replaces runs of route points with one straight segment
wherever the robot fits along that segment with room to spare, which keeps the
real corners and removes the fake ones.

It also answers "can the robot drive straight from here to there?" for the
path follower (body_clear), so it never steers at a point behind a wall.
"""

import cv2
import numpy as np

import campus_grid as cg
from robot_model import ROBOT_RADIUS

SAMPLE_M = 0.1          # check the robot fits every 0.1 m along a line
MAX_SHORTCUT_M = 20.0   # never replace more than 20 m of route with one segment
MARGIN_M = 0.6          # room kept from walls along a shortcut, so shortcuts and
                        # rounded corners stay near the middle of the path (A*
                        # prefers the middle) and cutting a corner doesn't hit a wall
CORNER_CUTS = (2.0, 1.0, 0.5)   # m: how far each rounding pass cuts into a corner


class RouteSmoother:

    def __init__(self, grid, radius=ROBOT_RADIUS, margin=MARGIN_M):
        free = cg.free_mask(grid).astype(np.uint8)
        clearance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        clearance *= grid.resolution
        # Two yes/no maps (bool keeps memory low): where a shortcut may run, and
        # where the robot's body fits at all
        self.fits_route = clearance > radius + margin
        self.fits_body = clearance >= radius
        del clearance
        self.res = grid.resolution

    def _line_ok(self, mask, a, b, skip_m=0.0):
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = np.linalg.norm(b - a)
        n = max(2, int(np.ceil(length / SAMPLE_M)) + 1)
        pts = np.linspace(a, b, n)
        if skip_m > 0:
            pts = pts[np.linalg.norm(pts - a, axis=1) >= skip_m]
            if len(pts) == 0:
                return True     # the whole line is within the skipped part
        r = (pts[:, 1] / self.res).astype(int)
        c = (pts[:, 0] / self.res).astype(int)
        H, W = mask.shape
        if r.min() < 0 or c.min() < 0 or r.max() >= H or c.max() >= W:
            return False
        return bool(mask[r, c].all())

    def clear(self, a, b):
        """True if a shortcut from a to b keeps the robot well clear of walls."""
        return self._line_ok(self.fits_route, a, b)

    def body_clear(self, a, b):
        """True if the robot's body fits all along the straight line from a to b.
        The first 0.2 m is skipped: the robot may already be close to a wall."""
        return self._line_ok(self.fits_body, a, b, skip_m=0.2)

    def smooth(self, route):
        """The route with every possible straight shortcut taken (start and end kept)."""
        route = np.asarray(route, dtype=float)
        if len(route) < 3:
            return route
        keep = [0]
        i = 0
        while i < len(route) - 1:
            j = i + 1
            # Extend the shortcut as far as the robot fits and it stays short
            while (j + 1 < len(route)
                   and np.linalg.norm(route[j + 1] - route[i]) <= MAX_SHORTCUT_M
                   and self.clear(route[i], route[j + 1])):
                j += 1
            keep.append(j)
            i = j
        smoothed = self.round_corners(route[keep])
        # Put points back every 0.5 m, so route-following code that looks up the
        # nearest route point still works
        return densify(smoothed, 0.5)

    def round_corners(self, pts):
        """Replace each sharp corner with a gentle curve.

        Each pass cuts every corner: the corner point is replaced by two points
        on its two sides (CORNER_CUTS meters from it, at most half the side),
        but only if the cut keeps the robot clear of walls. Repeating with
        shorter cuts turns a corner into a smooth arc (Chaikin's method)."""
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
                    out.append(v)            # no room to round this corner
            out.append(pts[-1])
            pts = _drop_duplicates(np.asarray(out))
        return pts


def _drop_duplicates(pts, min_gap=0.05):
    """Remove points closer than min_gap to the point before them (two corner
    cuts meeting in the middle of a short side leave such a pair). The last
    point is always kept."""
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) >= min_gap:
            keep.append(i)
    if keep[-1] != len(pts) - 1:
        keep[-1] = len(pts) - 1
    return pts[keep]


def densify(route, spacing):
    """Points along the polyline at most spacing meters apart (corners kept)."""
    route = _drop_duplicates(np.asarray(route, dtype=float))
    out = [route[0]]
    for a, b in zip(route[:-1], route[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        out.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
    return np.asarray(out)
