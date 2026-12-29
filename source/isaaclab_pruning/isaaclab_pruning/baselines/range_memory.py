"""A script that finds the branch with the two range sensors, and remembers what it saw.

The sensors stand 47 mm to each side of the tool and look straight ahead, 23 degrees to each side. A thin branch in
front of the tool is hit by about four of their 128 rays between 200 and 80 mm, and by almost none in the last 40 mm. So
one reading is little, and at the end there is none. This keeps every point it measured on the way in and lays a line
through those near the place the map gave.

Along the branch nothing can be seen: a round piece of wood looks the same everywhere. There the map's word is kept.
It is the bar a learned policy has to clear (docs/MEASUREMENT_TRAINING_ENV_2026-12-28.md).
"""

from __future__ import annotations

import numpy as np

#: Points further from the told place than this are other wood. The map is 12 mm off per axis.
KEEP_M = 0.060
#: A point belongs to a line when it is this close: the wood's radius and the sensor's noise.
ON_LINE_M = 0.008
#: How far off the told place a line may pass before it counts for less.
EXPECTED_OFF_M = 0.018
#: Two points closer than this give no direction.
SHORTEST_PAIR_M = 0.012
FEWEST_POINTS = 8
TRIES = 200


def nearest_line(points, told, seed=0):
    """``(a point on it, its direction, how many points it has)`` of the straight wood nearest to ``told``, or None."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.linalg.norm(points - told, axis=1) < KEEP_M]
    if len(points) < FEWEST_POINTS:
        return None
    draw = np.random.default_rng(seed)
    first, second = draw.integers(len(points), size=(2, TRIES))
    way = points[second] - points[first]
    length = np.linalg.norm(way, axis=1)
    use = length > SHORTEST_PAIR_M
    if not use.any():
        return None
    start, way = points[first][use], way[use] / length[use, None]
    away = np.linalg.norm(np.cross(points[None] - start[:, None], way[:, None]), axis=-1)
    off = np.linalg.norm(np.cross(told - start, way), axis=1)
    score = (away < ON_LINE_M).sum(axis=1) * np.exp(-0.5 * (off / EXPECTED_OFF_M) ** 2)
    best = score.argmax()
    middle, line = start[best], way[best]
    for _ in range(3):  # the first line runs through two noisy points; the points around it know better
        mine = points[np.linalg.norm(np.cross(points - middle, line), axis=1) < ON_LINE_M]
        if len(mine) < FEWEST_POINTS:
            return None
        middle = mine.mean(axis=0)
        line = np.linalg.svd(mine - middle)[2][0]
    return middle, line, len(mine)


def corrected(points, told, seed=0):
    """The told place moved sideways onto the wood that was seen. The told place itself if no wood was."""
    told = np.asarray(told, dtype=float)
    line = nearest_line(points, told, seed)
    if line is None:
        return told
    middle, way, _ = line
    return middle + way * ((told - middle) @ way)
