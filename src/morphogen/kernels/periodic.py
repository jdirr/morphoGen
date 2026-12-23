"""The periodic images of the objects of a box: those that come near a point or to another box."""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit


@njit(cache=True, inline="always")
def images_within(d, length, reach, periodic):
    """The first and the last of the periodic images of an offset ``d`` along an axis, ``length``
    apart, that are within ``reach``: the numbers of periods to add to it (none within: the last
    before the first; 0 and 0 if not ``periodic``)."""
    if not periodic:
        return 0, 0
    return math.ceil((-reach - d) / length), math.floor((reach - d) / length)


@njit(cache=True)
def images_in_box(centers, reach, low, high, lengths, periodic):
    """The objects that come to the box from ``low`` to ``high``, each within ``reach`` of its
    centre, with those of their images that do (``lengths`` apart along the axes, if
    ``periodic``): the number of the object and the place of its centre, the images of one after
    the other."""
    which = np.empty(len(centers), dtype=np.int64)
    places = np.empty((len(centers), 3))
    found = 0
    middle, half = 0.5 * (low + high), 0.5 * (high - low)
    for s in range(len(centers)):
        r = reach[s]
        x, y, z = centers[s, 0], centers[s, 1], centers[s, 2]
        dx, dy, dz = x - middle[0], y - middle[1], z - middle[2]
        first_i, last_i = images_within(dx, lengths[0], half[0] + r, periodic)
        first_j, last_j = images_within(dy, lengths[1], half[1] + r, periodic)
        first_k, last_k = images_within(dz, lengths[2], half[2] + r, periodic)
        for i in range(first_i, last_i + 1):
            gx = max(abs(dx + i * lengths[0]) - half[0], 0.0)
            for j in range(first_j, last_j + 1):
                gy = max(abs(dy + j * lengths[1]) - half[1], 0.0)
                for k in range(first_k, last_k + 1):
                    gz = max(abs(dz + k * lengths[2]) - half[2], 0.0)
                    if gx * gx + gy * gy + gz * gz > r * r:
                        continue
                    if found == len(which):  # room for as many again
                        which = np.concatenate((which, np.empty_like(which)))
                        places = np.concatenate((places, np.empty_like(places)))
                    which[found] = s
                    places[found, 0] = x + i * lengths[0]
                    places[found, 1] = y + j * lengths[1]
                    places[found, 2] = z + k * lengths[2]
                    found += 1
    return which[:found], places[:found]
