"""What stands beside the roads: landmarks, whose outlines roads keep clear of."""

import numpy as np

from .features import ring_area

CLEAR = 1.5        # Metres between a landmark and the edge of a road
FINE = 2.0         # Metres between the points at which that is looked at
CELL = 64.0        # Metres. What is near a place is found by these squares


def dense(points, step=FINE):
    """Points every so many metres along a line."""
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    cut = np.linspace(0, along[-1], max(int(np.ceil(along[-1] / step)), 1) + 1)
    return np.column_stack([np.interp(cut, along, points[:, i]) for i in (0, 1)])


def inside(places, ring):
    """Which places lie within an outline."""
    a, b = ring, np.roll(ring, -1, axis=0)
    a, b = a[a[:, 1] != b[:, 1]], b[a[:, 1] != b[:, 1]]
    x, y = places[:, :1], places[:, 1:]
    cuts = (a[:, 1] > y) != (b[:, 1] > y)
    return np.count_nonzero(cuts & (x < a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])), axis=1) % 2 == 1


class Landmark:
    def __init__(self, ring):
        ring = np.asarray(ring, float)
        self.ring = ring[:-1] if np.allclose(ring[0], ring[-1]) else ring
        self.edge = dense(np.vstack([self.ring, self.ring[:1]]))
        self.low, self.high = self.ring.min(0), self.ring.max(0)
        self.middle = (self.low + self.high) / 2

    def depth(self, places):
        """Metres from each place to the nearest wall, counted from the outside inwards: below 0 for what is outside."""
        away = np.hypot(*(places[:, None] - self.edge[None]).transpose(2, 0, 1)).min(1)
        return np.where(inside(places, self.ring), away, -away)


class Standing:
    """All landmarks that no real road runs through. Where one does, as through a gate, roads may go on doing so."""

    def __init__(self, outlines, lines):
        self.landmarks, self.cells = [], {}
        rings = [Landmark(o) for o in outlines if len(o) > 2 and abs(ring_area(np.asarray(o, float))) > 1]
        for one in rings:
            near = [line for line in lines if (line.min(0) < one.high).all() and (line.max(0) > one.low).all()]
            if sum(np.count_nonzero(inside(dense(line), one.ring)) for line in near) < 2:
                self.landmarks.append(one)
        for number, one in enumerate(self.landmarks):
            (left, top), (right, bottom) = (one.low // CELL).astype(int), (one.high // CELL).astype(int)
            for cell in ((x, y) for x in range(left, right + 1) for y in range(top, bottom + 1)):
                self.cells.setdefault(cell, set()).add(number)

    def near(self, points, reach):
        """Those whose box is no further than that from the box of some points."""
        if not self.landmarks:
            return []
        low, high = points.min(0) - reach, points.max(0) + reach
        (left, top), (right, bottom) = (low // CELL).astype(int), (high // CELL).astype(int)
        if (right - left + 1) * (bottom - top + 1) > len(self.landmarks):
            found = range(len(self.landmarks))
        else:
            found = sorted({n for x in range(left, right + 1) for y in range(top, bottom + 1) for n in self.cells.get((x, y), ())})
        return [one for one in (self.landmarks[n] for n in found) if (one.low < high).all() and (one.high > low).all()]

    def overlap(self, points, half):
        """How far a road so wide on each side reaches into landmarks, at worst. 0 if it is clear of them."""
        worst = 0.0
        for one in self.near(points, half):
            worst = max(worst, float(one.depth(dense(points)).max()) + half)
        return worst
