"""Roads as thick, soft ribbons: fewer, wider and smoother than they are, so that small errors do not show.

Roads, bridges and junctions are all the same shape, which the game's RoadRibbon.h describes."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .network import EVENER, WIDER, Network, wanted  # noqa: F401
from .progress import counted, nothing
from .recipe import SEA, TEXEL
from .roads import BANK, BANK_BEND, BANK_REACH
from .water import NONE

HIDDEN = 1.0       # Metres at each edge
EASE = 45.0        # Metres from a junction until a road is level from side to side


def soften(roads, ground=None, progress=nothing, landmarks=()):
    """Leaves out what is minor, turns tangles into plain junctions, and makes the rest wider and smoother.

    `ground` gives the height of the land at points. Roads keep clear of `landmarks`, which are outlines."""
    net = Network([r for r in roads if wanted(r)], ground or (lambda p: np.zeros(len(p))), progress, landmarks)
    net.simplify()
    return net.smoothed()


def below(course):
    """What the ground shows of a road: so much narrower that it stays hidden below the ribbon."""
    return replace(course, road=replace(course.road, points=course.points, width=max(course.road.width - 2 * HIDDEN, 1.0)))


def carve(land, surface, lines, progress=nothing):
    """Cuts the ground down to every ribbon, with a bank beside it. So none can come through one, however close
    another lies above it. Not where there is water, whose height is `surface`, unless that would come through too: then
    it goes on below the road. Returns both."""
    lower, dry = land.copy(), np.zeros(land.shape, bool)
    for _, line in counted(lines, progress, "roads"):
        for (ax, h, ay, wide, tilt), (bx, k, by, _, _) in zip(line[:-1], line[1:]):
            a, b, half = np.array((ax, ay)), np.array((bx, by)), wide + TEXEL * 0.75
            reach = half + BANK_REACH
            low = np.maximum(np.floor((np.minimum(a, b) - reach) / TEXEL).astype(int), 0)
            high = np.minimum(np.ceil((np.maximum(a, b) + reach) / TEXEL).astype(int), land.shape[::-1])
            if (low >= high).any():
                continue
            window = slice(low[1], high[1]), slice(low[0], high[0])
            if max(lower[window].max(), surface[window].max()) <= min(h, k) - abs(tilt) * half:
                continue
            x = (np.arange(low[0], high[0]) + 0.5) * TEXEL - a[0]
            y = ((np.arange(low[1], high[1]) + 0.5) * TEXEL - a[1])[:, None]
            dx, dy = b - a
            along = np.clip((x * dx + y * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
            aside = np.maximum(np.hypot(x - along * dx, y - along * dy) - half, 0)
            right = (y * dx - x * dy) / max(np.hypot(dx, dy), 1e-3)
            limit = h + along * (k - h) + tilt * np.clip(right, -half, half) + aside * (BANK + BANK_BEND * aside)
            np.minimum(lower[window], np.where(aside < BANK_REACH, limit, np.inf), out=lower[window])
            dry[window] |= (aside <= 0) & (surface[window] > limit - 0.1)
    wet = (surface != NONE) & ~(dry & (surface > SEA))
    return np.where(wet, land, lower).astype(np.float32), np.where(wet, surface, NONE).astype(np.float32)


def join(found):
    """The courses, joined into ribbons from one junction to the next.

    Each is whether it is paved, and rows of metres east, height, metres south, half the width, and how much it rises
    per metre to its right. All that meet lie in one plane there."""
    key = lambda p: tuple(p.round(2))
    edges, where = defaultdict(dict), {}
    for course in found:
        keys = [key(p) for p in course.points]
        for k, height, at in zip(keys, course.heights, course.points):
            where[k] = np.array((at[0], float(height), at[1]))
        for a, b in zip(keys[:-1], keys[1:]):
            if a != b:
                edges[a][b] = edges[b][a] = (course.road.width / 2, course.road.paved)

    def is_end(k):
        return len(edges[k]) != 2

    planes = {}
    for k, around in edges.items():
        if is_end(k) and len(around) > 1:
            ways = np.array([where[n] - where[k] for n in around])
            lengths = np.hypot(ways[:, 0], ways[:, 2])
            planes[k] = np.linalg.lstsq(np.vstack([ways[:, [0, 2]] / lengths[:, None], 0.02 * np.eye(2)]),
                                        np.concatenate([ways[:, 1] / lengths, [0, 0]]), rcond=None)[0]
    ribbons, done = [], set()
    for start in [k for k in edges if is_end(k)] + list(edges):  # Then what goes round in a circle
        for on in list(edges[start]):
            if (start, on) in done:
                continue
            line = [start, on]
            while not is_end(line[-1]) and line[-1] != start:
                line.append(next(n for n in edges[line[-1]] if n != line[-2]))
            done.update(zip(line[:-1], line[1:]))
            done.update(zip(line[1:], line[:-1]))
            half = np.array([edges[a][b][0] for a, b in zip(line[:-1], line[1:])])
            half = (np.concatenate([half[:1], half]) + np.concatenate([half, half[-1:]])) / 2
            for _ in range(40):  # Not wider from one step to the next
                half = np.convolve(np.pad(half, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
            at = np.array([where[k] for k in line])
            paved = np.mean([edges[a][b][1] for a, b in zip(line[:-1], line[1:])]) >= 0.5  # As most of it is
            ribbons.append((paved, np.column_stack([at, half, banks(at, planes.get(line[0]), planes.get(line[-1]))])))
    return ribbons


def banks(at, first, last):
    """How much a ribbon rises to its right: as the junctions at its ends do, and level further on."""
    way = np.gradient(at[:, [0, 2]], axis=0)
    way /= np.maximum(np.hypot(*way.T), 1e-6)[:, None]
    right = np.column_stack([-way[:, 1], way[:, 0]])
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(at[:, [0, 2]], axis=0).T))])
    ease = min(EASE, along[-1] / 2)
    bank = np.zeros(len(at))
    for plane, away in (first, along), (last, along[-1] - along):
        if plane is not None:
            t = np.clip(away / ease, 0, 1)
            bank += right @ plane * (1 - t * t * (3 - 2 * t))
    return bank
