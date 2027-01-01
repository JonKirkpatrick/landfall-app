"""Beds for the sea, lakes and rivers, and how high the water in them stands."""

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from scipy.ndimage import (distance_transform_edt, find_objects, gaussian_filter, label, map_coordinates, maximum_filter,
                           minimum_filter)

from . import features, strips
from .progress import counted, nothing
from .recipe import SEA, TEXEL

NONE = -1000.0     # The height of the water where there is none
DRY = 0.1          # Metres above the sea that land stays at least

SHELF = 34.6       # Metres from the shore. Up to there the sea gets SLOPE deeper per metre. These are SHORE_SHELF and
SLOPE = 0.13       # SHORE_SLOPE of the game's waves, in bin/shaders/common/water.glsl
STEEPEST = 0.5     # Metres deeper per metre beyond the shelf, at most
BEACH = 0.1        # Metres that a low shore rises per metre from the sea, at most, and how much more per metre from there
BEACH_BEND = 0.005
BEACH_REACH = 40.0
LOW, HIGH = 4.0, 9.0  # Metres. Shores that rise to less than LOW within a few steps are beaches, above HIGH cliffs
SHELTERED = 16.0   # Metres. How deep harbours and bays are taken to be in the middle, where nothing is known
KNOWN = 3.0        # Metres. Where the coarse map has less than this, it does not know of the water
DEEPEST = 400.0

SMALLEST_LAKE = 25  # Texels
SHORE = 0.2        # Metres that the shore of a lake is higher than its water, at least

# Metres from the middle to the edge, and of depth, for those that have no outline
FLOW = {"river": (6.0, 1.5), "canal": (5.0, 2.0), "stream": (3.0, 0.5)}
BANK = 0.4         # Metres that the ground may rise per metre at the edge of rivers and lakes
BANK_BEND = 0.03   # How much more with every metre from there, so that cliffs nearby stay
BANK_REACH = 20.0
DEEPEST_CUT = 8.0  # Metres. Where the land is higher than that above a river, it runs underground
STEP = 8.0         # Metres between points along a river
HIDDEN = 0.1, 0.8  # Metres that water is below the ground, at least, in the texels beside it. For drawing its edge


def coarse_depths(recipe, path):
    """At every texel, the depth of the sea in metres and how far to trust it, from 0 to 1."""
    with rasterio.open(path) as src:
        north, west = recipe.frame.to_degrees(*recipe.grid)
        per_north, per_east = recipe.frame.metres_per_degree
        rows, cols = recipe.shape
        depth = -src.read(1).astype(np.float32)
        profile = dict(driver="GTiff", count=2, dtype="float32", width=src.width, height=src.height, crs=src.crs,
                       transform=src.transform)
    # No trust at the edge of what is known, so there is no step
    trust = np.clip(gaussian_filter((depth > KNOWN).astype(np.float32), 1.0) * 2 - 1, 0, 1)
    with MemoryFile() as memory:
        with memory.open(**profile) as dst:
            dst.write(np.stack([depth, trust]))
        with memory.open() as src, WarpedVRT(
                src, crs=src.crs, transform=from_origin(west, north, TEXEL / per_east, TEXEL / per_north),
                width=cols, height=rows, resampling=Resampling.bilinear) as flat:
            return flat.read()


def beach(land, wet, progress=nothing):
    """Lets low land run out into the sea. Copernicus has the sea at 0 and what is beside it a step higher."""
    if not wet.any() or wet.all():
        return land
    near = 2 * round(24.0 / TEXEL) + 1
    result = land.astype(np.float32)

    def work(wide, inner, strip):
        ground, sea = land[wide], wet[wide]
        if not sea.any():
            return
        away = (distance_transform_edt(~sea) - 0.5) * TEXEL
        rise = SEA + DRY + away * (BEACH + BEACH_BEND * away)
        share = np.clip((HIGH - maximum_filter(ground, near)) / (HIGH - LOW), 0, 1)
        fade = np.clip((BEACH_REACH - away) / (BEACH_REACH / 2), 0, 1)
        result[strip] = np.where(sea, ground, ground + (np.minimum(ground, rise) - ground) * share * fade)[inner]

    strips.each(len(land), 32, work, progress)  # Four times as far as BEACH_REACH
    return result


OPEN = 768  # Texels. So far from the shore nothing depends on how far it is: 3 km


def sea_bed(land, wet, known, trust, progress=nothing):
    """Lowers the land under the sea. Nothing on dry land changes, so the coast stays where it is."""
    if not wet.any():
        return land
    result = land.astype(np.float32)

    def work(wide, inner, strip):
        sea = wet[wide]
        if not sea[inner].any():
            return
        away = np.maximum(distance_transform_edt(np.pad(sea, 1, mode="edge"))[1:-1, 1:-1][inner] * TEXEL - TEXEL / 2, 0) \
            if not sea.all() else np.full(land[strip].shape, 1e4)
        usual = SHELTERED * (1 - np.exp(-away / 70.0))
        depth = usual + (np.maximum(known[strip], usual * 0.6) - usual) * trust[strip]
        depth = np.minimum(depth, SLOPE * np.minimum(away, SHELF) + STEEPEST * np.maximum(away - SHELF, 0))
        depth = np.clip(depth, 0.15, DEEPEST).astype(np.float32)
        result[strip] = np.where(wet[strip], np.minimum(land[strip], SEA - depth), land[strip])

    strips.each(len(land), OPEN, work, progress, height=2 * strips.ROWS, at_once=2)
    return result


def lake_beds(land, parts, wet, progress=nothing):
    """Lakes get a bed that is deepest far from the shore, more so in large ones.

    `parts` has a number for each lake at its texels, since two that touch can be at different heights, on both sides
    of a dam. `wet` are the texels of other water. Returns the land and the height of the water."""
    land = land.copy()
    water = np.full(land.shape, NONE, np.float32)
    parts = np.where(wet, 0, parts)
    drawn = parts > 0
    done = []
    for i, place in enumerate(counted(find_objects(parts), progress, "lakes"), 1):
        if place is None:  # Covered by others
            continue
        place = tuple(slice(max(s.start - 6, 0), s.stop + 6) for s in place)
        inside = parts[place] == i
        size = int(inside.sum())
        if size < SMALLEST_LAKE:
            continue
        ground = land[place]
        near = distance_transform_edt(~inside)
        ring = (near > 0) & (near <= 2) & ~drawn[place] & ~wet[place]
        # Copernicus has made most lakes level already. Bumps by the shore are trees
        height = float(np.percentile(ground[inside], 25))
        if ring.any():
            height = min(height, float(np.percentile(ground[ring], 25)) - SHORE)
        height = max(height, SEA)
        away = distance_transform_edt(np.pad(inside, 1, mode="edge"))[1:-1, 1:-1] * TEXEL - TEXEL / 2
        furthest = float(away.max())
        deepest = np.clip(1.4 * (size * TEXEL ** 2 / 1e4) ** 0.36, 0.8, 40.0)
        rest = 1 - np.clip(away / furthest, 0, 1)
        depth = np.maximum(np.minimum(deepest * (1 - rest * rest), 0.25 * away), 0.15)
        ground[inside] = np.minimum(ground, height - depth)[inside]
        water[place][inside] = height
        done.append((height, i, place))
    # The highest last, so that the shore of a low lake never lets a higher one out
    for height, i, place in sorted(done, key=lambda lake: lake[:2]):
        away = (distance_transform_edt(parts[place] != i) - 0.5) * TEXEL
        shore = (away > 0) & (away < BANK_REACH) & ~drawn[place] & ~wet[place]
        ground = land[place]
        ground[shore] = np.minimum(ground, height + SHORE + away * (BANK + BANK_BEND * away))[shore]
        ring = shore & (away < 2 * TEXEL)
        ground[ring] = np.maximum(ground[ring], height + SHORE)
    return land, water


def follow(flows, ground, fixed):
    """The height of the water along rivers, which only ever run down, except into a lake that is known to be higher.

    `ground` and `fixed` give the height of the land at points, and of water that is already there, or NONE.
    Returns lists of points with heights: one array of x, y, height for each flow."""
    keys, places, chains = {}, [], []
    after, before = [], []

    def point(key, place):
        if key not in keys:
            keys[key] = len(places)
            places.append(place)
            after.append([])
            before.append(0)
        return keys[key]

    for n, flow in enumerate(flows):
        chain = [point(flow.nodes[0], flow.points[0])]
        for k in range(1, len(flow.nodes)):
            a, b = flow.points[k - 1], flow.points[k]
            pieces = max(int(np.ceil(np.hypot(*(b - a)) / STEP)), 1)
            for j in range(1, pieces):
                chain.append(point((n, k, j), a + (b - a) * j / pieces))
            chain.append(point(flow.nodes[k], b))
        chains.append(chain)
        for a, b in zip(chain[:-1], chain[1:]):
            after[a].append(b)
            before[b] += 1
    if not places:
        return []
    places = np.array(places)
    land, known = ground(places), fixed(places)
    height = land.copy()
    done = np.zeros(len(places), bool)
    ready = [i for i, n in enumerate(before) if not n]
    waiting = iter(range(len(places)))
    while True:
        if not ready:  # The rest runs in circles, so it has to begin somewhere
            ready = [i for i in waiting if not done[i]][:1] if not done.all() else []
            waiting = iter(range(len(places)))
            if not ready:
                break
        i = ready.pop()
        if done[i]:
            continue
        done[i] = True
        if known[i] != NONE:
            height[i] = known[i]
        height[i] = max(height[i], SEA)
        for j in after[i]:
            if not done[j]:
                height[j] = min(height[j], height[i])
                before[j] -= 1
                if before[j] <= 0:
                    ready.append(j)
    return [np.column_stack([places[chain], height[chain]]) for chain in chains]


def under_banks(surface, land):
    """Carries the water on a few steps under the ground beside it, so that whoever draws it finds its edge where the
    two meet. There it is always below the ground, also where a slope falls away beside a stream."""
    surface = surface.copy()
    for hidden in HIDDEN:
        beside = maximum_filter(surface, 3)
        new = (surface == NONE) & (beside != NONE)
        surface[new] = np.minimum(beside[new], land[new] - hidden)
    return surface


def at(field, order=1):
    """Reads a field at points in metres."""
    return lambda p: map_coordinates(field, (p[:, ::-1] / TEXEL - 0.5).T, order=order, mode="nearest")


def river_beds(land, water, flows, outlines, wet, progress=nothing):
    """Cuts rivers and streams into the land, and adds their water to `water`.

    Also returns the outlines without a river in them, numbered. Their height is not known."""
    land, water = land.copy(), water.copy()
    standing = np.where(wet, SEA, water).astype(np.float32)
    lowest = minimum_filter(land, 3)  # Lines and heights are not always in quite the same place
    courses = follow(flows, at(lowest), at(standing, order=0))
    still = standing != NONE
    del standing  # Large, as all of these

    # Rivers with an outline are as high as the nearest point of their middle
    broad = (features.draw(outlines, land.shape) > 0) & ~still
    middle = np.full(land.shape, np.nan, np.float32)
    for course in courses:
        x, y = (course[:, :2].T / TEXEL).astype(int)
        good = (x >= 0) & (y >= 0) & (x < land.shape[1]) & (y < land.shape[0])
        middle[y[good], x[good]] = course[good, 2]
    leftover = np.zeros(land.shape, np.int32)
    parts, _ = label(broad, np.ones((3, 3)))
    for i, place in enumerate(find_objects(parts), 1):
        place = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in place)
        inside = parts[place] == i
        heights = np.where(inside, middle[place], np.nan)
        if np.isnan(heights).all():
            leftover[place][inside] = i
            continue
        nearest = distance_transform_edt(np.isnan(heights), return_distances=False, return_indices=True)
        surface = heights[tuple(nearest)]
        away = distance_transform_edt(np.pad(inside, 1, mode="edge"))[1:-1, 1:-1] * TEXEL - TEXEL / 2
        depth = np.clip(0.25 * away, 0.15, 3.0)
        inside &= land[place] - surface < DEEPEST_CUT
        land[place][inside] = np.minimum(land[place], surface - depth)[inside]
        water[place][inside] = surface[inside]

    ground = at(lowest)
    for flow, course in counted(list(zip(flows, courses)), progress, "rivers and streams"):
        half, deep = FLOW[flow.tags["waterway"]]
        width = features.number(flow.tags.get("width"))
        half = min(max(width / 2 if width else half, 3.0), 60.0)  # Narrower would fall between the texels
        if flow.tags.get("tunnel", "no") != "no":
            continue
        above = ground(course[:, :2]) - course[:, 2] < DEEPEST_CUT
        for a, b in zip(course[:-1][above[:-1] & above[1:]], course[1:][above[:-1] & above[1:]]):
            cut(land, water, still, a, b, half, deep)
    return land, water, leftover


def cut(land, water, still, a, b, half, deep):
    """A piece of a river from a to b, each x, y and the height of the water."""
    reach = half + BANK_REACH
    low = np.maximum(np.floor((np.minimum(a, b)[:2] - reach) / TEXEL).astype(int), 0)
    high = np.minimum(np.ceil((np.maximum(a, b)[:2] + reach) / TEXEL).astype(int) + 1, land.shape[::-1])
    if (low >= high).any():
        return
    window = slice(low[1], high[1]), slice(low[0], high[0])
    x = (np.arange(low[0], high[0]) + 0.5) * TEXEL - a[0]
    y = ((np.arange(low[1], high[1]) + 0.5) * TEXEL - a[1])[:, None]
    dx, dy = b[:2] - a[:2]
    length = dx * dx + dy * dy
    along = np.clip((x * dx + y * dy) / length, 0, 1) if length > 0 else np.zeros((len(y), len(x)))
    away = np.hypot(x - along * dx, y - along * dy)
    surface = a[2] + along * (b[2] - a[2])
    within = away < half
    most = np.where(within, surface - np.maximum(deep * (1 - (away / half) ** 2), 0.1), surface + SHORE + (away - half) * (BANK + BANK_BEND * (away - half)))
    most[(away > reach) | still[window]] = np.inf
    np.minimum(land[window], most, out=land[window], casting="same_kind")
    new = within & ~still[window]
    water[window] = np.where(new, np.maximum(water[window], surface), water[window])
