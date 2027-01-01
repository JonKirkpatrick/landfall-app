"""Takes buildings out of the heights, and levels the ground for landmarks.

Copernicus measured the tops of things, in pixels of 30 m. A building shows up as a low, wide bump.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_opening

from . import features, strips
from .progress import counted, nothing
from .recipe import SEA, TEXEL

PIXEL = 30.0       # Metres, of Copernicus
CERTAINTY = 1.4    # How much higher than expected the bump of a building may be
STOREY = 3.2       # Metres
SMALL, LARGE = 100.0, 300.0  # Metres. Bumps up to so wide are looked for, around ordinary and around large buildings
LARGE_AREA = 5000.0          # Square metres
DRY = 0.1          # Metres above the sea that land stays at least
MATTERS = 160      # Texels. What is further away changes nothing: the widest filters reach 80, one after the other
MARGIN = 5.0       # Metres of level ground around a landmark
MOST = 6.0         # Metres that the ground is raised or lowered for one, at most

FAMOUS = {"parliament", "cathedral", "castle", "palace", "stadium", "triumphal_arch"}


def height_of(shape):
    """Metres, as far as one can tell."""
    if (known := features.number(shape.tags.get("height"))) is not None:
        return min(known, 400.0)
    if (levels := features.number(shape.tags.get("building:levels") or shape.tags.get("floors"))) is not None:
        return min(levels * STOREY + 1.5, 400.0)
    return 6.0 if shape.area < 250 else 9.0


def is_landmark(shape, names=()):
    tags = shape.tags
    return (tags.get("name") in names or "wikidata" in tags or "wikipedia" in tags or "historic" in tags
            or tags["building"] in FAMOUS or tags.get("tourism") in ("museum", "attraction") or tags.get("leisure") == "stadium")


def remove(land, buildings, progress=nothing):
    """Lowers what stands out around buildings, but never by more than those buildings can explain."""
    groups = []
    for size, group in ((SMALL, [b for b in buildings if b.area < LARGE_AREA]),
                        (LARGE, [b for b in buildings if b.area >= LARGE_AREA])):
        if group:
            groups.append((size, features.draw(group, land.shape, [height_of(b) for b in group])))
    result = np.empty_like(land)

    def work(wide, inner, strip):
        ground = land[wide]
        lower = np.zeros_like(ground)
        for size, drawn in groups:
            lower = np.maximum(lower, bumps(ground, drawn[wide], size))
        cleared = ground - np.minimum(gaussian_filter(lower, 1.0), ground)
        # The coast stays where it was
        result[strip] = np.where(ground < SEA + DRY, ground, np.maximum(cleared, SEA + DRY))[inner]

    strips.each(len(land), MATTERS, work, progress)
    return result


def bumps(land, heights, size):
    """How much of the land is buildings, whose `heights` are drawn on it, if their bumps are up to `size` wide."""
    expected = gaussian_filter(heights, PIXEL / 2.355 / TEXEL) * CERTAINTY
    stands_out = land - grey_opening(land, size=2 * round(size / TEXEL / 2) + 1)
    # On uneven land that can be lower than the ground really is. So also look at the ground without buildings nearby
    clear = (expected < 0.5).astype(np.float32)
    share = gaussian_filter(clear, size / 3 / TEXEL, truncate=2.5)
    nearby = gaussian_filter(land * clear, size / 3 / TEXEL, truncate=2.5) / np.maximum(share, 1e-3)
    stands_out = np.where(share > 0.05, np.minimum(stands_out, np.maximum(land - nearby, 0)), stands_out)
    return np.minimum(expected, stands_out)


def level(land, landmarks, wet, progress=nothing):
    """Makes the ground level under each landmark, and lets it run out into the land around."""
    result = land.copy()
    own = features.numbered(landmarks, land.shape, touched=True)
    for i, landmark in enumerate(counted(landmarks, progress, "landmarks"), 1):
        points = np.vstack([piece[0] for piece in landmark.rings]) / TEXEL
        reach = 20
        low = np.maximum(np.floor(points.min(0)).astype(int) - reach, 0)
        high = np.minimum(np.ceil(points.max(0)).astype(int) + reach, land.shape[::-1])
        if (low >= high).any():
            continue
        window = slice(low[1], high[1]), slice(low[0], high[0])
        mine = own[window] == i
        under = mine & ~wet[window]
        if not under.any():
            continue
        height = max(float(np.median(land[window][under])), SEA + 2 * DRY)
        away = distance_transform_edt(~mine) * TEXEL - MARGIN
        # The more it is cut into a slope, the further the slope is moved
        change = np.clip(height - land[window], -MOST, MOST)
        # The game shows bare rock on slopes above 0.5, so this must add little to the slope of the hill
        run = np.clip(8 * np.abs(change[mine]).max(), 16.0, reach * TEXEL - 12.0)
        share = 1 - np.clip(away / run, 0, 1)
        share = share * share * (3 - 2 * share)
        share[wet[window] | (own[window] != i) & (own[window] != 0)] = 0
        result[window] += change * share
    return result
