"""What covers the land: woods, marshes, fields, towns. From OpenStreetMap, where somebody has mapped it."""

import numpy as np

from . import features

# The numbers in the tiles. They must agree with src/environment/Cover.h in the game
UNKNOWN, WOODS, SCRUB, HEATH, MARSH, GRASS, FIELD, ROCK, SAND, TOWN, WORKS, PARK, ICE = range(13)

KINDS = {
    "natural": {"wood": WOODS, "scrub": SCRUB, "heath": HEATH, "fell": HEATH, "tundra": HEATH, "moor": HEATH, "wetland": MARSH,
                "grassland": GRASS, "bare_rock": ROCK, "scree": ROCK, "shingle": SAND, "sand": SAND, "beach": SAND, "glacier": ICE},
    "landuse": {"forest": WOODS, "farmland": FIELD, "orchard": FIELD, "vineyard": FIELD, "meadow": GRASS, "grass": GRASS,
                "recreation_ground": GRASS, "village_green": GRASS, "farmyard": TOWN, "residential": TOWN, "cemetery": PARK,
                "commercial": WORKS, "retail": WORKS, "industrial": WORKS, "quarry": WORKS, "landfill": WORKS,
                "railway": WORKS, "construction": WORKS},
    "leisure": {"park": PARK, "garden": PARK, "golf_course": GRASS, "pitch": GRASS},
    "aeroway": {"apron": WORKS, "aerodrome": GRASS},
}


def kind_of(tags):
    """What grows says more than what the land is used for, so it is asked first."""
    if tags.get("wetland") in ("tidalflat", "saltmarsh", "mangrove"):
        return UNKNOWN  # The sea has its own shore
    return next((kinds[tags[key]] for key, kinds in KINDS.items() if tags.get(key) in kinds), UNKNOWN)


def read(recipe, path):
    return list(features.areas(recipe, path, kind_of))


def build(shape, found):
    """The kind at each texel. Small shapes lie on top of large ones: a park in a town, a town in a forest."""
    if not found:
        return np.zeros(shape, np.uint8)
    found = sorted(found, key=lambda f: -f[0].area)
    return features.draw([s for s, _ in found], shape, [k for _, k in found]).astype(np.uint8)
