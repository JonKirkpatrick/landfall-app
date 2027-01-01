"""Water and buildings from OpenStreetMap, in metres east and south of the first texel's corner."""

import re
from dataclasses import dataclass

import numpy as np
import osmium
from rasterio import Affine
from rasterio.features import rasterize

from .recipe import TEXEL

FLOWING = {"river", "stream", "canal", "ditch", "drain", "lock", "rapids", "oxbow_river"}
LINES = {"river", "stream", "canal"}
NOT_WATER = {"wastewater", "fountain", "moat_dry"}


@dataclass(frozen=True)
class Shape:
    rings: list          # Lists of rings, the first of each around the others, which are holes
    tags: dict
    id: str = ""         # Such as way/39248805

    @property
    def area(self):
        return sum(abs(ring_area(r)) * (1 if i == 0 else -1) for piece in self.rings for i, r in enumerate(piece))


@dataclass(frozen=True)
class Flow:
    nodes: list          # Ids, from the source to the mouth
    points: np.ndarray
    tags: dict


@dataclass(frozen=True)
class Features:
    lakes: list
    rivers: list         # Outlines, where a river has one
    flows: list
    buildings: list


def ring_area(ring):
    x, y = ring[:, 0], ring[:, 1]
    return float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def areas(recipe, path, kind_of):
    """Each area in or beside the region with what `kind_of` makes of its tags, unless that is nothing."""
    corner, size = np.array(recipe.grid), np.array(recipe.shape[::-1]) * TEXEL

    def points(nodes):
        return np.array([recipe.frame.to_metres(n.lat, n.lon) for n in nodes]) - corner

    for thing in osmium.FileProcessor(str(path)).with_areas():
        if not thing.is_area() or not (kind := kind_of(tags := dict(thing.tags))):
            continue
        rings = [[points(outer)] + [points(inner) for inner in thing.inner_rings(outer)] for outer in thing.outer_rings()]
        if any((piece[0].max(0) > 0).all() and (piece[0].min(0) < size).all() for piece in rings):
            yield Shape(rings, tags), kind


def read(recipe, path):
    found = Features([], [], [], [])
    corner, size = np.array(recipe.grid), np.array(recipe.shape[::-1]) * TEXEL

    def points(nodes):
        return np.array([recipe.frame.to_metres(n.lat, n.lon) for n in nodes]) - corner

    def near(p):
        return (p.max(0) > 0).all() and (p.min(0) < size).all()

    things = osmium.FileProcessor(str(path)).with_areas(osmium.filter.KeyFilter("natural", "waterway", "building")) \
        .with_filter(osmium.filter.KeyFilter("natural", "waterway", "building"))
    for thing in things:
        tags = dict(thing.tags)
        if thing.is_way() and tags.get("waterway") in LINES and tags.get("intermittent") != "yes":
            nodes = [n for n in thing.nodes if n.location.valid()]
            if len(nodes) > 1 and near(p := points(nodes)):
                found.flows.append(Flow([n.ref for n in nodes], p, tags))
        elif thing.is_area():
            water = tags.get("natural") == "water" or tags.get("waterway") == "riverbank"
            building = tags.get("building", "no") != "no"
            if not water and not building or tags.get("intermittent") == "yes" or tags.get("water") in NOT_WATER:
                continue
            if building and (tags["building"] == "roof" or tags.get("location") == "underground"):
                continue
            rings = [[points(outer)] + [points(inner) for inner in thing.inner_rings(outer)] for outer in thing.outer_rings()]
            if not rings or not any(near(piece[0]) for piece in rings):
                continue
            flowing = tags.get("water") in FLOWING or tags.get("waterway") == "riverbank"
            (found.buildings if building else found.rivers if flowing else found.lakes).append(
                Shape(rings, tags, f"{'way' if thing.from_way() else 'relation'}/{thing.orig_id()}"))
    return found


def draw(shapes, shape, values=None, touched=False):
    """Fills shapes on the region's texels. Each has the value 1, or its own; where they overlap, the last one's."""
    polygons = [({"type": "MultiPolygon", "coordinates": [[r.tolist() for r in piece] for piece in s.rings]}, v)
                for s, v in zip(shapes, values if values is not None else [1.0] * len(shapes))]
    if not polygons:
        return np.zeros(shape, np.float32)
    return rasterize(polygons, out_shape=shape, transform=Affine(TEXEL, 0, 0, 0, TEXEL, 0), dtype="float32",
                     all_touched=touched)


def numbered(shapes, shape, touched=False):
    """The number of the shape at each texel, from 1, or 0. Small ones lie on top of large ones."""
    order = sorted(range(len(shapes)), key=lambda i: -shapes[i].area)
    return draw([shapes[i] for i in order], shape, [i + 1 for i in order], touched).astype(np.int32)


def number(text):
    """The metres in a tag such as "12", "12.5 m" or "12;14", or None."""
    match = re.match(r"\s*(\d+(?:\.\d+)?)\s*(m\b|;|$)", text or "")
    return float(match[1]) if match else None
