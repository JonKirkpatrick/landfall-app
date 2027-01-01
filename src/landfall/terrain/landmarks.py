"""The list of landmarks: well-known buildings, bridges, lighthouses, monuments. What they are and where, not how they look."""

import math
from dataclasses import dataclass

import numpy as np
import osmium

from . import buildings, features
from .recipe import RESOLUTION, TEXEL

MOST = 1000     # In a region. Those that matter less are left out
LARGEST = 400.0  # Metres. What is longer is a place rather than a thing, unless it is a building or a bridge
STRAIGHT = 0.35  # Metres that a corner has to stand out, to be one

# What a thing is, by its tags. The first that fits counts. Any of these has to have a name
NAMED = (("man_made", "lighthouse", "lighthouse"), ("man_made", "obelisk", "monument"), ("historic", "monument", "monument"),
         ("historic", "castle|fort", "castle"))
# And these a page in Wikidata as well, since most of them are nothing special
KNOWN = (("man_made", "bridge", "bridge"), ("man_made", "tower|water_tower|windmill|chimney|observatory|cross|gasometer", "tower"),
         ("historic", "memorial", "monument"), ("historic", "tower", "tower"), ("historic", "ruins|city_gate|ship|aircraft", "other"),
         ("tourism", "artwork", "artwork"), ("tourism", "attraction|museum", "other"), ("leisure", "stadium", "other"))
FLAT = {"plaque", "blue_plaque", "stolperstein", "bench", "tree", "mural", "graffiti", "painting", "mosaic"}
LAND = "natural", "waterway", "place", "boundary"  # Waterfalls, islands and parks are no buildings

# For Overpass. Buildings come with the roads
WANTED = "\n".join([f'  nwr[{key}~"^({values})$"][name];' for key, values, _ in NAMED]
                   + [f'  nwr[{key}~"^({values})$"][wikidata];' for key, values, _ in KNOWN] + ["  way[bridge][wikidata];"])

TAGS = ("building", "man_made", "historic", "tourism", "leisure", "amenity", "religion", "denomination", "bridge", "bridge:structure",
        "height", "building:levels", "building:material", "building:colour", "roof:shape", "roof:material", "roof:colour",
        "material", "architect", "artist_name", "start_date")


@dataclass(frozen=True)
class Found:
    id: str             # Such as way/39248805
    kind: str
    tags: dict
    points: np.ndarray  # Metres east and south of the first tile: around it, along it, or only one
    nodes: tuple = ()   # Of a line, to join it to others
    closed: bool = False

    @property
    def middle(self):
        return (self.points.min(0) + self.points.max(0)) / 2

    @property
    def length(self):
        return float(np.ptp(self.points, axis=0).max())

    @property
    def area(self):
        return abs(features.ring_area(self.points)) if self.closed else 0.0


def kind_of(tags):
    """What kind of landmark has such tags, or None. Buildings are for buildings.is_landmark to judge."""
    if tags.get("building", "no") != "no" or tags.get("memorial") in FLAT or tags.get("artwork_type") in FLAT:
        return None
    if "wikidata" in tags and tags.get("bridge", "no") != "no":
        return "bridge"
    for table, needed in (NAMED, "name"), (KNOWN, "wikidata"):
        for key, values, kind in table:
            if tags.get(key) in values.split("|") and needed in tags:
                return None if kind == "other" and any(k in tags for k in LAND) else kind
    return None


def name_of(tags):
    return tags.get("bridge:name") or tags.get("name") or tags.get("name:en")


def pages_of_roads(path):
    """Pages in Wikidata about a road or railway rather than a bridge of it: they are also on parts that are no bridge."""
    return {way.tags["wikidata"] for way in osmium.FileProcessor(str(path), osmium.osm.WAY).with_filter(osmium.filter.KeyFilter("wikidata"))
            if ("highway" in way.tags or "railway" in way.tags) and way.tags.get("bridge", "no") == "no"}


def read(recipe, path, built, roads):
    """All there are in the region, the most important first. `built` are the buildings that were read already, and `roads`
    is the file with the roads."""
    shift = np.array(recipe.grid) - recipe.corner
    found = [Found(b.id, "building", b.tags, max((piece[0] for piece in b.rings), key=lambda r: abs(features.ring_area(r))) + shift,
                   closed=True) for b in built if name_of(b.tags) and buildings.is_landmark(b, recipe.landmarks)]
    lines, of_roads = [], pages_of_roads(roads)

    def points(nodes):
        return np.array([recipe.frame.to_metres(n.lat, n.lon) for n in nodes]) - recipe.corner

    keys = osmium.filter.KeyFilter("man_made", "historic", "tourism", "leisure", "bridge")
    for thing in osmium.FileProcessor(str(path)).with_areas(keys).with_filter(keys):
        if thing.is_relation() or not (kind := kind_of(tags := dict(thing.tags))) or not name_of(tags):
            continue
        if thing.is_node():
            found.append(Found(f"node/{thing.id}", kind, tags, points([thing.location])))
        elif thing.is_area():
            rings = [points(ring) for ring in thing.outer_rings()]
            if rings:
                ring = max(rings, key=lambda r: abs(features.ring_area(r)))
                found.append(Found(f"{'way' if thing.from_way() else 'relation'}/{thing.orig_id()}", kind, tags, ring, closed=True))
        elif kind == "bridge" and not thing.is_closed():
            nodes = [n for n in thing.nodes if n.location.valid()]
            if len(nodes) > 1:
                lines.append(Found(f"way/{thing.id}", kind, tags, points(nodes), tuple(n.ref for n in nodes)))
    found = [f for f in found + joined([line for line in lines if line.tags["wikidata"] not in of_roads]) if f.kind in ("building", "bridge") or f.length <= LARGEST]
    size = np.array(recipe.shape[::-1]) // RESOLUTION * RESOLUTION * TEXEL
    found = [f for f in found if ((f.middle >= 0) & (f.middle < size)).all()]
    return [described(recipe, f) for f in chosen(found)[:MOST]]


def outlines(recipe, listed):
    """The outlines of those that read() lists, as the roads count: in metres from the first texel's corner. No bridges, as
    roads run over them."""
    shift, found = np.array(recipe.grid) - recipe.corner, []
    for about in listed:
        if "outline" in about and about["kind"] != "bridge":
            cos, sin = math.cos(math.radians(about["turned"])), math.sin(math.radians(about["turned"]))
            north = np.array(about["outline"]) @ np.array([[cos, sin], [-sin, cos]])
            found.append(north * [1, -1] + about["at"] - shift)
    return found


def joined(lines):
    """A bridge is often in pieces, and has one line for each direction. This leaves the longest line of each."""
    bridges = {}
    for line in lines:
        bridges.setdefault(line.tags["wikidata"], []).append(line)
    result = []
    for pieces in bridges.values():
        chains = []
        while pieces:
            chain = pieces.pop(0)
            while piece := next((p for p in pieces if {p.nodes[0], p.nodes[-1]} & {chain.nodes[0], chain.nodes[-1]}), None):
                pieces.remove(piece)
                a, b = (chain.nodes, chain.points), (piece.nodes, piece.points)
                if a[0][-1] not in (b[0][0], b[0][-1]):
                    a = a[0][::-1], a[1][::-1]
                if b[0][0] != a[0][-1]:
                    b = b[0][::-1], b[1][::-1]
                chain = Found(min(chain.id, piece.id), "bridge", chain.tags, np.vstack([a[1], b[1][1:]]), a[0] + b[0][1:])
            chains.append(chain)
        result.append(max(chains, key=lambda c: np.linalg.norm(np.diff(c.points, axis=0), axis=1).sum()))
    return result


def chosen(found):
    """Each only once. First what is well known and more than a building in use, and of those the largest."""
    order = sorted(found, key=lambda f: ("wikidata" not in f.tags, not is_special(f), -f.area, -f.length, f.id))
    result, seen = [], set()
    for thing in order:
        page = thing.tags.get("wikidata")
        # A point within a building is mostly the same thing again
        if page in seen or len(thing.points) == 1 and any(within(thing.points[0], b.points) for b in result if b.kind == "building"):
            continue
        if page:
            seen.add(page)
        result.append(thing)
    return result


def is_special(thing):
    tags = thing.tags
    return (thing.kind != "building" or tags["building"] in buildings.FAMOUS or tags.get("amenity") == "place_of_worship"
            or "historic" in tags or "heritage" in tags or "tourism" in tags and tags["tourism"] != "hotel")


def within(point, ring):
    (x, y), a, b = point, ring, np.roll(ring, -1, axis=0)
    cuts = (a[:, 1] > y) != (b[:, 1] > y)
    a, b = a[cuts], b[cuts]
    return bool(np.count_nonzero(x < a[:, 0] + (y - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])) % 2)


def direction(points, closed):
    """Degrees, from -45 to 45, counted from east to north, by which most of its walls are turned."""
    steps = np.diff(np.vstack([points, points[:1]]) if closed else points, axis=0)
    angles, lengths = np.degrees(np.arctan2(steps[:, 1], steps[:, 0])), np.hypot(*steps.T)
    tries = np.arange(-180, 180) / 4
    off = np.abs((angles[None] - tries[:, None] + 45) % 90 - 45)
    return float(tries[np.argmax((lengths * np.maximum(0, 1 - off / 4)).sum(1))])


def simpler(points, closed):
    """Without the corners that hardly are any."""
    points, i = [tuple(p) for p in points], 0 if closed else 1
    while i < len(points) - (not closed) and len(points) > (4 if closed else 2):
        a, b, c = points[i - 1], points[i], points[(i + 1) % len(points)]
        long = math.dist(a, c)
        if long < 1e-6 or abs((c[0] - a[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (c[1] - a[1])) / long < STRAIGHT:
            points.pop(i)
            i = max(i - 1, 0 if closed else 1)
        else:
            i += 1
    return points


def described(recipe, thing):
    """As it goes into the region. Its shape is in axes of its own, x along most walls and y to the left of that."""
    north = thing.points * [1, -1]  # Counted to the north
    if thing.closed and np.allclose(north[0], north[-1]):
        north = north[:-1]
    turned, middle = 0.0, north[0]
    if len(north) > 1:
        turned = direction(north, thing.closed)
        cos, sin = math.cos(math.radians(turned)), math.sin(math.radians(turned))
        own = north @ np.array([[cos, -sin], [sin, cos]])
        centre = (own.min(0) + own.max(0)) / 2
        middle = np.array([[cos, -sin], [sin, cos]]) @ centre
        own = own - centre
        if thing.closed and features.ring_area(own) > 0:
            own = own[::-1]
    at = middle * [1, -1]
    latitude, longitude = recipe.frame.to_degrees(*(at + recipe.corner))
    about = {"id": thing.id, "name": name_of(thing.tags), "kind": thing.kind, "at": [round(float(v), 1) for v in at],
             "latLon": [round(latitude, 6), round(longitude, 6)], "turned": turned}
    for key, tag in ("english", "name:en"), ("wikidata", "wikidata"):
        if thing.tags.get(tag, about["name"]) != about["name"]:
            about[key] = thing.tags[tag]
    if tags := {t: thing.tags[t] for t in TAGS if t in thing.tags}:
        about["tags"] = tags
    if len(north) > 1:
        about["outline" if thing.closed else "line"] = [[round(x, 1), round(y, 1)] for x, y in simpler(own, thing.closed)]
    return about
