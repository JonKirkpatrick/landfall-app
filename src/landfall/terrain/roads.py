"""Roads from OpenStreetMap: how high they lie, the ground along them, and the tiles the game draws them from."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import osmium
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from . import features, strips
from .progress import counted, nothing
from .recipe import TEXEL
from .water import NONE, at

# The tiles. All of this must match the game's Roads.h and common/roads.glsl
FINENESS = 2       # Texels along each side of a texel of height
RANGE = 8.0        # Metres from the edge of a road, inwards and outwards, that fit in a byte

LANE = 3.5         # Metres
NARROWEST = 2.4    # Metres. What is narrower would fall between the texels

# Metres of road, metres of shoulder to add when OpenStreetMap knows the number of lanes, and over how many metres
# its height is evened out: 0 leaves the ground as it is. Each half of a divided road is a way of its own.
KINDS = {
    "motorway": (10.0, 3.0, 40), "trunk": (9.0, 2.0, 35), "primary": (8.5, 1.0, 25), "secondary": (8.0, 1.0, 25),
    "tertiary": (7.5, 0.5, 20), "unclassified": (6.5, 0.0, 15), "residential": (7.0, 0.0, 15),
    "living_street": (6.0, 0.0, 15), "motorway_link": (6.0, 2.0, 30), "trunk_link": (6.0, 2.0, 25),
    "primary_link": (5.5, 1.0, 20), "secondary_link": (5.0, 1.0, 20), "tertiary_link": (5.0, 0.5, 15),
    "service": (4.5, 0.0, 12), "track": (3.0, 0.0, 10), "pedestrian": (5.0, 0.0, 12),
    "path": (2.4, 0.0, 0), "footway": (2.4, 0.0, 0), "cycleway": (3.0, 0.0, 0), "bridleway": (2.4, 0.0, 0),
}
NATURAL = {"track", "path", "footway", "bridleway"}  # Not paved, unless it is known that they are
UNPAVED = {"unpaved", "gravel", "fine_gravel", "compacted", "dirt", "earth", "ground", "grass", "mud", "sand",
           "pebblestone", "rock", "woodchips"}
MINOR = {"service": {"driveway", "parking_aisle", "drive-through", "emergency_access"}, "footway": {"sidewalk", "crossing"}}

STEP = 8.0         # Metres between points along a road
SHOULDER = 1.0     # Metres of level ground beside it
LEVEL = 4.0        # Metres to each side of the middle that are level at least: less would fall between the texels
BANK = 0.4         # Metres that a bank rises or falls per metre, at first
BANK_BEND = 0.03   # How much more with every metre from there
BANK_REACH = 24.0
ROOM = 5.5         # Metres from a road up to the deck of a bridge over it. The deck itself takes 1 of them
BRIDGE_EVEN = 8.0  # As above, for the bridges of paths
AROUND = 15.0      # Metres beside a bridge where Copernicus saw the bridge instead of the road below it
DECK = 1.0         # Metres that the ground stays below the top of a bridge, and more further from its ends, up to
BELOW = 2.5        # so much for one that carries cars, and
BELOW_PATH = 0.8   # so much for one that carries a path
WIDE = 4.0         # Metres from which it carries cars
FIRM = 5.0         # Metres from its ends where the ground reaches up to it
STEEPEST = 0.16    # Metres per metre, for roads that all lie in one plane where they meet
STRICT = 3e6       # How much that counts,
PLANE = 1e8        # and how much the plane does
BESIDE = 3e3       # How much it counts that a road is as high as the wider one it leaves, until
CLEAR = 3.0        # so many metres are between them
TUNNEL = 150.0     # Metres. One up to so long becomes an open road: the game has no tunnels
OVER = 12.0        # Metres beside such a road where what crosses it becomes a bridge
CULVERT = 25.0     # Metres. A bridge up to so long, with no road below it, becomes a bank with the water led through


@dataclass(frozen=True)
class Road:
    nodes: list         # Ids
    points: np.ndarray  # Metres east and south of the first texel's corner, one row each
    width: float
    paved: bool = True
    even: float = 0.0   # Metres over which its height is evened out
    bridge: bool = False
    name: str = ""
    layer: int = 0      # Which one is on top where two cross
    kind: str = ""      # As OpenStreetMap calls it
    oneway: bool = False  # Only from the first point to the last
    round: bool = False   # Part of a roundabout


def width_of(tags):
    """Metres, or None for what is not a road to paint."""
    kind = tags.get("highway")
    if (kind not in KINDS or tags.get("area") == "yes"
            or tags.get("indoor", "no") != "no" or tags.get(kind) in MINOR.get(kind, ())):
        return None
    usual, shoulder, _ = KINDS[kind]
    measured = features.number(tags.get("width"))
    if measured and 1.0 <= measured <= 60.0:
        return max(measured, NARROWEST)
    lanes = tags.get("lanes", "")
    if lanes.isdecimal() and 1 <= int(lanes) <= 12:
        return max(int(lanes) * LANE + shoulder, 4.0)
    return usual


def is_paved(tags):
    surface = tags.get("surface")
    return tags["highway"] not in NATURAL if surface is None else surface.split(":")[0] not in UNPAVED


def read(recipe, path):
    """The roads in and near the region."""
    corner = np.array(recipe.grid)
    size = np.array(recipe.shape[::-1]) * TEXEL
    roads, tunnels = [], []
    ways = osmium.FileProcessor(str(path)).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for way in ways:
        if not way.is_way():
            continue
        tags = dict(way.tags)
        width = width_of(tags)
        in_tunnel = tags.get("tunnel", "no") != "no"
        if width is None or in_tunnel and not KINDS[tags["highway"]][2]:
            continue
        nodes = [n for n in way.nodes if n.location.valid()]
        if len(nodes) < 2:
            continue
        points = np.array([recipe.frame.to_metres(n.lat, n.lon) for n in nodes]) - corner
        if in_tunnel and np.hypot(*np.diff(points, axis=0).T).sum() > TUNNEL:
            continue
        if (points.max(0) > -BANK_REACH).all() and (points.min(0) < size + BANK_REACH).all():
            oneway = tags.get("oneway", "yes" if tags["highway"] == "motorway" or tags.get("junction") == "roundabout" else "no")
            if oneway in ("-1", "reverse"):
                nodes, points = nodes[::-1], points[::-1]
            tunnels += [len(roads)] * in_tunnel
            roads.append(Road([n.ref for n in nodes], points, width * recipe.width_scale, is_paved(tags),
                              KINDS[tags["highway"]][2], tags.get("bridge", "no") != "no", tags.get("name", ""),
                              layer_of(tags), tags["highway"], oneway in ("yes", "true", "1", "-1", "reverse"),
                              tags.get("junction") in ("roundabout", "circular")))
    return bridge_over(roads, [roads[n] for n in tunnels])


def bridge_over(roads, tunnels):
    """The roads, with a bridge wherever one crosses what was a tunnel. The land above it is gone."""
    result = []
    for road in roads:
        spans = []
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(road.points, axis=0).T))])
        for below in tunnels if road.even and not road.bridge else ():
            if (below.layer >= road.layer or set(below.nodes) & set(road.nodes) or (below.points.max(0) < road.points.min(0)).any()
                    or (below.points.min(0) > road.points.max(0)).any()):
                continue
            a, way = road.points[:-1], np.diff(road.points, axis=0)
            for c, d in zip(below.points[:-1], np.diff(below.points, axis=0)):
                turn, gap = way[:, 0] * d[1] - way[:, 1] * d[0], c - a
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (gap[:, 0] * d[1] - gap[:, 1] * d[0]) / turn
                    u = (gap[:, 0] * way[:, 1] - gap[:, 1] * way[:, 0]) / turn
                for k in np.flatnonzero((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
                    middle, half = along[k] + t[k] * (along[k + 1] - along[k]), below.width / 2 + OVER
                    spans.append((max(middle - half, 0.0), min(middle + half, along[-1])))
        cuts = [0.0]  # From here to there on the ground, from there to the next a bridge, and so on
        for start, end in sorted(spans):
            if len(cuts) > 1 and start <= cuts[-1]:
                cuts[-1] = max(cuts[-1], end)
            else:
                cuts += [start, end]
        cuts.append(along[-1])
        if not spans:
            result.append(road)
            continue
        ids = {0.0: road.nodes[0], along[-1]: road.nodes[-1]}
        for n, (start, end) in enumerate(zip(cuts[:-1], cuts[1:])):
            if end <= start:
                continue
            inner = np.flatnonzero((along > start) & (along < end))
            at = np.concatenate([[start], along[inner], [end]])
            points = np.column_stack([np.interp(at, along, road.points[:, i]) for i in (0, 1)])
            nodes = [ids.setdefault(s, ("over", road.nodes[0], road.nodes[-1], round(s, 3))) for s in (start, end)]
            result.append(replace(road, nodes=[nodes[0], *(road.nodes[i] for i in inner), nodes[1]], points=points,
                                  bridge=bool(n % 2), layer=max(road.layer, 1) if n % 2 else road.layer))
    return result


def layer_of(tags):
    try:
        return int(tags["layer"])
    except (KeyError, ValueError):
        return int(tags.get("bridge", "no") != "no") - int(tags.get("tunnel", "no") != "no")


@dataclass(frozen=True)
class Course:
    """A road as short straight pieces, with the height at each point."""
    road: Road
    points: np.ndarray
    heights: np.ndarray


def crossings(roads, chains, places, progress=nothing):
    """Where a bridge passes over another road: which two, and for either the points before and after, and the share of
    the way between them."""
    first = np.concatenate([c[:-1] for c in chains])
    last = np.concatenate([c[1:] for c in chains])
    owner = np.repeat(np.arange(len(chains)), [len(c) - 1 for c in chains])
    layer = np.array([r.layer for r in roads])[owner]
    start, way = places[first], places[last] - places[first]
    low, high = np.minimum(start, start + way), np.maximum(start, start + way)
    found = []
    for n, road in enumerate(counted(roads, progress, "roads")):
        if not road.bridge:
            continue
        for k in np.flatnonzero(owner == n):
            near = np.flatnonzero((low <= high[k]).all(1) & (high >= low[k]).all(1) & (layer < road.layer))
            gap = start[near] - start[k]
            turn = way[k, 0] * way[near, 1] - way[k, 1] * way[near, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (gap[:, 0] * way[near, 1] - gap[:, 1] * way[near, 0]) / turn
                u = (gap[:, 0] * way[k, 1] - gap[:, 1] * way[k, 0]) / turn
            for i in np.flatnonzero((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
                other = near[i]
                if not {first[k], last[k]} & {first[other], last[other]}:
                    found.append((n, owner[other], first[k], last[k], t[i], first[other], last[other], u[i]))
    return found


def courses(roads, ground, planes=False, progress=nothing):
    """How high each road lies: near the ground, but even, and the same for all that meet in a point.

    `ground` gives the height of the land at points. Bridges take no notice of it, only of what they join and of the
    roads below them, which both give way until there is room. With `planes`, all roads that meet in a point lie in
    one plane there, whichever way they come, and none is steeper than STEEPEST if it can be helped."""
    places, index, chains = [], {}, []

    def point(key, place):
        if key not in index:
            index[key] = len(places)
            places.append(place)
        return index[key]

    for n, road in enumerate(roads):
        chain = [point(road.nodes[0], road.points[0])]
        for k, (a, b) in enumerate(zip(road.points[:-1], road.points[1:])):
            pieces = max(int(np.ceil(np.hypot(*(b - a)) / STEP)), 1)
            chain += [point((n, k, j), a + (b - a) * j / pieces) for j in range(1, pieces)]
            chain.append(point(road.nodes[k + 1], b))
        chains.append(np.array(chain))
    if not places:
        return []
    places = np.array(places)
    land = ground(places)
    over = [c for c in crossings(roads, chains, places, progress) if roads[c[1]].even]

    # The least squares of: how far it is from the ground, and how much its slope changes
    weight = np.zeros(len(places))
    first, middle, last, even = [], [], [], []
    ends, held, arms = {}, [], {}
    uses = Counter(place for chain in chains for place in chain[[0, -1]])
    for road, chain in zip(roads, chains):
        evened = road.even or road.bridge * BRIDGE_EVEN
        if not evened:
            continue
        lengths = np.hypot(*np.diff(places[chain], axis=0).T)
        if not road.bridge:
            np.add.at(weight, chain[:-1], lengths / 2)
            np.add.at(weight, chain[1:], lengths / 2)
        first.append(chain[:-2]), middle.append(chain[1:-1]), last.append(chain[2:])
        even.append(np.full(max(len(chain) - 2, 0), max(evened, 1.0)))
        if road.bridge:  # A path goes on along the ground, and so does whoever leaves a bridge that ends nowhere
            held += [end for end in chain[[0, -1]] if not road.even or uses[end] == 1]
        if not road.even:
            continue
        ends.setdefault(chain[0], []).append((chain[1], road.even))
        ends.setdefault(chain[-1], []).append((chain[-2], road.even))
        arms.setdefault(chain[0], []).append((road, chain))
        arms.setdefault(chain[-1], []).append((road, chain[::-1]))
    for here, meeting in ends.items():
        if len(meeting) == 2 and not planes:  # One road that is drawn in two parts
            (a, one), (b, two) = meeting
            first.append([a]), middle.append([here]), last.append([b]), even.append([max(min(one, two), 1.0)])
    a, b, c, even = (np.concatenate(part) for part in (first, middle, last, even))
    before, after = (np.maximum(np.hypot(*(places[p] - places[b]).T), 0.5) for p in (a, c))
    strength = even.astype(float) ** 2 / np.sqrt((before + after) / 2)
    row = np.arange(len(a))
    bend = csr_matrix((np.concatenate([strength / before, -strength / before - strength / after, strength / after]),
                       (np.concatenate([row, row, row]), np.concatenate([a, b, c]))), (len(a), len(places)))
    system = bend.T @ bend
    if planes:
        system = system + lie_flat(places, {k: v for k, v in ends.items() if len(v) > 1}) + lie_beside(places, arms.values())
    for upper, lower, *_, a, b, u in over:  # What was measured there is the bridge
        chain = chains[lower]
        middle_of = places[a] + (places[b] - places[a]) * u
        weight[chain[np.hypot(*(places[chain] - middle_of).T) < roads[upper].width / 2 + AROUND]] = 0
    weight[held] = np.maximum(weight[held], STEP)
    weight = np.maximum(weight, 1e-4)  # Paths have no other: they are as high as the ground, or the road they join
    system = system + csr_matrix((weight, (np.arange(len(places)),) * 2), (len(places),) * 2)

    # A few times, because what makes room in one place may take it in another
    tight, height = np.zeros(len(over), bool), None
    steps = np.unique(np.sort(np.concatenate([np.column_stack([c[:-1], c[1:]]) for c in chains]), axis=1), axis=0)
    span = np.maximum(np.hypot(*(places[steps[:, 1]] - places[steps[:, 0]]).T), 0.5)
    steep = np.zeros(len(steps))  # Which way each that is too steep climbs
    for _ in range(12 if planes else 5):
        rows = [over[i] for i in np.flatnonzero(tight)]
        where = np.array([[a, b, c, d] for _, _, a, b, _, c, d, _ in rows], int).reshape(-1, 4)
        share = np.array([[1 - t, t, u - 1, -u] for _, _, _, _, t, _, _, u in rows]).reshape(-1, 4)
        apart = csr_matrix((share.ravel(), (np.repeat(np.arange(len(rows)), 4), where.ravel())), (len(rows), len(places)))
        strict = 1000.0
        much = np.flatnonzero(steep)
        climb = csr_matrix((np.concatenate([-1 / span[much], 1 / span[much]]), (np.tile(np.arange(len(much)), 2), steps[much].T.ravel())),
                           (len(much), len(places)))
        height = splu((system + strict * apart.T @ apart + STRICT * climb.T @ climb).tocsc(), permc_spec="MMD_AT_PLUS_A",
                      diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(
            weight * land + strict * ROOM * apart.T @ np.ones(len(rows)) + STRICT * STEEPEST * climb.T @ steep[much])
        room = np.array([(1 - t) * height[a] + t * height[b] - (1 - u) * height[c] - u * height[d]
                         for _, _, a, b, t, c, d, u in over])
        slope = (height[steps[:, 1]] - height[steps[:, 0]]) / span
        fresh = (np.abs(slope) > STEEPEST * 1.05) & (steep == 0) & planes
        if not ((room < ROOM - 0.1) & ~tight).any() and not fresh.any():
            break
        steep[fresh] = np.sign(slope[fresh])
        tight |= room < ROOM - 0.1
    return [Course(road, places[chain], height[chain]) for road, chain in zip(roads, chains)]


def lie_flat(places, meetings):
    """The least squares that put all roads that meet into one plane. How it leans is worked out along with the
    heights, and then taken out of the equations again."""
    rows, cols, values = [], [], []
    for here, meeting in meetings.items():
        around = np.array([a for a, _ in meeting])
        ways = places[around] - places[here]
        far = np.maximum(np.hypot(*ways.T), 0.5)
        ways = ways / far[:, None]
        rises = np.column_stack([-1 / far, np.diag(1 / far)])
        # What is left of the slopes once the plane that fits them best has been taken away
        lean = np.linalg.solve(ways.T @ ways + 1e-3 * np.eye(2), ways.T)
        left = (np.eye(len(around)) - ways @ lean) @ rises
        part = PLANE * left.T @ left
        who = np.concatenate([[here], around])
        rows.append(np.repeat(who, len(who))), cols.append(np.tile(who, len(who))), values.append(part.ravel())
    if not rows:
        return csr_matrix((len(places),) * 2)
    return csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), (len(places),) * 2)


def lie_beside(places, meetings):
    """The least squares that keep a road as high as the wider one that it leaves, for as long as they lie side by side.
    Otherwise a slip road that climbs at once would tip the whole main road over."""
    rows, cols, values, count = [], [], [], 0
    for meeting in meetings:
        meeting = sorted(meeting, key=lambda arm: -arm[0].width)
        for k, (road, chain) in enumerate(meeting):
            for place in chain[1:]:
                # The nearest of the wider ones, and where along it
                best = None
                for other, main in meeting[:k]:
                    a, way = places[main[:-1]], np.diff(places[main], axis=0)
                    share = np.clip(((places[place] - a) * way).sum(1) / np.maximum((way ** 2).sum(1), 1e-9), 0, 1)
                    away = np.hypot(*(places[place] - a - share[:, None] * way).T)
                    i = away.argmin()
                    if away[i] < (road.width + other.width) / 2 + CLEAR and (best is None or away[i] < best[0]):
                        best = away[i], main[i], main[i + 1], share[i]
                if best is None:
                    break
                _, a, b, t = best
                rows += [count] * 3
                cols += [place, a, b]
                values += [1.0, t - 1.0, -t]
                count += 1
    level = csr_matrix((values, (rows, cols)), (count, len(places)))
    return BESIDE * level.T @ level


def paint(found, shape):
    """Numbers the pieces of roads, and says which one the middle of a road at each texel belongs to, from 0, or -1."""
    parts = [np.column_stack([c.points[:-1], c.heights[:-1], c.points[1:], c.heights[1:],
                              np.full(len(c.points) - 1, c.road.width / 2)]) for c in found]
    pieces = np.concatenate(parts) if parts else np.zeros((0, 7))
    painted = np.full(shape, -1, np.int32)
    for share in np.linspace(0, 1, int(STEP / 2) + 1):
        x, y = np.floor((pieces[:, 0:2] + (pieces[:, 3:5] - pieces[:, 0:2]) * share) / TEXEL).astype(int).T
        good = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
        painted[y[good], x[good]] = np.flatnonzero(good)
    return pieces, painted


def split(found, shape):
    """Those that lie on the ground, and the bridges that need to be built."""
    _, below = paint([c for c in found if not c.road.bridge], shape)
    ground, bridges = [], []
    for course in found:
        lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(course.points, axis=0).T))])
        if not course.road.bridge:
            ground.append(course)
            continue
        inner = course.points[(lengths > 5) & (lengths < lengths[-1] - 5)]
        x, y = np.floor(inner / TEXEL).astype(int).T
        good = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
        crosses = (below[y[good], x[good]] >= 0).any()
        (ground if lengths[-1] <= CULVERT and not crosses else bridges).append(course)
    return ground, bridges


def grade(land, surface, wet, lakes, found, bridges=(), progress=nothing):
    """Levels the ground across roads, with banks beside them. Streams go through below them.

    `surface` is the height of the water, `wet` the sea and `lakes` what else must not be filled in. Where there is
    too little room below a bridge, the ground is dug away."""
    pieces, painted = paint([c for c in found if c.road.even > 0], land.shape)
    if not (painted >= 0).any():
        return dig(land, surface, wet, np.zeros(land.shape, bool), found, bridges), surface
    reach = BANK_REACH + pieces[:, 6].max() + SHOULDER + TEXEL
    before, standing = land, surface
    land, surface, level = land.copy(), surface.copy(), np.zeros(land.shape, bool)

    def work(wide, inner, strip):
        if not (painted[wide] >= 0).any():
            return
        away, nearest = distance_transform_edt(painted[wide] < 0, return_indices=True)
        close = away * TEXEL < reach
        close[:inner.start] = close[inner.stop:] = False
        rows, cols = np.nonzero(close)
        near = pieces[painted[wide][nearest[0][close], nearest[1][close]]]
        rows += wide.start
        x, y = (cols + 0.5) * TEXEL - near[:, 0], (rows + 0.5) * TEXEL - near[:, 1]
        dx, dy = near[:, 3] - near[:, 0], near[:, 4] - near[:, 1]
        along = np.clip((x * dx + y * dy) / np.maximum(dx * dx + dy * dy, 1e-6), 0, 1)
        height = near[:, 2] + along * (near[:, 5] - near[:, 2])
        away = np.maximum(np.hypot(x - along * dx, y - along * dy) - np.maximum(near[:, 6] + SHOULDER, LEVEL), 0)

        here = rows, cols
        ground, water, sea = before[here], standing[here], wet[here]
        stream = (water != NONE) & ~sea & ~lakes[here]
        rise = away * (BANK + BANK_BEND * away)
        banked = np.clip(ground, height - rise, height + rise)
        change = (away < BANK_REACH) & (water == NONE) & ~sea | (away <= 0) & stream
        land[here] = np.where(change, banked, ground).astype(np.float32)
        surface[here] = np.where(change, NONE, water)
        level[here] = away <= 0

    strips.each(len(land), int(np.ceil(reach / TEXEL)) + 2, work, progress)
    return dig(land, surface, wet, level, found, bridges), surface


def dig(land, surface, wet, level, found, bridges):
    """Lowers the ground below bridges, and beside them as steep as a bank. Not where a road is `level`."""
    land = land.copy()
    # An end hangs in the air if only another bridge goes on from there
    ground = {tuple(p) for c in found for p in c.points.round(1)}
    met = Counter(p for c in bridges for p in {tuple(p) for p in c.points.round(1)})
    for course in sorted(bridges, key=lambda c: -c.road.width):
        points, half = course.points, course.road.width / 2
        on_land = [p in ground or met[p] == 1 for p in (tuple(end.round(1)) for end in points[[0, -1]])]
        if not course.road.even:
            settle(course, land, level, on_land)
        lengths = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        low = np.maximum(np.floor((points.min(0) - half - BANK_REACH) / TEXEL).astype(int), 0)
        high = np.minimum(np.ceil((points.max(0) + half + BANK_REACH) / TEXEL).astype(int), land.shape[::-1])
        if (low >= high).any():
            continue
        window = slice(low[1], high[1]), slice(low[0], high[0])
        x, y = np.meshgrid(*((np.arange(a, b) + 0.5) * TEXEL for a, b in zip(low, high)))
        away, deck, along = np.full(x.shape, np.inf), np.zeros(x.shape), np.zeros(x.shape)
        for k, ((a, b), (c, d)) in enumerate(zip(points[:-1], points[1:])):
            dx, dy = c - a, d - b
            t = np.clip(((x - a) * dx + (y - b) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
            gap = np.hypot(x - a - t * dx, y - b - t * dy)
            closer = gap < away
            away[closer] = gap[closer]
            deck[closer] = (course.heights[k] + t * (course.heights[k + 1] - course.heights[k]))[closer]
            along[closer] = (lengths[k] + t * (lengths[k + 1] - lengths[k]))[closer]
        inland = np.full(x.shape, np.inf)  # Metres to the nearest end that lies on land
        for lies, inwards in zip(on_land, (along, lengths[-1] - along)):
            if lies:
                inland = np.minimum(inland, inwards)
        aside = np.maximum(away - half - SHOULDER, 0)
        inside = np.clip(inland - FIRM, 0, BANK_REACH)
        below = BELOW if course.road.width >= WIDE else BELOW_PATH
        # Beyond an end the road on the ground begins. Only the texels right beside it count, or the ground between
        # them and those below the bridge would come through its corners
        past = (inland <= 0) & (away > half + TEXEL * 1.5)
        limit = deck - np.minimum(np.where(inside > 0, DECK, 0.1) + inside * BANK, DECK + below) + aside * (BANK + BANK_BEND * aside)
        change = (aside < BANK_REACH) & ~wet[window] & (~level[window] | (inland > 0) & (away < half + TEXEL * 0.7)) & ~past
        change &= (surface[window] == NONE) | (limit < surface[window])
        land[window] = np.where(change, np.minimum(land[window], limit), land[window])
    return land.astype(np.float32)


def settle(course, land, level, on_land):
    """Puts the bridge of a path back on the ground, which may have been dug away since. Not if it goes over a road."""
    x, y = np.clip(np.floor(course.points / TEXEL).astype(int), 0, np.array(land.shape[::-1]) - 1).T
    if level[y, x][1:-1].any():
        return
    gaps = (course.heights - at(land)(course.points))[[0, -1]] * on_land
    course.heights[:] -= np.linspace(*gaps, len(course.heights))


STRIP = 2048  # Rows of the road tiles that are worked out at once


def build(shape, found, progress=nothing):
    """The road tiles as one array: for every texel of 2 m, the metres to the edge of the nearest road, from -RANGE
    on it to RANGE, and whether that is paved. Both as bytes.

    Measured from the lines themselves instead of from painted texels, so roads are as smooth as the data."""
    fine = TEXEL / FINENESS
    shape = tuple((n - 1) * FINENESS + 1 for n in shape)
    result = np.empty((*shape, 2), np.uint8)
    found = sorted(found, key=lambda c: c.road.paved)
    # Every straight piece, in the order in which they are drawn
    pieces = [(a, b, c.road.width / 2, c.road.paved) for c in found
              for points in [c.road.points - TEXEL / 2]  # The first texel is where the first one of the heights is
              for a, b in zip(points[:-1], points[1:])]
    strips = [[] for _ in range(0, shape[0], STRIP)]
    for piece in pieces:
        a, b, half, _ = piece
        reach = half + RANGE
        low = np.maximum(np.floor((np.minimum(a, b) - reach) / fine).astype(int), 0)
        high = np.minimum(np.ceil((np.maximum(a, b) + reach) / fine).astype(int) + 1, shape[::-1])
        if (low >= high).any():
            continue
        for n in range(low[1] // STRIP, (high[1] - 1) // STRIP + 1):
            strips[n].append((*piece, low, high))
    for n, strip in enumerate(counted(strips, progress, "strips of land")):
        first, last = n * STRIP, min((n + 1) * STRIP, shape[0])
        nearest = np.full((last - first, shape[1]), RANGE, np.float32)
        paved = np.zeros(nearest.shape, np.uint8)
        for a, b, half, on_asphalt, low, high in strip:
            top, bottom = max(low[1], first), min(high[1], last)
            x = np.arange(low[0], high[0]) * fine - a[0]
            z = (np.arange(top, bottom) * fine - a[1])[:, None]
            dx, dz = b - a
            length = dx * dx + dz * dz
            along = np.clip((x * dx + z * dz) / length, 0.0, 1.0) if length > 0 else 0.0
            distance = np.hypot(x - along * dx, z - along * dz) - half
            window = slice(top - first, bottom - first), slice(low[0], high[0])
            closer = distance < nearest[window]
            nearest[window][closer] = distance[closer]
            paved[window][closer] = 255 if on_asphalt else 0
        result[first:last, :, 0] = np.round((np.clip(nearest, -RANGE, RANGE) + RANGE) / (2 * RANGE) * 255).astype(np.uint8)
        result[first:last, :, 1] = paved
    return result
