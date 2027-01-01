"""The roads as a network: junctions, and what runs from one to the next. Simpler than they are, for ribbons.

Real junctions have islands, slip roads and short links, which make a soft, wide road impossible to follow. Here
whatever is that small becomes one junction."""

from collections import defaultdict
from dataclasses import replace
from heapq import heappop, heappush

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .progress import counted, nothing
from .roads import LANE, Road
from .standing import CLEAR, Standing

STEP = 8.0         # Metres between points
WIDER = 1.25
NARROWEST = 5.0    # Metres, for cars, and
PATH = 3.6         # for paths
WIDEST = 24.0
# Metres. Every kind has one width, whatever turning lanes it has here and there
WIDTHS = {"motorway": 12.0, "trunk": 12.0, "primary": 11.0, "secondary": 11.0, "tertiary": 10.0, "unclassified": 9.0,
          "residential": 9.0, "living_street": 8.0, "motorway_link": 8.0, "trunk_link": 8.0, "primary_link": 8.0,
          "secondary_link": 8.0, "tertiary_link": 8.0}
DIVIDED = {"motorway": 22.0, "trunk": 22.0, "primary": 20.0, "secondary": 20.0, "tertiary": 18.0}
BROAD = 4          # Lanes from which a road that is not divided is as wide as one that is
RANKS = {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3, "unclassified": 2, "residential": 2,
         "living_street": 2, "motorway_link": 1, "trunk_link": 1, "primary_link": 1, "secondary_link": 1,
         "tertiary_link": 1, "service": 0.5, "track": 0.4}
HALVES = 34.0      # Metres between the middles of the two halves of a divided road,
HIGHWAY = 52.0     # and of a highway
PARTED = 150.0     # Metres for which they may be further apart
NEAR = 30.0        # Metres by which one half may be longer than the other
STEADY = 400.0     # Metres. A road is not wider or narrower for less than this, or half of it at its end
SMOOTH = 30.0      # Metres over which bends are evened out
EVENER = 1.5       # Slopes too: so many times as much as for roads that are painted on the ground
PATH_EVEN = 12.0   # Metres over which the height of paths is evened out
KEPT = {40, 35, 30, 25, 20, 15}  # What its height is evened out over tells the kind of road: see roads.KINDS
SHORTEST = 60.0    # Metres. What ends nowhere and is shorter is left out
CLOSE = 24.0       # Metres. Junctions no further apart become one,
CLOSER = 1.9       # and for each metre from the middle of a road to its edge so much more
TIGHT = 14.0       # Metres between their edges below which they always do
CLUSTER = 45.0     # unless it would reach further than this
LOOP = 200.0       # Metres round a loop that is not worth having
SLIP_LOOP = 400.0  # The same if one side is a slip road
DETOUR = 450.0     # And if that side is too short a link between two roads that must stay where they are
STEEP = 0.15       # Metres per metre, from which a loop loses a side instead of shrinking to a point
FORK = 45.0        # Metres in which two roads that part must be clear of each other
APART = 2.0        # Metres between their edges then
PAIR = 150.0       # Metres between two slip roads on either side of a road up to which they leave it at one place
TWINS = 3.0        # Metres between the edges of two that run side by side, up to which the lesser one gives way
SIDE = 30.0        # Metres that they must do so for
ALONE = 500.0      # Metres of road that lead nowhere else and are left out
REACH = 12.0       # Metres from an end that leads nowhere to the edge of a road that it then joins
SHIFT = 60.0       # Metres of road that give way when its end moves
PULL = 12.0        # Metres to the side that a main road may move when junctions become one
INTO = 1.0         # Metres that a road may reach further into a landmark then. What is left is put right at the end
ASIDE = 3.0        # Metres to each side of what stands in the way along which a road is pushed aside
PUSHES = 12        # Times that it is tried
ROUNDS = 12        # Each can make new small things that the next one clears up


def wanted(road):
    """Roads for cars, and the paths that have a name or a bridge."""
    return road.even in KEPT or (road.even == 0 and road.name and road.width >= 3.0) or road.bridge


def width_of(road):
    if road.kind in WIDTHS:
        is_broad = not road.oneway and road.kind in DIVIDED and road.width >= BROAD * LANE
        return DIVIDED[road.kind] if is_broad else WIDTHS[road.kind]
    return max(road.width * WIDER, NARROWEST if road.even else PATH)


def rank_of(road):
    return RANKS.get(road.kind, 2 if road.even else 0)


def lengths(points):
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])


def to_line(places, points):
    """Metres from each place to a line, and how far along it that is."""
    a, way = points[:-1], np.diff(points, axis=0)
    square = np.maximum((way ** 2).sum(1), 1e-9)
    gap = places[:, None] - a
    share = np.clip((gap * way).sum(2) / square, 0, 1)
    away = np.hypot(*(gap - share[..., None] * way).transpose(2, 0, 1))
    best = away.argmin(1)
    row = np.arange(len(places))
    return away[row, best], lengths(points)[best] + share[row, best] * np.sqrt(square[best])


class Edge:
    """What runs from junction `a` to junction `b`. `source` tells for each piece between its points which road it was,
    and `sense` whether a road that is one-way leads that way, 1, or back, -1."""

    def __init__(self, a, b, points, source, sense=1):
        keep = np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 0.01])
        keep[-1] = True
        self.sense = sense
        self.a, self.b, self.points, self.source = a, b, points[keep], np.asarray(source)[keep[1:]]
        self.along = lengths(self.points)  # Metres from its start to each point
        self.length = self.along[-1]
        self.wide = self.ranked = None  # What Network.width and rank have found
        self.box = self.points.min(0).tolist(), self.points.max(0).tolist()

    def seen_from(self, node):
        return self if self.a == node else self.turned()

    def turned(self):
        other = Edge(self.b, self.a, self.points[::-1], self.source[::-1], -self.sense)
        other.wide, other.ranked = self.wide, self.ranked
        return other

    def part(self, start, end, a, b):
        """From so many metres along to so many."""
        along = self.along
        inner = (along > start + 0.5) & (along < end - 0.5)
        cut = np.concatenate([[start], along[inner], [end]])
        points = np.column_stack([np.interp(cut, along, self.points[:, i]) for i in (0, 1)])
        middle = (cut[:-1] + cut[1:]) / 2
        return Edge(a, b, points, self.source[np.clip(np.searchsorted(along, middle) - 1, 0, len(self.source) - 1)], self.sense)

    def evened(self):
        """The same with a point every few metres."""
        along = self.along
        cut = np.linspace(0, self.length, max(int(round(self.length / STEP)), 1) + 1)
        points = np.column_stack([np.interp(cut, along, self.points[:, i]) for i in (0, 1)])
        middle = (cut[:-1] + cut[1:]) / 2
        return Edge(self.a, self.b, points, self.source[np.clip(np.searchsorted(along, middle) - 1, 0, len(self.source) - 1)], self.sense)


class Boxes:
    """Finds the edges whose box is near a place, without looking at each one. Edges may come and go meanwhile."""

    MANY = 200  # New edges until it is worth sorting them in

    def __init__(self, net, margin):
        self.net, self.margin = net, margin
        self.sort_in()

    def sort_in(self):
        self.last = self.net.count
        self.numbers = list(self.net.edges)
        boxes = np.array([e.box for e in self.net.edges.values()]).reshape(-1, 2, 2)
        self.left, self.top = (boxes[:, 0] - self.margin).T
        self.right, self.bottom = (boxes[:, 1] + self.margin).T

    def around(self, place):
        """Their numbers, the oldest first. Numbers only ever go up, and an edge that changes gets a new one."""
        if self.net.count - self.last > self.MANY:
            self.sort_in()
        x, y = place
        near = np.flatnonzero((self.left < x) & (x < self.right) & (self.top < y) & (y < self.bottom))
        found = [n for n in (self.numbers[i] for i in near) if n in self.net.edges]
        for number in range(self.last + 1, self.net.count + 1):
            if (edge := self.net.edges.get(number)) is not None:
                (left, top), (right, bottom) = edge.box
                if (left - self.margin < place[0] < right + self.margin
                        and top - self.margin < place[1] < bottom + self.margin):
                    found.append(number)
        return found


class Network:
    def __init__(self, roads, ground, progress=nothing, landmarks=()):
        self.roads, self.ground, self.progress = roads, ground, progress
        self.standing = Standing(landmarks, [r.points for r in roads])
        self.round = ""  # In words, for whoever waits
        self.widths = [width_of(r) for r in roads]
        self.places, self.edges, self.at = {}, {}, defaultdict(set)
        self.size = {}  # How far the junctions that were joined to each one lie from it
        self.resized = {}  # What as_wide has made
        self.clear = {}  # Pairs of edges at a junction that part_fork had nothing to do for
        self.count = 0
        uses = defaultdict(int)
        for road in roads:
            for n in road.nodes[1:-1]:
                uses[n] += 2
            for n in road.nodes[0], road.nodes[-1]:
                uses[n] += 1
        for number, road in enumerate(roads):
            cuts = [0] + [i for i in range(1, len(road.nodes) - 1) if uses[road.nodes[i]] > 2] + [len(road.nodes) - 1]
            for i, j in zip(cuts[:-1], cuts[1:]):
                for k in i, j:
                    self.places[road.nodes[k]] = road.points[k]
                self.add(Edge(road.nodes[i], road.nodes[j], road.points[i:j + 1], [number] * (j - i)))
        self.join_ends()

    # What it is made of
    def add(self, edge):
        self.count += 1
        self.edges[self.count] = edge
        self.at[edge.a].add(self.count), self.at[edge.b].add(self.count)
        return self.count

    def remove(self, number):
        edge = self.edges.pop(number)
        self.at[edge.a].discard(number), self.at[edge.b].discard(number)
        return edge

    def degree(self, node):
        return sum(1 + (self.edges[e].a == self.edges[e].b) for e in self.at[node])

    def width(self, edge):
        if edge.wide is None:
            edge.wide = float(np.median([self.widths[s] for s in edge.source])) if len(edge.source) else 0.0
        return edge.wide

    def rank(self, edge):
        if edge.ranked is None:
            edge.ranked = float(np.median([rank_of(self.roads[s]) for s in edge.source])) if len(edge.source) else 0.0
        return edge.ranked

    def join_ends(self):
        """Where only two meet there is no junction."""
        for node in list(self.at):
            if len(self.at[node]) == 2 and self.degree(node) == 2:
                one, two = (self.remove(e).seen_from(node) for e in list(self.at[node]))
                self.add(Edge(one.b, two.b, np.concatenate([one.points[::-1], two.points[1:]]),
                              np.concatenate([one.source[::-1], two.source]), two.sense if two.length > one.length else -one.sense))

    # Making it simpler
    def simplify(self):
        self.join_halves()
        for turn in range(ROUNDS):
            self.round = f", round {turn + 1} of {ROUNDS} at most"
            before = self.count
            for step in self.drop_stubs, self.shrink, self.drop_loops, self.join_halves, self.join_twins, self.join_loose, self.part_forks:
                step()
                self.join_ends()
            if self.count == before:
                break
        self.round = ""
        self.pair_slips()
        self.join_ends()
        self.drop_alone()
        self.steady()

    def counted(self, things, unit):
        return counted(things, self.progress, unit + self.round)

    def steady(self):
        """Evens out widths: what is wider or narrower for only a short way becomes as wide as what is beside it."""
        beside = {}  # For each end of an edge, the end of the one that goes on from there
        for node, around in self.at.items():
            ends = [(e, k) for e in around for k in (0, 1) if (self.edges[e].a, self.edges[e].b)[k] == node]
            out = [self.edges[e].points[min(3, len(self.edges[e].points) - 1)] if k == 0 else
                   self.edges[e].points[-min(4, len(self.edges[e].points))] for e, k in ends]
            for a, b in onwards(self.places[node], out, [self.rank(self.edges[e]) for e, _ in ends]):
                if min(self.rank(self.edges[ends[a][0]]), self.rank(self.edges[ends[b][0]])) >= 1:
                    beside[ends[a]], beside[ends[b]] = ends[b], ends[a]
        done = set()
        starts = [(e, k) for e in self.edges for k in (0, 1) if (e, k) not in beside]
        for start in starts + [(e, 0) for e in self.edges]:  # Then what goes round in a circle
            trail, end = [], start
            while end is not None and end[0] not in done:
                done.add(end[0])
                trail.append(end)
                end = beside.get((end[0], 1 - end[1]))
            pieces = []  # Of the whole trail: which edge, which piece of it, how long
            for number, k in trail:
                edge = self.edges[number]
                far = np.hypot(*np.diff(edge.points, axis=0).T)
                order = range(len(far)) if k == 0 else range(len(far) - 1, -1, -1)
                pieces += [(number, p, far[p]) for p in order]
            widths = np.array([self.widths[self.edges[e].source[p]] for e, p, _ in pieces])
            far = np.array([f for _, _, f in pieces])
            fixed = even_out(widths, far)
            for (number, p, _), wide, old in zip(pieces, fixed, widths):
                if wide != old:
                    self.edges[number].source[p] = self.as_wide(self.edges[number].source[p], wide)
                    self.edges[number].wide = None

    def as_wide(self, source, wide):
        """The same road with another width."""
        if (source, wide) not in self.resized:
            self.resized[source, wide] = len(self.roads)
            self.roads.append(self.roads[source])
            self.widths.append(wide)
        return self.resized[source, wide]

    def drop_alone(self):
        left = set(self.edges)
        while left:
            group, queue = set(), [left.pop()]
            while queue:
                number = queue.pop()
                group.add(number)
                queue += [e for n in (self.edges[number].a, self.edges[number].b) for e in self.at[n] if e not in group]
            left -= group
            if sum(self.edges[e].length for e in group) < ALONE:
                for number in group:
                    self.remove(number)

    def join_loose(self):
        """What ends at the edge of another road, or on it, joins it."""
        boxes = Boxes(self, WIDEST + REACH)
        for node in self.counted([n for n in self.at if len(self.at[n]) == 1 and self.degree(n) == 1], "loose ends"):
            if self.degree(node) != 1:
                continue
            number = next(iter(self.at[node]))
            edge, place = self.edges[number], self.places[node]
            layer = self.roads[edge.seen_from(node).source[0]].layer
            best = None
            for other in boxes.around(place):
                if other == number:
                    continue
                road = self.edges[other]
                reach = (self.width(edge) + self.width(road)) / 2 + REACH
                away, along = to_line(place[None], road.points)
                piece = min(np.searchsorted(road.along, along[0]), len(road.source)) - 1
                if away[0] < reach and self.roads[road.source[max(piece, 0)]].layer == layer and (best is None or away[0] < best[0]):
                    best = away[0], other, along[0]
            if best is None:
                continue
            _, other, along = best
            road = self.remove(other)
            if 1 < along < road.length - 1:
                self.count += 1
                fresh = ("loose", self.count)
                parts = road.part(0, along, road.a, fresh), road.part(along, road.length, fresh, road.b)
                self.places[fresh] = parts[0].points[-1]
                for part in parts:
                    self.add(part)
            else:
                fresh = road.a if along <= 1 else road.b
                self.add(road)
            mine = self.remove(number).seen_from(node)
            if fresh != mine.b or mine.length > LOOP:
                points = np.concatenate([self.places[fresh][None], mine.points])
                self.add(Edge(fresh, mine.b, points, np.concatenate([mine.source[:1], mine.source]), mine.sense))

    def join_halves(self):
        """The two halves of a divided road, one for each direction, become one road between them."""
        for _ in range(40):
            before = self.count
            self.join_twins(halves=True)
            self.join_ends()
            if self.count == before:
                break

    def join_twins(self, halves=False):
        """Where two run side by side, the lesser one gives way. Of two halves both do."""
        numbers, along, at, way, wide, layer = [], [], [], [], [], []
        for number, edge in self.edges.items():
            if edge.length < SIDE or edge.a == edge.b or (halves and not self.is_half(edge)):
                continue
            here = np.linspace(0, edge.length, int(edge.length / 6) + 2)
            measured = edge.along
            points = np.column_stack([np.interp(here, measured, edge.points[:, i]) for i in (0, 1)])
            ways = np.gradient(points, axis=0)
            source = edge.source[np.clip(np.searchsorted(measured, here) - 1, 0, len(edge.source) - 1)]
            numbers.append(np.full(len(here), number)), along.append(here), at.append(points)
            way.append(edge.sense * ways / np.maximum(np.hypot(*ways.T), 1e-6)[:, None])
            wide.append([self.widths[s] / 2 for s in source]), layer.append([self.roads[s].layer for s in source])
        if not numbers:
            return
        numbers, along, at, way, wide, layer = (np.concatenate(v) for v in (numbers, along, at, way, wide, layer))
        i, j = cKDTree(at).query_pairs(HIGHWAY if halves else 2 * wide.max() + TWINS, output_type="ndarray").T
        cos = (way[i] * way[j]).sum(1)
        good = numbers[i] != numbers[j]
        if halves:
            gap = at[j] - at[i]
            ranks = {e: self.rank(self.edges[e]) for e in set(numbers.tolist())}
            rank = np.array([ranks[e] for e in numbers[i].tolist()])
            good &= (cos < -0.9) & (np.abs((gap * way[i]).sum(1)) < 8) & (np.hypot(*gap.T) < np.where(rank >= 6, HIGHWAY, HALVES))
        else:
            good &= (layer[i] == layer[j]) & (np.abs(cos) > 0.94) & (np.hypot(*(at[i] - at[j]).T) < wide[i] + wide[j] + TWINS)
        weight = {e: self.weight(self.edges[e]) for e in set(numbers.tolist())}
        beside = defaultdict(list)
        for a, b in zip(i[good], j[good]):
            a, b = (a, b) if (weight[numbers[a]], numbers[a]) > (weight[numbers[b]], numbers[b]) else (b, a)
            beside[numbers[a], numbers[b]].append((along[a], along[b]))
        for (major, minor), found in self.counted(
                sorted(beside.items(), key=lambda item: (weight[item[0][0]][0], len(item[1])), reverse=True), "roads side by side"):
            if major not in self.edges or minor not in self.edges or (halves and not self.are_halves(major, minor)):
                continue
            found = np.array(sorted(found))
            runs = np.split(found, np.flatnonzero(np.diff(found[:, 0]) > PARTED) + 1)  # They may part, and meet again
            found = max(runs, key=len)
            (from_a, from_b), (to_a, to_b) = found.min(0), found.max(0)
            if min(to_a - from_a, to_b - from_b) > SIDE:
                self.join_twin(major, minor, from_a, to_a, from_b, to_b, halves)

    def main_road(self, edge):
        """The road halfway along it."""
        return self.roads[edge.source[min(np.searchsorted(edge.along[1:], edge.length / 2), len(edge.source) - 1)]]

    def is_half(self, edge):
        road = self.main_road(edge)
        return road.oneway and rank_of(road) >= 3

    def are_halves(self, major, minor):
        one, two = (self.main_road(self.edges[e]) for e in (major, minor))
        return abs(rank_of(one) - rank_of(two)) <= 1

    def weight(self, edge):
        """What matters more goes straight on, and the rest gives way."""
        return self.rank(edge), self.width(edge), edge.length

    def join_twin(self, major, minor, from_a, to_a, from_b, to_b, halves):
        one, two = self.edges[major], self.edges[minor]
        places = np.array([[np.interp(s, e.along, e.points[:, i]) for i in (0, 1)]
                           for e, s in ((one, from_a), (two, from_b), (two, to_b))])
        if np.hypot(*(places[0] - places[1])) > np.hypot(*(places[0] - places[2])):  # They run in opposite directions
            two = two.turned()
            from_b, to_b = two.length - to_b, two.length - from_b
        near = NEAR if halves else 14.0  # Metres from an end that are not worth a piece of their own
        cuts, joined, nodes = [], [], []
        for edge, start, end in (one, from_a, to_a), (two, from_b, to_b):
            cuts.append((0.0 if start < near else start, edge.length if end > edge.length - near else end))
        for side, ends in enumerate(((one.a, two.a), (one.b, two.b))):
            at_end = [cuts[k][side] == (0.0, e.length)[side] for k, e in enumerate((one, two))]
            node = ends[0] if at_end[0] else ends[1] if at_end[1] else ("twin", self.count + 1 + side)
            if all(at_end) and ends[0] != ends[1]:
                joined.append(ends)
            nodes.append(node)
        if nodes[0] == nodes[1] or any(set(ends) == set(nodes) for ends in joined):
            return
        self.remove(major), self.remove(minor)
        self.count += 2
        middle = one.part(*cuts[0], *nodes).evened()
        if halves:
            _, where = to_line(middle.points, two.points)
            other = np.column_stack([np.interp(where, two.along, two.points[:, i]) for i in (0, 1)])
            fresh = {}
            for s in set(middle.source):
                fresh[s] = len(self.roads)
                self.roads.append(replace(self.roads[s], oneway=False))
                self.widths.append(DIVIDED.get(self.roads[s].kind, min(self.widths[s] * 2, WIDEST)))
            middle = Edge(*nodes, (middle.points + other) / 2, [fresh[s] for s in middle.source])
        for node, place in zip(nodes, middle.points[[0, -1]]):
            self.move(node, place)
        self.add(middle)
        for edge, (start, end) in zip((one, two), cuts):
            if start > 0:
                self.add(self.moved(edge.part(0, start, edge.a, nodes[0]), nodes[0], True))
            if end < edge.length:
                self.add(self.moved(edge.part(end, edge.length, nodes[1], edge.b), nodes[1], False))
        for ends in joined:
            if all(self.at[n] for n in ends):
                self.merge(ends, middle.points[0 if ends[0] == one.a else -1])

    def move(self, node, place):
        """Moves a junction, and the ends of all that meets there."""
        self.places[node] = np.array(place)
        for number in list(self.at[node]):
            edge = self.edges[number]
            for at_end in (False, True):
                if (edge.b if at_end else edge.a) == node:
                    edge = self.moved(edge, node, at_end)
            self.edges[number] = edge

    def moved(self, edge, node, at_end):
        """The same, with one end where that junction is."""
        edge = edge.evened()
        along = edge.along
        away = along[-1] - along if at_end else along
        shift = self.places[node] - edge.points[-1 if at_end else 0]
        return Edge(edge.a, edge.b, edge.points + np.clip(1 - away / min(SHIFT, max(edge.length, 1)), 0, 1)[:, None] * shift, edge.source, edge.sense)

    def drop_stubs(self):
        for number, edge in list(self.edges.items()):
            ends = sorted((self.degree(edge.a), self.degree(edge.b)))
            if edge.length < (LOOP if edge.a == edge.b else SHORTEST if ends[0] == 1 and ends[1] > 1 else 0):
                self.remove(number)

    def places_for(self, nodes):
        """Where junctions may become one, the best place first: always on the road that matters most."""
        ranks = [sorted((self.rank(self.edges[e]) for e in self.at[n]), reverse=True)[:2] for n in nodes]
        best = np.array([self.places[n] for n, r in zip(nodes, ranks) if r == max(ranks)])
        centre = np.mean([self.places[n] for n in nodes], axis=0)
        best = best[np.argsort(np.hypot(*(best - centre).T), kind="stable")]
        return [*best] if len(best) < len(nodes) else [centre, *best]

    def mains(self, node):
        """The main roads that go on through a junction, each as a pair of edges seen from there: the same
        street on both sides, and not round a roundabout."""
        arms = [self.edges[e].seen_from(node) for e in self.at[node] if self.edges[e].a != self.edges[e].b]
        ways = [arm.points[min(3, len(arm.points) - 1)] for arm in arms]
        roads = [self.main_road(arm) for arm in arms]
        return [(arms[i], arms[j]) for i, j in onwards(self.places[node], ways, [self.rank(a) for a in arms])
                if min(self.rank(arms[i]), self.rank(arms[j])) >= 3 and roads[i].name == roads[j].name and not (roads[i].round or roads[j].round)]

    def place_for(self, nodes):
        """Where junctions can become one without harm, or None."""
        return next((place for place in self.places_for(list(nodes)) if self.may_merge(nodes, place)), None)

    def reach(self, edge, place):
        """How far the junction would reach that the ends of a road become. A place that is not the best must be near both."""
        if np.array_equal(place, self.places_for([edge.a, edge.b])[0]):
            return edge.length / 2 + max(self.size.get(edge.a, 0), self.size.get(edge.b, 0))
        return max(np.hypot(*(self.places[n] - place)) + self.size.get(n, 0) for n in (edge.a, edge.b))

    def may_merge(self, nodes, middle):
        """Not if that pulls a main road off its course, or any road onto a landmark."""
        for node in nodes:
            for pair in self.mains(node):
                outer = [arm for arm in pair if arm.b not in nodes]
                if len(outer) == 1:  # It may go on straight to there, as into a roundabout
                    points = outer[0].points
                    way = points[0] - points[min(3, len(points) - 1)]
                    outer = [np.vstack([points[0] + way / max(np.hypot(*way), 1e-6) * LOOP, points])]
                else:
                    outer = [arm.points for arm in outer]
                if outer and min(to_line(middle[None], line)[0][0] for line in outer) > PULL:
                    return False
        if not self.standing.near(np.array([self.places[n] for n in nodes]), SHIFT + WIDEST):
            return True
        for number in {e for n in nodes for e in self.at[n]}:
            edge = self.edges[number]
            if edge.a in nodes and edge.b in nodes and edge.length < LOOP:
                continue
            half = self.width(edge) / 2
            if self.standing.overlap(self.pulled(edge, nodes, middle).points, half) > max(self.standing.overlap(edge.points, half), 0) + INTO:
                return False
        return True

    def pulled(self, edge, nodes, middle):
        """An edge whose ends move to where junctions become one."""
        edge = edge.evened()
        points, along = edge.points.copy(), edge.along
        for is_in, away, k in (edge.a in nodes, along, 0), (edge.b in nodes, along[-1] - along, -1):
            if is_in:
                points += np.clip(1 - away / min(SHIFT, max(edge.length, 1)), 0, 1)[:, None] * (middle - edge.points[k])
        return Edge(nodes[0] if edge.a in nodes else edge.a, nodes[0] if edge.b in nodes else edge.b, points, edge.source, edge.sense)

    def merge(self, nodes, middle=None):
        """Makes one junction of several. What ran between them is gone if it was short."""
        nodes = list(nodes)
        if middle is None:
            middle = self.places_for(nodes)[0]
        here = nodes[0]
        self.size[here] = max(np.hypot(*(self.places[n] - middle)) + self.size.get(n, 0) for n in nodes)
        for number in {e for n in nodes for e in self.at[n]}:
            edge = self.remove(number)
            if edge.a in nodes and edge.b in nodes and edge.length < LOOP:
                continue
            self.add(self.pulled(edge, nodes, middle))
        self.places[here] = middle

    def shrink(self):
        for number in sorted(self.edges, key=lambda e: self.edges[e].length):
            edge = self.edges.get(number)
            if edge is None or edge.a == edge.b or min(self.degree(edge.a), self.degree(edge.b)) < 3:
                continue
            widest = [max(self.width(self.edges[e]) for e in self.at[n]) / 2 for n in (edge.a, edge.b)]
            if edge.length > CLOSE + CLOSER * sum(widest):
                continue
            if (place := self.place_for([edge.a, edge.b])) is None:
                # Too short for two junctions. It is not missed if there is another way, and no main road goes on along it
                if (not any(edge.a in (arm.b for arm in pair) for pair in self.mains(edge.b)) and not any(edge.b in (arm.b for arm in pair) for pair in self.mains(edge.a))
                        and self.way_round(number, DETOUR)):
                    self.remove(number)
                continue
            if edge.length < TIGHT + sum(widest):  # No room for both, whatever the land is like
                self.merge([edge.a, edge.b], place)
            elif self.reach(edge, place) < CLUSTER and self.slope(edge) < STEEP:
                self.merge([edge.a, edge.b], place)

    def slope(self, edge):
        low, high = self.ground(edge.points[[0, -1]])
        return abs(high - low) / max(edge.length, 1)

    def way_round(self, number, most=None):
        """The edges of the shortest other way from one end of an edge to the other, if the loop is small."""
        edge = self.edges[number]
        most = most or (SLIP_LOOP if self.rank(edge) == 1 else LOOP)
        queue, seen = [(0.0, 0, edge.a, ())], set()
        while queue:
            far, _, node, path = heappop(queue)
            if node == edge.b:
                return path
            if node in seen:
                continue
            seen.add(node)
            for other in self.at[node]:
                side = self.edges[other]
                if other != number and far + side.length + edge.length < most:
                    heappush(queue, (far + side.length, other, side.b if side.a == node else side.a, path + (other,)))
        return None

    def drop_loops(self):
        for number in sorted(self.edges, key=lambda e: self.edges[e].length):
            if number not in self.edges or self.edges[number].a == self.edges[number].b:
                continue
            path = self.way_round(number)
            if path is None:
                continue
            sides = [number, *path]
            steepest = max(sides, key=lambda e: self.slope(self.edges[e]))
            ranks = [self.rank(self.edges[e]) for e in sides]
            if len(sides) == 2:  # Two ways between the same places
                self.remove(min(sides, key=lambda e: (self.rank(self.edges[e]), self.width(self.edges[e]), -self.edges[e].length)))
            elif min(ranks) < max(ranks):  # A slip road, most often
                self.remove(max((e for e, r in zip(sides, ranks) if r == min(ranks)), key=lambda e: self.edges[e].length))
            elif self.slope(self.edges[steepest]) > STEEP:
                self.remove(steepest)
            elif (place := self.place_for(nodes := sorted({n for e in sides for n in (self.edges[e].a, self.edges[e].b)}, key=str))) is not None:
                self.merge(nodes, place)
            else:
                self.remove(self.least(sides))

    def least(self, sides):
        """The side of a loop that is missed least: one from which no road goes straight on, and then the longest."""
        def goes_on(number):
            found = 0
            for node in (self.edges[number].a, self.edges[number].b):
                around = [e for e in self.at[node] if self.edges[e].a != self.edges[e].b]
                ways = [self.edges[e].seen_from(node).points[min(3, len(self.edges[e].points) - 1)] for e in around]
                found += any(number in (around[i], around[j]) for i, j in onwards(self.places[node], ways, [self.rank(self.edges[e]) for e in around]))
            return found
        return min(sides, key=lambda e: (goes_on(e), self.weight(self.edges[e])[:2], -self.edges[e].length))

    def part_forks(self):
        """Where two roads part so slowly that they lie on each other, the lesser one leaves later."""
        for node in self.counted(list(self.at), "junctions"):
            again = len(self.at[node]) > 1
            while again:
                again = False
                arms = sorted(self.at[node], key=lambda e: self.weight(self.edges[e]), reverse=True)
                for i, j in ((i, j) for k, i in enumerate(arms) for j in arms[k + 1:]):
                    pair = self.edges[i], self.edges[j]
                    if any(e.a == e.b for e in pair):
                        continue
                    seen = self.clear.get((node, i, j))  # An edge that changes is another object
                    if seen and seen[0] is pair[0] and seen[1] is pair[1]:
                        continue
                    if not self.part_fork(node, i, j):
                        self.clear[node, i, j] = pair
                    else:
                        again = True
                        break

    def pair_slips(self):
        """Two slip roads that leave a main road on either side, one soon after the other, leave at the same place: there
        is no room for two junctions. The first one goes along with the road until the second."""
        for number in sorted(self.edges, key=lambda e: self.edges[e].length):
            edge = self.edges.get(number)
            if edge is None or edge.a == edge.b or self.rank(edge) < 3 or edge.length > PAIR:
                continue
            slips = [self.slip_at(n, number) for n in (edge.a, edge.b)]
            if None in slips:
                continue
            (one, side_a, ahead_a), (two, side_b, ahead_b) = slips
            if side_a == side_b or ahead_a == ahead_b:  # Seen from in between, one goes on ahead and one comes back
                continue
            # The one that runs along the edge moves to the end that it runs towards
            self.slide(*((one, edge.a, edge.b) if ahead_a else (two, edge.b, edge.a)))

    def slip_at(self, node, number):
        """The one slip road at a junction: its number, on which side of an edge it is, seen from the edge's start, and
        whether it runs along that edge instead of away from it."""
        others = [e for e in self.at[node] if e != number]
        slips = [e for e in others if self.rank(self.edges[e]) == 1 and self.edges[e].a != self.edges[e].b]
        if len(others) != 2 or len(slips) != 1:
            return None
        edge, slip = self.edges[number].evened(), self.edges[slips[0]].seen_from(node).evened()
        way = edge.points[-1] - edge.points[0]
        out = slip.points[min(6, len(slip.points) - 1)] - slip.points[0]
        aside = way[0] * out[1] - way[1] * out[0]
        inwards = way if node == edge.a else -way
        return slips[0], aside > 0, bool(inwards @ out > 0)

    def slide(self, slip, start, to):
        """Lets a slip road leave from another junction further on along the main road."""
        old = self.edges[slip].seen_from(start).evened()
        main = max((self.edges[e] for e in self.at[to] if e != slip and self.edges[e].a != self.edges[e].b
                    and start not in (self.edges[e].a, self.edges[e].b)), key=self.weight, default=None)
        if main is None or old.b == to:
            return
        aside, where = to_line(old.points, main.seen_from(to).points)
        clear = np.flatnonzero((where > np.maximum(FORK - 8, 1.8 * aside)) & (old.along < old.length - 12))
        if not len(clear):
            return
        self.remove(slip)
        rest = old.part(old.along[clear[0]], old.length, to, old.b)
        self.add(Edge(to, old.b, np.concatenate([self.places[to][None], rest.points]), np.concatenate([rest.source[:1], rest.source]), rest.sense))

    def part_fork(self, node, major, minor):
        one, two = (self.edges[e].seen_from(node) for e in (major, minor))
        reach = two.length
        steps = np.arange(4.0, reach, 4.0)
        if not len(steps):
            return False
        along = two.along
        places = np.column_stack([np.interp(steps, along, two.points[:, i]) for i in (0, 1)])
        away, where = to_line(places, one.points)
        clear = np.flatnonzero(away > (self.width(one) + self.width(two)) / 2 + APART)
        part = steps[clear[0]] if len(clear) else reach
        if part <= FORK + 4:
            return False
        if part > two.length - 12:  # Beside the other all the way
            self.remove(minor)
            return True
        leaves = where[clear[0]] - FORK + 8
        room = CLOSE + CLOSER * self.width(one) + 40  # From the last junction
        if leaves < room < one.length - FORK:
            later = np.flatnonzero((where > room + FORK - 8) & (steps >= part))
            if len(later) and steps[later[0]] < two.length - FORK:
                leaves, part = room, steps[later[0]]
        if leaves < 12:
            return False
        if leaves > one.length - 12:  # It leaves from where the other ends
            if one.b in (node, two.b):
                return False
            self.remove(minor)
            rest = two.part(part, two.length, one.b, two.b)
            self.add(Edge(one.b, two.b, np.concatenate([one.points[-1:], rest.points]), np.concatenate([rest.source[:1], rest.source]), rest.sense))
            return True
        self.count += 1
        fresh = ("fork", self.count)
        self.remove(major), self.remove(minor)
        near, far = one.part(0, leaves, node, fresh), one.part(leaves, one.length, fresh, one.b)
        rest = two.part(part, two.length, fresh, two.b)
        self.places[fresh] = near.points[-1]
        self.add(near), self.add(far)
        self.add(Edge(fresh, two.b, np.concatenate([near.points[-1:], rest.points]), np.concatenate([rest.source[:1], rest.source]), rest.sense))
        return True

    # Making it smooth
    def smoothed(self):
        """Roads with even steps that follow curves. Those that go on from each other at a junction are one curve."""
        places, index, chains = [], {}, []
        for number, edge in self.edges.items():
            if edge.length < 1:
                continue
            for node in edge.a, edge.b:
                if node not in index:
                    index[node] = len(places)
                    places.append(self.places[node])
            pieces = max(int(round(edge.length / STEP)), 3 if edge.a == edge.b else 1)
            even = edge.part(0, edge.length, edge.a, edge.b)
            along, cut = lengths(even.points), np.linspace(0, even.length, pieces + 1)
            inner = np.column_stack([np.interp(cut[1:-1], along, even.points[:, i]) for i in (0, 1)])
            chain = [index[edge.a], *range(len(places), len(places) + pieces - 1), index[edge.b]]
            places.extend(inner)
            middle = (cut[:-1] + cut[1:]) / 2
            chains.append((chain, even.source[np.clip(np.searchsorted(along, middle) - 1, 0, len(even.source) - 1)]))
        places = np.array(places)
        beside, ranks, triples = defaultdict(list), defaultdict(list), []
        for chain, source in chains:
            triples += zip(chain[:-2], chain[1:-1], chain[2:])
            beside[chain[0]].append(chain[1]), beside[chain[-1]].append(chain[-2])
            for here in chain[0], chain[-1]:
                ranks[here].append(rank_of(self.roads[source[len(source) // 2]]))
        for here, around in beside.items():
            for a, b in onwards(places[here], [places[a] for a in around], ranks[here]):
                triples.append((around[a], here, around[b]))
        weight = np.full(len(places), STEP)
        for here, around in beside.items():
            if len(around) == 1:
                weight[here] = 1000.0  # Ends stay
        smooth = places
        if triples:
            a, b, c = np.array(triples).T
            strength = SMOOTH ** 2 / np.sqrt(STEP)
            row = np.arange(len(a))
            bend = csr_matrix((np.concatenate([np.full(len(a), v * strength / STEP) for v in (1, -2, 1)]),
                               (np.tile(row, 3), np.concatenate([a, b, c]))), (len(a), len(places)))
            system = bend.T @ bend + csr_matrix((weight, (np.arange(len(places)),) * 2), (len(places),) * 2)
            smooth = splu(system.tocsc()).solve(weight[:, None] * places)
            smooth = self.past_landmarks(chains, smooth, places, weight, bend)
        found = []
        for chain, source in chains:
            start = 0
            looks = [(self.roads[s].bridge, self.roads[s].layer, self.roads[s].paved, self.roads[s].even, self.widths[s]) for s in source]
            for end in range(1, len(source) + 1):
                if end == len(source) or looks[end] != looks[start]:
                    old, part = self.roads[source[start]], chain[start:end + 1]
                    found.append(Road([("soft", p) for p in part], smooth[part], float(self.widths[source[start]]), old.paved,
                                      (old.even or PATH_EVEN) * EVENER, old.bridge, old.name, old.layer))
                    start = end
        return found


    def past_landmarks(self, chains, smooth, places, weight, bend):
        """Pushes smooth roads aside until they are clear of landmarks, and smooths them again."""
        close = [(chain, source, one) for chain, source in chains for one in self.standing.near(smooth[chain], WIDEST)]
        if not close:
            return smooth
        places, weight = places.copy(), weight.copy()
        for _ in range(PUSHES):
            push = np.zeros_like(places)
            for chain, source, one in close:
                half = np.array([self.widths[s] for s in source]) / 2
                half = np.maximum(np.concatenate([half[:1], half]), np.concatenate([half, half[-1:]]))
                move = aside(smooth[chain], half + CLEAR, one)
                far = np.hypot(*move.T)
                side = move / np.maximum(far, 1e-6)[:, None]
                push[chain] += np.maximum(far - (push[chain] * side).sum(1), 0)[:, None] * side  # What others don't do already
            moved = np.hypot(*push.T) > 0.05
            if not moved.any():
                break
            fresh = moved & (weight < 20 * STEP)
            places[fresh] = smooth[fresh]
            places[moved] += push[moved]  # Further each time, as smoothing takes some of it back
            weight[moved] = np.maximum(weight[moved], 20 * STEP)
            system = bend.T @ bend + csr_matrix((weight, (np.arange(len(places)),) * 2), (len(places),) * 2)
            smooth = splu(system.tocsc()).solve(weight[:, None] * places)
        return smooth


def aside(line, room, landmark):
    """How far each point of a line has to move to leave so much room beside a landmark: all to the same side of it."""
    move = np.zeros_like(line)
    near = np.flatnonzero(landmark.depth(line) > -room - STEP)
    if not len(near):
        return move
    run = line[max(near[0] - 1, 0):near[-1] + 2]
    way = run[-1] - run[0]
    way = way / max(np.hypot(*way), 1e-6)
    right = np.array([-way[1], way[0]])
    middle = run[np.hypot(*(run - landmark.middle).T).argmin()]
    side = right if (middle - landmark.middle) @ right >= 0 else -right
    along, out = landmark.edge @ way, landmark.edge @ side
    for k in near:
        beside = np.abs(along - line[k] @ way) < STEP / 2 + ASIDE
        if beside.any():
            move[k] = max(out[beside].max() + room[k] - line[k] @ side, 0) * side
    return move


def even_out(widths, far):
    """Widths along a road, without what changes back or changes again within STEADY metres, or just before its end."""
    widths = widths.copy()
    while True:
        cuts = np.flatnonzero(np.diff(widths)) + 1
        runs = np.split(np.arange(len(widths)), cuts)
        short = [k for k in range(len(runs)) if far[runs[k]].sum() < (STEADY if 0 < k < len(runs) - 1 else STEADY / 2)]
        if len(runs) < 2 or not short:
            return widths
        k = min(short, key=lambda k: far[runs[k]].sum())
        sides = [widths[runs[n][0]] for n in (k - 1, k + 1) if 0 <= n < len(runs)]
        widths[runs[k]] = min(sides, key=lambda w: abs(w - widths[runs[k][0]]))


def onwards(here, around, ranks):
    """Which of those around a junction go on from each other, in pairs. Those that matter most choose first."""
    ways = [(p - here) / max(np.hypot(*(p - here)), 1e-3) for p in around]
    pairs = sorted((-min(ranks[a], ranks[b]), float(ways[a] @ ways[b]), a, b) for a in range(len(ways)) for b in range(a + 1, len(ways)))
    used, found = set(), []
    for _, cos, a, b in pairs:
        if (cos < -0.5 or len(around) == 2) and not {a, b} & used:
            used |= {a, b}
            found.append((a, b))
    return found
