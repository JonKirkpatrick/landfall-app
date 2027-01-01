import json

import numpy as np
import pytest
from test_step2 import answers
from test_step3 import region

from landfall.terrain import features, landmarks, preview, regionfile, sources, tileset


class Map:
    """OpenStreetMap's XML, from points in metres east and south of the region's corner."""

    def __init__(self):
        self.nodes, self.ways, self.frame = {}, [], region().frame

    def node(self, x, y, **tags):
        for i, (at, _) in self.nodes.items():
            if at == (x, y) and not tags:
                return i
        self.nodes[len(self.nodes) + 1] = (x, y), tags
        return len(self.nodes)

    def way(self, *points, **tags):
        self.ways.append(([self.node(*p) for p in points], tags))
        return len(self.ways)

    def box(self, x, y, wide, tall, **tags):
        return self.way((x, y), (x + wide, y), (x + wide, y + tall), (x, y + tall), (x, y), **tags)

    def text(self):
        said = lambda tags: "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items())
        places = {i: self.frame.to_degrees(*np.add(region().corner, at)) for i, (at, _) in self.nodes.items()}
        return ('<osm version="0.6">' + "".join(f'<node id="{i}" lat="{lat:.9f}" lon="{lon:.9f}">{said(self.nodes[i][1])}</node>'
                                                for i, (lat, lon) in places.items())
                + "".join(f'<way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in nodes) + said(tags) + "</way>"
                          for i, (nodes, tags) in enumerate(self.ways, 1)) + "</osm>").encode()


@pytest.fixture
def listed(tmp_path, monkeypatch):
    def work(drawn):
        answers(monkeypatch, overpass=drawn.text())
        path = sources.fetch_osm(region(), tmp_path, wanted=landmarks.WANTED, prefix="landmarks-")
        return landmarks.read(region(), path, features.read(region(), path).buildings, path)
    return work


def test_a_building_is_where_it_is(listed):
    drawn = Map()
    drawn.box(200, 300, 40, 20, building="church", name="St. Mary", wikidata="Q1", height="31")
    (church,) = listed(drawn)
    assert (church["id"], church["name"], church["kind"], church["wikidata"]) == ("way/1", "St. Mary", "building", "Q1")
    assert church["at"] == pytest.approx([220, 310], abs=.11) and church["turned"] == 0
    assert sorted(church["outline"]) == [[-20, -10], [-20, 10], [20, -10], [20, 10]]
    assert features.ring_area(np.array(church["outline"])) < 0, "it goes round against the clock, with y to the north"
    assert church["tags"] == {"building": "church", "height": "31"}
    corner = region().frame.to_degrees(*np.add(region().corner, church["at"]))
    assert church["latLon"] == pytest.approx(corner, abs=2e-6)


@pytest.mark.parametrize("angle", [0, 20, -35, 44, 80])
def test_its_shape_can_be_turned_back(listed, angle):
    a = np.radians(angle)
    turn = lambda p: np.array([p[0] * np.cos(a) - p[1] * np.sin(a), p[0] * np.sin(a) + p[1] * np.cos(a)])  # y to the north
    corners = [(500 + x, 400 - y) for x, y in (turn(p) for p in ((-30, -10), (30, -10), (30, 10), (0, 10), (0, 25), (-30, 25)))]
    drawn = Map()
    drawn.way(*corners, corners[0], building="yes", historic="yes", name="Mill")
    (mill,) = listed(drawn)
    assert -45 <= mill["turned"] < 45 and (mill["turned"] - angle) % 90 in (0, pytest.approx(90, abs=.3), pytest.approx(0, abs=.3))
    a = np.radians(mill["turned"])
    back = [np.add(mill["at"], turn(p) * [1, -1]) for p in mill["outline"]]
    assert len(back) == 6 and all(min(np.hypot(*(b - c)) for c in corners) < .3 for b in back)


@pytest.mark.parametrize("tags, kind", [
    ({"man_made": "lighthouse"}, "lighthouse"), ({"historic": "monument"}, "monument"), ({"historic": "castle"}, "castle"),
    ({"historic": "memorial"}, None), ({"historic": "memorial", "wikidata": "Q1"}, "monument"),
    ({"historic": "memorial", "memorial": "plaque", "wikidata": "Q1"}, None), ({"man_made": "tower"}, None),
    ({"tourism": "attraction", "wikidata": "Q1"}, "other"), ({"tourism": "attraction", "wikidata": "Q1", "waterway": "waterfall"}, None),
    ({"tourism": "artwork", "artwork_type": "statue", "wikidata": "Q1"}, "artwork"), ({"shop": "bakery", "wikidata": "Q1"}, None),
    ({"tourism": "hotel", "wikidata": "Q1"}, None)])
def test_what_counts(tags, kind):
    assert landmarks.kind_of({"name": "It", **tags}) == kind


def test_a_point_is_only_a_place(listed):
    drawn = Map()
    drawn.node(100, 200, man_made="lighthouse", name="Cape Light")
    drawn.node(150, 200, man_made="lighthouse")
    (light,) = listed(drawn)
    assert light["at"] == pytest.approx([100, 200], abs=.11) and light["id"] == "node/1" and not {"outline", "line"} & set(light)


def test_a_bridge_is_put_together_from_its_pieces(listed):
    drawn = Map()
    same = {"bridge": "yes", "wikidata": "Q5", "highway": "primary", "name": "Long Bridge"}
    drawn.way((300, 100), (200, 100), **same)
    drawn.way((300, 100), (400, 100), **same)
    drawn.way((500, 130), (400, 100), **same)
    drawn.way((450, 145), (200, 115), **same)  # The other direction
    (bridge,) = listed(drawn)
    assert bridge["kind"] == "bridge" and len(bridge["line"]) == 3
    assert np.ptp(np.array(bridge["line"])[:, 0]) == pytest.approx(300, abs=5)


def test_a_road_does_not_become_a_landmark_where_it_crosses_a_bridge(listed):
    drawn = Map()
    same = {"highway": "primary", "wikidata": "Q6", "name": "Long Road"}
    drawn.way((100, 100), (200, 100), **same)
    drawn.way((200, 100), (300, 100), bridge="yes", **same)
    drawn.box(200, 95, 100, 10, man_made="bridge", name="Its Bridge", wikidata="Q7")
    assert [p["name"] for p in listed(drawn)] == ["Its Bridge"]


def test_each_is_listed_once_and_the_important_ones_first(listed):
    drawn = Map()
    drawn.box(100, 100, 90, 90, building="retail", name="Mall", wikidata="Q1")
    drawn.box(300, 100, 20, 30, building="cathedral", name="Cathedral", wikidata="Q2")
    drawn.box(400, 100, 50, 50, building="yes", historic="yes", name="Old House")
    drawn.box(500, 100, 50, 50, building="yes", historic="yes")
    drawn.node(310, 110, tourism="attraction", name="Cathedral", wikidata="Q2")
    drawn.node(312, 112, historic="monument", name="Tomb in it")
    drawn.node(-90, 100, man_made="lighthouse", name="Outside")
    assert [p["name"] for p in listed(drawn)] == ["Cathedral", "Mall", "Old House"]


def test_nothing_there_is_no_mistake(listed):
    assert listed(Map()) == []


def test_they_go_into_the_region_and_stay_there(tmp_path):
    recipe, one = region(), {"id": "way/1", "name": "Þórshöfn", "kind": "building", "at": [1.0, 2.0]}
    channels = {"height": np.ones(recipe.shape, np.float32)}
    path = tileset.write(recipe, channels, tmp_path, picture=preview.small(channels), landmarks=[one])
    assert json.loads(regionfile.Region(path).read("LMRK")) == {"landmarks": [one]} and tileset.Tileset(path).landmarks == [one]
    path = tileset.write(recipe, channels, tmp_path)
    assert regionfile.Region(path).read("LMRK") is None and tileset.Tileset(path).landmarks == []


@pytest.mark.parametrize("angle", [0, 20, -35])
def test_roads_are_told_where_landmarks_stand(listed, angle):
    a = np.radians(angle)
    corners = [(500 + x * np.cos(a) - y * np.sin(a), 400 - x * np.sin(a) - y * np.cos(a)) for x, y in ((-30, -10), (30, -10), (30, 10), (-30, 25))]
    drawn = Map()
    drawn.way(*corners, corners[0], building="yes", historic="yes", name="Mill")
    drawn.box(100, 100, 50, 10, man_made="bridge", wikidata="Q2", name="Bridge")
    (outline,) = landmarks.outlines(region(), listed(drawn))
    shift = np.array(region().grid) - region().corner
    assert all(min(np.hypot(*(p + shift - c)) for c in corners) < .3 for p in outline)
