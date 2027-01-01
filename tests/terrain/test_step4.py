import numpy as np
import pytest

from landfall.terrain import pipeline, roads, water
from landfall.terrain.recipe import TEXEL, Frame, Recipe
from landfall.terrain.roads import Road

N = 257
X = (np.arange(N) + 0.5) * TEXEL
EAST, SOUTH = np.meshgrid(X, X)
DRY = np.zeros((N, N), bool)
NO_WATER = np.full((N, N), water.NONE, np.float32)


def road(points, first=1, **more):
    return Road(more.pop("nodes", list(range(first, first + len(points)))), np.array(points, float),
                more.pop("width", 8.0), even=more.pop("even", 15.0), **more)


def graded(land, found, surface=NO_WATER, lakes=DRY):
    ground, bridges = roads.split(roads.courses(found, water.at(land)), land.shape)
    return *roads.grade(land, surface, DRY, lakes, ground, bridges), ground, bridges


def test_road_is_level_across_a_slope():
    slope = (20 + SOUTH * 0.2).astype(np.float32)
    land, *_ = graded(slope, [road([[20, 502], [1000, 502]])])
    across = land[:, 128]
    on = np.abs(X - 502) <= 5
    assert on.sum() >= 2 and np.ptp(across[on]) < 0.05
    assert np.array_equal(land[SOUTH < 460], slope[SOUTH < 460])
    assert np.abs(np.diff(across)).max() < 3


def test_road_is_smoother_than_the_ground_and_stays_near_it():
    rough = (30 + 1.5 * np.sin(EAST / 6)).astype(np.float32)
    (course,) = roads.courses([road([[20, 500], [1000, 500]])], water.at(rough))
    assert np.ptp(course.heights[5:-5]) < 0.8 and abs(course.heights.mean() - 30) < 0.2
    hill = (30 + EAST * 0.08).astype(np.float32)
    (course,) = roads.courses([road([[20, 500], [1000, 500]])], water.at(hill))
    assert np.abs(course.heights - (30 + course.points[:, 0] * 0.08)).max() < 0.05


def test_roads_meet_at_the_same_height():
    rough = (30 + 3 * np.sin(EAST / 40) * np.cos(SOUTH / 30)).astype(np.float32)
    a, b = roads.courses([road([[20, 500], [500, 500], [1000, 500]], nodes=[1, 2, 3]),
                          road([[500, 100], [500, 500]], nodes=[4, 2])], water.at(rough))
    where = np.flatnonzero((a.points == [500, 500]).all(1))
    assert a.heights[where] == pytest.approx(b.heights[-1])


def test_bridge_ignores_the_valley_and_the_road_below():
    valley = np.where(np.abs(EAST - 500) < 40, 5, 30).astype(np.float32)
    over = [road([[20, 500], [440, 500]], nodes=[1, 2]), road([[440, 500], [560, 500]], nodes=[2, 3], bridge=True),
            road([[560, 500], [1000, 500]], nodes=[3, 4])]
    land, _, ground, bridges = graded(valley, over + [road([[500, 20], [500, 1000]], first=10)])
    assert len(ground) == 3 and len(bridges) == 1
    assert np.abs(bridges[0].heights - 30).max() < 1.5
    assert land[125, 124] == pytest.approx(5, abs=0.5)


def test_stream_goes_through_below_a_road_but_a_lake_is_not_filled():
    land = np.full((N, N), 20, np.float32)
    stream = np.abs(EAST - 500) < 6
    land[stream] = 18
    surface = np.where(stream, 18.5, water.NONE).astype(np.float32)
    short = [road([[20, 500], [490, 500]], nodes=[1, 2]), road([[490, 500], [510, 500]], nodes=[2, 3], bridge=True),
             road([[510, 500], [1000, 500]], nodes=[3, 4])]
    result, left, ground, bridges = graded(land, short, surface)
    assert not bridges and result[124, 124] == pytest.approx(20, abs=0.3) and left[124, 124] == water.NONE
    assert left[60, 124] == 18.5 and result[60, 124] == 18
    result, left, *_ = graded(land, short, surface, stream)
    assert result[124, 124] == 18 and left[124, 124] == 18.5


@pytest.mark.parametrize("tags, paved", [({"highway": "residential"}, True), ({"highway": "track"}, False),
                                         ({"highway": "path", "surface": "asphalt"}, True),
                                         ({"highway": "service", "surface": "gravel"}, False)])
def test_surface(tags, paved):
    assert roads.is_paved(tags) == paved


def test_driveways_and_sidewalks_are_left_out():
    assert roads.width_of({"highway": "service", "service": "driveway"}) is None
    assert roads.width_of({"highway": "footway", "footway": "sidewalk"}) is None
    assert roads.width_of({"highway": "path"}) == roads.NARROWEST


def crossing(width=10.0, even=25.0):
    flat = np.full((N, N), 20, np.float32)
    flat[np.abs(EAST - 500) < 12] = 24  # The bridge itself, as Copernicus saw it
    found = [road([[20, 500], [470, 500]], nodes=[1, 2], width=width, even=even),
             road([[470, 500], [530, 500]], nodes=[2, 3], bridge=True, layer=1, width=width, even=even),
             road([[530, 500], [1000, 500]], nodes=[3, 4], width=width, even=even),
             road([[500, 20], [500, 1000]], first=10, width=10.0, even=25.0)]
    return graded(flat, found)


@pytest.mark.parametrize("width, even", [(10.0, 25.0), (2.4, 0.0)])
def test_bridge_has_room_for_the_road_below(width, even):
    land, _, ground, (bridge,) = crossing(width, even)
    middle = np.interp(500, bridge.points[:, 0], bridge.heights)
    below = water.at(land)(np.array([[500.0, 500.0]]))[0]
    assert middle - below > roads.ROOM - 0.3
    slopes = np.abs(np.diff(bridge.heights) / np.diff(bridge.points[:, 0]))
    assert slopes.max() < (0.1 if even else 0.45)  # Those of paths have steps
    ends = water.at(land)(bridge.points[[0, -1]])
    assert np.abs(ends - bridge.heights[[0, -1]]).max() < (0.4 if even else 0.6)  # The game adds a ramp


def test_ground_below_a_bridge_is_dug_away_but_not_at_its_ends():
    bump = np.full((N, N), 20, np.float32)
    bump[np.hypot(EAST - 500, SOUTH - 500) < 20] = 30
    found = [road([[20, 500], [440, 500]], nodes=[1, 2]), road([[440, 500], [560, 500]], nodes=[2, 3], bridge=True, layer=1),
             road([[560, 500], [1000, 500]], nodes=[3, 4])]
    land, _, _, (bridge,) = graded(bump, found)
    along = np.array([[x, 500.0] for x in range(455, 546, 5)])
    assert (np.interp(along[:, 0], bridge.points[:, 0], bridge.heights) - water.at(land)(along)).min() > roads.DECK
    assert np.abs(water.at(land)(bridge.points[[0, -1]]) - bridge.heights[[0, -1]]).max() < 0.3


def test_ground_does_not_come_through_the_corners_of_a_bridge():
    hillside = (20 + 0.5 * (SOUTH - 500) + 0.2 * np.abs(EAST - 500)).astype(np.float32)
    path = dict(width=2.4, even=0.0)
    for start in range(440, 445):  # Wherever its ends lie between the texels
        found = [road([[20, 500], [start, 500]], nodes=[1, 2], **path), road([[start, 500], [560, 500]], nodes=[2, 3], bridge=True, layer=1, **path),
                 road([[560, 500], [1000, 500]], nodes=[3, 4], **path), road([[500, 20], [500, 1000]], first=10)]
        land, _, _, (bridge,) = graded(hillside, found)
        for end in 0, -1:
            corners = bridge.points[end] + np.array([[0, -1.2], [0, 1.2]])
            assert (water.at(land)(corners) - bridge.heights[end]).max() < 0.12


def test_layer_says_which_bridge_is_on_top():
    assert roads.layer_of({"bridge": "yes"}) == 1 and roads.layer_of({"bridge": "yes", "layer": "2"}) == 2
    assert roads.layer_of({}) == 0 and roads.layer_of({"layer": "ground"}) == 0


def test_what_crosses_a_tunnel_becomes_a_bridge():
    below = road([[500, 480], [500, 520]], nodes=[1, 2], layer=-1)
    over = road([[20, 500], [300, 500], [980, 500]], nodes=[3, 4, 5], even=35.0, name="High Street")
    beside = road([[20, 900], [980, 900]], nodes=[6, 7])
    first, bridge, last, other = roads.bridge_over([over, beside], [below])
    assert [r.bridge for r in (first, bridge, last)] == [False, True, False] and other is beside
    assert bridge.points[:, 0].min() == 500 - 16 and bridge.points[:, 0].max() == 500 + 16
    assert first.nodes == [3, 4, bridge.nodes[0]] and last.nodes == [bridge.nodes[1], 5]
    assert bridge.layer > below.layer and bridge.name == "High Street"


def test_the_ribbons_are_what_lies_in_the_region():
    recipe = Recipe("Test", Frame(48.0, -53.0, 47.5), (3, 3), (5, 5))
    line = np.column_stack([np.linspace(-100, 1100, 121), np.full(121, 7.0), np.full(121, 502.0), np.full(121, 4.0), np.zeros(121)])
    (listed,) = pipeline.described(recipe, [(True, line)])
    points = np.array(listed["points"])
    assert points[0, 0] > 0 and points[-1, 0] < 1024 and np.allclose(points[:, 2], 500) and np.allclose(points[:, 1], 7)
