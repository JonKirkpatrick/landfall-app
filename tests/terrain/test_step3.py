import numpy as np
import pytest

from landfall.terrain import buildings, features, heights, pipeline, recipe as recipes, roads, sources, water
from landfall.terrain.features import Features, Flow, Shape
from landfall.terrain.recipe import SEA, TEXEL, Frame, Recipe

N = 257
X = (np.arange(N) + 0.5) * TEXEL
EAST, SOUTH = np.meshgrid(X, X)


def region(**more):
    return Recipe("Test", Frame(46.5, 10.5, 46.49), (0, 0), (0, 0), **more)


def square(x, y, wide, tall=None, **tags):
    tall = tall or wide
    ring = np.array([[x, y], [x + wide, y], [x + wide, y + tall], [x, y + tall], [x, y]], float)
    return Shape([[ring]], tags)


def flat(height):
    return np.full((N, N), height, np.float32)


NOTHING = np.zeros((2, N, N), np.float32)
DRY = np.zeros((N, N), bool)


def shaped(land, found=Features([], [], [], []), ocean=DRY, known=NOTHING, **more):
    return pipeline.shape_land(region(**more), land, ocean, known, found, say=lambda *_: None)[:2]


def test_sea_gets_deeper_and_the_coast_stays():
    land = np.maximum((500 - EAST) * 0.05, 0).astype(np.float32)
    wet = land <= SEA
    known = np.stack([flat(80.0), (EAST > 800).astype(np.float32)])
    result = water.sea_bed(land, wet, *known)
    assert np.array_equal(result[~wet], land[~wet])
    assert (result[wet] < SEA).all()
    row = SEA - result[128]
    first = np.flatnonzero(wet[128])[0]
    assert row[first + 1] < 1.5 and row[-1] == pytest.approx(80, abs=1)
    assert (np.diff(row[first:]) > -0.01).all()


def test_known_depths_never_make_land_of_the_sea():
    result = water.sea_bed(flat(0.0), EAST > 500, np.full((N, N), -40.0), flat(1.0))
    assert (result[EAST > 500] < SEA).all()


def test_coast_is_where_the_ocean_ends():
    ocean = EAST > 600
    low = np.where(ocean, 0, np.where(EAST > 300, 1.0, 0.0)).astype(np.float32)  # Behind it, land as low as the sea
    land, surface = shaped(low, ocean=ocean)
    assert (land[ocean] < SEA).all() and (surface[ocean] == SEA).all()
    assert (land[~ocean] > SEA).all() and (surface[~ocean] == water.NONE).all()


def test_harbour_that_is_called_a_river_is_sea():
    sea = np.zeros((9, 9), bool)
    sea[:, :3] = True
    level = np.zeros((9, 9), bool)
    level[4, 3:7] = level[0, 8] = True  # An inlet, and a pond that does not reach the sea
    found = heights.joined(sea, level)
    assert found[4, 6] and not found[0, 8] and found.sum() == sea.sum() + 4


def test_lake():
    lake = square(300, 300, 400)
    land, surface = shaped(flat(20.0), Features([lake], [], [], []))
    inside = features.draw([lake], land.shape) > 0
    level = surface[inside].max()
    assert (surface[inside] == level).all() and (surface[~inside] == water.NONE).all()
    assert 19 < level < 20 and (land[~inside] > level).all()
    depth = level - land
    assert depth[125, 125] == depth[inside].max() > 3 and depth[125, 76] < 1


def test_shore_of_a_lake_has_no_wall():
    land = np.where(SOUTH > 690, 26, 20).astype(np.float32)  # The outline reaches into a bank
    result, surface = shaped(land, Features([square(300, 300, 400)], [], [], []))
    assert np.abs(np.diff(result[170:178, 125])).max() < 3
    assert (result[surface == water.NONE] > surface.max()).all()


def test_high_lake_beside_a_low_one_stays_in():
    land = np.where(EAST < 508, 30, 20).astype(np.float32)
    result, surface = shaped(land, Features([square(200, 300, 300), square(508, 300, 300)], [], [], []))
    between = result[120, 125:127]
    assert (between > surface[120, 100]).all()


def test_two_lakes_at_a_dam_keep_their_heights():
    land = np.where(EAST < 500, 30, 20).astype(np.float32)
    _, surface = shaped(land, Features([square(200, 300, 300), square(500, 300, 300)], [], [], []))
    assert surface[120, 90] > 29 and surface[120, 160] < 20.1


def stream(points, first=1, **tags):
    return Flow(list(range(first, first + len(points))), np.array(points, float), {"waterway": "stream", **tags})


def test_river_only_runs_down_and_cuts_through_what_is_in_its_way():
    land = (60 - EAST * 0.03).astype(np.float32)
    land[:, 120:126] += 4  # Trees, or a road
    result, surface = shaped(land, Features([], [], [stream([[20, 500], [1000, 500]])], []))
    bed = np.flatnonzero(surface[:, 100] > 0)
    line = surface[bed[len(bed) // 2], 6:248]
    assert (line > 0).all() and (np.diff(line) < 1e-4).all()
    assert (surface > result)[surface > 0].all()
    assert result[bed[0], 123] < 47 and result[20, 123] == land[20, 123]


def test_streams_that_meet_are_never_higher_below():
    ground = lambda p: np.where(p[:, 0] < 100, 50.0, np.where(p[:, 1] > 100, 30.0, 40.0))
    one = Flow([1, 2, 3], np.array([[0, 0], [150, 0], [300, 0]], float), {})
    two = Flow([4, 2], np.array([[150, 150], [150, 0]], float), {})
    first, second = water.follow([one, two], ground, lambda p: np.full(len(p), water.NONE))
    assert second[-1, 2] == first[len(first) // 2, 2] == first[-1, 2] == 30
    assert (np.diff(first[:, 2]) <= 0).all() and (np.diff(second[:, 2]) <= 0).all()
    circle = Flow([1, 2, 1], np.array([[0, 0], [50, 0], [0, 0]], float), {})
    assert np.isfinite(water.follow([circle], ground, lambda p: np.full(len(p), water.NONE))[0]).all()


def test_stream_leaves_a_cliff_beside_it_alone():
    land = np.where(SOUTH > 520, 80, 10).astype(np.float32)
    result, _ = shaped(land, Features([], [], [stream([[20, 500], [1000, 500]])], []))
    assert np.abs(result - land)[SOUTH > 526].max() == 0


def test_stream_goes_under_a_hill_instead_of_splitting_it():
    land = (60 - EAST * 0.03).astype(np.float32)
    land[:, 120:140] += 30
    result, surface = shaped(land, Features([], [], [stream([[20, 500], [1000, 500]])], []))
    assert np.array_equal(result[:, 127:133], land[:, 127:133]) and (surface[:, 127:133] == water.NONE).all()
    assert (surface[:, 60] > 0).any() and (surface[:, 200] > 0).any()


def test_water_goes_on_under_its_banks():
    land = np.full((20, 20), 10.0, np.float32)
    land[:, 12:] = 2.0  # The slope falls away beside it
    surface = np.full(land.shape, water.NONE, np.float32)
    surface[:, 8:12], land[:, 8:12] = 9.0, 7.0
    carried = water.under_banks(surface, land)
    assert (carried[:, 8:12] == 9).all()
    assert (carried[:, 7] == 9).all() and (carried[:, 6] == 9).all() and (carried[:, :6] == water.NONE).all()
    assert (carried[:, 12:14] < land[:, 12:14]).all() and (carried[:, 14:] == water.NONE).all()


def test_culvert_leaves_the_road_above_it():
    land = (60 - EAST * 0.03).astype(np.float32)
    result, _ = shaped(land, Features([], [], [stream([[20, 500], [1000, 500]], tunnel="culvert")], []))
    assert np.array_equal(result, land)


def measured(ground, building, height):
    """What Copernicus would see of a building."""
    from scipy.ndimage import gaussian_filter
    return ground + gaussian_filter(features.draw([building], ground.shape, [height]), 3.2)


def test_building_is_taken_out_but_a_hill_stays():
    slope = (30 + EAST * 0.05).astype(np.float32)
    shop = square(480, 480, 50, building="yes", height="15")
    land = measured(slope, shop, 15)
    assert np.abs(land - slope).max() > 6
    assert np.abs(buildings.remove(land, [shop]) - slope).max() < 1.5
    hill = slope + 40 * np.exp(-((EAST - 505) ** 2 + (SOUTH - 505) ** 2) / 40 ** 2)
    house = square(495, 495, 10, building="house")
    assert np.abs(buildings.remove(hill, [house]) - hill).max() < 1.5


def test_ground_under_a_landmark_is_level():
    slope = (30 + EAST * 0.05).astype(np.float32)
    hall = square(480, 480, 60, building="yes", wikidata="Q1")
    land = buildings.level(slope, [hall], DRY)
    under = features.draw([hall], slope.shape) > 0
    assert np.ptp(land[under]) < 0.01
    assert np.array_equal(land[SOUTH < 380], slope[SOUTH < 380])
    assert np.hypot(*np.gradient(land, TEXEL)).max() < 0.4


@pytest.mark.parametrize("tags, metres", [({"height": "12.5 m"}, 12.5), ({"building:levels": "3"}, 11.1),
                                          ({"floors": "11"}, 36.7), ({"height": "40'"}, 9.0), ({}, 9.0)])
def test_height_of_buildings(tags, metres):
    assert buildings.height_of(square(0, 0, 20, building="yes", **tags)) == pytest.approx(metres)


def test_landmarks():
    known = lambda **tags: buildings.is_landmark(square(0, 0, 9, **{"building": "yes", **tags}), ("Town Hall",))
    assert known(wikidata="Q1") and known(name="Town Hall") and known(building="parliament")
    assert not known(name="Shed")


def test_reading_openstreetmap(tmp_path, monkeypatch):
    from test_step2 import answers
    nodes = {1: (46.499, 10.501), 2: (46.499, 10.504), 3: (46.496, 10.504), 4: (46.496, 10.501),
             5: (46.498, 10.502), 6: (46.498, 10.503), 7: (46.497, 10.503), 8: (46.497, 10.502)}
    way = lambda i, refs, tags: (f'<way id="{i}">' + "".join(f'<nd ref="{r}"/>' for r in refs)
                                 + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")
    text = ('<osm version="0.6">' + "".join(f'<node id="{i}" lat="{a}" lon="{o}"/>' for i, (a, o) in nodes.items())
            + way(1, [1, 2, 3, 4, 1], {}) + way(2, [5, 6, 7, 8, 5], {"building": "yes", "name": "On the island"})
            + way(3, [1, 5], {"waterway": "stream"}) + way(4, [2, 6], {"waterway": "ditch"})
            + '<relation id="1"><member type="way" ref="1" role="outer"/><member type="way" ref="2" role="inner"/>'
            '<tag k="type" v="multipolygon"/><tag k="natural" v="water"/></relation></osm>')
    answers(monkeypatch, overpass=text.encode())
    found = features.read(region(), sources.fetch_osm(region(), tmp_path))
    assert (len(found.lakes), len(found.rivers), len(found.flows), len(found.buildings)) == (1, 0, 1, 1)
    lake = features.draw(found.lakes, (N, N)) > 0
    assert lake.any() and not lake[features.draw(found.buildings, (N, N)) > 0].any()


def test_depths_must_be_a_picture(tmp_path, monkeypatch):
    from test_step2 import answers
    answers(monkeypatch, exportImage=b'{"error": {"code": 500}}')
    with pytest.raises(sources.Unavailable):
        sources.fetch_depths(region(), tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_mistakes_in_a_region_file_are_named(tmp_path):
    path = recipes.save_new(region(landmarks=("Köln \"Dom\"",)), tmp_path)
    assert recipes.load(path) == region(landmarks=("Köln \"Dom\"",))
    path.write_text(path.read_text().replace("width_scale", "witdh_scale"))
    with pytest.raises(ValueError, match="witdh_scale"):
        recipes.load(path)


def test_heights_are_where_the_game_puts_them(tmp_path):
    """Its first height is at the corner of the tile, and the next one 4 m further."""
    import rasterio
    from rasterio.transform import from_origin
    from landfall.terrain import heights
    side = 3600
    slope = np.tile(np.arange(side, dtype=np.float32), (side, 1))  # A metre higher with every pixel to the east
    path = tmp_path / heights.cell_name(46, 10)
    with rasterio.open(path, "w", driver="GTiff", width=side, height=side, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(10 - 0.5 / side, 47 + 0.5 / side, 1 / side, 1 / side)) as dst:
        dst.write(slope, 1)
    one = Recipe("Test", Frame(46.5, 10.5, 46.49), (0, 0), (0, 0))
    land = heights.build(one, tmp_path)
    pixel = one.frame.metres_per_degree[1] / side
    assert land[100, 0] == pytest.approx(side / 2, abs=0.02)
    assert land[100, 200] == pytest.approx(side / 2 + 200 * TEXEL / pixel, abs=0.02)


def test_low_shore_is_a_beach_and_a_cliff_stays():
    wet = EAST < 400
    low = np.where(wet, 0, 2.5).astype(np.float32)
    result = water.beach(low, wet)
    first = np.flatnonzero(~wet[128])[0]
    assert result[128, first] < 0.8 and np.diff(result[128, first:first + 20]).max() < 1.3
    assert np.array_equal(result[EAST > 445], low[EAST > 445])
    high = np.where(wet, 0, 30).astype(np.float32)
    assert np.array_equal(water.beach(high, wet), high)
