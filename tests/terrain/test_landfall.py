import json
import struct
import zlib

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from landfall.terrain import heights, pipeline, preview, regionfile, roads, tileset
from landfall.terrain.recipe import RESOLUTION, TEXEL, Frame, Recipe, load
from landfall.terrain.regionfile import Region


def region(rows=(0, 1), cols=(0, 1), north=46.5, west=10.5):
    return Recipe("Test", Frame(north, west, north), rows, cols)


def make_cell(folder, lat, lon, size=360):
    """A degree of land that rises evenly to the east and to the north."""
    pixel = 1 / size
    transform = from_origin(lon - 0.5 / 3600, lat + 1 + 0.5 / 3600, pixel, pixel)
    x = lon + (np.arange(size) + 0.5) * pixel
    y = lat + 1 - (np.arange(size) + 0.5) * pixel
    land = (1000 * (x - 10) + 500 * (y[:, None] - 45)).astype(np.float32)
    with rasterio.open(folder / heights.cell_name(lat, lon), "w", driver="GTiff", width=size, height=size, count=1,
                       dtype="float32", crs="EPSG:4326", transform=transform) as dst:
        dst.write(land, 1)


def test_recipe_of_st_johns():
    recipe = load("recipes/stjohns.toml")
    assert recipe.shape == (21 * 256 + 1, 21 * 256 + 1)
    assert heights.cells(recipe) == [(47, -53)]
    lat, lon = recipe.frame.to_degrees(*recipe.corner)
    assert recipe.frame.to_metres(lat, lon) == pytest.approx(recipe.corner)


def test_names_of_cells():
    assert heights.cell_name(47, -53) == "Copernicus_DSM_COG_10_N47_00_W053_00_DEM.tif"
    assert heights.cell_name(-1, 7) == "Copernicus_DSM_COG_10_S01_00_E007_00_DEM.tif"


def test_land_is_smooth_where_four_degrees_meet(tmp_path):
    for lat in 45, 46:
        for lon in 10, 11:
            make_cell(tmp_path, lat, lon)
    recipe = region(north=46.01, west=10.99)
    assert len(heights.cells(recipe)) == 4
    land = heights.build(recipe, tmp_path)
    lat, lon = recipe.frame.to_degrees(*np.meshgrid((np.arange(land.shape[1]) + 0.5) * TEXEL,
                                                   (np.arange(land.shape[0]) + 0.5) * TEXEL))
    assert np.abs(land - (1000 * (lon - 10) + 500 * (lat - 45))).max() < 0.5


def test_missing_data_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="N46_00_E010"):
        heights.build(region(), tmp_path)


def straight(points, width, **more):
    points = np.array(points, float)
    return roads.Course(roads.Road(list(range(len(points))), points, width, **more), points, np.zeros(len(points)))


def metres(value):
    return value[..., 0] / 255 * 2 * roads.RANGE - roads.RANGE


def test_road_is_as_wide_as_it_is():
    value = roads.build((257, 257), [straight([[102.0, 0.0], [102.0, 1024.0]], 8.0)])
    x = np.arange(513) * TEXEL / roads.FINENESS  # In the tile, whose corner is the middle of the first texel
    assert np.allclose(metres(value)[128], np.clip(np.abs(x - 100) - 4.0, -8, 8), atol=0.04)
    assert (value[128, 46:54, 1] == 255).all()


def test_narrow_path_has_no_gaps():
    value = roads.build((257, 257), [straight([[10.0, 13.0], [900.0, 431.0]], roads.NARROWEST, paved=False)])
    on = metres(value) < 0.05
    assert all(on[:, i].any() for i in range(10, 440)) and not value[..., 1].any()


def test_road_reaches_over_the_edge_of_a_tile(tmp_path):
    recipe = region()
    edge = RESOLUTION * TEXEL
    field = roads.build(recipe.shape, [straight([[edge - 6.0, 0.0], [edge - 6.0, 2048.0]], 7.0)])
    file = tileset.write(recipe, {"height": np.zeros(recipe.shape, np.float32), "roads": field}, tmp_path)
    back, seam = tileset.read(file, "roads")
    assert seam == 0 and np.array_equal(back, field)
    assert back[100, RESOLUTION * roads.FINENESS + 1, 0] < 255  # The tile to the east knows of a road that never enters it


@pytest.mark.parametrize("tags, width", [
    ({"highway": "residential"}, 7.0),
    ({"highway": "primary", "lanes": "4"}, 15.0),
    ({"highway": "primary", "lanes": "2;3"}, 8.5),
    ({"highway": "tertiary", "width": "9.5 m", "lanes": "2"}, 9.5),
    ({"highway": "residential", "tunnel": "no"}, 7.0),
    ({"highway": "corridor"}, None),
])
def test_width_of_roads(tags, width):
    assert roads.width_of(tags) == width


def test_writing_leaves_no_mess(tmp_path):
    recipe = region(rows=(3, 3), cols=(5, 6))
    land = np.zeros(recipe.shape, np.float32)
    first = tileset.write(recipe, {"height": land, "roads": roads.build(recipe.shape, [])}, tmp_path)
    before = json.loads(Region(first).read("INFO"))
    tileset.write(recipe, {"height": land}, tmp_path)  # The roads of before must not stay
    assert sorted(Region(first).parts) == [("HGHT", 3, 5), ("HGHT", 3, 6), ("INFO", 0, 0)]
    assert json.loads(Region(first).read("INFO"))["id"] == before["id"]
    whole = first.read_bytes()
    land[0, 0] = np.nan
    with pytest.raises(ValueError):
        tileset.write(recipe, {"height": land}, tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["Test.region"] and first.read_bytes() == whole


def test_writing_spares_what_it_did_not_make(tmp_path):
    recipe = region()
    (tmp_path / "Test.region").write_text("something else")
    with pytest.raises(FileExistsError):
        tileset.write(recipe, {"height": np.zeros(recipe.shape, np.float32)}, tmp_path)
    assert (tmp_path / "Test.region").read_text() == "something else"


def test_a_region_says_what_it_is(tmp_path):
    recipe = Recipe("Test", Frame(46.5, 10.5, 46.5), (0, 0), (0, 1), title="Þórshöfn \"T\"", author="Somebody")
    line = {"paved": True, "points": [[1, 2, 3, 4, 0], [9, 2, 3, 4, 0]]}
    channels = {"height": np.ones(recipe.shape, np.float32)}
    made = Region(tileset.write(recipe, channels, tmp_path, [line], preview.small(channels)))
    info = json.loads(made.read("INFO"))
    assert (info["title"], info["author"], info["land"]["name"]) == (recipe.title, "Somebody", "Test")
    assert info["outline"] == list(recipe.outline) and len(info["id"]) == 32
    assert info["credits"] == [tileset.CREDITS["height"]]
    assert json.loads(made.read("RIBN")) == {"ribbons": [line]}
    picture = made.read("PICT")
    width, height = struct.unpack_from("<HH", picture)
    assert (width, height) == (256, 128) and len(picture) == 4 + 3 * width * height


@pytest.mark.parametrize("packing", [regionfile.PLAIN, regionfile.DEFLATED, regionfile.NUMBERS])
def test_packing_loses_nothing(packing):
    for data in b"", np.random.default_rng(1).bytes(4000), (100 * np.sin(np.arange(5000) / 99)).astype("<f4").tobytes():
        assert regionfile.unpack(regionfile.pack(data, packing), len(data), packing) == data


def test_numbers_are_packed_as_the_game_expects():
    numbers = struct.pack("<4I", 5, 5, 0x01020304, 1)  # Steps: 5, 0, 0x010202FF, 0xFEFDFCFD
    assert zlib.decompress(regionfile.pack(numbers, regionfile.NUMBERS)).hex(" ", 4) == "0500fffd 000002fc 000002fd 000001fe"


def test_damage_is_noticed(tmp_path):
    file = tileset.write(region(), {"height": np.ones(region().shape, np.float32)}, tmp_path)
    whole = bytearray(file.read_bytes())
    for at, problem in (0, "not a region"), (8, "version"), (60, "list of its parts"), (90, "INFO 0 0"), (len(whole) - 1, "list of its parts"):
        wrong = whole.copy()
        wrong[at] ^= 0xFF
        file.write_bytes(wrong)
        with pytest.raises(ValueError, match=problem):
            Region(file).check()
    file.write_bytes(whole[:-500])
    with pytest.raises(ValueError):
        Region(file)


def test_older_tiles_become_a_region(tmp_path):
    recipe = region(rows=(2, 2))
    land = np.random.default_rng(2).random(recipe.shape, np.float32)
    land = (np.round(land * tileset.STEPS) / tileset.STEPS).astype("<f4")
    old = tmp_path / "Test"
    (old / "tiles").mkdir(parents=True)
    for col in 0, 1:
        (old / "tiles" / f"tile_2_{col}.bin").write_bytes(land[:, col * RESOLUTION:][:, :RESOLUTION + 1].tobytes())
    line = {"paved": False, "points": []}
    (old / "test_manifest.json").write_text(json.dumps({
        "name": "Test", "tileBoundsUpperLeft": {"row": 2, "col": 0}, "tileBoundsLowerRight": {"row": 2, "col": 1},
        "tileDirectory": "./tiles", "channels": ["height"], "ribbons": [line]}))
    file = pipeline.convert(recipe, old, tmp_path)
    again = tileset.Tileset(file)
    assert np.array_equal(tileset.read(again, "height")[0], land) and again.ribbons == [line]
    with pytest.raises(ValueError, match="recipe"):
        pipeline.convert(region(), old, tmp_path)


def test_a_tile_keeps_its_edge_beside_one_without_any_water(tmp_path):
    """A river that runs into the sea lies a little lower than that under its banks, up to the last row and column."""
    recipe = region(rows=(0, 1), cols=(0, 1))
    surface = np.full(recipe.shape, -1000.0, np.float32)
    surface[100:110, 200:RESOLUTION + 1] = surface[200:RESOLUTION + 1, 100:110] = -0.1875
    surface[100:110, 200:210] = 3.0  # So this tile has water, and the others only what they share with it
    file = tileset.write(recipe, {"height": np.ones(recipe.shape, np.float32), "water": surface}, tmp_path)
    assert [key for key in Region(file).parts if key[0] == "WATR"] == [("WATR", 0, 0)]
    assert np.array_equal(tileset.read(file, "water")[0], surface)
