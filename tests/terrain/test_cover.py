import numpy as np
import pytest

from landfall.terrain import cover, sources, tileset, water
from landfall.terrain.regionfile import Region
from landfall.terrain.features import Shape
from landfall.terrain.recipe import Frame, Recipe


def region(rows=(0, 0), cols=(0, 0)):
    return Recipe("Test", Frame(46.5, 10.5, 46.49), rows, cols)


def square(x, y, wide):
    return Shape([[np.array([[x, y], [x + wide, y], [x + wide, y + wide], [x, y + wide], [x, y]], float)]], {})


@pytest.mark.parametrize("tags, kind", [
    ({"natural": "wood"}, cover.WOODS), ({"landuse": "forest"}, cover.WOODS),
    ({"landuse": "residential", "natural": "wood"}, cover.WOODS), ({"landuse": "residential"}, cover.TOWN),
    ({"natural": "wetland"}, cover.MARSH), ({"natural": "wetland", "wetland": "tidalflat"}, cover.UNKNOWN),
    ({"leisure": "park", "landuse": "grass"}, cover.GRASS), ({"landuse": "military"}, cover.UNKNOWN), ({}, cover.UNKNOWN)])
def test_kinds(tags, kind):
    assert cover.kind_of(tags) == kind


def test_small_lies_on_large_in_any_order():
    shapes = [(square(400, 400, 100), cover.PARK), (square(0, 0, 900), cover.WOODS), (square(300, 300, 300), cover.TOWN)]
    for some in shapes, shapes[::-1]:
        field = cover.build((257, 257), some)
        assert [field[i // 4, i // 4] for i in (50, 350, 450, 1000)] == [cover.WOODS, cover.TOWN, cover.PARK, cover.UNKNOWN]


def test_tiles_with_nothing_known_are_left_out(tmp_path):
    here = region(cols=(0, 1))
    field = np.zeros(here.shape, np.uint8)
    field[10:20, 300:310] = cover.FIELD
    heights = np.ones(here.shape, np.float32)
    file = tileset.write(here, {"height": heights, "water": heights * water.NONE, "cover": field}, tmp_path)
    assert [key for key in Region(file).parts if key[0] in ("COVR", "WATR")] == [("COVR", 0, 1)]
    again, seam = tileset.read(file, "cover")
    assert np.array_equal(again, field) and seam == 0
    assert tileset.Tileset(file).channels == ["height", "water", "cover"]


def test_cover_does_not_change_which_roads_are_kept(tmp_path):
    here = region()
    assert sources.osm_path(here, tmp_path) != sources.osm_path(here, tmp_path, sources.COVER, "cover-")
