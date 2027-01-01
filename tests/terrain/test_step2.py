import io
import json
import urllib.error

import numpy as np
import pytest

from landfall.terrain import heights, pipeline, recipe as recipes, roads, sources
from landfall.terrain.recipe import Frame, Recipe

OSM = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="test">
  <node id="1" lat="46.49" lon="10.51"/>
  <node id="2" lat="46.48" lon="10.52"/>
  <way id="7"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/></way>
</osm>
"""


class Answer(io.BytesIO):
    def __init__(self, body, length=None):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body) if length is None else length)}


def region(**more):
    return Recipe("Test", Frame(46.5, 10.5, 46.49), (0, 1), (0, 1), **more)


def answers(monkeypatch, **bodies):
    """Pretends to be the internet. Returns the addresses that were asked for."""
    asked = []

    def urlopen(request, timeout, context):
        asked.append(request.full_url)
        for part, body in bodies.items():
            if part in request.full_url:
                if isinstance(body, Exception):
                    raise body
                return body if isinstance(body, Answer) else Answer(body() if callable(body) else body)
        raise urllib.error.HTTPError(request.full_url, 404, "no", {}, None)
    monkeypatch.setattr(sources.urllib.request, "urlopen", urlopen)
    return asked


def left_over(folder):
    return [p.name for p in folder.rglob("*") if "partial" in p.name]


def test_globe():
    # Known lengths of a degree at 45 degrees, in metres
    assert recipes.wgs84(45) == pytest.approx((111131.8, 78846.8), abs=0.5)
    round_frame = Frame(48, -53, 47.5, "round")
    assert round_frame.to_metres(47, -53)[1] == pytest.approx(111320)


def test_new_region_can_be_read_back_and_is_never_replaced(tmp_path):
    path = recipes.save_new(region(width_scale=1.5), tmp_path)
    assert recipes.load(path) == region(width_scale=1.5)
    with pytest.raises(FileExistsError):
        recipes.save_new(region(), tmp_path)
    assert recipes.load(path).width_scale == 1.5


@pytest.mark.parametrize("name", ["", "../up", "St Johns", "7th", "é", "a" * 41])
def test_bad_names(name):
    with pytest.raises(ValueError):
        Recipe(name, Frame(46.5, 10.5, 46.5), (0, 1), (0, 1))


def test_osm_is_packed_and_kept(tmp_path, monkeypatch):
    asked = answers(monkeypatch, overpass=OSM.encode())
    path = sources.fetch_osm(region(), tmp_path)
    assert sources.fetch_osm(region(), tmp_path) == path and len(asked) == 1
    (road,) = roads.read(region(), path)
    assert road.width == 7.0 and len(road.points) == 2
    bigger = Recipe("Test", region().frame, (0, 2), (0, 1))
    assert sources.osm_path(bigger, tmp_path) != path
    assert not left_over(tmp_path)


@pytest.mark.parametrize("body", [
    OSM.replace("</osm>", "<remark> runtime error: Query timed out </remark>\n</osm>").encode(),
    OSM[:-20].encode(),
    Answer(OSM.encode(), length=9999),
    urllib.error.HTTPError("https://overpass", 429, "busy", {}, None),
    TimeoutError("timed out"),
])
def test_broken_osm_is_not_kept(tmp_path, monkeypatch, body):
    answers(monkeypatch, overpass=body)
    with pytest.raises(sources.Unavailable):
        sources.fetch_osm(region(), tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_heights_know_the_sea(tmp_path, monkeypatch):
    asked = answers(monkeypatch, tileList=b"Copernicus_DSM_COG_10_N46_00_E011_00_DEM\r\n", N46_00_E011=lambda: b"land")
    at_edge = Recipe("Test", Frame(46.5, 10.99, 46.49), (0, 1), (0, 1))
    assert sources.fetch_heights(at_edge, tmp_path) == {(46, 10)}
    assert (tmp_path / "dem" / heights.cell_name(46, 11)).read_bytes() == b"land"
    assert (tmp_path / "dem" / heights.cell_name(46, 11, "WBM")).exists()
    assert len(asked) == 3


def test_withheld_land_is_not_sea(tmp_path, monkeypatch):
    answers(monkeypatch, tileList=b"Copernicus_DSM_COG_10_N46_00_E011_00_DEM\r\n")
    with pytest.raises(sources.Unavailable, match="N40_00_E044"):
        sources.fetch_heights(Recipe("Yerevan", Frame(40.5, 44.5, 40.5), (0, 1), (0, 1)), tmp_path)


def test_fewer_pixels_far_from_the_equator():
    x = (np.arange(2400) + 0.5) / 2400
    wide = heights.wider(np.tile(x, (3, 1)).astype(np.float32), 3600)
    assert np.abs(wide - (np.arange(3600) + 0.5) / 3600)[:, 2:-2].max() < 1e-6
