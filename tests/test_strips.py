"""What is worked out strip by strip must be the same as all at once, and finding roads quickly as finding them slowly."""

import numpy as np
import pytest

from landfall.terrain import buildings, network, preview, roads, strips, water
from landfall.terrain.features import Shape
from landfall.terrain.recipe import TEXEL
from landfall.terrain.roads import Course, Road

ROWS, COLS = 1300, 300
WHOLE = 1 << 20  # Rows. More than there are


@pytest.fixture(scope="module")
def land():
    """Hills that run into the sea, with some noise."""
    y, x = np.mgrid[:ROWS, :COLS]
    hills = 30 * np.sin(x / 40) * np.cos(y / 90) + 12 * np.sin(y / 17) + 8
    noise = np.random.default_rng(3).random((ROWS, COLS)) * 2
    return np.maximum(hills + noise, 0).astype(np.float32)


def street(points, width=8.0, **more):
    points = np.array(points, float)
    return Road(list(range(len(points))), points, width, even=15, **more)


def both(monkeypatch, work):
    """What comes out all at once, and in narrow strips."""
    found = []
    for height in WHOLE, 70:
        monkeypatch.setattr(strips, "ROWS", height)
        monkeypatch.setattr(roads, "STRIP", height)
        found.append(work())
    return found


def test_every_row_is_done_once():
    for height in 1, 7, 100, 1000:
        rows = np.arange(100)
        done = np.zeros(100, int)

        def work(wide, inner, strip, rows=rows, done=done):
            assert np.array_equal(rows[wide][inner], rows[strip])
            assert wide.start == max(strip.start - 5, 0) and wide.stop == min(strip.stop + 5, 100)
            done[strip] += 1

        strips.each(100, 5, work, height=height)
        assert (done == 1).all()


def test_trouble_in_a_strip_is_not_lost():
    def work(wide, inner, strip):
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        strips.each(10, 0, work)


def test_buildings(land, monkeypatch):
    rng = np.random.default_rng(5)

    def house(size):
        x, y = rng.random(2) * (COLS * TEXEL, ROWS * TEXEL)
        ring = np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]])
        return Shape([[ring]], {"building": "yes", "height": "20"})

    houses = [house(15) for _ in range(300)] + [house(120) for _ in range(20)]
    whole, pieces = both(monkeypatch, lambda: buildings.remove(land, houses))
    assert np.array_equal(whole, pieces) and not np.array_equal(whole, land)


def test_shores(land, monkeypatch):
    wet = land <= 0
    known = np.full(land.shape, 60.0, np.float32), np.full(land.shape, 0.5, np.float32)
    for work in (lambda: water.beach(land, wet), lambda: water.sea_bed(land, wet, *known)):
        whole, pieces = both(monkeypatch, work)
        assert np.array_equal(whole, pieces) and not np.array_equal(whole, land)


def test_a_wide_sea(monkeypatch):
    """The shore may be many strips away."""
    land = np.full((5000, 20), 0.0, np.float32)
    land[:10] = 5
    flat = np.zeros(land.shape, np.float32)
    beds = []
    for height in 2500, 64:
        monkeypatch.setattr(strips, "ROWS", height)
        beds.append(water.sea_bed(land, land <= 0, flat + 300, flat + 1))
    assert np.array_equal(*beds)
    assert beds[0][10:].min() == -300


def test_roads(land, monkeypatch):
    found = [
        street([[50, 20], [700, 2500], [300, 5100]]),
        street([[20, 2600], [1180, 2500]], 12.0, paved=False),
        street([[600, 30], [640, 5000]]),
    ]
    courses = [Course(r, r.points, np.full(len(r.points), 10.0)) for r in found]
    nowhere = np.zeros(land.shape, bool)
    surface = np.full(land.shape, water.NONE, np.float32)
    whole, pieces = both(
        monkeypatch, lambda: roads.grade(land, surface, land <= 0, nowhere, courses)
    )
    assert np.array_equal(whole[0], pieces[0]) and np.array_equal(whole[1], pieces[1])
    assert not np.array_equal(whole[0], land)
    drawn, in_pieces = both(monkeypatch, lambda: roads.build((ROWS, COLS), courses))
    assert np.array_equal(drawn, in_pieces) and (drawn[..., 0] < 128).any()


def test_pictures(land):
    rng = np.random.default_rng(7)
    channels = {
        "height": land,
        "roads": rng.integers(0, 256, (2 * ROWS - 1, 2 * COLS - 1, 2), np.uint8),
        "water": np.full(land.shape, 3.0, np.float32),
        "cover": rng.integers(0, 13, land.shape, np.uint8),
    }
    fields = {**channels, "roads": channels["roads"][::2, ::2]}
    assert np.array_equal(preview.drawn(channels), preview.drawn_at_once(fields, 0.0))


def test_finds_the_edges_near_a_place():
    """Also those that have come and gone since it began."""
    rng = np.random.default_rng(11)

    def line(number):
        a = rng.random(2) * 2000
        return Road(
            [(number, 0), (number, 1)], np.array([a, a + rng.random(2) * 300 - 150]), 8.0, even=15
        )

    net = network.Network([line(n) for n in range(300)], lambda p: np.zeros(len(p)))
    boxes = network.Boxes(net, 36.0)
    for turn in range(500):
        net.remove(next(iter(net.edges)))
        road = line(1000 + turn)
        net.add(network.Edge(*road.nodes, road.points, [0]))
        x, y = place = rng.random(2) * 2000
        near = [
            n
            for n, e in net.edges.items()
            if e.box[0][0] - 36 < x < e.box[1][0] + 36 and e.box[0][1] - 36 < y < e.box[1][1] + 36
        ]
        assert boxes.around(place) == near
