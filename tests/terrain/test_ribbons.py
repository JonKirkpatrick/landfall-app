"""Roads as soft ribbons."""

import numpy as np

from landfall.terrain import network, ribbons, roads, water
from landfall.terrain.recipe import TEXEL
from landfall.terrain.roads import Course, Road
from landfall.terrain.standing import Landmark, dense


def road(nodes, points, width=7.0, even=15, **more):
    return Road(nodes, np.array(points, float), width, True, even, **more)


def lines_of(found, ground=lambda p: np.zeros(len(p))):
    return ribbons.join(roads.courses(ribbons.soften(found, ground), ground, planes=True))


def meetings(lines):
    """For every place where ribbons end: which way each goes from there, how it climbs, and how it leans."""
    ends = {}
    for _, line in lines:
        for seen, side in (line, 1), (line[::-1], -1):
            way = seen[1, [0, 2]] - seen[0, [0, 2]]
            far = np.hypot(*way)
            ends.setdefault(tuple(seen[0, [0, 2]].round(2)), []).append((way / far, (seen[1, 1] - seen[0, 1]) / far, side * seen[0, 4]))
    return {k: v for k, v in ends.items() if len(v) > 1}


def test_soft_roads_stay_joined_and_bend_gently():
    corner = road([1, 2, 3], [(0, 0), (300, 0), (300, 300)])
    side = road([2, 4], [(300, 0), (700, 0)])
    soft = ribbons.soften([corner, side])
    assert all(r.width > 7 for r in soft)
    assert len(meetings(lines_of([corner, side]))) == 1
    (_, line), = lines_of([corner])
    way = np.diff(line[:, [0, 2]], axis=0)
    angle = np.unwrap(np.arctan2(way[:, 1], way[:, 0]))
    assert abs(angle[-1] - angle[0]) > 1.4 and np.abs(np.diff(angle)).max() < 0.35  # It was 1.57 all at once
    assert np.allclose(line[0, [0, 2]], (0, 0), atol=1) and np.allclose(line[-1, [0, 2]], (300, 300), atol=1)


def test_all_that_meet_lie_in_one_plane():
    def hill(p):
        return 0.12 * p[:, 0] + 25 * np.sin(p[:, 1] / 90)

    lines = lines_of([road([1, 2, 3], [(0, 0), (300, 40), (600, 0)]), road([2, 4], [(300, 40), (330, 500)]), road([2, 5], [(300, 40), (150, -400)])], hill)
    (arms,), = [list(meetings(lines).values())]
    ways, climbs, leans = (np.array(v) for v in zip(*arms))
    plane = np.linalg.lstsq(ways, climbs, rcond=None)[0]
    assert len(arms) == 4 and np.hypot(*plane) > 0.05
    assert np.abs(ways @ plane - climbs).max() < 0.005
    assert np.abs(np.column_stack([-ways[:, 1], ways[:, 0]]) @ plane - leans).max() < 0.02
    for _, line in lines:
        climb = np.diff(line[:, 1]) / np.hypot(*np.diff(line[:, [0, 2]], axis=0).T)
        assert np.abs(climb).max() < roads.STEEPEST * 1.1


def test_a_tangle_becomes_one_junction():
    # A road that joins another by three short links, as at Goldstream
    through = road([1, 2, 3, 4, 5], [(0, -400), (0, -35), (0, 0), (0, 35), (0, 400)])
    links = [road([6, 2], [(30, 0), (0, -35)]), road([6, 3], [(30, 0), (0, 0)]), road([6, 4], [(30, 0), (0, 35)])]
    lines = lines_of([through, *links, road([6, 7], [(30, 0), (500, 0)])])
    (arms,) = meetings(lines).values()
    assert len(lines) == 3 and len(arms) == 3


def highway(nodes, points, **more):
    return road(nodes, points, 10.0, 40, kind="trunk", oneway=True, **more)


def widest_gap(line, z):
    inner = line[(line[:, 0] > 100) & (line[:, 0] < 1100)]
    return np.abs(inner[:, 2] - z).max()


def test_the_halves_of_a_divided_road_become_one():
    # Cut at different places, with a side road on each half, and at one place further apart
    there = [highway([1, 2], [(0, 0), (400, 0)]), highway([2, 3], [(400, 0), (1200, 0)])]
    back = [highway([4, 5], [(1200, 20), (700, 20)]), highway([5, 9, 10, 6], [(700, 20), (500, 28), (300, 20), (0, 20)])]
    sides = [road([2, 7], [(400, 0), (400, -300)], kind="residential"), road([5, 8], [(700, 20), (700, 300)], kind="residential")]
    lines = [line for _, line in lines_of(there + back + sides)]
    main = [line for line in lines if np.ptp(line[:, 0]) > 150]
    assert len(lines) == 5 and len(main) == 3
    for line in main:
        assert widest_gap(line, 10) < 5
        assert np.allclose(2 * line[:, 3], network.DIVIDED["trunk"], atol=0.1)
    # Two that go the same way are no halves
    apart = lines_of([highway([1, 2], [(0, 0), (900, 0)]), highway([3, 4], [(0, 25), (900, 25)])])
    assert len(apart) == 2


def test_a_road_keeps_its_width():
    # Turning lanes, and a short stretch between that is not divided
    pieces = [((0, 500), 9.0), ((500, 620), 17.0), ((620, 1200), 9.0)]
    (_, line), = lines_of([road([i, i + 1], [(a, 0), (b, 0)], w, 25, kind="secondary") for i, ((a, b), w) in enumerate(pieces)])
    assert np.ptp(line[:, 3]) < 0.01
    ways = [highway([1, 2], [(0, 0), (600, 0)]), highway([3, 1], [(600, 14), (0, 0)]),
            road([2, 3], [(600, 0), (600, 14)], 10, 40, kind="trunk"), road([2, 4], [(600, 0), (750, 7)], 9, 35, kind="trunk"),
            highway([4, 5], [(750, 7), (1400, 0)]), highway([6, 4], [(1400, 14), (750, 7)]),
            road([7, 1, 8], [(0, -300), (0, 0), (0, 300)], kind="residential")]
    long = [line for _, line in lines_of(ways) if np.ptp(line[:, 0]) > 100]
    assert len(long) == 1
    for line in long:
        assert np.allclose(2 * line[:, 3], network.DIVIDED["trunk"], atol=0.1)
    far = np.full(30, 40.0)
    widths = np.repeat([12.0, 22.0], 15)
    assert (network.even_out(widths, far) == widths).all()  # Where it really changes, it does


def test_slip_roads_do_not_move_the_main_road():
    main = road([1, 2, 3, 4], [(-600, 0), (-40, 0), (0, 0), (600, 0)], 9, 35, kind="trunk")
    side = road([3, 5, 6], [(0, 0), (0, 40), (0, 500)], 8, 25, kind="secondary")
    slip = road([2, 5], [(-40, 0), (-8, 8), (0, 40)], 6, 25, kind="trunk_link", oneway=True)
    lines = [line for _, line in lines_of([main, side, slip])]
    assert len(lines) == 3
    assert max(np.abs(line[:, 2]).max() for line in lines if np.ptp(line[:, 0]) > 300) < 1.5


def test_a_road_that_leaves_slowly_leaves_later_and_at_once():
    lines = lines_of([road([1, 2, 3], [(-400, 0), (0, 0), (900, 0)], 9), road([2, 9, 4], [(0, 0), (300, 12), (700, 200)], 5)])
    (arms,) = meetings(lines).values()
    ways = np.array([a[0] for a in arms])
    sharpest = np.degrees(np.arccos(np.clip(np.sort((ways @ ways.T)[np.triu_indices(3, 1)])[-1], -1, 1)))
    assert sharpest > 8


def test_slip_roads_on_either_side_leave_at_one_place():
    main = road([1, 2, 3, 4], [(-600, 0), (0, 0), (60, 0), (900, 0)], 9, 35, kind="trunk", oneway=False)
    slips = [road([n, n + 10, n + 20], [(x, 0), (x + 90, side * 35), (x + 400, side * 160)], 6, 25, kind="trunk_link", oneway=True)
             for n, x, side in ((2, 0, 1), (3, 60, -1))]
    lines = lines_of([main, *slips])
    (arms,) = meetings(lines).values()
    assert len(lines) == 4 and len(arms) == 4
    ways = sorted(np.degrees(np.arctan2(way[1], way[0])) for way, _, _ in arms)
    assert -45 < ways[0] < -12 and abs(ways[1]) < 8 and 12 < ways[2] < 45


def test_a_slip_road_that_climbs_does_not_tip_the_main_road():
    main = road([1, 2, 3], [(-600, 0), (0, 0), (600, 0)], 20, 35, kind="trunk", oneway=False)
    slip = road([2, 4, 5], [(0, 0), (90, 35), (400, 160)], 6, 25, kind="trunk_link", oneway=True)
    lines = lines_of([main, slip], lambda p: np.clip(p[:, 1] - 12, 0, 150) * 0.4)
    wide = [line for _, line in lines if line[:, 3].max() > 9]
    ramp = next(line for _, line in lines if line[:, 3].max() < 9)
    assert np.ptp(ramp[:, 1]) > 15
    assert wide and max(np.abs(line[:, 4]).max() for line in wide) < 0.04


def test_what_is_minor_is_left_out():
    street = road([1, 2, 3], [(-300, 0), (200, 0), (400, 0)])
    drive = road([2, 5], [(200, 0), (200, 30)], 4.5)
    trail = road([3, 6], [(400, 0), (400, 300)], 2.4, 0)
    assert len(ribbons.soften([street, drive, trail])) == 1


def test_no_ground_or_water_comes_through_a_road_below_another():
    def line(z, height):
        return True, np.array([(20.0, height, z, 3.5, 0.0), (180.0, height, z, 3.5, 0.0)])

    land = np.full((50, 50), 18.0, np.float32)
    surface = np.full(land.shape, water.NONE, np.float32)
    surface[:, :8], surface[:, 20] = 5.0, 18.5  # A lake far below, and a stream that would run across the road
    cut, left = ribbons.carve(land, surface, [line(100.0, 10.0), line(114.0, 18.0)])
    row = int(100 / TEXEL)
    assert (cut <= land).all() and (cut[:, :8] == 18).all() and (left[:, :8] == 5).all()
    assert cut[row - 1:row + 1, 10:40].max() <= 10.0
    assert left[row, 20] == water.NONE and left[2, 20] == 18.5
    assert cut[0, 25] > 17


def test_the_network_keeps_far_places_connected():
    grid = [road([(i, j), (i, j + 1)], [(i * 250, j * 250), (i * 250, j * 250 + 250)]) for i in range(4) for j in range(3)]
    grid += [road([(i, j), (i + 1, j)], [(i * 250, j * 250), (i * 250 + 250, j * 250)]) for i in range(3) for j in range(4)]
    net = network.Network(grid, lambda p: np.zeros(len(p)))
    net.simplify()
    assert len(net.edges) == 24 - 4 and all(net.degree(n) != 2 for n in net.at if net.at[n])


def reaches_into(ring, soft):
    """How many metres the roads reach into a landmark, at most."""
    return max(Landmark(ring).depth(dense(r.points)).max() + r.width / 2 for r in soft)


def box(left, top, right, bottom):
    return np.array([(left, top), (right, top), (right, bottom), (left, bottom)], float)


def test_a_main_street_keeps_its_course_beside_a_junction():
    # As at Water Street in St. John's: slip roads between two main roads, in a loop that is not worth having
    water = road([1, 2, 3, 4], [(0, -500), (0, -30), (0, 30), (0, 500)], 15, 35, kind="primary", name="Water Street")
    other = road([5, 6, 7], [(-70, -500), (-70, 0), (-70, 500)], 15, 40, kind="motorway", name="Highway")
    slips = [road([6, 2], [(-70, 0), (0, -30)], 6, 25, kind="primary_link"), road([6, 3], [(-70, 0), (0, 30)], 6, 25, kind="primary_link"),
             road([2, 9, 3], [(0, -30), (-25, 0), (0, 30)], 6, 25, kind="primary_link")]
    soft = ribbons.soften([water, other, *slips])
    street = np.vstack([r.points for r in soft if r.name == "Water Street"])
    assert np.abs(street[:, 0]).max() < 3 and np.ptp(street[:, 1]) > 990


def test_a_link_too_short_between_two_main_roads_is_left_out():
    # Hutchings Street, with the slip road beside it as another way
    water = road([1, 2, 3, 4], [(0, -500), (0, 0), (0, 130), (0, 500)], 15, 35, kind="primary", name="Water Street")
    other = road([5, 6, 7, 8], [(-60, -500), (-60, 0), (-60, 130), (-60, 500)], 15, 40, kind="motorway", name="Highway")
    link = road([6, 2], [(-60, 0), (0, 0)], 7, 25, kind="residential", name="Hutchings Street")
    slip = road([7, 3], [(-60, 130), (0, 130)], 6, 25, kind="primary_link")
    soft = ribbons.soften([water, other, link, slip])
    for name, x in ("Water Street", 0), ("Highway", -60):
        assert np.abs(np.vstack([r.points for r in soft if r.name == name])[:, 0] - x).max() < 3
    assert sum(np.ptp(r.points[:, 0]) > 30 for r in soft) == 1  # One way across is enough


def test_a_street_goes_straight_across_a_main_road():
    # As at Torbay Road: a slip road in every corner must not make two junctions of one
    main = road([1, 2, 3, 4, 5], [(0, -500), (0, -40), (0, 0), (0, 40), (0, 500)], 15, 35, kind="primary", name="Torbay Road")
    street = road([6, 7, 3, 8, 9], [(-500, 0), (-40, 0), (0, 0), (40, 0), (500, 0)], 8, 25, kind="secondary", name="Newfoundland Drive")
    slips = [road([a, b], [p, q], 6, 25, kind="primary_link", oneway=True)
             for a, p, b, q in ((2, (0, -40), 8, (40, 0)), (8, (40, 0), 4, (0, 40)), (4, (0, 40), 7, (-40, 0)), (7, (-40, 0), 2, (0, -40)))]
    lines = lines_of([main, street, *slips])
    (arms,) = meetings(lines).values()
    assert len(lines) == 4 and len(arms) == 4
    assert max(min(np.abs(line[:, 0]).max(), np.abs(line[:, 2]).max()) for _, line in lines) < 2


def test_side_streets_are_not_bent_round_a_block():
    # Meares Street in Victoria: it must not be pulled to the next crossing along Cook Street
    cook = road([1, 2, 3, 4], [(0, -500), (0, 0), (0, 62), (0, 500)], 14, 35, kind="primary", name="Cook Street")
    fort = road([5, 2, 6], [(-500, 0), (0, 0), (500, 0)], 11, 30, kind="secondary", name="Fort Street")
    meares = road([7, 3, 8], [(-500, 62), (0, 62), (500, 62)], 7, 25, kind="residential", name="Meares Street")
    soft = ribbons.soften([cook, fort, meares])
    assert np.abs(np.vstack([r.points for r in soft if r.name == "Meares Street"])[:, 1] - 62).max() < 3


def test_a_roundabout_still_becomes_one_junction():
    angles = np.radians(np.arange(0, 361, 30))
    ring = road([1, 11, 12, 2, 13, 14, 3, 15, 16, 4, 17, 18, 1], np.column_stack([25 * np.cos(angles), 25 * np.sin(angles)]), 8, 35,
                kind="primary", name="Circle", round=True, oneway=True)
    arms = [road([n, n + 20], [(25 * x, 25 * y), (500 * x, 500 * y)], 9, 35, kind="primary", name=name)
            for n, x, y, name in ((1, 1, 0, "East"), (2, 0, 1, "Main"), (3, -1, 0, "East"), (4, 0, -1, "Main"))]
    lines = lines_of([ring, *arms])
    (meeting,) = meetings(lines).values()
    assert len(lines) == 4 and len(meeting) == 4


def test_roads_keep_clear_of_landmarks():
    # A street that is wider here than in truth, with a house right beside it
    street = road([1, 2], [(-400, 0), (400, 0)], 7, 35, kind="primary")
    house = box(-15, 4, 15, 30)
    assert reaches_into(house, ribbons.soften([street])) > 1
    soft = ribbons.soften([street], landmarks=[house])
    points = np.vstack([r.points for r in soft])
    assert reaches_into(house, soft) < 0 and np.abs(points[:, 1]).max() < 6
    assert np.abs(points[np.abs(points[:, 0]) > 200, 1]).max() < 0.5  # And nothing moves further away


def test_a_loop_around_a_landmark_does_not_close_on_it():
    # As around Gower Street United Church
    corners = {1: (-30, -17), 2: (30, -17), 3: (0, 35)}
    streets = [road([a, b], [corners[a], corners[b]], 7, 25, kind="secondary", name=f"Side {a}") for a, b in ((1, 2), (2, 3), (3, 1))]
    streets += [road([n, n + 10], [(x, y), (x * 12, y * 12)], 7, 25, kind="secondary", name=f"Street {n}") for n, (x, y) in corners.items()]
    church = box(-6, -6, 6, 6)
    closed, soft = ribbons.soften(streets), ribbons.soften(streets, landmarks=[church])
    assert len(closed) == 3 and reaches_into(church, closed) > 5
    assert reaches_into(church, soft) < 0
    ends = np.array([p for r in soft for p in (r.points[0], r.points[-1])])
    assert all(np.hypot(*(ends - np.multiply(at, 12)).T).min() < 1 for at in corners.values())  # Every street still leads here


def test_a_road_through_a_landmark_stays():
    street = road([1, 2], [(-400, 0), (400, 0)], 7, 35, kind="primary")
    gate = box(-10, -20, 10, 20)
    with_gate, without = (ribbons.soften([street], landmarks=marks) for marks in ([gate], []))
    assert np.allclose(with_gate[0].points, without[0].points)
