import re

import numpy as np

from landfall import commands
from landfall.terrain import network, progress, ribbons
from landfall.terrain.progress import Steps, counted, words
from landfall.terrain.roads import Road


def test_says_what_it_counts():
    assert words(12_000, 96_815, "buildings") == "12,000 of 96,815 buildings"
    assert words(20_000_000, 40_000_000) == "20 MB of 40"
    assert words(7_000_000, 0) == "7 MB"


def test_hands_on_everything_and_ends_with_all_of_it(monkeypatch):
    monkeypatch.setattr(progress, "OFTEN", 0.0)
    told = []
    assert list(counted("abc", lambda *now: told.append(now), "letters")) == ["a", "b", "c"]
    assert told == [("letters", n, 3, "letters") for n in range(4)]
    assert list(counted([], lambda *_: told.append("nothing"), "letters")) == []
    assert "nothing" not in told


def test_does_not_report_every_single_one():
    told = []
    for _ in counted(range(100_000), lambda *now: told.append(now), "numbers"):
        pass
    assert 2 <= len(told) < 50


def test_adds_up_the_time_of_each_kind(monkeypatch):
    clock = iter([0.0, 10.0, 20.0, 85.0, 110.0, 110.5])
    monkeypatch.setattr(progress.time, "monotonic", lambda: next(clock))
    said = []
    steps = Steps(said.append)
    steps.begin("roads", "Reading the roads")
    steps.begin("water")
    steps.begin("roads")
    steps.begin("picture")
    assert steps.summary() == "water 1:05, roads 0:35"  # And hardly anything for the picture
    assert steps.took == {"roads": 35.0, "water": 65.0, "picture": 0.5}
    assert said == ["Reading the roads"]


def test_lines_of_progress_begin_with_two_spaces_and_are_few(monkeypatch, capsys):
    """The game takes every other line for a new step."""
    now = [0.0]
    monkeypatch.setattr(commands.time, "monotonic", lambda: now[0])
    shown = commands.Shown()
    for done in range(1000):
        now[0] = done / 100  # Ten seconds altogether
        shown("roads", done, 1000, "roads")
    lines = capsys.readouterr().out.splitlines()
    assert 15 <= len(lines) <= 21
    assert all(re.fullmatch(r"  [\d,]+ of 1,000 roads", line) for line in lines)


def test_counting_changes_no_road(monkeypatch):
    monkeypatch.setattr(progress, "OFTEN", 0.0)

    def street(nodes, points):
        return Road(nodes, np.array(points), 8.0, even=15, kind="residential")

    grid = [street([(i, 0), (i, 1)], [[i * 150.0, 0.0], [i * 150.0, 900.0]]) for i in range(6)]
    grid.append(street([(i, 1) for i in range(6)], [[i * 150.0, 900.0] for i in range(6)]))
    told = []
    plain = ribbons.soften(grid)
    watched = ribbons.soften(grid, progress=lambda *now: told.append(now))
    assert len(plain) == len(watched) > 0
    assert all(np.array_equal(a.points, b.points) for a, b in zip(plain, watched, strict=True))
    assert any(f"round 1 of {network.ROUNDS} at most" in unit for *_, unit in told)
