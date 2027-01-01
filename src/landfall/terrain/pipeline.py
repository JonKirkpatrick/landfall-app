"""From a recipe to a region."""

import time

import numpy as np

from . import buildings, cover, features, heights, landmarks, preview, ribbons, roads, sources, tileset, water
from .progress import Steps, clock, nothing
from .recipe import RESOLUTION, SEA, TEXEL

MARGIN = 12.0  # Metres from the edge of the region where roads end


def fetch(recipe, cache, say=print, progress=nothing):
    """Downloads what is not in the cache yet. Returns the degrees that are sea, and the files with the rest."""
    return (sources.fetch_heights(recipe, cache, say, progress), sources.fetch_osm(recipe, cache, say, progress),
            sources.fetch_depths(recipe, cache, say, progress), sources.fetch_cover(recipe, cache, say, progress),
            sources.fetch_osm(recipe, cache, say, progress, landmarks.WANTED, "landmarks-", "landmarks"))


def shape_land(recipe, land, ocean, known, found, ways=(), say=print, planes=False, progress=nothing):
    """Turns what was measured into land for the game.

    `known` are the coarse depths, or what reads them: they are large, and only needed once. Returns it, the height of the water on it, the roads that lie on the ground, and the bridges."""
    steps = say if isinstance(say, Steps) else Steps(say)
    wet = ocean
    land = np.where(wet, land, np.maximum(land, SEA + water.DRY))  # The game's sea covers whatever is lower
    if recipe.buildings:
        steps.begin("buildings", f"Taking {len(found.buildings):,} buildings out of the land")
        land = np.where(wet, land, buildings.remove(land, found.buildings, progress))
        landmarks = [b for b in found.buildings if buildings.is_landmark(b, recipe.landmarks)]
        say(f"Levelling the ground for {len(landmarks):,} landmarks")
        land = buildings.level(land, landmarks, wet, progress)
    steps.begin("roads", "Working out how high the roads lie")
    on_ground, bridges = roads.split(roads.courses(ways, water.at(land), planes, progress), land.shape)
    steps.begin("water", "Making a bed for the sea")
    land = water.beach(land, wet, progress)
    land = water.sea_bed(land, wet, *(known() if callable(known) else known), progress)
    surface = np.full(land.shape, water.NONE, np.float32)
    lakes = np.zeros(land.shape, bool)
    if recipe.inland:
        say(f"Making beds for {len(found.lakes):,} lakes and {len(found.flows):,} pieces of rivers and streams")
        land, surface = water.lake_beds(land, features.numbered(found.lakes, land.shape), wet, progress)
        lakes = surface != water.NONE
        land, surface, leftover = water.river_beds(land, surface, found.flows, found.rivers, wet, progress)
        land, more = water.lake_beds(land, leftover, wet | (surface != water.NONE), progress)
        surface = np.maximum(surface, more)
        lakes |= more != water.NONE
    steps.begin("roads", "Levelling the ground across the roads")
    land, surface = roads.grade(land, surface, wet, lakes, on_ground, bridges, progress)
    surface[wet] = SEA
    if (surface[wet] <= land[wet]).any():
        raise AssertionError("Some of the sea has no depth")
    return land.astype(np.float32), surface, on_ground, bridges


def described(recipe, lines):
    """The ribbons for the region, in the game's metres: what lies in the region, in one or more pieces each."""
    shift = np.array(recipe.grid) - recipe.corner
    size = np.array(recipe.shape[::-1]) * TEXEL
    listed = []
    for paved, line in lines:
        at = line[:, [0, 2]]
        inside = ((at > MARGIN) & (at < size - MARGIN)).all(1)
        for piece in np.split(np.arange(len(line)), np.flatnonzero(np.diff(inside.astype(int))) + 1):
            if inside[piece[0]] and len(piece) > 1:
                points = line[piece] + [shift[0], 0, shift[1], 0, 0]
                listed.append({"paved": bool(paved), "points": [[round(float(v), 3) for v in p] for p in points]})
    return listed


def build(recipe, cache, out, say=print, progress=nothing):
    """Each step says what it is about to do, so that a long one is not taken for the one before."""
    say = steps = Steps(say)
    say(f"{recipe.name}: {recipe.shape[1] // RESOLUTION} by {recipe.shape[0] // RESOLUTION} tiles")
    steps.begin("downloads")
    sea, osm, depths, covers, known = fetch(recipe, cache, say, progress)
    steps.begin("land", "Putting the land together")
    land = heights.build(recipe, cache / "dem", sea)
    ocean = heights.ocean(recipe, cache / "dem", land, sea)
    steps.begin("roads", "Reading the roads")
    found = roads.read(recipe, osm)
    steps.begin("land", "Reading buildings, lakes and rivers")
    built = features.read(recipe, osm)
    listed_landmarks = landmarks.read(recipe, known, built.buildings, osm)
    say(f"Found {len(listed_landmarks):,} landmarks")
    steps.begin("roads", f"Making {len(found):,} roads simpler and smoother")
    ways = ribbons.soften(found, water.at(land), progress, landmarks.outlines(recipe, listed_landmarks))
    land, surface, on_ground, bridges = shape_land(recipe, land, ocean, lambda: water.coarse_depths(recipe, depths), built, ways, steps, planes=True, progress=progress)
    say("Joining the roads, and fitting the ground to them")
    lines = ribbons.join(on_ground + bridges)
    land, surface = ribbons.carve(land, surface, lines, progress)
    say(f"Land up to {land.max():.0f} m, sea down to {max(SEA - land.min(), 0):.0f} m")
    listed = described(recipe, lines)
    say(f"{len(found):,} roads became {len(listed):,} ribbons, {len(bridges)} of them over others or over water")
    steps.begin("land", "Reading what covers the land")
    covered = cover.build(recipe.shape, cover.read(recipe, covers))
    dry = land > surface
    say(f"What covers the land is known for {100 * np.count_nonzero(covered[dry]) / max(np.count_nonzero(dry), 1):.0f} % of it")
    steps.begin("roads", "Drawing the roads on the ground")
    drawn = roads.build(recipe.shape, [ribbons.below(c) for c in on_ground], progress)
    channels = {"height": land, "roads": drawn, "water": water.under_banks(surface, land),
                "cover": np.where(ocean, 0, covered)}
    steps.begin("picture", "Drawing a picture of it")
    picture = preview.small(channels)
    steps.begin("packing", "Packing the tiles")
    file = tileset.write(recipe, channels, out, listed, picture, progress, listed_landmarks)
    say(f"Minutes it took: {steps.summary()}")
    say(f"Written to {file} after {clock(time.monotonic() - steps.start)}")
    return file


def convert(recipe, tiles, out):
    """Packs a folder of tiles from before there were regions. Nothing in them changes."""
    old = tileset.Tileset(tiles)
    corners = [{"row": recipe.rows[i], "col": recipe.cols[i]} for i in (0, 1)]
    if old.land["name"] != recipe.name or [old.land["tileBoundsUpperLeft"], old.land["tileBoundsLowerRight"]] != corners:
        raise ValueError(f"{tiles} was not made from the recipe of {recipe.name}")
    channels = {channel: tileset.read(old, channel)[0] for channel in old.channels}
    return tileset.write(recipe, channels, out, old.ribbons, preview.small(channels), landmarks=old.landmarks)
