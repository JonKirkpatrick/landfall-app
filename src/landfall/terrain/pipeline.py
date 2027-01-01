"""From a recipe to a region."""

import time

import numpy as np

from . import buildings, cover, features, heights, preview, ribbons, roads, sources, tileset, water
from .recipe import RESOLUTION, SEA, TEXEL

MARGIN = 12.0  # Metres from the edge of the region where roads end


def fetch(recipe, cache, say=print, progress=sources.nothing):
    """Downloads what is not in the cache yet. Returns the degrees that are sea, and the files with the rest."""
    return (sources.fetch_heights(recipe, cache, say, progress), sources.fetch_osm(recipe, cache, say, progress),
            sources.fetch_depths(recipe, cache, say, progress), sources.fetch_cover(recipe, cache, say, progress))


def shape_land(recipe, land, ocean, known, found, ways=(), say=print, planes=False):
    """Turns what was measured into land for the game.

    Returns it, the height of the water on it, the roads that lie on the ground, and the bridges."""
    wet = ocean
    land = np.where(wet, land, np.maximum(land, SEA + water.DRY))  # The game's sea covers whatever is lower
    if recipe.buildings:
        land = np.where(wet, land, buildings.remove(land, found.buildings))
        landmarks = [b for b in found.buildings if buildings.is_landmark(b, recipe.landmarks)]
        land = buildings.level(land, landmarks, wet)
        say(f"{len(found.buildings)} buildings taken out, and level ground for {len(landmarks)} landmarks")
    on_ground, bridges = roads.split(roads.courses(ways, water.at(land), planes), land.shape)
    land = water.sea_bed(water.beach(land, wet), wet, *known)
    surface = np.full(land.shape, water.NONE, np.float32)
    lakes = np.zeros(land.shape, bool)
    if recipe.inland:
        land, surface = water.lake_beds(land, features.numbered(found.lakes, land.shape), wet)
        lakes = surface != water.NONE
        land, surface, leftover = water.river_beds(land, surface, found.flows, found.rivers, wet)
        land, more = water.lake_beds(land, leftover, wet | (surface != water.NONE))
        surface = np.maximum(surface, more)
        lakes |= more != water.NONE
        say(f"{len(found.lakes)} lakes, {len(found.flows)} pieces of rivers and streams")
    land, surface = roads.grade(land, surface, wet, lakes, on_ground, bridges)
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


def build(recipe, cache, out, say=print, progress=sources.nothing):
    start = time.time()
    say(f"{recipe.name}: {recipe.shape[1] // RESOLUTION} by {recipe.shape[0] // RESOLUTION} tiles")
    sea, osm, depths, covers = fetch(recipe, cache, say, progress)
    land = heights.build(recipe, cache / "dem", sea)
    ocean = heights.ocean(recipe, cache / "dem", land, sea)
    found = roads.read(recipe, osm)
    ways = ribbons.soften(found, water.at(land))
    land, surface, on_ground, bridges = shape_land(recipe, land, ocean, water.coarse_depths(recipe, depths),
                                                   features.read(recipe, osm), ways, say, planes=True)
    lines = ribbons.join(on_ground + bridges)
    land, surface = ribbons.carve(land, surface, lines)
    say(f"Land up to {land.max():.0f} m, sea down to {max(SEA - land.min(), 0):.0f} m")
    listed = described(recipe, lines)
    say(f"{len(found)} roads became {len(listed)} ribbons, {len(bridges)} of them over others or over water")
    covered = cover.build(recipe.shape, cover.read(recipe, covers))
    dry = land > surface
    say(f"What covers the land is known for {100 * np.count_nonzero(covered[dry]) / max(np.count_nonzero(dry), 1):.0f} % of it")
    channels = {"height": land, "roads": roads.build(recipe.shape, [ribbons.below(c) for c in on_ground]), "water": water.under_banks(surface, land),
                "cover": np.where(ocean, 0, covered)}
    file = tileset.write(recipe, channels, out, listed, preview.small(channels))
    say(f"Written to {file} after {time.time() - start:.0f} s")
    return file


def convert(recipe, tiles, out):
    """Packs a folder of tiles from before there were regions. Nothing in them changes."""
    old = tileset.Tileset(tiles)
    corners = [{"row": recipe.rows[i], "col": recipe.cols[i]} for i in (0, 1)]
    if old.land["name"] != recipe.name or [old.land["tileBoundsUpperLeft"], old.land["tileBoundsLowerRight"]] != corners:
        raise ValueError(f"{tiles} was not made from the recipe of {recipe.name}")
    channels = {channel: tileset.read(old, channel)[0] for channel in old.channels}
    return tileset.write(recipe, channels, out, old.ribbons, preview.small(channels))
