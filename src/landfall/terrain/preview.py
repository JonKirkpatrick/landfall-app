"""Pictures of land from above."""

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling

from . import cover, recipe as recipes, roads, tileset

SEA = 45, 85, 140
COVERS = {cover.WOODS: (60, 110, 55), cover.SCRUB: (125, 145, 80), cover.HEATH: (160, 135, 100), cover.MARSH: (130, 110, 150),
          cover.GRASS: (150, 185, 105), cover.FIELD: (205, 190, 105), cover.ROCK: (170, 165, 160), cover.SAND: (225, 210, 165),
          cover.TOWN: (190, 150, 140), cover.WORKS: (165, 130, 140), cover.PARK: (125, 190, 120), cover.ICE: (235, 245, 250)}
SHALLOW, DEEP = (120, 175, 200), (15, 40, 90)


def relief(land, east_step, south_step):
    """Light from the north-west, as on maps."""
    south, east = np.gradient(land, south_step, east_step)
    return np.clip(150 - 220 * (south + east), 20, 245)[..., None].repeat(3, 2)


def of_tileset(tiles, sea=0.0):
    tiles = tileset.Tileset(tiles)
    return Image.fromarray(drawn({channel: tileset.read(tiles, channel)[0] for channel in tiles.channels}, sea))


def small(channels, size=256):
    """The picture that goes into a region, this many pixels wide or high at most."""
    picture = Image.fromarray(drawn(channels))
    picture.thumbnail((size, size), Image.Resampling.BOX)
    return np.asarray(picture)


def drawn(channels, sea=0.0):
    """Red, green and blue for every texel."""
    land = channels["height"]
    picture = relief(land, recipes.TEXEL, recipes.TEXEL)
    if "cover" in channels:
        kinds, light = channels["cover"], picture / 150
        for kind, colour in COVERS.items():
            picture = np.where((kinds == kind)[..., None], np.clip(np.array(colour) * light, 0, 255), picture)
    surface = np.full(land.shape, sea, np.float32)
    if "water" in channels:
        surface = np.maximum(surface, channels["water"])
    depth = np.maximum(surface - land, 0)[..., None]
    picture = np.where(depth > 0, np.array(SHALLOW) + (np.array(DEEP) - SHALLOW) * (1 - np.exp(-depth / 25)), picture)
    if "roads" in channels:
        road = channels["roads"][::roads.FINENESS, ::roads.FINENESS]
        picture[road[..., 0] < 128] = (150, 110, 60)
        picture[(road[..., 0] < 128) & (road[..., 1] > 127)] = (215, 70, 35)
    return picture.astype(np.uint8)


def of_cell(path, size=600):
    """A whole degree, from the small copies inside the file."""
    with rasterio.open(path) as src:
        land = src.read(1, out_shape=(size, size), resampling=Resampling.average)
        lat = (src.bounds.top + src.bounds.bottom) / 2
    north, east = recipes.wgs84(lat)
    picture = relief(land * 2.0, east / size, north / size)  # Steeper, since so much is averaged away
    picture[land <= 0] = SEA
    return Image.fromarray(picture.astype(np.uint8))
