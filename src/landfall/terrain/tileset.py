"""The land as the game reads it: cut into tiles, and packed into a region file."""

import datetime
import json
import os
import struct
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import regionfile, roads
from .progress import counted, nothing
from .recipe import APRON, RESOLUTION, SEA
from .water import NONE

MAKER = "landfall"

CREDITS = {
    "height": "Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH "
              "2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The "
              "organisations in charge of the Copernicus programme by law or by delegation do not incur any "
              "liability for any use of the Copernicus WorldDEM-30",
    "roads": "© OpenStreetMap contributors. What these tiles hold from OpenStreetMap is available under the Open "
              "Database License: https://opendatacommons.org/licenses/odbl/1-0/",
    "water": "Depth of the sea from NOAA National Centers for Environmental Information, whose mosaic includes "
              "the GEBCO grid",
}
STEPS = 256       # In a metre of height. What is finer means nothing, and takes more space
PREFIX = {"height": "tile", "roads": "road", "water": "water", "cover": "cover"}  # Of the files before there were regions
PART = {"height": ("HGHT", regionfile.NUMBERS), "roads": ("ROAD", regionfile.DEFLATED),
        "water": ("WATR", regionfile.DEFLATED), "cover": ("COVR", regionfile.DEFLATED)}
NOTHING = {"water": NONE, "cover": 0}  # What a tile holds everywhere if it is left out


def path_of(out, name):
    return Path(out) / (name + regionfile.SUFFIX)


def write(recipe, channels, out, ribbons=(), picture=None, progress=nothing, landmarks=()):
    """Writes the whole region or nothing, and leaves nothing else behind.

    `picture` is red, green and blue for every pixel, from above."""
    target, old = path_of(out, recipe.name), None
    if target.exists():
        old = made_before(target)
        if old is None:
            raise FileExistsError(f"{target} was not made by {MAKER}, so it stays")
    ready = {}
    for channel, field in channels.items():
        fine, kind, values = layout(channel)
        expected = tuple((n - APRON) * fine + APRON for n in recipe.shape) + values
        if field.shape != expected or not np.isfinite(field.min() + field.max()):
            raise ValueError(f"Something is wrong with the {channel}")
        ready[channel] = field

    lat, lon = recipe.frame.to_degrees(*recipe.corner)
    info = {
        "id": old["id"] if old else uuid.uuid4().hex,  # Made again, it is still the same region
        "title": recipe.title or recipe.name,
        "author": recipe.author,
        "made": datetime.date.today().isoformat(),
        "outline": recipe.outline,
        "credits": [CREDITS[channel] for channel in channels if channel in CREDITS],
        "land": {
            "name": recipe.name,
            "worldOriginLatLon": [round(lat, 6), round(lon, 6)],
            "tileBoundsUpperLeft": {"row": recipe.rows[0], "col": recipe.cols[0]},
            "tileBoundsLowerRight": {"row": recipe.rows[1], "col": recipe.cols[1]},
            "channels": list(channels),
            "madeBy": MAKER,
        },
    }

    def packed(place):
        """The tiles of all channels at one place."""
        row, col = place
        made = []
        for channel, field in ready.items():
            fine, kind, _ = layout(channel)
            step, side = RESOLUTION * fine, RESOLUTION * fine + APRON
            y, x = (row - recipe.rows[0]) * step, (col - recipe.cols[0]) * step
            tile = field[y:y + side, x:x + side]
            if kind == "<f4":
                tile = np.round(tile * STEPS) / STEPS
            tile = tile.astype(kind)
            if channel in NOTHING and tile.max() <= max(NOTHING[channel], SEA):
                continue  # The game knows of the sea
            part, packing = PART[channel]
            data = tile.tobytes()
            made.append((part, regionfile.pack(data, packing), len(data), packing, row, col))
        return made

    places = [(row, col) for row in range(recipe.rows[0], recipe.rows[1] + 1) for col in range(recipe.cols[0], recipe.cols[1] + 1)]
    with regionfile.Writer(target) as region, ThreadPoolExecutor(max((os.cpu_count() or 2) // 2, 1)) as pool:
        region.add("INFO", json.dumps(info, indent=2, ensure_ascii=False).encode())
        if ribbons:
            region.add("RIBN", json.dumps({"ribbons": ribbons}, separators=(",", ":")).encode())
        if landmarks:
            region.add("LMRK", json.dumps({"landmarks": landmarks}, ensure_ascii=False, separators=(",", ":")).encode())
        if picture is not None:
            height, width, _ = picture.shape
            region.add("PICT", struct.pack("<HH", width, height) + picture.astype(np.uint8).tobytes())
        made = pool.map(packed, places)
        for _ in counted(places, progress, "tiles"):
            for part in next(made):
                region.add_packed(*part)
    return target


def layout(channel):
    """Texels along each side of a texel of height, what a value is, and how many there are for a texel."""
    return {"roads": (roads.FINENESS, "u1", (2,)), "cover": (1, "u1", ())}.get(channel, (1, "<f4", ()))


def made_before(path):
    """What a region says about itself, if Landfall has made it."""
    try:
        info = json.loads(regionfile.Region(path).read("INFO") or b"")
        return info if info["land"]["madeBy"] == MAKER and info["id"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Tileset:
    """Land that is there: a region file, or the manifest and the folder of tiles that Landfall made before."""

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            found = sorted(path.glob("*_manifest.json"))
            if len(found) != 1:
                raise FileNotFoundError(f"There should be one *_manifest.json in {path}, not {len(found)}")
            path = found[0]
        self.path = path
        self.region = regionfile.Region(path) if path.suffix == regionfile.SUFFIX else None
        if self.region:
            self.land = json.loads(self.region.read("INFO"))["land"]
            self.ribbons = json.loads(self.region.read("RIBN") or "{}").get("ribbons", [])
            self.landmarks = json.loads(self.region.read("LMRK") or "{}").get("landmarks", [])
        else:
            self.land = json.loads(path.read_text(encoding="utf-8"))
            self.ribbons, self.landmarks = self.land.get("ribbons", []), []
        self.channels = self.land["channels"]

    def tile(self, channel, row, col):
        """Its bytes, or None."""
        if self.region:
            return self.region.read(PART[channel][0], row, col)
        try:
            return (self.path.parent / self.land["tileDirectory"] / f"{PREFIX[channel]}_{row}_{col}.bin").read_bytes()
        except FileNotFoundError:
            return None


def read(tiles, channel):
    """A channel as one array again, and the largest difference where two tiles repeat the same texels."""
    tiles = tiles if isinstance(tiles, Tileset) else Tileset(tiles)
    first, last = tiles.land["tileBoundsUpperLeft"], tiles.land["tileBoundsLowerRight"]
    rows, cols = (last[k] - first[k] + 1 for k in ("row", "col"))
    fine, kind, values = layout(channel)
    step, side = RESOLUTION * fine, RESOLUTION * fine + APRON
    field = np.full((rows * step + APRON, cols * step + APRON, *values), NOTHING.get(channel, 0), kind)
    seam = 0.0
    for r in range(rows):
        for c in range(cols):
            row, col = first["row"] + r, first["col"] + c
            data = tiles.tile(channel, row, col)
            if data is None:
                if channel in NOTHING:
                    continue  # The tiles beside it know what is on the edges they share with it
                raise FileNotFoundError(f"{tiles.path} has no {channel} for the tile {row} {col}")
            tile = np.frombuffer(data, kind)
            if tile.size != field[:side, :side].size:
                raise ValueError(f"{tiles.path}: the {channel} of the tile {row} {col} has {tile.size} values instead of {field[:side, :side].size}")
            tile = tile.reshape(side, side, *values)
            y, x = r * step, c * step
            if r and channel not in NOTHING:  # Tiles without any are left out
                seam = max(seam, float(np.abs(field[y, x:x + side].astype(float) - tile[0])[bool(c):].max()))
            if c and channel not in NOTHING:
                seam = max(seam, float(np.abs(field[y:y + side, x].astype(float) - tile[:, 0])[bool(r):].max()))
            field[y:y + side, x:x + side] = tile
    return field, seam
