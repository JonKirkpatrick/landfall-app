"""What to build: a recipe, and where its land lies on the globe."""

import json
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

TEXEL = 4.0        # Metres. These four must agree with src/core/WorldCoordinates.hpp in the game.
RESOLUTION = 256   # Texels along a tile
APRON = 1          # Texels repeated from the next tile
TILE = TEXEL * RESOLUTION

SEA = 0.0          # Metres. Heights are measured from the sea, here and in the game

METRES_PER_DEGREE = 111320.0


def wgs84(latitude):
    """Metres per degree to the north and to the east, on the globe as it really is: a little flat."""
    a, e2 = 6378137.0, 0.00669437999014
    phi = math.radians(latitude)
    curve = 1 - e2 * math.sin(phi) ** 2
    return math.radians(a * (1 - e2) / curve ** 1.5), math.radians(a * math.cos(phi) / math.sqrt(curve))


@dataclass(frozen=True)
class Frame:
    """A flat map: metres east and south of the north-west corner of tile 0, 0."""

    north: float
    west: float
    scale_latitude: float
    globe: str = "wgs84"  # "round" is what the first tiles were made with

    def __post_init__(self):
        if self.globe not in ("wgs84", "round"):
            raise ValueError(f'globe must be "wgs84" or "round", not {self.globe!r}')

    @property
    def metres_per_degree(self):
        """To the north, and to the east."""
        if self.globe == "wgs84":
            return wgs84(self.scale_latitude)
        return METRES_PER_DEGREE, METRES_PER_DEGREE * math.cos(math.radians(self.scale_latitude))

    def to_metres(self, lat, lon):
        north, east = self.metres_per_degree
        return (lon - self.west) * east, (self.north - lat) * north

    def to_degrees(self, east, south):
        per_north, per_east = self.metres_per_degree
        return self.north - south / per_north, self.west + east / per_east


@dataclass(frozen=True)
class Recipe:
    name: str
    frame: Frame
    rows: tuple[int, int]  # First and last, both included
    cols: tuple[int, int]
    osm: str | None = None   # An extract to use instead of downloading one
    width_scale: float = 1.0
    inland: bool = True      # Whether lakes and rivers get a bed
    buildings: bool = True   # Whether buildings are taken out of the heights
    landmarks: tuple[str, ...] = ()  # Names of buildings to level the ground for, besides the well-known ones
    title: str = ""   # What the player reads. Its name if left out
    author: str = ""  # Who made it, for those who want to say so

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,39}", self.name):
            raise ValueError(f"The name {self.name!r} becomes a file: use up to 40 letters and digits, and begin with a letter")
        for what, span in ("rows", self.rows), ("cols", self.cols):
            if len(span) != 2 or span[0] > span[1] or span[0] < 0:
                raise ValueError(f"{what} must be the first and the last tile, not {list(span)}")

    @property
    def shape(self):
        """Texels from north to south and from west to east, with one apron at the far edges."""
        return tuple((last - first + 1) * RESOLUTION + APRON for first, last in (self.rows, self.cols))

    @property
    def corner(self):
        """Metres east and south of the frame's origin."""
        return self.cols[0] * TILE, self.rows[0] * TILE

    @property
    def grid(self):
        """The corner of the first texel. The game takes a height to be that of the texel's middle, and has
        the first one at the corner of the tile."""
        return tuple(at - TEXEL / 2 for at in self.corner)

    @property
    def outline(self):
        """North, west, south and east, in degrees."""
        east, south = self.corner
        far = east + (self.cols[1] - self.cols[0] + 1) * TILE, south + (self.rows[1] - self.rows[0] + 1) * TILE
        return *self.frame.to_degrees(east, south), *self.frame.to_degrees(*far)


def load(path):
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    roads, land = (data.get(k, {}) for k in ("roads", "land"))
    known = {"": {"name", "title", "author", "frame", "tiles", "roads", "land"}, "tiles": {"rows", "cols"},
             "roads": {"osm", "width_scale"}, "land": {"lakes_and_rivers", "remove_buildings", "landmarks"}}
    for part, keys in known.items():
        if strange := set(data.get(part, {}) if part else data) - keys:
            raise ValueError(f"{path}: not known{f' under [{part}]' if part else ''}: {', '.join(sorted(strange))}")
    return Recipe(
        name=data["name"],
        frame=Frame(**data["frame"]),
        rows=tuple(data["tiles"]["rows"]),
        cols=tuple(data["tiles"]["cols"]),
        osm=roads.get("osm"),
        width_scale=roads.get("width_scale", 1.0),
        inland=land.get("lakes_and_rivers", True),
        buildings=land.get("remove_buildings", True),
        landmarks=tuple(land.get("landmarks", ())),
        title=str(data.get("title", "")),
        author=str(data.get("author", "")),
    )


def save_new(recipe, folder):
    """Writes a recipe for a new region. An old one is never replaced."""
    path = Path(folder) / f"{recipe.name.lower()}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    title = f"title = {json.dumps(recipe.title, ensure_ascii=False)}\n" if recipe.title else ""
    text = f"""name = "{recipe.name}"
{title}
# Where tile 0, 0 has its north-west corner, and the latitude at which a degree is measured
[frame]
north = {recipe.frame.north}
west = {recipe.frame.west}
scale_latitude = {recipe.frame.scale_latitude}

# The first and last tile, counted from there to the south and to the east. Each is 1024 m wide.
[tiles]
rows = {list(recipe.rows)}
cols = {list(recipe.cols)}

[roads]
width_scale = {recipe.width_scale}     # 1 draws roads as wide as they are

[land]
lakes_and_rivers = {str(recipe.inland).lower()}
remove_buildings = {str(recipe.buildings).lower()}
landmarks = {json.dumps(list(recipe.landmarks), ensure_ascii=False)}          # More buildings to level the ground for, by their name in OpenStreetMap
"""
    try:
        with open(path, "x", encoding="utf-8") as file:
            file.write(text)
    except FileExistsError:
        raise FileExistsError(f"There is already a region called {recipe.title or recipe.name}: {path}") from None
    return path
