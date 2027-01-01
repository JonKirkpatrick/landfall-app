"""Downloads. Everything goes into the cache, is kept there under the name of what it is, and is never half there."""

import json
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
import zlib

import certifi
import osmium

from .heights import cell_name, cells
from .progress import nothing
from .recipe import TEXEL

COPERNICUS = "https://copernicus-dem-30m.s3.amazonaws.com"
NOAA = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_global_mosaic/ImageServer/exportImage"
OVERPASS = "https://overpass-api.de/api/interpreter"
AGENT = {"User-Agent": "landfall/0.1 (terrain tile maker)"}
TIMEOUT = 60              # Seconds without a sign of life
OVERPASS_SECONDS = 180
LARGEST_FOR_OVERPASS = 65  # Kilometres along a side. It is a shared service, for small areas.
AROUND = 200.0            # Metres of OpenStreetMap beyond the edges of the region
DEPTH_AROUND = 2000.0     # And of depths
DEPTH_STEP = 100.0        # Metres between depths. They are only known every 450 m in most places

# Copernicus leaves some land out of its public data, around Armenia and Azerbaijan. Whatever is missing between
# these degrees is therefore not taken for sea: latitudes and longitudes, both ends included.
WITHHELD = (38, 41), (43, 50)

# What the steps after this one will want is fetched at the same time
WANTED = """
  way[highway];
  way[waterway];
  way[aeroway];
  way[natural=coastline];
  wr[natural~"^(water|wetland)$"];
  wr[waterway=riverbank];
  wr[building];
  wr[man_made~"^(bridge|pier|breakwater|embankment)$"];
"""

# Asked for on its own, so that roads stay as they were in regions that have them already
COVER = """
  wr[natural~"^(wood|scrub|heath|grassland|fell|tundra|moor|wetland|bare_rock|scree|shingle|sand|beach|glacier)$"];
  wr[landuse~"^(forest|farmland|farmyard|meadow|orchard|vineyard|grass|recreation_ground|village_green|cemetery|residential|commercial|retail|industrial|quarry|landfill|railway|construction)$"];
  wr[leisure~"^(park|golf_course|pitch|garden)$"];
  wr[aeroway~"^(aerodrome|apron)$"];
"""


class Unavailable(OSError):
    """Something could not be downloaded."""


def trusted():
    """The certificates that come with Landfall: a packaged Python doesn't find those of the computer it runs on."""
    return ssl.create_default_context(cafile=certifi.where())


def request(url, data=None, headers={}):
    try:
        return urllib.request.urlopen(urllib.request.Request(url, data, {**AGENT, **headers}), timeout=TIMEOUT
                                      if data is None else OVERPASS_SECONDS + TIMEOUT, context=trusted())
    except urllib.error.HTTPError as problem:
        reason = {429: "it is busy, or was asked too often. Try again in a few minutes",
                  504: "it is too busy. Try again in a few minutes"}.get(problem.code, f"it answered {problem.code}")
        raise Unavailable(f"{urllib.parse.urlsplit(url).hostname}: {reason}") from None
    except OSError as problem:
        raise Unavailable(f"{urllib.parse.urlsplit(url).hostname}: {getattr(problem, 'reason', problem)}") from None


def save(url, path, what, progress=nothing, data=None, headers={}, finish=None):
    """Downloads to a file beside `path`, and only moves it there once it is whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        with request(url, data, headers) as answer, open(partial, "wb") as file:
            total = int(answer.headers.get("Content-Length") or 0)
            packed = answer.headers.get("Content-Encoding") == "gzip"
            done = 0
            unpack = zlib.decompressobj(31) if packed else None
            try:
                while block := answer.read(1 << 18):
                    done += len(block)
                    file.write(unpack.decompress(block) if packed else block)
                    progress(what, done, total)
            except (OSError, zlib.error) as problem:
                raise Unavailable(f"{what}: the download broke off ({problem})") from None
            if total and done != total or packed and not unpack.eof:
                raise Unavailable(f"{what}: the download broke off")
        if finish:
            finish(partial, path)
        else:
            partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def available_cells(cache):
    """South-west corners of the degrees that Copernicus has. It leaves out those with nothing but sea."""
    path = cache / "dem" / "tileList.txt"
    if not path.exists():
        save(f"{COPERNICUS}/tileList.txt", path, "the list of Copernicus cells")
    found = re.findall(r"_([NS])(\d\d)_00_([EW])(\d{3})_00_DEM", path.read_text())
    return {(int(lat) * (1 if ns == "N" else -1), int(lon) * (1 if ew == "E" else -1)) for ns, lat, ew, lon in found}


def fetch_heights(recipe, cache, say=nothing, progress=nothing):
    """Gets the degrees the region needs, and returns those that are sea."""
    layers = {"DEM": "", "WBM": "AUXFILES/"}
    absent = [cell for cell in cells(recipe)
              if not all((cache / "dem" / cell_name(*cell, layer)).exists() for layer in layers)]
    if not absent:
        return set()
    there = available_cells(cache)
    withheld = [cell for cell in absent if cell not in there and WITHHELD[0][0] <= cell[0] <= WITHHELD[0][1] and WITHHELD[1][0] <= cell[1] <= WITHHELD[1][1]]
    if withheld:
        raise Unavailable("Copernicus does not publish this land (Armenia, Azerbaijan and around): "
                          + ", ".join(cell_name(*cell)[22:36] for cell in withheld))
    for cell in absent:
        if cell in there:
            name = cell_name(*cell)
            say(f"Downloading height for {name[22:25]} {name[29:33]}")
            for layer, folder in layers.items():
                file = cell_name(*cell, layer)
                if not (cache / "dem" / file).exists():
                    save(f"{COPERNICUS}/{name[:-4]}/{folder}{file}", cache / "dem" / file, file, progress)
    return {cell for cell in absent if cell not in there}


def box(recipe, around):
    """South, west, north and east of the region and what is around it, in degrees."""
    east, south = recipe.corner
    rows, cols = recipe.shape
    north, west = recipe.frame.to_degrees(east - around, south - around)
    bottom, right = recipe.frame.to_degrees(east + cols * TEXEL + around, south + rows * TEXEL + around)
    return tuple(round(v, 6) for v in (bottom, west, north, right))


def osm_path(recipe, cache, wanted=WANTED, prefix=""):
    """An extract that the recipe names, or one that is only for this region, however its edges may change."""
    if recipe.osm:
        return cache / "osm" / f"{recipe.osm}.osm.pbf"
    key = zlib.crc32(json.dumps([box(recipe, AROUND), wanted]).encode())
    return cache / "osm" / f"{prefix}{recipe.name.lower()}-{key:08x}.osm.pbf"


def pack(partial, path):
    """Turns Overpass's XML into the usual, much smaller format, if it is complete."""
    with open(partial, "rb") as file:
        file.seek(max(partial.stat().st_size - 2000, 0))
        end = file.read().decode(errors="replace")
    remark = re.search(r"<remark>\s*(.*?)\s*</remark>", end, re.S)
    if remark or not end.rstrip().endswith("</osm>"):
        raise Unavailable(f"OpenStreetMap: {remark[1] if remark else 'the answer is not complete'}")
    packed = path.with_name("partial-" + path.name)  # The ending tells osmium the format
    packed.unlink(missing_ok=True)
    try:
        with osmium.SimpleWriter(str(packed)) as writer:
            for thing in osmium.FileProcessor(osmium.io.File(str(partial), "osm")):
                writer.add(thing)
        packed.replace(path)
    finally:
        packed.unlink(missing_ok=True)


def fetch_cover(recipe, cache, say=nothing, progress=nothing):
    """Woods, marshes, fields, towns: what covers the land."""
    return fetch_osm(recipe, cache, say, progress, COVER, "cover-", "what covers the land")


def fetch_osm(recipe, cache, say=nothing, progress=nothing, wanted=WANTED, prefix="", what="roads, water and buildings"):
    path = osm_path(recipe, cache, wanted, prefix)
    if path.exists():
        return path
    if recipe.osm:
        raise FileNotFoundError(f"The region names an extract that is not there: {path}")
    side = max(recipe.shape) * TEXEL / 1000
    if side > LARGEST_FOR_OVERPASS:
        raise ValueError(f"The region is {side:.0f} km long. Above {LARGEST_FOR_OVERPASS} km, download an extract from "
                         f"https://download.geofabrik.de, put it in {path.parent} as <name>.osm.pbf, and add "
                         'osm = "<name>" under [roads] in the recipe.')
    say(f"Asking OpenStreetMap for {what}")
    edges = ",".join(map(str, box(recipe, AROUND)))
    query = f"[out:xml][timeout:{OVERPASS_SECONDS}][bbox:{edges}];({wanted});(._;>;);out;"
    save(OVERPASS, path, "OpenStreetMap", progress, urllib.parse.urlencode({"data": query}).encode(),
         {"Accept-Encoding": "gzip"}, pack)
    return path


def is_picture(partial, path):
    """The service answers with a page when something is wrong."""
    with open(partial, "rb") as file:
        if file.read(4) not in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
            raise Unavailable("NOAA: it did not send depths. Try again in a few minutes")
    partial.replace(path)


def fetch_depths(recipe, cache, say=nothing, progress=nothing):
    """A coarse map of the sea's bed, in metres above the sea, from NOAA's mosaic of what is known."""
    south, west, north, east = edges = box(recipe, DEPTH_AROUND)
    path = cache / "depth" / f"{recipe.name.lower()}-{zlib.crc32(json.dumps(edges).encode()):08x}.tif"
    if path.exists():
        return path
    say("Asking NOAA for the depth of the sea")
    tall, wide = (n * TEXEL + 2 * DEPTH_AROUND for n in recipe.shape)
    query = {"bbox": f"{west},{south},{east},{north}", "bboxSR": 4326, "imageSR": 4326, "format": "tiff",
             "size": f"{round(wide / DEPTH_STEP)},{round(tall / DEPTH_STEP)}", "pixelType": "F32",
             "interpolation": "RSP_BilinearInterpolation", "f": "image"}
    save(f"{NOAA}?{urllib.parse.urlencode(query)}", path, "NOAA", progress, finish=is_picture)
    return path
