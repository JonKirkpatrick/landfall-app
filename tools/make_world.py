#!/usr/bin/env python3
"""Makes src/landfall/resources/frontend/assets/world.json, the map to pick a region on, from Natural Earth (public domain).

    python3 tools/make_world.py FOLDER

FOLDER holds ne_10m_land.json, ne_10m_lakes.json and ne_10m_populated_places_simple.json, from
https://github.com/nvkelso/natural-earth-vector/tree/master/geojson, renamed from .geojson.
"""

import json
import sys
from pathlib import Path

STEPS = 100  # Per degree: about a kilometre


def shapes(path):
    """A list of polygons, each a list of rings, each a flat list x, y, x, y in hundredths of a degree.

    After the first point come the steps from one to the next, which are shorter to write down."""
    out = []
    for feature in json.loads(path.read_text())["features"]:
        geometry = feature["geometry"]
        for polygon in geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]:
            rings = []
            for ring in polygon:
                flat, last = [], None
                for x, y, *_ in ring:
                    point = round(x * STEPS), round(y * STEPS)
                    if point != last:
                        flat += point if last is None else (point[0] - last[0], point[1] - last[1])
                        last = point
                if len(flat) >= 8:
                    rings.append(flat)
                elif not rings:
                    break  # Too small to see, and so are its holes
            if rings:
                out.append(rings)
    return out


folder = Path(sys.argv[1])
places = [[p["name"], p["adm0name"], round(p["latitude"], 2), round(p["longitude"], 2), p["scalerank"]]
          for p in (f["properties"] for f in json.loads((folder / "ne_10m_populated_places_simple.json").read_text())["features"])]
world = {"steps": STEPS, "land": shapes(folder / "ne_10m_land.json"), "lakes": shapes(folder / "ne_10m_lakes.json"),
         "places": sorted(places, key=lambda p: p[4])}
target = Path(__file__).resolve().parent.parent / "src/landfall/resources/frontend/assets/world.json"
target.write_text(json.dumps(world, ensure_ascii=False, separators=(",", ":")) + "\n")
print(f"{target.stat().st_size / 1e6:.1f} MB, {len(world['land'])} pieces of land, {len(places)} places")
