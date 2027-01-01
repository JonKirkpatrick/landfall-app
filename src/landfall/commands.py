"""What Landfall does without a window. The game builds its locations with this.

Each step is a line of its own, and progress begins with two spaces. The last line of a region that is done begins
with "Written to". Whatever went wrong is the last line on standard error, and then the program ends with a 1.
"""

import argparse
import sys
import time
import webbrowser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from landfall.config import Settings
from landfall.folders import Folders
from landfall.terrain import pipeline, regionfile, tileset
from landfall.terrain import preview as pictures
from landfall.terrain import recipe as recipes
from landfall.terrain.progress import words


class Shown:
    """Progress on lines of their own, but not so many that nobody can read them."""

    OFTEN = 0.5  # Seconds between counts

    def __init__(self):
        self.last = None
        self.then = time.monotonic()

    def __call__(self, what, done, total, unit=""):
        if unit:
            now = time.monotonic()
            if now - self.then < self.OFTEN:
                return
            self.then, self.last = now, None
        else:
            part = what, done * 10 // total if total else done // 5_000_000
            if part == self.last:
                return
            self.last = part
        print(f"  {words(done, total, unit)}", flush=True)


def build(args):
    pipeline.build(recipes.load(args.recipe), Path(args.cache), Path(args.out), progress=Shown())


def fetch(args):
    pipeline.fetch(recipes.load(args.recipe), Path(args.cache), progress=Shown())


def show_map(args):
    import uvicorn

    from landfall.backend.app import create_app

    app = create_app(folders=Folders(Path(args.recipes), Path(args.cache), Path(args.out)))
    address = f"http://localhost:{args.port}/"
    print(f"The map is at {address}. Stop it with Ctrl+C.")
    if not args.no_browser:
        webbrowser.open(address)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


def compare(args):
    """How two regions differ, and whether the tiles of each fit together."""
    a, b = tileset.Tileset(args.first), tileset.Tileset(args.second)
    for channel in sorted({*a.channels} & {*b.channels}):
        (one, seam_one), (two, seam_two) = tileset.read(a, channel), tileset.read(b, channel)
        print(
            f"{channel}: tiles differ at their edges by up to {seam_one:g} in the first and {seam_two:g} in the second"
        )
        if one.shape != two.shape:
            print("  they cover different areas")
            continue
        difference = np.abs(one.astype(float) - two)
        print(f"  largest difference {difference.max():g}, average {difference.mean():g}")


def preview(args):
    pictures.of_tileset(args.region, args.sea).save(args.picture)


def convert(args):
    recipe = recipes.load(args.recipe)
    print(f"Written to {pipeline.convert(recipe, Path(args.tiles), Path(args.out))}")


def show_version(_args):
    """The game reads this, to know whether the two fit together."""
    try:
        now = version("landfall")
    except PackageNotFoundError:
        now = "unknown"
    print(f"landfall {now}")
    print(f"region format {regionfile.VERSION}")


NAMES = ("map", "build", "fetch", "compare", "preview", "convert", "version")


def main(arguments=None):
    for stream in sys.stdout, sys.stderr:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(
                encoding="utf-8", line_buffering=True
            )  # Whoever started it reads along
    mine = Folders.for_user(Settings.from_environment())
    parser = argparse.ArgumentParser(
        prog="landfall", description="Makes regions for Initial Conditions, without a window."
    )
    commands = parser.add_subparsers(required=True)

    folders = argparse.ArgumentParser(add_help=False)
    folders.add_argument(
        "--cache", default=mine.cache, help="folder with the downloaded data (%(default)s)"
    )
    folders.add_argument("--out", default=mine.regions, help="folder for the regions (%(default)s)")

    command = commands.add_parser(
        "map",
        parents=[folders],
        help="pick a region on the map, in the browser instead of a window",
    )
    command.add_argument(
        "--recipes", default=mine.recipes, help="folder with the recipes (%(default)s)"
    )
    command.add_argument("--port", type=int, default=8712)
    command.add_argument("--no-browser", action="store_true", help="only print the address")
    command.set_defaults(run=show_map)

    command = commands.add_parser(
        "build", parents=[folders], help="make a region, downloading what it needs"
    )
    command.add_argument("recipe", help="such as recipes/stjohns.toml")
    command.set_defaults(run=build)

    command = commands.add_parser(
        "fetch", parents=[folders], help="only download what a region needs"
    )
    command.add_argument("recipe")
    command.set_defaults(run=fetch)

    command = commands.add_parser("compare", help="see how two regions differ")
    command.add_argument("first", help="region, or a folder of older tiles")
    command.add_argument("second")
    command.set_defaults(run=compare)

    command = commands.add_parser("preview", help="draw a region from above")
    command.add_argument("region", help="region, or a folder of older tiles")
    command.add_argument("picture", help="such as out/stjohns.png")
    command.add_argument("--sea", type=float, default=0.0, help="its height in metres")
    command.set_defaults(run=preview)

    command = commands.add_parser("convert", help="pack tiles from before there were region files")
    command.add_argument("recipe", help="what they were made from")
    command.add_argument("tiles", help="the folder with their manifest")
    command.add_argument("--out", default=mine.regions, help="folder for the region (%(default)s)")
    command.set_defaults(run=convert)

    command = commands.add_parser(
        "version", help="say which Landfall this is, and which region files it writes"
    )
    command.set_defaults(run=show_version)

    args = parser.parse_args(arguments)
    try:
        args.run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, NotImplementedError) as problem:
        parser.exit(1, f"{problem}\n")
    return 0
