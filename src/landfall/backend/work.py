"""Builds one region at a time in the background, and says how far it is."""

from __future__ import annotations

import logging
import re
import threading
import unicodedata

from landfall.folders import Folders
from landfall.terrain import heights, pipeline, tileset
from landfall.terrain import recipe as recipes
from landfall.terrain.progress import words

LARGEST = 60  # Tiles along a side
LONGEST = 60  # Letters in a title

# Letters that don't come apart into a plain one and an accent
LETTERS = str.maketrans(
    {"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D", "ı": "i"}
    | {"þ": "th", "Þ": "Th", "ß": "ss", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe"}
)

logger = logging.getLogger(__name__)


class Problem(Exception):
    """Something to tell whoever is at the map."""


def name_for(title: str) -> str:
    """Letters and digits only, beginning with a letter: "St. John's" becomes StJohns."""
    plain = title.translate(LETTERS)
    plain = re.sub(r"[^A-Za-z0-9]", "", unicodedata.normalize("NFKD", plain))
    return plain.lstrip("0123456789")[:40]


class Work:
    def __init__(self, folders: Folders) -> None:
        self.folders = folders
        self.lock = threading.Lock()
        self.job = {"busy": False, "region": None, "lines": [], "progress": None, "error": None}

    def recipes(self) -> dict[str, recipes.Recipe]:
        found = {}
        for path in sorted(self.folders.recipes.glob("*.toml")):
            try:
                found[path.stem] = recipes.load(path)
            except (ValueError, KeyError, TypeError) as problem:
                logger.warning("%s: %s", path, problem)
        return found

    def recipe(self, file: object) -> recipes.Recipe:
        recipe = self.recipes().get(file) if isinstance(file, str) else None
        if not recipe:
            raise Problem("There is no such region")
        return recipe

    def state(self) -> dict:
        regions = []
        for file, recipe in self.recipes().items():
            made = tileset.path_of(self.folders.regions, recipe.name)
            regions.append(
                {
                    "file": file,
                    "name": recipe.name,
                    "title": recipe.title or recipe.name,
                    "outline": recipe.outline,
                    "cols": recipe.shape[1] // recipes.RESOLUTION,
                    "rows": recipe.shape[0] // recipes.RESOLUTION,
                    "cells": heights.cells(recipe),
                    "built": made.stat().st_mtime_ns if made.exists() else None,
                }
            )
        cells = []
        for path in (self.folders.cache / "dem").glob("Copernicus_DSM_COG_10_*_DEM.tif"):
            if match := re.search(r"_([NS])(\d\d)_00_([EW])(\d{3})_00_", path.name):
                lat, lon = int(match[2]), int(match[4])
                cells.append((lat if match[1] == "N" else -lat, lon if match[3] == "E" else -lon))
        with self.lock:
            job = {**self.job, "lines": self.job["lines"][:]}
        return {"regions": regions, "cells": cells, "largest": LARGEST, "job": job}

    def start(self, wish: dict) -> str:
        """Begins with a region that has a recipe, or with a new one. Returns the name of its recipe."""
        is_new = "region" not in wish
        recipe = self._new(wish) if is_new else self.recipe(wish["region"])
        with self.lock:
            if self.job["busy"]:
                raise Problem(f"Still busy with {self.job['region']}")
            file = wish.get("region")
            if is_new:
                try:
                    file = recipes.save_new(recipe, self.folders.recipes).stem
                except FileExistsError:
                    raise Problem(f"There is already a region called {recipe.title}") from None
            self.job = {
                "busy": True,
                "region": recipe.title or recipe.name,
                "lines": [],
                "progress": None,
                "error": None,
            }
        threading.Thread(
            target=self._run, args=(recipe,), name="landfall-build", daemon=True
        ).start()
        return file

    @staticmethod
    def _new(wish: dict) -> recipes.Recipe:
        try:
            title = " ".join(
                "".join(c if c.isprintable() else " " for c in str(wish["name"])).split()
            )[:LONGEST]
            name = name_for(title)
            if not name:
                raise Problem("Its name needs at least one of the letters A to Z")
            rows, cols = int(wish["rows"]), int(wish["cols"])
            north, west = round(float(wish["north"]), 6), round(float(wish["west"]), 6)
            if not (1 <= rows <= LARGEST and 1 <= cols <= LARGEST):
                raise Problem(f"A region can have 1 to {LARGEST} tiles along a side")
            if not (-85 < north < 84 and -180 <= west < 180):
                raise Problem("That is too close to a pole, or beyond the edge of the map")
            middle = round(north - rows * recipes.TILE / 2 / recipes.METRES_PER_DEGREE, 6)
            frame = recipes.Frame(north, west, middle)
            recipe = recipes.Recipe(name, frame, (0, rows - 1), (0, cols - 1), title=title)
        except (KeyError, TypeError, ValueError, OverflowError) as problem:
            raise Problem(str(problem)) from None
        if recipe.outline[3] > 180:
            raise Problem("A region cannot cross the edge of the map yet")
        return recipe

    def _run(self, recipe: recipes.Recipe) -> None:
        def say(line: str) -> None:
            logger.info("%s: %s", recipe.name, line)
            with self.lock:
                self.job["lines"].append(line)
                self.job["progress"] = None

        def progress(what: str, done: int, total: int, unit: str = "") -> None:
            with self.lock:
                self.job["progress"] = [words(done, total, unit), done, total]

        error = None
        try:
            pipeline.build(recipe, self.folders.cache, self.folders.regions, say, progress)
        except Exception as problem:  # Whatever it is, the page should show it
            error = str(problem) or type(problem).__name__
            logger.exception("%s was not built", recipe.name)
        with self.lock:
            self.job.update(busy=False, progress=None, error=error)
