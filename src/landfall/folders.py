"""Where recipes, downloads and regions are kept."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from landfall.config import Settings
from landfall.paths import AppPaths


@dataclass(frozen=True, slots=True)
class Folders:
    recipes: Path
    cache: Path
    regions: Path

    @classmethod
    def for_user(cls, settings: Settings) -> Folders:
        """The ones of whoever is signed in. Nothing is created yet."""
        paths = AppPaths.for_app(settings.app_name, settings.app_id)
        return cls(paths.data / "recipes", paths.cache, paths.data / "regions")
