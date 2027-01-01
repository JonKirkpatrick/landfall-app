"""Shows a file in the computer's own file manager."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def outside_environment() -> dict[str, str]:
    """The environment for other programs: a packaged Landfall points to its own libraries, which would break them."""
    environment = dict(os.environ)
    if getattr(sys, "frozen", False):
        original = environment.pop("LD_LIBRARY_PATH_ORIG", None)
        environment.pop("LD_LIBRARY_PATH", None)
        if original:
            environment["LD_LIBRARY_PATH"] = original
    return environment


def reveal(file: Path) -> None:
    command = (
        ["open", "-R", str(file)] if sys.platform == "darwin" else ["xdg-open", str(file.parent)]
    )
    subprocess.Popen(
        command,
        env=outside_environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
