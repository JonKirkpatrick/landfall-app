import subprocess
import sys

import pytest

from landfall import commands
from landfall.desktop import launcher
from landfall.terrain import pipeline, sources

RECIPE = """name = "Here"
[frame]
north = 42.0
west = 12.4
scale_latitude = 42.0
[tiles]
rows = [0, 0]
cols = [0, 0]
"""


@pytest.fixture
def recipe(tmp_path):
    path = tmp_path / "recipe.toml"
    path.write_text(RECIPE)
    return path


def test_the_game_can_build_without_a_window(recipe, tmp_path, monkeypatch, capsys):
    asked = []

    def build(recipe, cache, out, progress):
        asked.append((recipe.name, cache, out))
        progress("heights", 20_000_000, 40_000_000)
        print(f"Written to {out / 'Here.region'} after 1 s")

    monkeypatch.setattr(pipeline, "build", build)
    monkeypatch.setattr(launcher.webview, "create_window", lambda *a, **k: pytest.fail("a window"))
    folders = ["--cache", str(tmp_path / "c"), "--out", str(tmp_path / "o")]
    assert launcher.main(["build", str(recipe), *folders]) == 0
    assert asked == [("Here", tmp_path / "c", tmp_path / "o")]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "  20 MB of 40" and lines[-1].startswith("Written to ")


def test_says_what_went_wrong(recipe, monkeypatch, capsys):
    def build(*_args, **_kwargs):
        raise sources.Unavailable("NOAA: it is busy")

    monkeypatch.setattr(pipeline, "build", build)
    with pytest.raises(SystemExit) as end:
        commands.main(["build", str(recipe)])
    assert end.value.code == 1
    assert capsys.readouterr().err.splitlines()[-1] == "NOAA: it is busy"


def test_says_which_regions_it_writes(capsys):
    assert commands.main(["version"]) == 0
    assert "region format 1" in capsys.readouterr().out.splitlines()


def test_lines_come_at_once():
    """Whoever reads along must not wait until the end."""
    code = (
        "import time; from landfall import commands;"
        "commands.show_version = lambda a: (print('first'), time.sleep(30));"
        "commands.main(['version'])"
    )
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) as it:
        assert it.stdout.readline() == "first\n"
        assert it.poll() is None
        it.kill()


def test_every_command_is_known_to_the_launcher(capsys):
    for name in commands.NAMES:
        with pytest.raises(SystemExit) as end:
            commands.main([name, "--help"])
        assert end.value.code == 0
    with pytest.raises(SystemExit):
        commands.main(["--help"])
    listed = capsys.readouterr().out.split("{")[-1].split("}")[0]
    assert set(listed.split(",")) == set(commands.NAMES)


def test_certificates_come_along():
    assert sources.trusted().cert_store_stats()["x509_ca"] > 50
