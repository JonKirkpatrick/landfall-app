from pathlib import Path

from scripts.package import main
from scripts.package_common import load_config
from scripts.package_linux import render_spec as render_linux_spec
from scripts.package_macos import render_spec as render_macos_spec

REPOSITORY = Path(__file__).resolve().parents[1]


def test_dispatches_linux_dry_run(monkeypatch, capsys):
    monkeypatch.setattr("scripts.package._current_platform", lambda: "linux")
    monkeypatch.setattr(
        "scripts.package.package_linux",
        lambda arguments: 0 if arguments == ["--root", str(REPOSITORY), "--dry-run"] else 1,
    )

    assert main(["--dry-run"]) == 0
    assert "Selected linux packaging workflow." in capsys.readouterr().err


def test_dispatches_macos_options(monkeypatch, tmp_path, capsys):
    icon = tmp_path / "application.icns"
    monkeypatch.setattr("scripts.package._current_platform", lambda: "darwin")
    observed = {}

    def fake_macos(arguments):
        observed["arguments"] = arguments
        return 0

    monkeypatch.setattr("scripts.package.package_macos", fake_macos)
    monkeypatch.setattr("scripts.package._current_platform", lambda: "macos")

    assert main(["--icon", str(icon), "--dry-run"]) == 0
    assert observed["arguments"] == [
        "--root",
        str(REPOSITORY),
        "--dry-run",
        "--icon",
        str(icon),
    ]
    assert "Selected macos packaging workflow." in capsys.readouterr().err


def test_rejects_platform_specific_option_on_other_platform(monkeypatch, capsys):
    monkeypatch.setattr("scripts.package._current_platform", lambda: "linux")

    assert main(["--icon", "application.icns"]) == 2
    assert "--icon is only supported for macOS" in capsys.readouterr().err


def test_rejects_unsupported_current_platform(monkeypatch, capsys):
    monkeypatch.setattr("scripts.package._current_platform", lambda: "win32")

    assert main([]) == 2
    assert "unsupported platform 'win32'" in capsys.readouterr().err


def test_packages_named_in_the_project_are_collected():
    config = load_config()

    assert {"rasterio", "osmium"} <= set(config.collect)
    for spec in (
        render_linux_spec(config, config.root / "entry.py"),
        render_macos_spec(config, config.root / "entry.py"),
    ):
        compile(spec, "spec", "exec")
        assert "'rasterio'" in spec
