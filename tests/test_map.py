import time

import pytest
from fastapi.testclient import TestClient

from landfall.backend import map as the_map
from landfall.backend.app import create_app
from landfall.backend.work import name_for
from landfall.folders import Folders
from landfall.terrain import pipeline, sources, tileset
from landfall.terrain import recipe as recipes

WISH = {"name": "Rome", "north": 42.0, "west": 12.4, "rows": 12, "cols": 14}


@pytest.fixture
def folders(tmp_path):
    return Folders(tmp_path / "recipes", tmp_path / "cache", tmp_path / "regions")


@pytest.fixture
def built(monkeypatch):
    done = []

    def build(recipe, cache, out, say, progress):
        done.append(recipe)
        say("working")
        if recipe.name == "Bad":
            raise sources.Unavailable("no luck")

    monkeypatch.setattr(pipeline, "build", build)
    return done


@pytest.fixture
def page(folders, built):
    with TestClient(create_app(folders=folders), base_url="http://127.0.0.1:8712") as client:
        yield client


def finished(page):
    for _ in range(200):
        job = page.get("/api/state").json()["job"]
        if not job["busy"]:
            return job
        time.sleep(0.02)
    raise AssertionError("still busy")


def test_page_builds_a_region(page, built, folders):
    answer = page.post("/api/build", json=WISH)
    assert (answer.status_code, answer.json()) == (200, {"ok": True, "region": "rome"})
    job = finished(page)
    assert job["error"] is None and job["lines"] == ["working"]
    assert recipes.load(folders.recipes / "rome.toml") == built[0]
    (shown,) = page.get("/api/state").json()["regions"]
    assert (shown["cols"], shown["rows"], shown["cells"]) == (14, 12, [[41, 12]])
    assert shown["built"] is None
    assert page.post("/api/build", json=WISH).status_code == 400  # The name is taken
    assert page.post("/api/build", json={"region": "rome"}).status_code == 200
    finished(page)
    assert len(built) == 2


def test_any_title_will_do(page, built, folders):
    title = 'Þórs "höfn" \\ 2'
    answer = page.post("/api/build", json={**WISH, "name": f"  {title}\n"})
    assert answer.status_code == 200
    finished(page)
    assert (built[0].name, built[0].title) == ("Thorshofn2", title)
    assert recipes.load(folders.recipes / "thorshofn2.toml").title == title
    assert page.get("/api/state").json()["regions"][0]["title"] == title


def test_names_lose_what_files_do_not_like():
    assert name_for("St. John's") == "StJohns"
    assert name_for("Łódź") == "Lodz"
    assert name_for("../x") == "x"
    assert name_for("100 Mile House") == "MileHouse"
    assert name_for("東京") == ""


def test_page_shows_what_went_wrong(page):
    page.post("/api/build", json={**WISH, "name": "Bad"})
    assert finished(page)["error"] == "no luck"


@pytest.mark.parametrize(
    "change",
    [
        {"rows": 0},
        {"cols": 61},
        {"north": 89},
        {"west": 179.99},
        {"name": "東京"},
        {"name": ""},
        {"north": "x"},
        {"north": "nan"},
        {"rows": "inf"},
        {"region": "../rome"},
        {"region": ["rome"]},
    ],
)
def test_page_refuses_nonsense(page, built, folders, change):
    answer = page.post("/api/build", json={**WISH, **change})
    assert answer.status_code == 400 and answer.json()["error"]
    assert not built and not folders.recipes.exists()


def test_other_sites_cannot_get_in(page, built):
    evil = {"Host": "evil.example"}
    assert page.get("/api/state", headers=evil).status_code == 400
    assert page.post("/api/build", json=WISH, headers=evil).status_code == 400
    as_text = {"Content-Type": "text/plain"}
    for address in "/api/build", "/api/reveal":
        assert page.post(address, content="{}", headers=as_text).status_code == 404
        assert (
            page.post(
                address, content="[]", headers={"Content-Type": "application/json"}
            ).status_code
            == 400
        )
    assert page.get("/relief/..%2F..%2Fx.png").status_code == 404
    assert page.get("/preview/..%2Fx.png").status_code == 404
    assert page.get("/preview/Rome.png").status_code == 404
    assert not built


def test_shows_the_file_only_when_there_is_one(page, folders, monkeypatch):
    shown = []
    monkeypatch.setattr(the_map, "reveal", shown.append)
    page.post("/api/build", json=WISH)
    finished(page)
    assert page.post("/api/reveal", json={"region": "rome"}).status_code == 400
    file = tileset.path_of(folders.regions, "Rome")
    file.parent.mkdir(parents=True)
    file.write_bytes(b"")
    assert page.post("/api/reveal", json={"region": "rome"}).status_code == 200
    assert page.post("/api/reveal", json={"region": "/etc/passwd"}).status_code == 400
    assert shown == [file]
