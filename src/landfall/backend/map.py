"""What the map asks for: the regions, pictures of them, and building one."""

from __future__ import annotations

import functools
import io
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from landfall.backend.reveal import reveal
from landfall.backend.work import Problem, Work
from landfall.terrain import heights, preview, tileset


@functools.lru_cache(maxsize=64)
def _relief(path: Path, _changed: int) -> bytes:
    return _encoded(preview.of_cell(path))


@functools.lru_cache(maxsize=8)
def _region(path: Path, _changed: int) -> bytes:
    picture = preview.of_tileset(path)
    return _encoded(picture.reduce(max(1, max(picture.size) // 1800)))


def _encoded(picture) -> bytes:
    file = io.BytesIO()
    picture.save(file, "PNG", compress_level=3)
    return file.getvalue()


def _picture(draw, path: Path) -> Response:
    try:
        content = draw(path, path.stat().st_mtime_ns)
    except FileNotFoundError:
        raise HTTPException(404, "Not found") from None
    return Response(content, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


async def _wish(request: Request) -> dict:
    """A form on another site cannot send this kind without asking first."""
    if request.headers.get("content-type") != "application/json":
        raise HTTPException(404, "Not found")
    try:
        wish = await request.json()
    except ValueError:
        wish = None
    if not isinstance(wish, dict):
        raise Problem("Not a region")
    return wish


def create_router(work: Work) -> APIRouter:
    router = APIRouter()

    @router.get("/api/state")
    def state() -> JSONResponse:
        return JSONResponse(work.state(), headers={"Cache-Control": "no-store"})

    @router.post("/api/build")
    async def build(request: Request) -> dict:
        return {"ok": True, "region": work.start(await _wish(request))}

    @router.post("/api/reveal")
    async def show(request: Request) -> dict:
        recipe = work.recipe((await _wish(request)).get("region"))
        file = tileset.path_of(work.folders.regions, recipe.name)
        if not file.exists():
            raise Problem("It is not built yet")
        try:
            reveal(file)
        except OSError:
            raise Problem(f"The file is {file}") from None
        return {"ok": True}

    @router.get("/relief/{cell}.png")
    def relief(cell: str) -> Response:
        match = re.fullmatch(r"(-?[0-9]{1,2})_(-?[0-9]{1,3})", cell)
        if not match:
            raise HTTPException(404, "Not found")
        return _picture(
            _relief, work.folders.cache / "dem" / heights.cell_name(int(match[1]), int(match[2]))
        )

    @router.get("/preview/{name}.png")
    def region(name: str) -> Response:
        if not re.fullmatch(r"[A-Za-z0-9]+", name):
            raise HTTPException(404, "Not found")
        return _picture(_region, tileset.path_of(work.folders.regions, name))

    return router
