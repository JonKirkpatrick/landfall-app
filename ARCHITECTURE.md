# How Landfall is made

Landfall comes from the [Bedrock](https://github.com/JonKirkpatrick/bedrock) template, which has the window, the local server and the packaging. `.bedrock/metadata.toml` says which version. What is Landfall's own sits on top.

| Part of `src/landfall` | What it does | From |
|---|---|---|
| `desktop/launcher.py` | Starts the server and the window, or hands over to a command | Bedrock |
| `backend/app.py` | Puts the web application together | Bedrock |
| `config.py`, `identity.py`, `paths.py`, `runtime_resources.py` | Settings, name, the user's folders, files that come along | Bedrock |
| `backend/map.py` | What the map asks the server for | Landfall |
| `backend/work.py` | Builds one region at a time in the background | Landfall |
| `backend/reveal.py` | Shows a file in the file manager | Landfall |
| `folders.py` | Where recipes, downloads and regions are kept | Landfall |
| `commands.py` | Everything without a window | Landfall |
| `terrain/` | Turns map data into land. Knows nothing of windows or servers | Landfall |
| `resources/frontend` | The map: plain HTML, CSS and JavaScript | Landfall |

## Rules to keep

- The window's loop runs on the main thread, and Uvicorn on one of its own. A region is built on a third, which ends with the program.
- The server listens on 127.0.0.1 only, on a port that the system picks, through a socket that is bound before Uvicorn starts. It counts as ready when it gives the right identity.
- It answers only to the names `127.0.0.1` and `localhost`, and builds only for requests sent as JSON, so that other sites in a browser can't use it. Other programs of the same user can.
- Starting and stopping have a time limit, and what goes wrong is reported.
- Commands must work without a screen, and without GTK or WebKit.
- Nothing is written beside the program. It is only read from.
- Downloads use the certificates of `certifi`: a packaged Python doesn't find those of the computer.
- Other programs that Landfall starts must not get its library path, see `outside_environment`.

## Packaging

`scripts/package.py` has PyInstaller make a folder on Linux and an application on a Mac. `collect` under `[tool.bedrock.packaging]` in `pyproject.toml` names packages that PyInstaller has to take along whole. Bedrock didn't have that setting. Without `attr`, `osmium` and `rasterio` in it, the packaged Landfall doesn't start.

On Linux the window uses WebKit from the system. Whatever libraries that loads are left out of the package, see `libraries_of_webkit`: older copies would be loaded first, and a newer WebKit fails with them. So the package is made on the oldest system it should run on.

The `BEDROCK_` variables in `config.py` set the size of the window and the time limits.
