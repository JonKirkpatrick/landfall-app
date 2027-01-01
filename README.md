# Landfall

Turns open map data into regions for [Initial Conditions](https://github.com/JonKirkpatrick/initial-conditions): real land, with its sea, lakes, rivers and roads.

Open it, go to a town, press **Draw a region**, drag, give it a name and build it. Whatever it needs is downloaded. Regions that are built appear on the map with their relief and roads, and **Show its file** opens the folder with the finished `.region`. Put that into the game's `bin/locations`, and New Game lists it.

The squares of the grid are degrees: each is one Copernicus file. A region can have up to 60 tiles of 1024 m along a side, and reach over the edges of degrees. Closing the window stops a region that is still being built; what was downloaded for it is kept.

This is the second Landfall, a desktop application made from [Bedrock](https://github.com/JonKirkpatrick/bedrock). The first needed Python and uv to run. The rules for the land are the same in both, in `src/landfall/terrain`, and began as a copy of [landfall](https://github.com/JonKirkpatrick/landfall) at `bec3bd4`.

## Without a window

```sh
landfall build recipes/stjohns.toml     # downloads what is missing, and writes StJohns.region
landfall fetch recipes/stjohns.toml     # only downloads
landfall preview StJohns.region stjohns.png   # draws it from above
landfall compare StJohns.region another.region
landfall convert recipes/stjohns.toml FOLDER  # packs tiles from before there were region files
landfall map                            # the map in a browser
landfall version
```

On a Mac the program is `Landfall.app/Contents/MacOS/landfall`. `--cache` and `--out` say where downloads and regions go. Without them they go where the window puts them, which `landfall --show-paths` lists: downloads under Cache, recipes and regions under Data. Everything in the cache can be deleted at any time. To get newer roads, delete the region's files in its folder `osm`.

The game builds its locations with `landfall build`, so these must stay as they are:

- Each step is a line of its own, printed at once when it begins. Progress begins with two spaces, such as `  1,200 of 41,701 roads`.
- The last line begins with `Written to`, and the program ends with 0.
- If something goes wrong, the last line on standard error says what, and the program ends with 1.
- `landfall version` has the lines `landfall 0.3.1` and `region format 1`: its own version, and that of the files it writes. The game only uses a Landfall whose region format it knows.

## Recipes

What to build is in a recipe, a small file. The map writes one for each region. Those in `recipes/` are for the land that comes with the game, and for trying things out. `title` is what the player reads, and `author` is there for those who want to say who made it. Both can be left out, and go above `[frame]`.

## Where the data come from

- **Height:** Copernicus GLO-30, from its public bucket on AWS. It has no files for degrees with only sea, and none for Armenia, Azerbaijan and some land around them, which cannot be built.
- **Roads:** OpenStreetMap, through the Overpass API. Lakes, rivers and buildings come along with them. Overpass is a shared service for small areas, so each region is only asked for once.
- **Landmarks:** buildings come with the roads. Bridges, lighthouses, monuments and the like are asked for on their own.
- **What covers the land:** OpenStreetMap too, asked for on its own. Some regions are mapped thoroughly and others hardly at all.
- **Where the sea is:** the water mask that belongs to Copernicus GLO-30. Some harbours and inlets are rivers there, so any water that lies at 0 m and joins the sea counts as sea.
- **Depth of the sea:** the global mosaic of NOAA. It is coarse, and near St. John's it knows nothing of the harbour.
- **A bigger extract** can be used instead: put it in the folder `osm` of the cache as `<name>.osm.pbf`, and add `osm = "<name>"` under `[roads]` in the recipe.
- **The map of the world:** Natural Earth, made into `world.json` by `tools/make_world.py`.

The map is served only to this computer, and other sites open in a browser cannot use it.

## How the land is made

1. **Buildings** are taken out. Copernicus measured the tops of things, so they show up as wide bumps. Ground is only lowered where it stands out, and never by more than the building there explains.
2. **Landmarks** get level ground: buildings that OpenStreetMap links to Wikipedia or Wikidata, historic ones, museums, cathedrals and the like. Name others under `landmarks` in the recipe. Those that have a name are also listed, with bridges, lighthouses, monuments, castles, towers and works of art. Lighthouses, monuments and castles count if they have a name, and the others if they are in Wikidata as well, so the better a place is mapped, the more there are. `landmarks.py` has the rules.
3. **The sea** gets a bed. Low land runs out into it, and cliffs stay. Near the shore it falls as gently as the game's waves expect, and further out it follows the known depths. Where nothing is known, as in harbours, it goes down to 16 m.
4. **Lakes** get a bed that is deepest far from the shore, and more so in large lakes. Their real depth is not known.
5. **Rivers and streams** are cut into the land. Their water only ever runs down, except into a lake that is known to be higher. Where the land is more than 8 m above it, it runs underground.
6. **Roads** become thick, smooth ribbons, like those of a toy, rather than exact copies. What is minor or very short is left out. The two halves of a divided road become one, every kind of road has one width, and tangles of islands and short links become plain junctions, unless that would pull a main street off its course: then a link that is too short is left out. Roads keep clear of landmarks that they don't run through in truth: they are pushed aside, and a small loop around one loses a side instead of becoming a point. A slip road leaves the main road at one place and stays level with it until the two are clear of each other. Where one road crosses another, both give way until there is 5.5 m between them. The land is then cut or raised to meet them. Short bridges over a stream become a bank, and short tunnels become open road, with a bridge for whatever crosses it.
7. **What covers the land** is drawn from the woods, marshes, fields, towns and so on in OpenStreetMap, small ones on top of large ones. Where nobody has mapped any, the tiles say so, and the game decides by itself what grows there.

Heights are metres above the sea, in the tiles as in the game: the coast lies where it really is. The game's sea covers everything below 0, so land that is lower than the sea, as behind dikes, is raised to just above it.

`lakes_and_rivers = false` leaves lakes and rivers out.

## What is in a region

The game's [docs/region-format.md](https://github.com/JonKirkpatrick/initial-conditions/blob/main/docs/region-format.md) describes the file itself. `src/landfall/terrain/regionfile.py` and the game must agree on it. The land in it is cut into tiles:

- 256×256 texels of 4 m, plus one row and column repeated from the next tile: 257×257 little-endian 32-bit floats, from north to south and west to east.
- `HGHT` is the height in metres, and `ROAD` holds the roads.
- `WATR` is the height of the surface of lakes and rivers, or -1000 where there is none. It goes on for two texels under the banks, always below the ground, so that the shore is where the two meet. The sea is 0 there. Tiles without lakes or rivers have no such part.
- `COVR` is what covers the land, one byte for each texel: 0 unknown, 1 woods, 2 scrub, 3 heath, 4 marsh, 5 grass, 6 field, 7 rock, 8 sand, 9 town, 10 works (industry, shops, quarries), 11 park, 12 ice. Tiles where all is unknown have no such part. `src/landfall/terrain/cover.py` and the game's `src/environment/Cover.h` must agree.
- The first value of a tile is measured exactly at its north-west corner, and the others every 4 m from there.
- Heights are rounded to 4 mm. What is finer means nothing, and takes more space.
- Roads are finer: 513×513 texels of 2 m, of which the last row and column are the first of the next tile. Each has two bytes. The first is the distance to the edge of the nearest road, from 0 for 8 m inside it to 255 for 8 m or more outside. The second is 255 if that road is paved, and 0 if not. The game's `src/environment/Roads.h` and `bin/shaders/common/roads.glsl` read them, and must agree with `src/landfall/terrain/roads.py`.
- The width of a road for cars depends on its kind, and on whether it has four lanes or more. Long tunnels, driveways, aisles of car parks and pavements are left out.
- `RIBN` lists the roads and their bridges: whether each is paved, and points as x, height, z, half the width, and how much it rises per metre to its right, all in metres from the first tile. Those that end in the same place meet there. The `ROAD` tiles hold only those on the ground, a metre narrower at each edge, so that the ribbons hide them.
- `LMRK` lists the landmarks, the most important first: what each is called, where it is, and its outline. How it looks is not known here. Regions without any have no such part.

The whole region is worked out as one piece and cut up at the end, so tiles always fit together.

The rules for roads are the same everywhere. If a place comes out badly, a rule changes, never that place by hand, and the next build is better everywhere.

## Working on it

Python 3.11 or later. On Ubuntu the window needs these first:

```sh
sudo apt install gobject-introspection libgirepository1.0-dev libcairo2-dev gir1.2-gtk-3.0 gir1.2-webkit2-4.1
```

Then, in a virtual environment:

```sh
python -m pip install -e ".[dev,packaging]" "pywebview[gtk]"   # on a Mac without the last one
landfall
python -m pytest
python -m ruff check . && python -m ruff format --check .
python scripts/package.py      # makes dist/linux/landfall or dist/macos/Landfall.app
```

`src/landfall/terrain` and its tests are left out of Ruff, so that they can be compared with the first Landfall. [ARCHITECTURE.md](ARCHITECTURE.md) says how the parts fit together.

The workflow **Package** builds the application for Linux and for both kinds of Mac, and makes a small region with each. For a tag such as `v0.2.0` it also puts them into a draft release, which somebody has to publish. The game downloads the newest release by the names of its files, such as `landfall-macos-arm64.zip` and the `.sha256` beside it, so those must stay as they are. They aren't signed by a registered developer, so macOS warns about those that come from a browser. On Linux the window needs GTK 3 and WebKit2GTK 4.1 from the system; building without a window needs neither. It runs on Ubuntu 24.04 and newer, or whatever is as recent.

## Credits

Landfall is not connected with or endorsed by any of these. Anything made with their data must carry their notices, which are in each region under `credits`. Leave them there if you publish one.

- Map of the world: [Natural Earth](https://www.naturalearthdata.com), public domain.
- Height: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.
- Depth of the sea: NOAA National Centers for Environmental Information, whose mosaic includes the [GEBCO](https://www.gebco.net) grid.
- Roads, water and buildings: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/). What regions hold from it stays under that licence when they are published.

## License

The code is under the [MIT License](LICENSE). The data it downloads, and the regions made from them, stay under the terms of their sources, named above.
