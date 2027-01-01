# Working on Landfall

[README.md](README.md) says what it does and how to set it up, and [ARCHITECTURE.md](ARCHITECTURE.md) which rules to keep.

- This repository is public. Keep personal details out of it.
- macOS and Linux only. Don't claim that something works on a system where it wasn't tried.
- The game reads what `landfall build` and `landfall version` print, and the region files. Changing either means changing the game too: see "Without a window" in the README, and `docs/region-format.md` in the game.
- Roads and land come from rules alone. Change a rule, never one place by hand.
- Run the tests and Ruff. The tests open no window, so after changing the start or the window, go through [docs/desktop-smoke-test.md](docs/desktop-smoke-test.md). After changing what gets packaged, build a region with the packaged program.
- OpenStreetMap's Overpass is a shared service. Don't ask it for the same thing again and again: keep the cache.
