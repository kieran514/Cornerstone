# Community map tiles

Each contributor has one folder here, named after their GitHub account, holding only `.cbin` tiles.

**To add a street, follow [Add Your Street to the Map](../README.md#add-your-street-to-the-map).** It covers setup, private places, mapping, and checking your tiles.

Every Pull Request is checked by the validator on `main`:

- the exact `CS2B` layout, `32/128/384` sizes, and no hidden bytes
- real camera rotations, cameras within 500 m of the cell, and corners within 250 m of the cameras
- a file name (`<S2 cell>.<name>.cbin`) that matches the tile's real location
- at most 5 MB a tile and 100 MB a Pull Request
- no name that is already live, so use a new `TAG` for every recording

A maintainer reviews it. After the merge, the tiles go live on their own.
