# Contributing to Cornerstone

Cornerstone is a community-built, photo-free 3D street map for on-device visual positioning on iPhone. Every merged `.cbin` street tile makes the world map larger and earns you verified credit on the **Map Pioneers** leaderboard in the app and web explorer.

---

## 1. Add Your Street to the Map (Recommended)

You do **not** need to upload raw videos or photos to any server. You map locally (or in a free Google Colab T4 session) and submit **only** compact, photo-free `.cbin` binary tiles (~0.15 MB per ~150 m S2 cell).

### Option A — Free Google Colab T4 GPU (Zero local setup)

1. Open [`notebooks/Cornerstone_Map_Colab.ipynb`](notebooks/Cornerstone_Map_Colab.ipynb) in Google Colab (`Runtime → Change runtime type → T4 GPU`).
2. Upload an iPhone recording `.zip` from the app's **Developer mode**, a dashcam `.mp4` (with optional `.gpx`), or run the built-in public Mapillary test clip.
3. Enter your **Privacy Zones** (bounding boxes around any private endpoints such as home or work) inside Colab's ephemeral session — they are never written to git.
4. Download the verified `.cbin` bundle at the end of the notebook and open a Pull Request adding them under `community_tiles/<your-github-handle>/`.

### Option B — Local Linux PC (NVIDIA GPU, ≥12 GB VRAM)

```bash
# One-time setup (~20 GB models + Python envs)
bash tools/setup_mapping.sh
source .venv-mapping/bin/activate
python tools/check_mapping.py
```

1. **Create a private `my_privacy.json` (git-ignored)** hiding any private endpoints using fixed off-center road-junction bounding boxes:
   ```json
   [
     {"kind": "box", "min_lat": 52.4800, "max_lat": 52.4835, "min_lon": -1.8950, "max_lon": -1.8900}
   ]
   ```
   > **Important:** Never commit `my_privacy.json` or `my_privacy.json.locked.json`. Keep the same off-center box across rebuilds so boundaries cannot be averaged across snapshots.

2. **Map your recording or dashcam clip:**
   ```bash
   NAME=high_street
   HANDLE=your-github-handle
   TAG=$(echo ${HANDLE}_walk01 | tr A-Z a-z)   # lowercase; a new one for every recording, and no street name

   # App recording folder (uses iPhone GPS + ARKit VIO — most accurate):
   python run_video.py --recording path/to/$NAME --stride 8

   # OR dashcam/phone MP4 video:
   # python run_video.py --video $NAME.mp4 --lat 52.4810 --lon -1.8900 --heading 90 --stride 8

   # Route bundle adjustment
   python vps/whole_walk.py out/$NAME out/$NAME/whole.npz --hold-lens

   # Pack into S2 level-16 cells using the shared live PQ-32 codebook
   mkdir -p out/$NAME/vps_s2
   curl -fsSL https://tiles.kieransaunders.com/codebook.bin -o out/$NAME/vps_s2/codebook.bin
   python vps/tiles.py pack out/$NAME out/$NAME/whole.npz out/$NAME/vps_s2 16 $TAG \
     --features aliked --aspect-look --dedup-m 12 --privacy-zones my_privacy.json
   python vps/tiles.py shrink out/$NAME/vps_s2

   # Export into your contributor folder
   rm -f community_tiles/$HANDLE/*.$TAG.cbin   # leftovers of an earlier try
   python tools/export_mobile_tiles.py out/$NAME/vps_s2 community_tiles/$HANDLE
   rm -f community_tiles/$HANDLE/index.json community_tiles/$HANDLE/codebook.bin
   ```

3. **Verify before opening a Pull Request:**
   ```bash
   python tools/verify_cbin.py community_tiles --require-prefix --files community_tiles/$HANDLE/*.$TAG.cbin
   ```

Every PR runs `tools/verify_cbin.py` from trusted `main`:
- Strict `CS2B` v1 binary header, zero padding bytes, and exact `32 / 128 / 384` dimensions
- Valid `SO(3)` camera poses, cameras within 500 m of the S2 cell, and 3D corners within 250 m of cameras
- Filename `<s2_cell>.<tag>.cbin` matching the tile's real WGS-84 location
- Hard caps: ≤ 5 MB per tile, ≤ 100 MB per PR, and zero overwrites of existing live tiles

After maintainer review and merge, GitHub Actions automatically merges your verified tiles into the live CDN and updates `contributors.json`.

---

## 2. Mapillary & Open Street-Photo Attribution

If you build tiles from [Mapillary](https://www.mapillary.com) imagery:
- Name your tag `mly_<id>` (producing `<cell>.mly_<id>.cbin`).
- Add a source attribution row (photographer, date, sequence link) to [`community_tiles/README.md`](community_tiles/README.md#mapillary-sources).
- Mapillary-derived tiles remain under **CC BY-SA 4.0**.

---

## 3. Code & iOS Contributions

1. Fork the repository and create a branch from `main`.
2. Run the unit & security test suite before opening a PR:
   ```bash
   pytest tests -q
   ```
3. Never commit personal coordinates, home photos, private keys, or raw recordings.
4. Keep the **commercial pipeline (`--stack commercial`) and iOS runtime (`ios/`) 100% free of `maploc/` (non-commercial) imports**.

---

## 4. License

- Core mapping engine, CLI tools, tests, and web explorer (`tools/`, `vps/`, `tests/`, `web/`, `notebooks/`): **Apache-2.0** (see [`LICENSE`](LICENSE)).
- iOS app (`ios/`): **GNU GPLv3** (see [`ios/LICENSE`](ios/LICENSE)).
- Community `.cbin` tiles submitted under `community_tiles/` are made available for public distribution via the Cornerstone CDN under Apache-2.0 (or CC BY-SA 4.0 when derived from Mapillary imagery).

There is **no** external CLA to sign.
