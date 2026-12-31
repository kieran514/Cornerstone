# Cornerstone

**Your iPhone's camera finds where you are: to centimetres on mapped streets, and closer than raw GPS on streets nobody has mapped yet. Open source, photo-free and built by the community.**

<p align="center">
  <img src="https://tiles.kieransaunders.com/mapped_so_far.gif" alt="A phone finds itself on a Birmingham street from what its camera sees, with a chart of the typical error: 9 cm in clear weather, 16 cm in rain, 26 cm in snow and 70 cm at night. The view then zooms out to every map square so far, with the latest count." width="100%"/>
  <br/>
  <sub><i>A replay of a real phone walk in Birmingham, then every square mapped so far, redrawn whenever new tiles are merged. The walk's photos were matched on a PC. The errors come from a separate test on the <a href="https://www.boreas.utias.utoronto.ca/">Boreas</a> driving dataset (CC BY 4.0): the median over the photos it placed, out of 48 per condition, against survey-grade positions. At night it couldn't place 29% of them, and the app, which only accepts a match it is sure of, turns down about half. Map © OpenStreetMap contributors.</i></sub>
</p>

### Works before your street is mapped

No map of your street yet? Cornerstone compares what the camera sees with the roads and buildings on OpenStreetMap, and uses that to correct your phone's GPS and compass. When you reach a mapped street, it switches to centimetres by itself.

| | Where it works | Typical position error | Typical heading error |
|---|---|---:|---:|
| Phone GPS and compass *(simulated city error)* | Everywhere | 9.1 m | 12° |
| **Cornerstone, street not mapped** | Streets with OpenStreetMap data | **3.7 m** | **3°** |
| **Cornerstone, street mapped** | [Mapped squares](#live-community-coverage) | **9 cm** clear, 16 cm rain, 26 cm snow, 70 cm night | **0.1°** clear and rain, 0.3° snow and night |

<sub><i>First two rows: replays of four real walks in London and Birmingham on a PC, with city-level GPS and compass error added by simulation. With milder GPS error (4.3 m), it got to 2.8 m. This mode hasn't been measured live on a phone yet. Last row: the separate Boreas test described above, over the photos it placed. "Centimetres" is how precisely a photo locks onto a tile; how precisely a tile itself sits on Earth is limited by GPS and OpenStreetMap to a few metres. <a href="#unmapped-streets">How this was tested, and its limits</a>.</i></sub>

### The Problem → The Solution
- **Why GPS fails in cities:** Urban GPS drifts **5–15 m** off the street and phone compasses routinely spin **20–45°** between buildings — making walking directions confusing and AR anchors float in the wrong place.
- **Why cloud VPS doesn't scale openly:** Existing visual positioning APIs require uploading live camera frames to proprietary servers and paying per-query cloud GPU costs.
- **How Cornerstone solves both, in two steps:**
  1. **On a street nobody has mapped:** a neural network on your iPhone turns the camera view into a small top-down plan and lines it up with OpenStreetMap. Joining several views as you walk corrects your position and, most of all, which way you're facing.
  2. **On a mapped street:** your iPhone downloads a small **photo-free tile** (3D corners and compact fingerprints, no photos) and matches the camera view against it, on the phone. That gives **centimetre-level** position and heading, **3D AR walking arrows**, and **3D Cairns** that stay where you put them.

<p align="center">
  <img src="docs/cornerstone_how_it_works.gif" alt="Three steps on the same street: film it, keep only the corners, and a phone finds itself there. Typical error: 9 cm in clear weather, 16 cm in rain, 26 cm in snow and 70 cm at night." width="100%"/>
  <br/>
  <sub><i>How it works, on one real street. The errors are from the same Boreas test as above.</i></sub>
</p>

---

## Live Community Coverage

The stats card and animated coverage map below update automatically from the static CDN whenever a community PR merges:

<p align="center">
  <img src="https://tiles.kieransaunders.com/stats_card.svg" alt="Cornerstone live coverage stats and verified Map Pioneers" width="100%"/>
</p>

<details>
<summary><b>View Animated S2 Coverage Growth Map (Live from R2 CDN)</b></summary>
<p align="center">
  <img src="https://tiles.kieransaunders.com/map_growth_live.gif" alt="Live Cornerstone community S2 map growing route by route over OpenStreetMap" width="100%"/>
</p>
</details>

- **Live Interactive 3D Explorer & Coverage Map:** **[cornerstone.kieransaunders.com](https://cornerstone.kieransaunders.com)** · **Interactive iPhone Preview:** **[cornerstone.kieransaunders.com/ios-preview.html](https://cornerstone.kieransaunders.com/ios-preview.html)**
- **Map your street for free on Google Colab (T4 GPU, zero local setup):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kieran514/Cornerstone/blob/main/notebooks/Cornerstone_Map_Colab.ipynb) · **Contributor guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## Using the iOS App

1. **Install Cornerstone** *(iOS 17+, compatible from iPhone XR / SE 2 through iPhone 16 Pro)*.
2. **Walk or pick a destination (`🔍 Where to?`):** On any mapped street, the app streams only the tiny S2 tiles around you (about 200 KB per file), keeps them for offline use, and works out your position and heading on the phone itself, upright or sideways. It works at night too, but less often and less precisely.
3. **Place persistent 3D Cairns:** Once locked to the map, tap **Place Cairn** to anchor a 3D stacked stone Cairn onto the real pavement — return another day and it reappears on the same spot.
4. **On a street that isn't mapped yet?** The app switches to **OSM Compass** (the amber badge) and corrects your GPS and heading using OpenStreetMap. In our tests, typical error fell from 9.1 m to 3.7 m and from 12° to 3°. It changes to centimetres as soon as you reach a mapped street. It needs the two optional Compass models in your build, a connection to fetch the OpenStreetMap data the first time, and some light.

---

## Add Your Street to the Map

Cornerstone has no central GPU server — contributors process their own walks or dashcam drives locally and submit the resulting compact, photo-free `.cbin` tiles via Pull Request:

You need Linux, an NVIDIA GPU with 12 GB of memory, and about 30 GB of free disk. An iPhone or a dashcam is enough to record.

1. **Set up once.** This makes two Python environments (`.venv-mapping`, and `.venv-ba` for bundle adjustment), downloads every model, and checks that they work:
   ```bash
   sudo apt install git curl ffmpeg
   git clone https://github.com/kieran514/cornerstone.git && cd cornerstone
   bash tools/setup_mapping.sh
   ```
   If anything is missing later, `python tools/check_mapping.py` says what and how to fix it.
2. **Record a street** (any 1080p/4K dashcam MP4, or enable **Developer mode** in the iOS app to record a walk with synchronized ARKit VIO and transfer it to your own GPU PC over Wi-Fi). Note the latitude and longitude where the video starts, to within about 10 m, and the rough compass direction you set off in (0 north, 90 east, 180 south, 270 west).
3. **Create `my_privacy.json`** listing the places to leave out: your home, work, and anywhere the video starts or ends that is private. Git ignores this file; never share it. Use an address with a radius, or a box cut at road junctions:
   ```json
   [
     {"lat": 51.5074, "lon": -0.1278, "radius_m": 240, "jitter_m": 120},
     {"kind": "box", "min_lat": 51.500, "max_lat": 51.503, "min_lon": -0.130, "max_lon": -0.125}
   ]
   ```
4. **Map it.** Change the values at the top; `NAME` must be the video's file name without its ending, `TAG` a short new name for the tiles (it is public, so no dates or places), and `HANDLE` your GitHub name:
   ```bash
   source .venv-mapping/bin/activate
   NAME=my_street; HANDLE=your-github-name; TAG=$(echo ${HANDLE}_walk01 | tr A-Z a-z); LAT=51.5074; LON=-0.1278; HEADING=90

   # Reconstruct the street and place it on OpenStreetMap (writes out/$NAME; open out/$NAME/index.html to check the route)
   python run_video.py --video $NAME.mp4 --lat $LAT --lon $LON --heading $HEADING --stride 8

   # Bundle adjustment over the whole route
   python vps/whole_walk.py out/$NAME out/$NAME/whole.npz --hold-lens

   # Pack into S2 cells with the shared codebook, leaving out your private places
   mkdir -p out/$NAME/vps_s2
   curl -fsSL https://tiles.kieransaunders.com/codebook.bin -o out/$NAME/vps_s2/codebook.bin
   python vps/tiles.py pack out/$NAME out/$NAME/whole.npz out/$NAME/vps_s2 16 $TAG \
     --features aliked --aspect-look --dedup-m 12 --privacy-zones my_privacy.json
   python vps/tiles.py shrink out/$NAME/vps_s2

   # Export the tiles into your folder
   rm -f community_tiles/$HANDLE/*.$TAG.cbin   # leftovers of an earlier try
   python tools/export_mobile_tiles.py out/$NAME/vps_s2 community_tiles/$HANDLE
   rm -f community_tiles/$HANDLE/index.json community_tiles/$HANDLE/codebook.bin
   ```
   **Recorded with the app?** Use its folder instead: `NAME` is the folder's name, and `python run_video.py --recording path/to/$NAME --stride 8` replaces the first command. It uses the phone's GPS and real distances, which is much more reliable. **Any other video?** Add a GPS track of the drive with `--gps track.gpx` if you can. Without one, only the start is known and the rest is worked out from the shape of the streets, which can end up tens or even hundreds of metres off.

   Look at the route before going on. If it is on the wrong street or runs the wrong way, correct the start position or the heading and run it again. For a walk, `--mode walk` also helps.
5. **Check the tiles and open a Pull Request** with only the `.cbin` files:
   ```bash
   python tools/verify_cbin.py community_tiles --require-prefix --files community_tiles/$HANDLE/*.$TAG.cbin
   ```
   GitHub Actions runs the trusted validator from `main` on every PR (verifying exact `CS2B` schema, zero padding, `32/128/384` dims, valid `SO(3)` poses, filename S2 cell matching actual WGS-84 coordinates, 5 MB/tile cap, no filename overwrites, and SHA-256 digests). After maintainer approval and merge, verified tiles sync to the public CDN automatically.

---

## Privacy & Honest Limitations

Cornerstone is designed to be **photo-free and static-only**, not cryptographically private:
- **Zero photos stored or uploaded:** Tiles store only quantized 3D corner offsets (`int16`, 4 mm step), 32-byte PQ-32 descriptors, and view poses. Dynamic objects (people, vehicles) are masked out before packing (`0/87` Birmingham and `0/82` Toulouse people/vehicles re-detected under Pittaluga-style UNet feature inversion, LPIPS `0.879` vs `0.649` unmasked — though pooling ~2,181 corners across adjacent views recovers `12%` rough scene layout, so we report maps as photo-free/static-only rather than uninvertible).
- **Tile requests reveal coarse location to the host:** Downloading an S2 level-16 tile (~150 × 110 m) reveals to the tile CDN roughly which street block you are querying (the same way loading map tiles reveals your region to a map provider). No device IDs, photos, or trajectories are uploaded.
- **Unmapped streets ask OpenStreetMap for data:** when the OSM Compass is in use, the app asks a public OpenStreetMap server (Overpass) for the roads and buildings in the map square you're in, about 150 m across, then keeps them on your phone. That server can see which square you asked about, but not where you are in it. No photos are sent.
- **Anonymous counts, only if you say yes:** the app asks once. If you agree, it sends counts after each walk: for each *mapped* square, how many photos matched, how fast, and whether it was dark; what failed (for example, a download); the phone model, app version and day. It never sends photos, your route, the order or time of the squares, unmapped places you walked, or any ID. The server adds the counts up and keeps no single report. *Ask for this street* sends that one square when you tap it. Settings shows the last report word for word and turns it off.
- **Search and walking directions come from Apple Maps:** what you type in *Where to?* goes to Apple, and to lead you somewhere the app asks Apple for a walking route from where you are, as any app with Apple's maps does.
- **Residential privacy masking:** `--privacy-zones` supports fixed off-center road-junction bounding boxes (`kind: "box"`, recommended — chosen once and reused across rebuilds so boundaries cannot be averaged across snapshots) as well as OS CSPRNG (`secrets.SystemRandom`) irregular ellipses, making private endpoints significantly harder to infer from public tile boundaries.

---

## Technical Details & Benchmarks

<details>
<summary><b>On-Device iOS Pipeline & Security Hardening</b></summary>

- **Zero-backend localization (`ios/Sources/CornerstoneLive/`):** Pure-Swift Google S2 level-16 indexing, strict bounds- and padding-checked `.cbin` parser (`LocalVPSEngine.swift`), CryptoKit SHA-256 verification and 5 MB per-tile cap, 24-cell (~12 MB) LRU RAM cap for 3 GB RAM iPhones, off-main-thread CoreML loading (`DINOv2Look` + `ALIKEDLocal` / `ALIKEDLocalPortrait` end-to-end SDDH + `LightGlueALIKED` 500×500 masked transformer, ~70 MB total, 100% Apache-2.0 / BSD-3-Clause), aspect-preserving letterboxing for undistorted portrait & landscape geometry, 35 m cross-device spatial fallback, closed-form **2-point Upright PnP RANSAC**, 60 m GPS anti-spoofing gate, and 60 Hz ARKit VIO fusion (`Fusion.swift`).
- **Network & App Store privacy:** `NSAllowsLocalNetworking` enforces HTTPS for all public hosts (allowing LAN HTTP only for Developer Mode self-hosted PCs); includes `ios/PrivacyInfo.xcprivacy`.

</details>

<details>
<summary><b>Verified Benchmarks: Commercial vs Research Stack</b></summary>

### 1. Real Outdoor Revisit Walk (Live Portrait iPhone Photos, 1.65 km)

**Apples-to-apples across all 195 mapped-street walk photos within 12 m of a mapped camera (live 46-cell off-center R2 `.cbin` pack, compiled Swift engine, real ARKit gravity vectors):**

| Pipeline | Found (`≥12`) | Sure (`≥20`) | Sure within 3 s | Wrong-Street Single-Frame Sure | Notes |
|---|---:|---:|---:|---:|---|
| **PC / GPU (`ALIKED-2048` + `LightGlue`, `600×800`)** | **81.5%** | **76.9%** | **81%** | **0 / 66** | Full-walk `Fusion.swift`: `99.9%` lock, `0.8 s` first lock, `4.6 cm` step med |
| **iPhone On-Device CoreML (`DINOv2` + `ALIKED-500 SDDH` fp32 + `LightGlueALIKED` fp16)** | **80.5%** | **75.9%** | **79%** | **1 / 66 (`1.5%`)** | **Within 1% of PC**; `2.86 m` med vs phone GPS; `Fusion.swift`'s 2-frame gate rejects isolated single-frame FPs |
| iPhone fallback (pure-Swift PQ-32 MNN, no LightGlue) | 46.7% | 40.0% | — | 0% | Graceful fallback if `LightGlueALIKED.mlpackage` is omitted |

**Full 897-photo walk replay (PC `LightGlue` + `Fusion.swift` across commercial vs legacy research maps):**

| Map & Pipeline | Found (`≥12`) | Sure (`≥20`) | `Fusion.swift` Lock | First Lock | Fused Step Med (`≥30`) | Map Size |
|---|---:|---:|---:|---:|---:|---:|
| Legacy Research (`SuperPoint-256`, NC) | 69.2% | 54.3% | ~94.0% | ~18.0 s | — | — |
| Mixed NC/C Map (LoopMap/OrienterNet + ALIKED) | 97.0% | 93.0% | 99.8% | 3.3 s | 6.5 cm | 59.3 MB |
| **Commercial Dedup Map (PC LightGlue)** | **96.1%** | **90.2%** | **99.9% (`896/897`)** | **0.8 s** | **4.6 cm** | **39.6 MB** *(19.7 MB off-center masked)* |

- Bidirectional commercial ICP/PGO fusion (`walk_fwd → walk_rev`): **`19.7 → 7.9 cm`** median point-to-plane across `368k` overlap points (`0.00%` VIO distortion).
- Cross-device dashcam fusion (`trip19 → walk_rev`): **`169.3 → 24.1 cm`** (`7.0×` tighter, `0.00%` distortion).

### 2. Placing New Maps on OpenStreetMap (Apache-2.0 street-mapping weights)

| Benchmark | `geom_maploc` (zero-training) | `OrienterNet` *(CC-BY-NC, 13 cities)* | **Cornerstone** *(Apache-2.0, 4 cities)* |
|---|---|---|---|
| **MGL 8 Unseen Cities (`360°`, `±18 m`)** | — | `6.12 m` / `4.1°` / `45.5% R@5m` / `58.3% R@10m` | **`4.58 m` / `3.8°` / `52.5% R@5m` / `72.7% R@10m`** |
| **LaMAria Zero-Shot Walks (`navpf3`)** | Lost @ 118–149 m | `1.8 m` (`1_19`) / `2.0 m` (`R_11`) | **`1.6 m` (`1_19`) / `1.4 m` (`R_11`), `100% < 5 m`** |
| **KITTI Zero-Shot Drives (`navpf3`, 4 seqs)** | `1.8–3.1 m` | `~1.5–1.9 m` | **`1.2 / 2.0 / 1.6 / 1.6 m`, `100% < 5 m`, never lost** |
| **KITTI `Test2` Single-Frame (`±20 m, ±10°`)** | — | **`3.14 m` / `64.0% R@5m`** | `4.33 m` / `55.5% R@5m` |

<a id="unmapped-streets"></a>
### 3. Unmapped Streets: OSM Compass vs GPS

Median error over four real walks, each tested in landscape and portrait with three random seeds:

| | Position | Within 5 m | Worst 10% of moments | Heading | First 100 m |
|---|---:|---:|---:|---:|---:|
| GPS and compass alone | 9.1 m | 19% | over 16.3 m | 12.3° | 9.1 m |
| GPS smoothed with ARKit motion | 6.1 m | 42% | over 13.9 m | 5.4° | 9.1 m |
| **OSM Compass** | **3.7 m** | **73%** | **over 6.9 m** | **2.8°** | **5.1 m** |

- **The GPS and compass errors are simulated** (8.5 m per axis, plus one 30 m jump per walk). The photos and OpenStreetMap data are real.
- **It helps most when GPS is bad.** With 4.3 m GPS error it reached 2.8 m, about the same as smoothing GPS with motion (2.7 m).
- **The true positions aren't survey-grade.** In Birmingham they come from the phone's own GPS and motion track, so this shows how much added error is removed, not absolute accuracy.
- **The settings were tuned on these same walks**, and the model was partly chosen by its result on the night one. Expect new streets to be somewhat worse, especially at night.
- **Night is harder:** 4.4–4.6 m and 6–7° on one short lit walk. In near darkness it stops and leaves GPS in charge.
- **Replayed on a PC, not measured live on a phone.** The app uses the same model and matching steps.
- Tested in the UK only. Open areas without mapped buildings give it little to work with.

### 4. Cross-Weather Relocalisation & Long-Loop 3D Mapping (Unseen Boreas)

| Evaluation | Research Stack (NC) | Commercial Stack (Permissive) | Verdict |
|---|---|---|---|
| **Boreas Snow (`sure` / `med`)** | `93.8%` / `35 cm` (`SP-256`) | **`97.9%` / `26 cm`** (`ALIKED-500 PQ-32`) | **Commercial wins** |
| **Boreas Night (`sure` / `med`)** | `31.2%` / `69 cm` (`SP-256`) | **`58.3–70.8%` / `66–75 cm`** (`ALIKED-500 + 2-pt`) | **Commercial wins (`2×`)** |
| **Wrong-Street False Positives** | `0 / 96` | **`0 / 96`** | **Tie (zero FPs)** |
| **400 m Monocular 180° U-Turn Loop** | **`0.42 m`** (`LoopMap`) | `3.38 m` (`MapAnything-Apache` + ICP/PGO) | **Monocular-only gap** *(phones use ARKit VIO)* |

`Sure` above means at least 20 matching corners. **The app asks for 26**, because wrong streets sometimes reached 20:

| 48 photos per condition | Clear | Rain | Snow | Night |
|---|---:|---:|---:|---:|
| Accepted at 26 corners | 100% | 100% | 94% | 52% |
| Typical error of those | 9 cm | 16 cm | 23 cm | 63 cm |

None of the accepted photos was in the wrong place. In a separate test on streets the photos weren't taken on, the limit of 26 let through 2 of 207 dashcam photos (21 at the old limit) and none of 557 open street photos (2 at the old limit). The limit was chosen on these same photos.

On the 897-photo walk above, fewer single photos are accepted at 26 (81.3% instead of 90.2%), but the position still stayed locked for 99.9% of the walk, because the phone's motion fills the gaps.

<a id="open-photo-maps"></a>
### 5. Maps Made from Open Street Photos

Streets from Mapillary, Panoramax and KartaView are placed using every photo's own GPS, and refused if they don't follow it. They are less accurate than a street you record with the app:

| | Result |
|---|---|
| Distance from the photos' own GPS | 1.5 m typical, over 137 streets |
| Photos from other days that found themselves on the map | 55% (106 of 193, on 40 streets) |
| Distance of those from their own GPS | 4.8 m typical; 9 of the 106 were over 15 m off |

Tested on a PC with the app's matching steps, starting from a simulated GPS error of about 10 m. The photos' GPS has errors of its own, which are included. The other 97 streets had no photo from another day to test with.

</details>

<details>
<summary><b>Self-Hosting Your Own Tile CDN & Building from Source</b></summary>

### Building the iOS App in Xcode
1. Export the CoreML bundles (Apache-2.0 + BSD-3-Clause; `ALIKEDLocal*` in `float32` to avoid 16-bit coordinate overflow, `DINOv2Look` + `LightGlueALIKED` + optional Tier-2 `CompassBEV` / `CompassOSM` in `float16` ANE):
   ```bash
   pip install coremltools
   python tools/export_coreml_vps.py --out ios/Models
   # Optional: the OSM Compass, for streets nobody has mapped yet
   curl -fLO https://github.com/kieran514/Cornerstone/releases/latest/download/cornerstone_compass_v3.pt
   python tools/export_coreml_compass.py --out ios/Models
   ```
2. Open `ios/Cornerstone.xcodeproj` in Xcode, add the bundles from `ios/Models/` (`DINOv2Look.mlpackage`, `ALIKEDLocal.mlpackage`, `ALIKEDLocalPortrait.mlpackage`, `LightGlueALIKED.mlpackage`, plus optional `CompassBEV.mlpackage` & `CompassOSM.mlpackage`) to the `Cornerstone` target (**Compile Sources**), set **Build Configuration → Release**, select your Developer Team, and build (`PrivacyInfo.xcprivacy` is already wired into the project).

### Self-Hosting Your Own Static S2 CDN
Any static HTTPS host works (`index.json`, `codebook.bin`, `*.cbin`):
- **Cloudflare R2 + Custom Domain (recommended for production):** attach a Custom Domain with "Cache Everything" + a WAF rate-limit rule and disable the dev `r2.dev` URL; serve `*.cbin` with `max-age=86400` and `index.json` with `max-age=60`.
- **Hugging Face Datasets / S3 / GitHub Pages:** upload `out/mobile_cdn_public/*` and point **Developer mode → Map host** in the app to your URL.

### Running Tests & 3D Map Viewer
```bash
# Full Python + compiled-Swift + adversarial tile-validator test suite
pytest tests -q

# Interactive 3D OSM viewer for any packed S2 map
python tools/all_maps_3d.py out/my_map/vps_s2 --out out/all_maps_3d.html
python -m http.server 8132 --bind 127.0.0.1 --directory out
```

</details>

---

## License

| Component | License | Notes |
|---|---|---|
| **Cornerstone Core & Mapping Engine** (`tools/`, `vps/`, `tests/`, Compass weights) | **Apache-2.0** *(see [`LICENSE`](LICENSE))* | Uses Apache-2.0 / BSD-3 weights (`MapAnything-Apache`, Compass, `DINOv2`, `ALIKED`). `--stack commercial`, the iOS app, and the `.cbin` runtime import zero `maploc/` code. |
| **Cornerstone iOS App** (`ios/`) | **GNU GPLv3** *(see [`ios/LICENSE`](ios/LICENSE))* | Open for public privacy audits & personal builds; prohibits closed commercial App Store clones. Official App Store builds are published by the copyright holder. |
| **Commercial ML Backbones** (`MapAnything-Apache`, `DINOv2-S/14`, `ALIKED-N16`, `LightGlue`) | **Apache-2.0 / BSD-3-Clause** | Used by `--stack commercial` (default) and the iOS app. |
| **Research Comparison Baseline** (`maploc/`) | **CC-BY-NC** *(non-commercial, see [`maploc/LICENSE`](maploc/LICENSE))* | Upstream Meta *OrienterNet*, kept strictly for academic comparison (`--stack research`). Not imported or used by `--stack commercial`, the iOS app, or the `.cbin` tiles. |
| **Open Street Tiles** (`*.mly_*.cbin`, `*.pmx_*.cbin`, `*.kv_*.cbin`) | **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)** | Corner maps derived from open street imagery on Mapillary, Panoramax, and KartaView (`CC BY-SA 4.0`). Changed from the originals: only 3D corners, fingerprints, and camera poses are kept — zero photos. Full attribution is listed in [`community_tiles/README.md`](community_tiles/README.md). |
| **Map Geometry** | **ODbL / CDLA-Permissive** | OpenStreetMap (`© OpenStreetMap contributors`); compatible with Overture Maps (`CDLA-Permissive`). |

### Trademark & Hosted CDN Fair Use
- **Brand & Official App:** The **Cornerstone** name, icon, and official App Store distribution are reserved by the copyright holder. Forks of the open-source codebase must use a distinct name and icon.
- **Hosted R2 CDN:** The live public CDN (`pub-*.r2.dev` / future `tiles.cornerstone-vps.org`) is funded and operated for the official Cornerstone app and personal/development builds. Third-party apps or commercial services must self-host their own mirror of the `.cbin` tiles (see *Self-Hosting Your Own Static S2 CDN* above).
