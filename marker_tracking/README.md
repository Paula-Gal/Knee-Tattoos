# Marker tracking

Video of a body with markers in, marker positions (camera frame, metres) out.

## Place markers on a pelvis-leg mesh

The picker authors a reusable, source-bound JSON layout. It uses Blender's interactive viewport, so do not pass `-b` when launching it.

```bash
python run_pelvis_leg.py male right
blender --python marker_tracking/blender/place_markers.py -- \
  --npz output/pelvis/pelvis_leg_anim_male_right.npz \
  --output output/pelvis/layout_shin_experiment_male_right.json --pose 0
```

In the `Markers` sidebar, choose a reference pose and click **Set Reference Pose**, then click **Pick Marker Center** and select a visible leg-skin face. Pelvis faces and mixed pelvis/leg faces are rejected for manual picks. Set the marker ID, label, size in metres, rotation, and an existing texture image; use **Preview Marker** to see a textured tangent-plane preview and **Add Marker to Layout** to keep it. Add more markers, then save the JSON layout. The preview is for authoring; the generated patch is fitted to the skin surface.

The saved face index is local to `skin_faces`, with barycentric weights in that face's vertex order. The layout stores gender, side, region, reference pose, and a SHA-256 fingerprint of the complete exported mesh/pose data. Relative texture paths resolve from the layout file. Layouts are not interchangeable between different gender/side exports.

## Generate the MiKneeSoTA marker set

The paper's Table 1 defines 30 retroreflective marker sites in 15 bilateral pairs; it does not specify their physical diameter. The generator uses a configurable 14 mm default. Each one-leg-plus-pelvis model receives 17 markers: bilateral LASI/RASI and LPSI/RPSI on pelvis-labeled skin, plus the 13 markers for its selected leg: THI, KNE, TIB, ANK, HEE, TOE, MFE, MTI, KNM, LTC, MTC, KNA, and MED. The hip joint centers (LFEP/RFEP) illustrated in Fig. 1 are not physical markers and are not added as decals.

The paper gives anatomical descriptions and schematic views, not coordinates on these SKEL meshes. Therefore the generator places **provisional anatomical proxies** using the exported joints, pelvis bounds, and side-specific directions, then projects each target onto the nearest triangle in its permitted pelvis/leg region. These are not exact palpated clinical locations. MiKneeSoTA supplies rough placement references only; marker families and appearances are configured independently.

### Configure marker styles

Edit `marker_tracking/presets/mikneesota_marker_styles.json` or pass another JSON file with `--style-preset`. The preset is separate from the site-position rules and resolves defaults plus partial per-code overrides. A style can set `family` (descriptive metadata such as `aruco_4x4_50`, `stag_hd11`, or `custom`), `shape` (`square`, `circle`, or `texture_alpha`), `texture`, `size_m`, and `rotation_deg`. `size_m` is the square patch side length or the circle's diameter. The family label alone does not generate a pattern or add a detector; the optional ArUco setup below generates ArUco images, while other families use supplied images.

```json
{
  "schema_version": 1,
  "defaults": {
    "family": "stag_hd11",
    "shape": "square",
    "texture": "textures/stag_hd11.png",
    "size_m": 0.04,
    "rotation_deg": 0
  },
  "sites": {
    "LASI": {
      "family": "aruco_4x4_50",
      "shape": "square",
      "texture": "textures/aruco_4x4_50_17.png",
      "size_m": 0.03,
      "rotation_deg": 12
    },
    "RPSI": {
      "family": "custom",
      "shape": "texture_alpha",
      "texture": "textures/round_custom.png"
    }
  }
}
```

Texture paths may be absolute or relative to the preset JSON. Every referenced image must exist before generation. The general bundled preset uses a neutral generated disc image under `output/pelvis/`; style changes affect appearance and patch footprint only, not the paper-site center anchors.

### Generate and render ArUco markers

The repository includes an optional OpenCV generator and `aruco_mikneesota_styles.json` preset. It generates 30 distinct `DICT_4X4_50` patterns (one for each possible left/right paper code); each one-leg-plus-pelvis model uses 17 of them. The preset uses 25 mm patches by default and 14 mm for the two heel sites because larger heel patches fail the surface-fit checks. These dimensions are configurable examples, not sizes specified by the paper.

For a clean checkout, first build the four source exports (requires the SKEL model files and Blender):

```powershell
python run_pelvis_leg.py all
```

Then run the all-in-one commands from the repository root:

```powershell
python run_pelvis_leg_markers.py mikneesota all --render
python run_pelvis_leg_markers.py aruco all --render
```

The first creates the bundled MiKneeSoTA placeholder-style scenes; the second makes the ArUco patterns if needed, generates separate ArUco geometry, then builds and renders the ArUco scenes. Use `--force` when regenerating existing outputs. A complete ArUco texture set is left unchanged; if it is incomplete, recreate it explicitly with `python scripts\generate_aruco_textures.py --force`.

To run one case only, use (for example) `python run_pelvis_leg_markers.py aruco male right --render`. The layout/geometry generator still creates the four geometry files, so all four source NPZs are needed. Outputs are separate: default MiKneeSoTA style scenes and takes go under `output\pelvis\`; ArUco layouts, geometry, scenes, and takes go under `output\pelvis\aruco\`. The scene names end in `_mikneesota.blend` or `_aruco.blend` and do not replace the marker-free scenes. A take is a 46-frame PNG sequence with `camera.json` and geometric `ground_truth.csv`, not an MP4.

For manual, component-by-component generation, create the texture assets and ArUco marker geometry with:

```powershell
python scripts\generate_aruco_textures.py
python scripts\generate_mikneesota_markers.py `
  --style-preset marker_tracking\presets\aruco_mikneesota_styles.json `
  --output-dir output\pelvis\aruco
```

Then set the Blender executable (or substitute its full path) and run the importer for a plain scene or either marker style. These examples create distinct male-right scenes:

```powershell
$blender = 'blender'
& $blender '-b' '--python' 'scripts\blender_import_pelvis_leg.py' '--' `
  'output\pelvis\pelvis_leg_anim_male_right.npz' `
  'output\pelvis\pelvis_leg_male_right_no_markers_manual.blend'
& $blender '-b' '--python' 'scripts\blender_import_pelvis_leg.py' '--' `
  'output\pelvis\pelvis_leg_anim_male_right.npz' `
  'output\pelvis\pelvis_leg_male_right_mikneesota_manual.blend' `
  '--marker-geometry' 'output\pelvis\markers_mikneesota_male_right.npz'
& $blender '-b' '--python' 'scripts\blender_import_pelvis_leg.py' '--' `
  'output\pelvis\pelvis_leg_anim_male_right.npz' `
  'output\pelvis\aruco\pelvis_leg_male_right_aruco_manual.blend' `
  '--marker-geometry' 'output\pelvis\aruco\markers_mikneesota_male_right.npz'
```

Open either `.blend` in Blender and use Material Preview; zoom into the leg to inspect the textures, which are small at the full-body camera framing. The `run_pelvis_leg_markers.py` runner is preferable for routine use because it also checks/generates the style geometry and can render all selected cases.

To generate MiKneeSoTA-site geometry with the bundled placeholder style directly (all four pelvis-leg NPZ exports are required), run:

```powershell
python scripts/generate_mikneesota_markers.py
```

This writes four source-bound layout files (`mikneesota_layout_<gender>_<side>.json`), four animated marker geometry files (`markers_mikneesota_<gender>_<side>.npz`), and the bundled default disc image under `output/pelvis/`. Each geometry NPZ contains 17 stable marker IDs, resolved family/shape/texture/size/rotation fields, center/corner/normal data, and a 9 × 9 barycentric grid for every exported pose. All grid samples are recomputed from the source skin triangles in each pose, so the patches follow the surface; the default fit tolerance is 10 mm to accommodate the curved heel proxy. Use `--style-preset` to select a reusable appearance file, `--marker-size-mm` to override all preset sizes, `--grid-resolution`, `--fit-tolerance-m`, `--max-projection-distance-m`, and `--force` to configure or regenerate the outputs.

The generated marker NPZ is then passed to the existing Blender importer as in the preview section below. The per-model marker IDs are stable across genders and sides; `paper_code` and `paper_table_row` retain the paper's anatomical code and Table 1 row.

## Generate animated marker geometry

```powershell
python scripts\generate_marker_geometry.py `
  --npz output\pelvis\pelvis_leg_anim_male_right.npz `
  --layout output\pelvis\layout_shin_experiment_male_right.json
```

The generator validates provenance and marker fields, fits a configurable odd-resolution surface grid (default `9 × 9`), and rejects patches that cross their declared pelvis/leg region, leave the skin, exceed the fit tolerance, or fold. Use `--grid-resolution` and `--fit-tolerance-m` to adjust the geometry checks. By default it writes `output/pelvis/markers_<layout>_<gender>_<side>.npz`; `--force` allows replacing an existing file.

## Preview and render a take

Build a separate markerized scene; the regular pelvis-leg runner and its no-marker output remain unchanged:

```powershell
$blender = 'blender'
& $blender '-b' '--python' 'scripts\blender_import_pelvis_leg.py' '--' `
  'output\pelvis\pelvis_leg_anim_male_right.npz' `
  'output\pelvis\pelvis_leg_male_right_mikneesota_manual.blend' `
  '--marker-geometry' 'output\pelvis\markers_mikneesota_male_right.npz'
& $blender '-b' 'output\pelvis\pelvis_leg_male_right_mikneesota_manual.blend' `
  '--python' 'marker_tracking\blender\export_take.py' '--' `
  '--output-dir' 'output\pelvis\takes\manual_male_right'
```

The marker meshes use the same absolute shape keys and frame-to-pose mapping as `Skin`, with only a 0.1 mm display offset; ground truth remains on the true surface. The Blender material applies UV-space square/circle masks independently of the input image alpha, or uses the supplied texture alpha for `texture_alpha`; the Blender objects retain marker family and shape metadata. Render/export requires the exact experimental timeline (do not build with `--visual`). Each take contains `rgb/frame_0000.png` onward, `camera.json` with intrinsics/extrinsics and source metadata, and `ground_truth.csv` with one row per frame/marker. Its common `frame`, `time_s`, `marker_id`, `u_px`, `v_px`, `x_m`, `y_m`, and `z_m` fields follow the tracking table's naming and camera coordinate convention; the remaining columns contain four camera-space corners and the camera-space normal. `marker_tracking.table` remains the observation CSV contract, including its `detected` and `valid` flags; this geometric ground-truth file does not fabricate detector observations.

## Project layout and tests

- `layout.py` and `anchors.py`: versioned layouts, mesh provenance, patch fitting, and per-pose barycentric evaluation.
- `paper_layout.py`: MiKneeSoTA table definitions and approximate, region-constrained surface proxy placement.
- `scripts/generate_mikneesota_markers.py`: creates all four paper-preset layouts and animated geometry files.
- `run_pelvis_leg_markers.py`: builds separate MiKneeSoTA-style or ArUco marker scenes and optionally renders their takes.
- `scripts/generate_aruco_textures.py` and `presets/aruco_mikneesota_styles.json`: generate and assign the optional distinct ArUco patterns.
- `blender/place_markers.py`: interactive surface picker and marker preview.
- `blender/export_take.py`: rendered frames, camera metadata, and camera-space geometry ground truth.
- `marker_tracking/`: tracking pipeline modules (`io`, `detect`, `lift`, `table`, `evaluate`, `run`).
- `tests/`: synthetic layout/geometry and ground-truth checks, plus tracking table tests.

From the project root, install project and test dependencies and run all marker-tracking tests:


```powershell
python -m pip install -r requirements.txt
python -m pytest marker_tracking\tests
```
