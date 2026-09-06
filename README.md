# ATUM-vEM-AutoImaging

Automated serial-section volume electron microscopy acquisition for a Zeiss SEM, driven through
the Atlas 5 / Rhodium orchestration stack.

Sections collected on tape by an ATUM (Automated Tape-collecting Ultramicrotome) are mounted on a
wafer in a snake (boustrophedon) layout. For each section the program acquires an overview,
registers it against the previous section to locate the same region of interest, runs autofocus
and stigmation, acquires a tiled high-resolution mosaic of that ROI, and queues the mosaic for
stitching — unattended, for hundreds of sections in a row.

Key capabilities:

- **ROI propagation between sections** by SIFT + FLANN + RANSAC similarity fit, with acceptance
  gates on inlier count, inlier ratio, ROI-angle consistency, and ROI containment.
- **Automatic snake-row handling.** Every section is matched in both orientations (as-is and
  rotated 180 deg) and the better accepted result wins, so the 180 deg flip at each row turn is
  handled without any operator action.
- **Descriptor-free fallback.** When SIFT collapses on low-contrast, self-similar tissue across a
  large rotation, a phase-correlation rotation search sweeps 0-360 deg and recovers the transform.
- **Crash-safe, callback-driven design.** Rhodium starts a fresh Python process for every
  callback, so all state lives in files and every step is idempotent and resumable.
- **Monitoring UI** (`monitor_ui.py`) for parameters, live overview/match/ROI visualisation,
  project switching, section rollback, and alignment-reference overrides.

## Repository layout

- `python/` - the acquisition program (see "Main modules" below)
- `python/protos_py/` - auto-generated Python wrappers for the gRPC proto files. Regenerate with
  `build_protos_2_py.bat` when the protos change.
- `library/protos/` - copies of the proto files for the Rhodium DMS gRPC server
- `library/schemas/` - JSON schemas and worked examples for the Rhodium granule messages
- `tests/` - offline tests for the matching and imaging core

## Main modules

| File | Role |
| --- | --- |
| `stage_controller.py` | The controller. Rhodium invokes it once per callback; it drives stage moves, imaging settings, overview capture, ROI matching, autofocus/stigmation, and the tile loop. |
| `monitor_ui.py` | Tk monitoring and control panel. Parameters, visualisation, projects, rollback. |
| `project_management.py` | Project registry, per-section manifests, section numbering and state. |
| `stitch_tiles.py` / `stitch_registration.py` | Mosaic stitching and tile-to-tile registration. |
| `RoiIdentEllPoly.py` | ROI geometry, autofocus profiles, coordinate conversion and drawing. |
| `RhDmsUtils.py` | gRPC helpers for the Rhodium DMS (vendor-supplied). |
| `tiff_viewer.py` | Memory-mapped viewer for full-resolution stitched TIFFs. |
| `fix_imports.py` | `sys.path` shim so `protos_py` resolves from any working directory. |

## Setup

1. Run `python -m pip install -r python/requirements.txt`.
2. Generate the gRPC Python wrappers with `build_protos_2_py.bat` when the proto files change.
3. Start the monitor with `python python/monitor_ui.py`.

The controller and monitor use the same project registry. Set `NBIF_DATA_ROOT` before launching
either program to choose a data location. Without it, the established microscope data folder at
`C:\code\GitHub\NBIF\NBIF-precision-imaging\python\datamanagement` is used when it exists;
otherwise data is stored beside the Python scripts.

## Projects and section recovery

The monitor's Project panel can create and switch between named projects. Every project has its
own parameters, counters, autofocus profile, section state, logs, images, tiles, stitch jobs, and
stitched outputs. The controller reads the active project at the start of every Rhodium callback.
Switching is blocked while the current project has a prepared section or active tile run.

`Rollback From Section...` is inclusive. For example, rolling back from section 100 moves section
100 and all later overview, metadata, ROI, tile, QA, and stitch artifacts into a timestamped
project `trash` folder. It also resets transient callback state so the next section is 100. Files
are moved rather than permanently deleted, and `rollback_report.json` records every moved file.
Rolling back from section 1 also quarantines any legacy `overview_0` artifact and resets the saved
autofocus profile.

Key project paths are:

- `overview_images/overview_N.tif`: overview input for section N.
- `templates_and_metadata/`: matching crops and transforms.
- `Aquired_ROI/section_NNNNN/`: raw individual tiles and `tile_manifest.json`.
- `Aquired_ROI/acquired_N.tif`: geometry-aware, dtype-preserving QA mosaic of all tiles.
- `Aquired_ROI/acquired_N_preview.png`: native-viewable, display-only mosaic preview.
- `qa/af_region_NNNNN.tif`: accepted autofocus/ROI overlay.
- `stitched/section_NNNNN.tif`: full-resolution position-aware stitch.
- `stitched/section_NNNNN_preview.png`: native-viewable, display-only stitch preview.
- `state/sections/`: authoritative section progress for non-legacy projects.
- `logs/logs.txt` and `state/events.jsonl`: detailed run and tile-transition logs.

## ROI and external autofocus selection

The first overview opens one combined rectangle editor. The imaging ROI is green and the external
autofocus area is yellow. During this initial selection, autofocus must be completely inside the
overview and outside the imaging ROI plus the configured safety margin. Later matched mappings are
allowed to extend beyond the new overview without stopping acquisition.

- `B`: draw or replace the imaging rectangle.
- `A`: enter autofocus-rectangle mode.
- `M`: move a rectangle.
- `R`: rotate a rectangle.
- `X`: stretch a rectangle along its rotated axes.
- `D`: delete the rectangle under the pointer.
- `W`: clear editable selections.
- `Q`, Enter: validate and accept. Esc cancels the section.

With the default `external_overview_only` policy, one explicit autofocus operation runs after each
matched overview. The combined selection menu opens only when the autofocus area is first created
(or after `Reset Autofocus Region`). Later sections reuse the saved area, map it using the matched
ROI's translation and rotation, and save a non-interactive QA overlay. If the mapped AF rectangle
extends beyond a later overview or overlaps the protected ROI, the complete geometry is still drawn
on an expanded QA canvas and a warning is logged, but autofocus and acquisition continue. Normalized
coordinates, micrometres, rotation, pixel corners, bounds state, and overlap area are logged.
Auto-Stig runs at the configured completed-section cadence using the same external area. Per-tile
embedded AFAS is disabled under this policy; `legacy_tile_local` is available only as an explicit
compatibility option.

The external autofocus command uses an offset beam geometry and does not reposition the stage.
Tile stage targets remain relative to the overview-centre stage position, and the controller logs
target versus reported stage position for every tile. At section completion the stage remains at
the last tile centre; there is no hidden return move.

## Mosaic acquisition

`Mosaic X split` and `Mosaic Y split` are split counts: columns are `X split + 1`, rows are
`Y split + 1`, and total tiles per ROI are their product. The state machine has no four-tile
limit. Horizontal and vertical overlap are independently selected in the monitor and expressed as
percentages of tile width and tile height respectively (10% defaults).

All tile commands use one common ROI angle. Returned DMS rasters are saved unchanged, including
the black filler around rotated rectangular scans; the old acquired-image straightening outputs
and monitor option have been removed. A journal records the expected move/image callback, run UUID,
tile index, image ID, target and actual stage positions, checksum, and saved path. A tile advances
only after its unique image is safely written. On restart, already journaled files are skipped and
the first incomplete tile is selected; unexpected or duplicate callbacks pause the section for
review/rollback instead of silently changing tile order. Section acquisition settings are also
snapshotted, so changing monitor parameters between Rhodium callbacks cannot change later tiles in
the active section.

## Position-aware stitching

`python/stitch_tiles.py` always starts from `tile_manifest.json` stage coordinates. `stage` keeps
those placements unchanged; `sift` and `fast` optionally refine translation around that prior.
`fast` means FAST keypoint detection with BRISK binary descriptors. Registration never changes tile
angle, scale, or shear, and candidate translations beyond the configured maximum stage correction
are rejected. If a feature pair cannot be accepted, that tile falls back to its nominal stage
placement instead of aborting the stitch.

Feature search can use `expected` (the nominal intersection plus a margin), `half` (the two facing
half-tiles), or `full` (both complete tiles). Expected is fastest and least ambiguous; full is the
slowest but is useful when the nominal overlap is unreliable. Descriptor counts are capped. For
every tile after the first, a PNG in `<output_stem>_match_qa/` shows only the accepted inlier
matches, feature/match counts, nominal displacement, and measured displacement. Rejected attempts
also produce a labeled QA PNG with no accepted green match lines.

A geometry-derived validity mask excludes rotated black filler. Overlap compositing can use
`feather`, `average`, or `priority`. Priority mode sorts by `tile_index`: the lowest-numbered tile is
the top authoritative layer, and later tiles fill only pixels not already covered by valid geometry.
It never averages or feathers overlapping values, and it always uses facing-half feature matching.
The conservative geometry mask can also be inset by a number of source-tile pixels. The inset is
applied independently to all four edges in the tile's rotated coordinate system; the source raster
is not rotated, resampled, or intensity-cropped. Mask vertices retain 1/256-pixel precision.
TIFF dtype is preserved, including 16-bit data, and full outputs use BigTIFF/memory-mapped
processing. Tiles are inspected from their headers and streamed one pair at a time instead of all
being retained in memory. The QA preview is produced synchronously after the last tile; the
full-resolution stitch can run in a separate background Python process.

The stitched TIFF is the analytical source of truth. It preserves the source dtype (including all
16 bits of a `uint16` acquisition), is written uncompressed, and uses BigTIFF so outputs larger than
4 GB remain valid. BigTIFF and scientific 16-bit grayscale are not supported by many native Windows
image viewers even though the file is valid and readable by Python/ImageJ. After writing, the
stitcher reopens the TIFF header and fails the job if its dtype changed or any TIFF compression was
introduced. These facts are recorded under `analysis_tiff` in the `.tif.json` report.

Every stitch also creates an 8-bit PNG companion ending in `_preview.png`. It is downsampled to the
configured maximum dimension and contrast-mapped using display percentiles. This conversion is only
for viewing; it does not modify the TIFF and must not be used for quantitative analysis. PNG's file
compression is lossless, but the 16-to-8-bit display conversion and optional downsampling are not.
The exact sampling stride and contrast mapping are recorded under `display_preview` in the report.

Examples:

```powershell
# Stitch a section in a project.
python python\stitch_tiles.py --project "C:\path\to\project" --section 100 --overwrite

# Stitch a tile directory directly during testing.
python python\stitch_tiles.py --tile-dir "C:\path\to\Aquired_ROI\section_00100" --overwrite

# SIFT refinement using the nominal overlap; saves accepted-match QA by default.
python python\stitch_tiles.py --tile-dir "C:\path\to\section_00100" `
  --registration sift --overlap-search expected --overwrite

# FAST refinement using the two facing half-tiles.
python python\stitch_tiles.py --tile-dir "C:\path\to\section_00100" `
  --registration fast --overlap-search half --overwrite

# First tile wins every overlap; matching is automatically restricted to facing halves.
python python\stitch_tiles.py --tile-dir "C:\path\to\section_00100" `
  --blend priority --registration fast --mask-inset-px 50 --save-mask-qa --overwrite

# Inspect placement and memory estimates without writing an image.
python python\stitch_tiles.py --manifest "C:\path\to\tile_manifest.json" --dry-run

# Make a display preview for a stitch that already exists; the TIFF is not changed.
python python\stitch_tiles.py --preview-from-tiff "C:\path\to\section_00100.tif"
```

### Full-resolution TIFF viewer

`tiff_viewer.py` opens the analytical stitched TIFF directly as a read-only memory map. It renders
only the visible source rectangle, so 1:1 inspection and higher zoom do not load the complete
BigTIFF into RAM or alter its 16-bit values. The monitor's Stitching panel opens it with
`Open Full-Resolution TIFF Viewer`.

```powershell
# Open the viewer and add files or recursively search folders from its buttons.
python python\tiff_viewer.py

# Recursively load every TIFF from a comparison/test output folder at startup.
python python\tiff_viewer.py "C:\old_project\section_100_all_options"

# Start with an explicit set of analytical TIFF files.
python python\tiff_viewer.py "C:\test\sift_full.tif" "C:\test\fast_full.tif"
```

Use the searchable file list or Previous/Next (`PageUp`/`PageDown`) to move through stitches. Drag
the image to pan, use the mouse wheel or Zoom buttons to zoom around the pointer, and use `Fit` or
`1:1` for exact source-pixel inspection. The status line reports source coordinates and the exact
underlying pixel value. Display-percentile and smoothing controls affect the screen view only. The
viewer intentionally rejects TIFF layouts that cannot be memory-mapped rather than silently loading
a potentially multi-gigabyte compressed TIFF into memory; the analytical TIFFs written by this
stitcher are compatible.

### Older flat tile folders and comparison runs

When `--tile-dir` has no `tile_manifest.json`, the CLI numerically sorts the image filenames and
creates `generated_tile_manifest.json`. Supply the old acquisition grid and nominal tile overlap:

`--overlap-x-percent` and `--overlap-y-percent` accept 0 through 100: use `50` for half overlap or
`100` when consecutive images have the same nominal footprint. These percentages define nominal
placement; `--overlap-search expected|half|full` separately defines how much image area feature
registration examines.

```powershell
# One selected configuration for an old 4-column snake-order folder.
python python\stitch_tiles.py --tile-dir "C:\old_project\section_100_tiles" `
  --tile-glob "tile_*.tif" --grid-cols 4 --tile-order snake `
  --overlap-x-percent 10 --overlap-y-percent 10 `
  --blend priority --registration fast --overlap-search half `
  --comparison-output-dir "C:\old_project\section_100_stitch_test" --overwrite

# Compare stage placement, SIFT, and FAST; both feature modes use facing halves.
python python\stitch_tiles.py --tile-dir "C:\old_project\section_100_tiles" `
  --tile-glob "tile_*.tif" --grid-cols 4 --tile-order snake `
  --overlap-x-percent 10 --overlap-y-percent 10 `
  --blend priority --all-options --display-preview-max-dimension 3000 `
  --comparison-output-dir "C:\old_project\section_100_all_options" --overwrite
```

`--all-options` saves three configurations: the stage-only baseline, SIFT with facing-half matching,
and FAST with facing-half matching.
Each configuration has a TIFF, native PNG preview, JSON report, and per-pair match QA PNGs. The root
folder contains `comparison_grid.png` and `comparison_report.json`. All three analytical TIFFs are
always written at full resolution; `--display-preview-max-dimension` limits only their display-only
PNG companions. For rotated legacy rasters with black filler, also supply `--rotation-deg`,
`--content-width-px`, and `--content-height-px` so the generated masks describe the pre-rotation
content rectangle.

### Conservative geometry-mask crop sweep

Use `--mask-inset-sweep` to test 10, 25, 50, 100, and 200 source pixels removed from every local
rotated tile edge. Each configuration is stitched independently at full resolution using priority
compositing and facing-half matching. SIFT is the default placement method for this sweep; use
`--registration fast` or `--registration stage` to override it for all five runs. Because the inset is removed from both opposing edges,
each tile's pre-rotation content width and height must each be greater than twice the requested
inset (greater than 400 px for the 200 px run).

```powershell
python python\stitch_tiles.py --tile-dir "C:\old_project\section_100_tiles" `
  --tile-glob "tile_*.tif" --grid-cols 4 --tile-order snake `
  --overlap-x-percent 10 --overlap-y-percent 10 `
  --registration fast --mask-inset-sweep `
  --display-preview-max-dimension 3000 `
  --comparison-output-dir "C:\old_project\section_100_mask_sweep" --overwrite
```

The root contains `mask_inset_comparison_grid.png` and
`mask_inset_comparison_report.json`. Each `inset_NNNNpx` folder contains the full-resolution TIFF,
its display PNG and JSON report, match QA, and `cropped_tile_qa`. Every cropped-tile QA PNG has the
source with a green retained boundary on the left and a right-hand view where magenta marks pixels
discarded by the conservative mask. These are display-only QA files; tile and stitch intensity data
remain unchanged.

The monitor exposes stage/SIFT/FAST registration, expected/half/full feature search, matching
thresholds, and accepted-match QA. Selecting the priority compositor sets feature search to `half`.
New acquisition runs default to priority compositing, SIFT registration, half-tile feature search,
and a 100 px conservative geometry-mask inset.
It also has `Stitch Selected Section` and
`Create Preview From Existing Stitch`. Its stitched
and acquired views prefer the PNG companion when one exists. Stitch reports are saved beside the
TIFF as `.tif.json`, while automatic job records move from `stitch_jobs/pending` to `completed` or
`failed`.

## Matching modes

The monitor exposes three matching modes:

- `roi_template`: match the previous cropped ROI against the new overview.
- `full_overview`: match consecutive complete overview images, then transform the previous rotated
  ROI through the overview affine. This is the slower, more stable option when larger biological
  structures are more reliable than the ROI crop.
- `template_then_overview`: try ROI-template matching first and fall back to full-overview matching.

Full-overview matching supports downscaling and deterministic descriptor caps. FLANN is tried first;
the brute-force fallback has its own lower cap and is always kept below OpenCV's matcher index limit.
Match choice, feature counts, backend, inlier count/ratio, affine, rotation, and lookback source are
written to the project log.

## Verification

Run the focused non-hardware suite with:

```powershell
python -m unittest discover -s tests -v
```

It covers rotated external-AF mapping, outside-ROI validation, independent overlap geometry,
default removal of tile AFAS, recoverable rollback (including nested tile folders and
`overview_0`), project switching guards, tile callback correlation, exact Rhodium JSON-output
isolation, full-overview ROI affine propagation, and 16-bit position-aware stitching of equally
rotated tiles.
