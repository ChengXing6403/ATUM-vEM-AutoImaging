"""Per-section performance metrics for ROI tracing, autofocus, tiles and stitching.

Every project keeps its metrics in ``<project>/metrics/``:

- ``section_metrics.jsonl``: append-only records written while a run is in progress. One
  JSON object per line: ``{"timestamp", "section_number", "stage", ...fields}``. Stages are
  ``roi_tracking``, ``autofocus``, ``autostig``, ``tile`` and ``stitch``. Several records
  for the same section and stage are merged in time order (later values win), so a host
  retry or a second write adds to the first record instead of duplicating it.
- ``section_metrics.csv``: one row per section, rebuilt from the JSONL, the section
  manifests, the tile manifests and the stitch reports. This is the file to plot from.
- ``section_metrics.png``: optional quick-look trend figure (``--plot``).

The controller and the stitch worker record live. For sections acquired before metrics
existed, ``--backfill`` reconstructs what it can from ``logs/logs.txt``, the saved ROI
crops, the metadata files and the stitch reports. ``--tile-focus`` also measures tile
sharpness by re-reading every tile (slow: every tile TIFF is read once).

Usage::

    python section_metrics.py                          # active project: rebuild the CSV
    python section_metrics.py --project <id|name|path> --backfill --plot
    python section_metrics.py --backfill --tile-focus  # also measure existing tiles

Metric definitions are listed in README.md ("Performance metrics").
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA_VERSION = 1
METRICS_DIRNAME = "metrics"
JSONL_NAME = "section_metrics.jsonl"
CSV_NAME = "section_metrics.csv"
PLOT_NAME = "section_metrics.png"

# Stage name -> CSV column prefix.
STAGE_PREFIX = {
    "roi_tracking": "roi_",
    "autofocus": "af_",
    "autostig": "stig_",
    "stitch": "stitch_",
}

# Fixed leading column order; any other recorded field is appended alphabetically.
CSV_COLUMNS = [
    "section",
    "status",
    "status_detail",
    "prepared_at",
    "completed_at",
    "acquisition_min",
    "cycle_min",
    # ROI tracing
    "roi_status",
    "roi_method",
    "roi_detector",
    "roi_reference_section",
    "roi_lookback_depth",
    "roi_flip_180",
    "roi_keypoints_template",
    "roi_keypoints_overview",
    "roi_matches",
    "roi_inliers",
    "roi_inlier_ratio",
    "roi_inlier_rmse_px",
    "roi_phase_response",
    "roi_rotation_deg",
    "roi_rotation_change_deg",
    "roi_center_x_um",
    "roi_center_y_um",
    "roi_center_shift_um",
    "roi_row_turned_180",
    "roi_residual_reliable",
    "roi_residual_shift_px",
    "roi_residual_shift_um",
    "roi_residual_rotation_deg",
    "roi_crop_ncc",
    "roi_crop_ncc_detrended",
    "roi_crop_ssim",
    "roi_match_time_s",
    "roi_overview_inverted",
    "roi_exposure_mean_ratio",
    "roi_exposure_range_ratio",
    # Autofocus / autostigmation
    "af_status",
    "af_attempts",
    "af_duration_s",
    "stig_status",
    "stig_attempts",
    "stig_duration_s",
    # Tiles
    "tile_count",
    "tile_focus_lapvar_mean",
    "tile_focus_lapvar_min",
    "tile_focus_lapvar_cv",
    "tile_focus_lapvar_norm_mean",
    "tile_focus_lapvar_norm_min",
    "tile_focus_brenner_norm_mean",
    "tile_intensity_mean",
    "tile_contrast_std_mean",
    "tile_content_fraction_mean",
    "tile_stage_error_um_mean",
    "tile_stage_error_um_max",
    "tile_time_s_mean",
    # Stitching
    "stitch_status",
    "stitch_registration",
    "stitch_pairs_attempted",
    "stitch_pairs_accepted",
    "stitch_acceptance_rate",
    "stitch_matches_min",
    "stitch_matches_median",
    "stitch_inlier_error_px_median",
    "stitch_inlier_error_px_max",
    "stitch_correction_px_mean",
    "stitch_correction_px_max",
    "stitch_correction_um_mean",
    "stitch_correction_um_max",
    "stitch_seam_ncc_nominal_mean",
    "stitch_seam_ncc_mean",
    "stitch_seam_ncc_min",
    "stitch_time_s",
]


# ---------------------------------------------------------------------------
# Paths and record I/O
# ---------------------------------------------------------------------------

def metrics_folder(project_root) -> Path:
    return Path(project_root) / METRICS_DIRNAME


def jsonl_path(project_root) -> Path:
    return metrics_folder(project_root) / JSONL_NAME


def csv_path(project_root) -> Path:
    return metrics_folder(project_root) / CSV_NAME


def _clean(value):
    """Make a value JSON-safe: numpy scalars to Python, NaN/inf to None, arrays to lists."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def record(project_root, section_number, stage, **fields):
    """Append one metrics record. Never raises: metrics must not stop an acquisition."""
    try:
        entry = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": datetime.now().isoformat(),
            "section_number": int(section_number),
            "stage": str(stage),
            **_clean(fields),
        }
        path = jsonl_path(project_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, default=str) + "\n"
        # One write per record keeps lines whole when the controller and a background
        # stitch worker append at the same time.
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        return entry
    except Exception:
        return None


def load_records(project_root) -> list[dict]:
    path = jsonl_path(project_root)
    records = []
    try:
        with open(path, "r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict) and "section_number" in value and "stage" in value:
                    records.append(value)
    except OSError:
        pass
    records.sort(key=lambda item: str(item.get("timestamp", "")))
    return records


def summary_text(fields: dict) -> str:
    """Compact ``key=value`` text of scalar fields, for the human-readable log."""
    parts = []
    for key, value in fields.items():
        if isinstance(value, (dict, list, tuple)):
            continue
        if isinstance(value, float):
            value = f"{value:.4g}"
        parts.append(f"{key}={value}")
    return ", ".join(parts)


def purge_sections_from(project_root, section_number: int, trash_folder) -> int:
    """Move records for ``section_number`` and later into ``trash_folder`` (rollback)."""
    source = jsonl_path(project_root)
    if not source.exists():
        return 0
    keep, moved = [], []
    with open(source, "r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                number = int(json.loads(line).get("section_number", 0))
            except (ValueError, TypeError, AttributeError):
                keep.append(line)
                continue
            (moved if number >= int(section_number) else keep).append(line)
    if not moved:
        return 0
    target = Path(trash_folder) / METRICS_DIRNAME / JSONL_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as stream:
        stream.writelines(moved)
    temporary = source.with_name(source.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        stream.writelines(keep)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, source)
    return len(moved)


# ---------------------------------------------------------------------------
# Image metrics
# ---------------------------------------------------------------------------

def _gray(image) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return arr


def content_mask(gray, block=16, erode_blocks=2) -> np.ndarray:
    """Scanned-content mask for a tile, at full resolution.

    Rotated scans are padded with zero-valued filler that touches the image border. Dark
    tissue can also be zero, so a plain ``> 0`` test is wrong; instead the filler is the
    all-zero region connected to the border (found on a block grid), and the result is
    eroded so the staircase scan edge never contributes a false edge.
    """
    h, w = gray.shape[:2]
    bh, bw = max(1, math.ceil(h / block)), max(1, math.ceil(w / block))
    padded = np.zeros((bh * block, bw * block), dtype=np.uint8)
    padded[:h, :w] = (gray > 0).astype(np.uint8)
    any_signal = padded.reshape(bh, block, bw, block).max(axis=(1, 3))
    empty = (any_signal == 0).astype(np.uint8)
    framed = np.pad(empty, 1, constant_values=1)
    flood = framed.copy()
    ff_mask = np.zeros((framed.shape[0] + 2, framed.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 2)
    border_filler = (flood[1:-1, 1:-1] == 2)
    content = (~border_filler).astype(np.uint8)
    if erode_blocks > 0:
        kernel = np.ones((2 * erode_blocks + 1, 2 * erode_blocks + 1), dtype=np.uint8)
        content = cv2.erode(content, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    full = np.repeat(np.repeat(content, block, axis=0), block, axis=1)[:h, :w]
    return full.astype(bool)


def focus_metrics(image, sigma=1.0, strip_rows=1024) -> dict:
    """Image-based sharpness of one tile, over its scanned content only.

    The image is lightly smoothed (Gaussian, ``sigma`` px) so detector shot noise does not
    dominate, then processed in row strips to bound memory on 8k x 8k tiles.

    - ``focus_lapvar``: variance of the Laplacian (Pech-Pacheco et al. 2000).
    - ``focus_lapvar_norm``: ``focus_lapvar`` / intensity variance; insensitive to
      brightness/contrast changes, so it tracks focus rather than detector settings.
    - ``focus_brenner_norm``: Brenner gradient, mean of (I(x+2) - I(x))^2, over intensity
      variance.
    """
    gray = _gray(image)
    h, w = gray.shape[:2]
    mask = content_mask(gray)
    content_fraction = float(mask.mean()) if mask.size else 0.0
    if content_fraction <= 0.0 or h < 8 or w < 8:
        return {"content_fraction": content_fraction}
    full_scale = float(np.iinfo(gray.dtype).max) if np.issubdtype(gray.dtype, np.integer) else 1.0

    n = s_i = s_ii = 0.0
    s_l = s_ll = 0.0
    n_b = s_b = 0.0
    halo = 4
    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        a0, a1 = max(0, y0 - halo), min(h, y1 + halo)
        strip = gray[a0:a1].astype(np.float32) / full_scale
        if sigma > 0:
            strip = cv2.GaussianBlur(strip, (0, 0), sigma)
        lap = cv2.Laplacian(strip, cv2.CV_32F, ksize=1)
        core = slice(y0 - a0, y0 - a0 + (y1 - y0))
        m = mask[y0:y1]
        if not m.any():
            continue
        values = strip[core][m].astype(np.float64)
        lap_values = lap[core][m].astype(np.float64)
        n += values.size
        s_i += values.sum()
        s_ii += np.square(values).sum()
        s_l += lap_values.sum()
        s_ll += np.square(lap_values).sum()
        brenner = np.square(strip[core][:, 2:] - strip[core][:, :-2])
        bm = m[:, 2:] & m[:, :-2]
        n_b += float(bm.sum())
        s_b += float(brenner[bm].astype(np.float64).sum())
    if n < 2:
        return {"content_fraction": content_fraction}
    mean_i = s_i / n
    var_i = max(0.0, s_ii / n - mean_i * mean_i)
    var_l = max(0.0, s_ll / n - (s_l / n) ** 2)
    brenner_mean = s_b / n_b if n_b else float("nan")
    result = {
        "content_fraction": content_fraction,
        "intensity_mean": mean_i * full_scale,
        "contrast_std": math.sqrt(var_i) * full_scale,
        # Reported on a 0-255 intensity scale so values compare across 8/16-bit data.
        "focus_lapvar": var_l * 255.0 ** 2,
    }
    if var_i > 1e-12:
        result["focus_lapvar_norm"] = var_l / var_i
        result["focus_brenner_norm"] = brenner_mean / var_i
    return result


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b) / denom) if denom > 0 else float("nan")


# Phase-correlation peaks below this are indistinguishable from unrelated images (measured:
# 180 deg-rotated crops of real sections give 0.001-0.02), so the shift is not reported as
# trustworthy. Correctly traced sections typically give 0.3-0.8.
RESIDUAL_MIN_RESPONSE = 0.1


def _detrend(image: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    """Remove slow brightness gradients (charging, uneven exposure) and keep structure."""
    return image - cv2.GaussianBlur(image, (0, 0), sigma)


def _rigid_residual(ref_f, cur_f, max_angle=3.0):
    """Best (angle, dx, dy, response) aligning ``cur`` to ``ref``: rotation + translation.

    A translation-only phase correlation loses its peak entirely when the crops differ by
    even ~1 deg (edge pixels move several px), which the rotation-search fallback can leave
    behind; so the angle is searched too, coarse then fine.
    """
    h, w = ref_f.shape
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    centre = (w / 2.0, h / 2.0)

    def probe(angle):
        rotated = cur_f if angle == 0 else cv2.warpAffine(
            cur_f, cv2.getRotationMatrix2D(centre, float(angle), 1.0), (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
        )
        (dx, dy), response = cv2.phaseCorrelate(ref_f, rotated, window)
        return float(response), float(angle), float(dx), float(dy)

    best = max(probe(a) for a in np.arange(-max_angle, max_angle + 1e-6, 0.5))
    best = max([best] + [probe(best[1] + a) for a in np.arange(-0.4, 0.41, 0.1) if abs(a) > 1e-6])
    response, angle, dx, dy = best
    return angle, dx, dy, response


def roi_alignment_metrics(reference_crop, current_crop, um_per_px=None) -> dict:
    """Independent check of ROI tracing: compare the previous and new ROI crops.

    Both crops are de-rotated to the ROI frame, so with perfect tracing they show the same
    tissue at the same place (consecutive sections differ only by their biology).

    - ``residual_shift_px``/``_um`` and ``residual_rotation_deg``: the rigid misalignment
      remaining between the two crops (rotation + phase-correlation translation search).
      This is the ROI tracing error the matcher left uncorrected.
    - ``phase_response``: correlation peak strength. ``residual_reliable`` is False below
      ``RESIDUAL_MIN_RESPONSE``: there is no peak, so the shift is a random number, not an
      error. That happens when the two sections share too little fine structure.
    - ``crop_ncc``: zero-mean normalized cross-correlation of the raw crops. It measures
      image similarity, so brightness gradients, debris or folds lower it even when the
      tracing is perfect. ``crop_ncc_detrended`` removes slow gradients first.
    - ``crop_ssim``: structural similarity index.

    If the reference was stored with the opposite contrast polarity it is inverted first
    (``crop_polarity_flipped``), so a polarity change is not mistaken for a tracing failure.
    """
    ref = _gray(reference_crop)
    cur = _gray(current_crop)
    if ref is None or cur is None or ref.size == 0 or cur.size == 0:
        return {}
    if cur.shape != ref.shape:
        cur = cv2.resize(cur, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    ref_f = ref.astype(np.float32)
    cur_f = cur.astype(np.float32)
    # Decide polarity on detrended structure: a dark charging band can make the raw NCC
    # negative between two correctly matched, same-polarity crops.
    ncc_detrended = _ncc(_detrend(ref_f), _detrend(cur_f))
    flipped = False
    if math.isfinite(ncc_detrended) and ncc_detrended < 0:
        # Inverting the reference exactly negates its correlation with the current crop.
        top = float(np.iinfo(ref.dtype).max) if np.issubdtype(ref.dtype, np.integer) else float(ref_f.max())
        ref_f, ncc_detrended, flipped = top - ref_f, -ncc_detrended, True
    result = {
        "crop_ncc": _ncc(ref_f, cur_f),
        "crop_ncc_detrended": ncc_detrended,
        "crop_polarity_flipped": flipped,
    }
    try:
        from skimage.metrics import structural_similarity

        data_range = float(max(ref_f.max(), cur_f.max()) - min(ref_f.min(), cur_f.min())) or 1.0
        result["crop_ssim"] = float(structural_similarity(ref_f, cur_f, data_range=data_range))
    except Exception:
        pass
    if min(ref_f.shape) >= 16:
        angle, dx, dy, response = _rigid_residual(ref_f, cur_f)
        shift = math.hypot(dx, dy)
        result.update(
            {
                # cur was rotated by ``angle`` to align, so it sits at -angle relative to ref.
                "residual_rotation_deg": -angle,
                "residual_dx_px": dx,
                "residual_dy_px": dy,
                "residual_shift_px": shift,
                "phase_response": response,
                "residual_reliable": bool(response >= RESIDUAL_MIN_RESPONSE),
            }
        )
        if um_per_px:
            result["residual_shift_um"] = float(shift * float(um_per_px))
    return result


def roi_geometry_metrics(jsons, overview_fov_um, overview_shape) -> dict:
    """ROI centre (um from the overview centre; x right, y up) and rotation."""
    try:
        item = jsons[0] if not isinstance(jsons, np.ndarray) else jsons.item(0)
        rect = item["Rectangle"]
        h, w = overview_shape[:2]
        fov_x = float(overview_fov_um)
        fov_y = fov_x * float(h) / float(w)
        return {
            "center_x_um": float(rect["Offset"]["X"]["Value"]) * fov_x,
            "center_y_um": float(rect["Offset"]["Y"]["Value"]) * fov_y,
            "width_um": float(rect["Width"]["Value"]) * fov_x,
            "height_um": float(rect["Height"]["Value"]) * fov_y,
            "rotation_deg": float(rect["Rotation"]["Value"]) % 360.0,
        }
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Stitch metrics
# ---------------------------------------------------------------------------

def _finite(values):
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def _mean(values):
    values = _finite(values)
    return statistics.fmean(values) if values else None


def _median(values):
    values = _finite(values)
    return statistics.median(values) if values else None


def _max(values):
    values = _finite(values)
    return max(values) if values else None


def _min(values):
    values = _finite(values)
    return min(values) if values else None


def _parse_time(value):
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def seconds_between(start, end):
    a, b = _parse_time(start), _parse_time(end)
    return (b - a).total_seconds() if a and b else None


def stitch_metrics_from_report(report: dict) -> dict:
    """Summarize a stitch report (``stitched/section_NNNNN.tif.json``) for one section.

    Pairs are tile-to-tile registrations. ``correction`` is how far feature registration
    moved a tile away from its stage-reported position, ``inlier_error`` is the spread of
    the agreeing feature matches, and ``seam_ncc`` is the overlap correlation of the two
    tiles at the stage-only (nominal) and final placements.
    """
    registration = report.get("registration") or {}
    pairs = registration.get("pairs") or []
    accepted = [p for p in pairs if p.get("status") == "accepted"]
    corrections = [
        math.hypot(*p["correction_px"][:2]) for p in accepted if p.get("correction_px")
    ]
    ppu_x = report.get("pixels_per_um_x")
    ppu_y = report.get("pixels_per_um_y")
    ppu = None
    if ppu_x and ppu_y:
        ppu = 0.5 * (float(ppu_x) + float(ppu_y))
    attempted = int(registration.get("attempted_pairs", len(pairs)) or 0)
    n_accepted = int(registration.get("accepted_pairs", len(accepted)) or 0)
    out = {
        "status": report.get("status"),
        "registration": registration.get("mode"),
        "pairs_attempted": attempted,
        "pairs_accepted": n_accepted,
        "acceptance_rate": (n_accepted / attempted) if attempted else None,
        "matches_min": _min(p.get("accepted_matches") for p in accepted),
        "matches_median": _median(p.get("accepted_matches") for p in accepted),
        "inlier_error_px_median": _median(p.get("median_inlier_error_px") for p in accepted),
        "inlier_error_px_max": _max(p.get("median_inlier_error_px") for p in accepted),
        "correction_px_mean": _mean(corrections),
        "correction_px_max": _max(corrections),
        "seam_ncc_nominal_mean": _mean(p.get("seam_ncc_nominal") for p in pairs),
        "seam_ncc_mean": _mean(p.get("seam_ncc_final") for p in pairs),
        "seam_ncc_min": _min(p.get("seam_ncc_final") for p in pairs),
        "time_s": seconds_between(report.get("created"), report.get("completed")),
        "tile_count": report.get("tile_count"),
    }
    if ppu:
        out["correction_um_mean"] = out["correction_px_mean"] / ppu if out["correction_px_mean"] is not None else None
        out["correction_um_max"] = out["correction_px_max"] / ppu if out["correction_px_max"] is not None else None
    return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as stream:
            value = json.load(stream)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _section_manifests(project_root) -> dict[int, dict]:
    root = Path(project_root)
    folder = root / "state" / "sections"
    if not folder.exists():
        folder = root / "sections"  # legacy flat project
    manifests = {}
    for path in folder.glob("section_*.json"):
        match = re.match(r"section_(\d+)\.json$", path.name, re.IGNORECASE)
        value = _read_json(path) if match else None
        if value is not None:
            manifests[int(match.group(1))] = value
    return manifests


def _signed_angle(delta):
    return (float(delta) + 180.0) % 360.0 - 180.0


def _tile_summary(tile_manifest: dict | None, tile_records: dict[int, dict]) -> dict:
    out = {}
    tiles = (tile_manifest or {}).get("tiles") or []
    if tiles:
        out["tile_count"] = len(tiles)
        out["tile_stage_error_um_mean"] = _mean(t.get("stage_error_um") for t in tiles)
        out["tile_stage_error_um_max"] = _max(t.get("stage_error_um") for t in tiles)
        out["tile_time_s_mean"] = _mean(
            seconds_between(t.get("move_requested_at"), t.get("saved_at")) for t in tiles
        )
    if tile_records:
        values = list(tile_records.values())
        lapvar = _finite(v.get("focus_lapvar") for v in values if v.get("focus_lapvar") is not None)
        out.setdefault("tile_count", len(values))
        out["tile_focus_lapvar_mean"] = _mean(lapvar)
        out["tile_focus_lapvar_min"] = _min(lapvar)
        if len(lapvar) >= 2 and statistics.fmean(lapvar) > 0:
            out["tile_focus_lapvar_cv"] = statistics.pstdev(lapvar) / statistics.fmean(lapvar)
        out["tile_focus_lapvar_norm_mean"] = _mean(v.get("focus_lapvar_norm") for v in values)
        out["tile_focus_lapvar_norm_min"] = _min(v.get("focus_lapvar_norm") for v in values)
        out["tile_focus_brenner_norm_mean"] = _mean(v.get("focus_brenner_norm") for v in values)
        out["tile_intensity_mean"] = _mean(v.get("intensity_mean") for v in values)
        out["tile_contrast_std_mean"] = _mean(v.get("contrast_std") for v in values)
        out["tile_content_fraction_mean"] = _mean(v.get("content_fraction") for v in values)
    return {k: v for k, v in out.items() if v is not None}


def build_rows(project_root) -> list[dict]:
    root = Path(project_root)
    manifests = _section_manifests(root)
    merged: dict[int, dict[str, dict]] = {}
    tiles: dict[int, dict[int, dict]] = {}
    for rec in load_records(root):
        number = int(rec["section_number"])
        stage = str(rec["stage"])
        fields = {
            k: v for k, v in rec.items()
            if k not in ("schema_version", "timestamp", "section_number", "stage")
        }
        if stage == "tile":
            idx = int(fields.get("tile_index", -1))
            tiles.setdefault(number, {}).setdefault(idx, {}).update(fields)
        else:
            merged.setdefault(number, {}).setdefault(stage, {}).update(fields)

    rows = []
    for number in sorted(set(manifests) | set(merged) | set(tiles)):
        if number < 1:
            continue
        manifest = manifests.get(number, {})
        row = {
            "section": number,
            "status": manifest.get("status"),
            "status_detail": manifest.get("error") or manifest.get("reason"),
            "prepared_at": manifest.get("prepared_at"),
            "completed_at": manifest.get("completed_at"),
            "acquisition_min": None,
        }
        seconds = seconds_between(manifest.get("prepared_at"), manifest.get("completed_at"))
        if seconds is not None:
            row["acquisition_min"] = seconds / 60.0
        stages = merged.get(number, {})
        for stage, fields in stages.items():
            prefix = STAGE_PREFIX.get(stage, stage + "_")
            for key, value in fields.items():
                if isinstance(value, (dict, list)):
                    continue
                row[prefix + key] = value

        if "stitch" not in stages:
            report = _read_json(root / "stitched" / f"section_{number:05d}.tif.json")
            if report and report.get("status") == "complete":
                for key, value in stitch_metrics_from_report(report).items():
                    row["stitch_" + key] = value

        tile_manifest = None
        if manifest.get("tile_manifest_path"):
            tile_manifest = _read_json(manifest["tile_manifest_path"])
        if tile_manifest is None:
            tile_manifest = _read_json(root / "Aquired_ROI" / f"section_{number:05d}" / "tile_manifest.json")
        row.update(_tile_summary(tile_manifest, tiles.get(number, {})))
        rows.append(row)

    # Section-to-section quantities. The ROI is always traced from the last section that
    # has one, so shifts are measured against that section, skipping failed ones.
    last_completed = None
    last_traced = None
    for row in rows:
        finished = _parse_time(row.get("completed_at"))
        if last_completed is not None and finished is not None:
            row["cycle_min"] = (finished - last_completed).total_seconds() / 60.0
        if finished is not None:
            last_completed = finished
        if row.get("roi_center_x_um") is None or row.get("roi_center_y_um") is None:
            continue
        if last_traced is not None:
            row["roi_center_shift_um"] = math.hypot(
                float(row["roi_center_x_um"]) - float(last_traced["roi_center_x_um"]),
                float(row["roi_center_y_um"]) - float(last_traced["roi_center_y_um"]),
            )
            if row.get("roi_rotation_deg") is not None and last_traced.get("roi_rotation_deg") is not None:
                # A snake-row turn rotates the whole section by ~180 deg; that is expected
                # and recorded separately, so the change is reported modulo 180 deg.
                change = _signed_angle(
                    float(row["roi_rotation_deg"]) - float(last_traced["roi_rotation_deg"])
                )
                row["roi_row_turned_180"] = abs(change) > 90.0
                row["roi_rotation_change_deg"] = _signed_angle(change - 180.0) if abs(change) > 90.0 else change
        last_traced = row
    return rows


def write_csv(project_root, rows=None) -> Path:
    """Rebuild ``section_metrics.csv``. Raises OSError if it cannot be replaced (open in Excel)."""
    rows = build_rows(project_root) if rows is None else rows
    extra = sorted({key for row in rows for key in row} - set(CSV_COLUMNS))
    columns = CSV_COLUMNS + extra
    path = csv_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (f"{value:.6g}" if isinstance(value, float) else value)
                    for key, value in row.items()
                    if value is not None
                }
            )
    try:
        os.replace(temporary, path)
    except OSError:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise
    return path


def refresh_csv(project_root, logger=None) -> Path | None:
    """Best-effort CSV rebuild for the live program; logs instead of raising."""
    try:
        return write_csv(project_root)
    except Exception as exc:
        if logger is not None:
            logger.log(
                f"Could not rebuild {csv_path(project_root)} ({exc}); the JSONL records are "
                "intact. Close the CSV if it is open in another program; it is rebuilt at the "
                "next section or with 'python section_metrics.py'.",
                level="WARN",
            )
        return None


# ---------------------------------------------------------------------------
# Quick-look figure
# ---------------------------------------------------------------------------

def _reliable(row):
    """Residual measurement had a real correlation peak (older records lack the flag)."""
    flag = row.get("roi_residual_reliable")
    if flag is None or flag == "":
        response = _as_float(row.get("roi_phase_response"))
        return response is not None and response >= RESIDUAL_MIN_RESPONSE
    return str(flag).lower() in ("true", "1")


def _af_success(row):
    status = row.get("af_status")
    return None if not status else (100.0 if status == "success" else 0.0)


# (key or value function, title, row filter, mode). mode "points" draws dots + running
# median; "rate" draws only the running mean of a 0/100 series (a success percentage).
PLOT_PANELS = [
    ("roi_residual_shift_um", "ROI tracing: residual shift vs previous section (µm)", _reliable, "points"),
    ("roi_residual_rotation_deg", "ROI tracing: residual rotation (deg)", _reliable, "points"),
    ("roi_inliers", "ROI tracing: RANSAC inliers (dashed: acceptance minimum)", None, "points"),
    (_af_success, "Autofocus: instrument reports success, % (running, 20 sections)", None, "rate"),
    ("af_duration_s", "Autofocus duration (s)", None, "points"),
    ("tile_focus_lapvar_norm_mean", "Tile sharpness (normalized Laplacian variance)", None, "points"),
    ("tile_stage_error_um_max", "Tile stage error, max (µm)", None, "points"),
    ("stitch_inlier_error_px_median", "Stitch: pair inlier error, median (px)", None, "points"),
    ("stitch_correction_um_max", "Stitch: correction from stage position, max (µm)", None, "points"),
    ("stitch_seam_ncc_mean", "Stitch: seam overlap NCC", None, "points"),
]


def _as_float(value):
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def write_plot(project_root, rows=None) -> Path | None:
    """Small-multiple trend figure: one panel per metric, sections on the x axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = build_rows(project_root) if rows is None else rows
    panels = []
    for key, title, keep, mode in PLOT_PANELS:
        value = key if callable(key) else (lambda r, k=key: _as_float(r.get(k)))
        points = [(r["section"], value(r)) for r in rows if keep is None or keep(r)]
        points = [(x, y) for x, y in points if y is not None]
        if len(points) >= 3:
            panels.append((key, title, points, mode))
    if not panels:
        return None
    unreliable = [
        r["section"] for r in rows
        if r.get("roi_residual_shift_um") not in (None, "") and not _reliable(r)
    ]
    params = _read_json(Path(project_root) / "params.json") or {}
    min_inliers = _as_float(params.get("match_min_inliers")) or 8.0
    first, last = rows[0]["section"], rows[-1]["section"]
    pad = max(1.0, 0.01 * (last - first))

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    point_color, trend_color, fail_color = "#86b6ef", "#184f95", "#d03b3b"
    failed = [r["section"] for r in rows if r.get("status") in ("failed", "skipped")]

    cols = 3
    nrows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(5.2 * cols, 2.9 * nrows), squeeze=False)
    fig.patch.set_facecolor(surface)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax, (key, title, points, mode) in zip(axes.ravel(), panels):
        xs = np.array([p[0] for p in points], dtype=float)
        ys = np.array([p[1] for p in points], dtype=float)
        ax.set_facecolor(surface)
        if mode == "rate":
            half = 10
            rate = np.array([np.mean(ys[max(0, i - half): i + half]) for i in range(len(ys))])
            ax.plot(xs, rate, color=trend_color, linewidth=2, zorder=3)
            ax.set_ylim(0, 100)
        else:
            ax.scatter(xs, ys, s=10, color=point_color, linewidths=0, zorder=2)
            if len(ys) >= 5:
                window = max(5, len(ys) // 25) | 1
                half = window // 2
                trend = np.array([np.median(ys[max(0, i - half): i + half + 1]) for i in range(len(ys))])
                ax.plot(xs, trend, color=trend_color, linewidth=2, zorder=3)
        if key == "roi_inliers":
            ax.axhline(min_inliers, color=muted, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            ax.set_ylim(bottom=0)
        for section in failed:
            ax.axvline(section, color=fail_color, linewidth=0.8, alpha=0.5, zorder=1)
        ax.set_xlim(first - pad, last + pad)
        ax.set_title(title, fontsize=9.5, color=ink, loc="left")
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
        ax.set_xlabel("Section", fontsize=8, color=muted)
    caption = "Dots: per section. Line: running median."
    if failed:
        caption += " Red lines: failed or skipped sections."
    if unreliable:
        listed = ", ".join(str(s) for s in unreliable[:12]) + (" ..." if len(unreliable) > 12 else "")
        caption += (
            f" Residual panels omit {len(unreliable)} section(s) with no correlation peak "
            f"(phase response < {RESIDUAL_MIN_RESPONSE}): {listed}."
        )
    fig.text(0.01, 0.005, caption, fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path = metrics_folder(project_root) / PLOT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Backfill for sections acquired before live metrics existed
# ---------------------------------------------------------------------------

_LINE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] \[(\w+)\] (.*)$")
_RE = {
    "parsed": re.compile(r"Parsed previous_state='([^']*)', state_status='([^']*)'"),
    "fovo": re.compile(r"FOVO=([\d.]+) um"),
    "polarity_written": re.compile(
        r"Writing overview: .*?section=(\d+),(?:.*polarity=(inverted from grab|as grabbed))?"
    ),
    "exposure": re.compile(
        r"Overview exposure: mean=[\d.]+ \(previous [\d.]+, ratio ([\d.]+)\), 1-99% "
        r"range=[\d.]+ \(previous [\d.]+, ratio ([\d.]+)\)"
    ),
    "attempt": re.compile(r"Match attempt (\d+)/(\d+) using metadata_overview_(\d+)"),
    "pass": re.compile(r"Match pass: 180 deg pre-rotation (on|off)"),
    "descriptors": re.compile(r"Number of descriptors in template: \((\d+), \d+\) and in overview: \((\d+), \d+\)"),
    "features": re.compile(r"^Features \[(\d+)\]\[(\d+)\]"),
    "matches": re.compile(r"^Matches \[(\d+)\] via"),
    "accepted_pass": re.compile(
        r"Accepted match: 180 deg pre-rotation (on|off), (\d+) inliers \(ratio ([\d.]+)\)"
    ),
    "rotation_search": re.compile(r"phase-correlation response=([\d.]+)"),
    "rotation_search_ok": re.compile(r"Rotation search ROI: rotation=[\d.-]+ deg, good_match=True"),
    "accepted_from": re.compile(r"Accepted match from metadata_overview_(\d+)"),
    "all_failed": re.compile(r"All lookback match attempts failed"),
    "manifest": re.compile(r"Section manifest: project=[^,]*, section=(\d+), status=(\w+)"),
    "af_issue": re.compile(r"^Issuing autofocus command"),
    "as_issue": re.compile(r"^Issuing AutoStig"),
}


def _parse_log_ts(text):
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def parse_log_metrics(log_path) -> dict[int, dict[str, dict]]:
    """Reconstruct ROI-tracing and AF/AS records per section from ``logs.txt``."""
    out: dict[int, dict[str, dict]] = {}
    pending: dict = {}
    current_pass = None
    current_section = None
    writing_section = None
    issued = {}
    try:
        stream = open(log_path, "r", encoding="utf-8", errors="replace")
    except OSError:
        return out
    with stream:
        for raw in stream:
            m = _LINE.match(raw.rstrip("\n"))
            if not m:
                continue
            ts, msg = _parse_log_ts(m.group(1)), m.group(3)

            hit = _RE["parsed"].search(msg)
            if hit:
                state, status = hit.group(1), hit.group(2)
                kind = {"AutoFocus": "autofocus", "AutoStig": "autostig"}.get(state)
                if kind and current_section is not None:
                    rec = out.setdefault(current_section, {}).setdefault(kind, {"attempts": 0})
                    rec["attempts"] += 1
                    rec["status"] = "success" if "success" in status.lower() else (
                        "failed" if "fail" in status.lower() else status
                    )
                    start = issued.pop(kind, None)
                    if start and ts:
                        rec["duration_s"] = (ts - start).total_seconds()
                continue
            if _RE["af_issue"].search(msg):
                issued["autofocus"] = ts
                continue
            if _RE["as_issue"].search(msg):
                issued["autostig"] = ts
                continue
            hit = _RE["fovo"].search(msg)
            if hit:
                pending["_fovo"] = float(hit.group(1))
                continue
            hit = _RE["polarity_written"].search(msg)
            if hit:
                writing_section = int(hit.group(1))
                fovo = pending.get("_fovo")
                pending = {"_fovo": fovo, "_passes": {}, "_start": None}
                if hit.group(2):
                    pending["overview_inverted"] = hit.group(2).startswith("inverted")
                current_pass = None
                continue
            hit = _RE["exposure"].search(msg)
            if hit:
                pending["exposure_mean_ratio"] = float(hit.group(1))
                pending["exposure_range_ratio"] = float(hit.group(2))
                continue
            hit = _RE["attempt"].search(msg)
            if hit:
                # Older logs have no "Match pass" lines: one unflipped pass per attempt.
                current_pass = "off"
                pending["_passes"] = {"off": {}}
                pending.pop("_accepted", None)
                pending["lookback_depth"] = int(hit.group(1)) - 1
                pending["reference_section"] = int(hit.group(3))
                if pending.get("_start") is None:
                    pending["_start"] = ts
                continue
            hit = _RE["pass"].search(msg)
            if hit:
                current_pass = hit.group(1)
                pending.setdefault("_passes", {})[current_pass] = {}
                continue
            hit = _RE["descriptors"].search(msg)
            if hit and current_pass is not None:
                pending["_passes"][current_pass].update(
                    {"keypoints_template": int(hit.group(1)), "keypoints_overview": int(hit.group(2))}
                )
                continue
            hit = _RE["features"].search(msg)
            if hit and current_pass is not None:
                pending["_passes"][current_pass].setdefault("keypoints_template", int(hit.group(1)))
                pending["_passes"][current_pass].setdefault("keypoints_overview", int(hit.group(2)))
                continue
            hit = _RE["matches"].search(msg)
            if hit and current_pass is not None:
                pending["_passes"][current_pass]["matches"] = int(hit.group(1))
                continue
            hit = _RE["accepted_pass"].search(msg)
            if hit:
                flip = hit.group(1)
                pending["_accepted"] = {
                    **pending.get("_passes", {}).get(flip, {}),
                    "flip_180": flip == "on",
                    "inliers": int(hit.group(2)),
                    "inlier_ratio": float(hit.group(3)),
                    "method": "descriptor",
                }
                continue
            hit = _RE["rotation_search"].search(msg)
            if hit:
                pending["_phase_response"] = float(hit.group(1))
                continue
            if _RE["rotation_search_ok"].search(msg):
                pending["_rotation_ok"] = True
                continue
            hit = _RE["accepted_from"].search(msg)
            if hit:
                accepted = pending.get("_accepted")
                if accepted is None and pending.get("_rotation_ok"):
                    accepted = {"method": "rotation_search",
                                "phase_response": pending.get("_phase_response")}
                elif accepted is None and pending.get("_passes"):
                    # Older logs have no per-pass acceptance summary; use the last pass.
                    accepted = {**list(pending["_passes"].values())[-1], "method": "descriptor",
                                "flip_180": current_pass == "on"}
                pending["_final"] = {**(accepted or {}), "status": "accepted",
                                     "reference_section": int(hit.group(1))}
                if pending.get("_start") and ts:
                    pending["_final"]["match_time_s"] = (ts - pending["_start"]).total_seconds()
                continue
            if _RE["all_failed"].search(msg) and writing_section is not None:
                pending["_final"] = {"status": "failed"}
                continue
            hit = _RE["manifest"].search(msg)
            if hit:
                number, status = int(hit.group(1)), hit.group(2)
                if status == "prepared":
                    current_section = number
                    issued.clear()
                if number == writing_section and status in ("prepared", "skipped", "failed"):
                    final = pending.get("_final")
                    if final is None and status == "prepared":
                        final = {"status": "manual_selection", "method": "manual"}
                    if final is not None:
                        rec = {k: v for k, v in final.items() if v is not None}
                        for key in ("overview_inverted", "exposure_mean_ratio",
                                    "exposure_range_ratio", "lookback_depth"):
                            if key in pending and rec.get("status") == "accepted":
                                rec[key] = pending[key]
                        if rec.get("status") != "accepted" and "overview_inverted" in pending:
                            rec["overview_inverted"] = pending["overview_inverted"]
                        if pending.get("_fovo"):
                            rec["_fovo"] = pending["_fovo"]
                        out.setdefault(number, {})["roi_tracking"] = rec
                    writing_section = None
    return out


def _resolve_path(path_text, root: Path, folder: str) -> Path:
    """Stored paths may come from another checkout; fall back to the project folder."""
    path = Path(str(path_text))
    if path.exists():
        return path
    return root / folder / path.name


def roi_crop_metrics_for_section(root: Path, number: int, reference: int | None, fovo: float | None) -> dict:
    meta_dir = root / "templates_and_metadata"
    meta = meta_dir / f"metadata_overview_{number}.tif.npz"
    out = {}
    try:
        data = np.load(meta, allow_pickle=True)
    except Exception:
        return out
    image_path = _resolve_path(data["image_path"].item(), root, "overview_images")
    shape = None
    try:
        from PIL import Image

        with Image.open(image_path) as overview:  # header only; pixels are not decoded
            shape = (overview.height, overview.width)
    except Exception:
        pass
    if shape is not None and fovo:
        out.update(roi_geometry_metrics(data["jsons"], fovo, shape))
    if reference:
        cur = cv2.imread(str(meta_dir / f"cropped_overview_{number}.tif"), cv2.IMREAD_GRAYSCALE)
        ref = cv2.imread(str(meta_dir / f"cropped_overview_{reference}.tif"), cv2.IMREAD_GRAYSCALE)
        if cur is not None and ref is not None:
            um_per_px = (fovo / shape[1]) if (shape is not None and fovo) else None
            out.update(roi_alignment_metrics(ref, cur, um_per_px))
    return out


def backfill(project_root, tile_focus=False, force=False, log=print) -> dict:
    """Add records for sections that have none yet; returns counts per stage."""
    root = Path(project_root)
    existing = {(int(r["section_number"]), str(r["stage"])) for r in load_records(root)}
    existing_tiles = {
        (int(r["section_number"]), int(r.get("tile_index", -1)))
        for r in load_records(root) if r.get("stage") == "tile"
    }
    manifests = _section_manifests(root)
    params = _read_json(root / "params.json") or {}
    default_fovo = _as_float(params.get("overview_fov"))
    counts = {"roi_tracking": 0, "autofocus": 0, "autostig": 0, "tile": 0, "stitch": 0}

    log_metrics = parse_log_metrics(root / "logs" / "logs.txt")
    for number in sorted(set(manifests) | set(log_metrics)):
        if number < 1:
            continue
        stages = log_metrics.get(number, {})
        roi = dict(stages.get("roi_tracking", {}))
        fovo = roi.pop("_fovo", None) or default_fovo
        if force or (number, "roi_tracking") not in existing:
            if roi or (root / "templates_and_metadata" / f"metadata_overview_{number}.tif.npz").exists():
                reference = roi.get("reference_section") if roi.get("status") == "accepted" else None
                roi.update(roi_crop_metrics_for_section(root, number, reference, fovo))
                if roi:
                    record(root, number, "roi_tracking", source="backfill", **roi)
                    counts["roi_tracking"] += 1
        for kind in ("autofocus", "autostig"):
            if kind in stages and (force or (number, kind) not in existing):
                record(root, number, kind, source="backfill", **stages[kind])
                counts[kind] += 1
        if force or (number, "stitch") not in existing:
            report = _read_json(root / "stitched" / f"section_{number:05d}.tif.json")
            if report and report.get("status") == "complete":
                record(root, number, "stitch", source="backfill", **stitch_metrics_from_report(report))
                counts["stitch"] += 1

    if tile_focus:
        for number in sorted(manifests):
            manifest_path = manifests[number].get("tile_manifest_path")
            tile_manifest = _read_json(manifest_path) if manifest_path else None
            if tile_manifest is None:
                tile_manifest = _read_json(root / "Aquired_ROI" / f"section_{number:05d}" / "tile_manifest.json")
            for tile in (tile_manifest or {}).get("tiles") or []:
                idx = int(tile.get("tile_index", -1))
                if not force and (number, idx) in existing_tiles:
                    continue
                if not tile.get("image_path"):
                    continue
                path = _resolve_path(tile["image_path"], root, f"Aquired_ROI/section_{number:05d}")
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    continue
                fields = focus_metrics(image)
                record(root, number, "tile", source="backfill", tile_index=idx,
                       row=tile.get("row"), col=tile.get("col"), **fields)
                counts["tile"] += 1
            log(f"  section {number}: tile focus measured")
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def resolve_project_root(spec: str | None) -> Path:
    if spec:
        candidate = Path(spec)
        if candidate.is_dir() and (candidate / "project.json").exists():
            return candidate.resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_management import ProjectManager

    manager = ProjectManager()
    if not spec:
        return manager.active().root
    for project in manager.list_projects():
        if spec in (project.project_id, project.name):
            return project.root
    raise SystemExit(f"No project matches '{spec}'. Give a project id, name, or folder.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--project", help="Project id, name, or folder (default: active project)")
    parser.add_argument("--backfill", action="store_true",
                        help="Reconstruct metrics for sections that have no records yet")
    parser.add_argument("--tile-focus", action="store_true",
                        help="With --backfill: measure sharpness of existing tiles (slow)")
    parser.add_argument("--force", action="store_true",
                        help="With --backfill: add records even where some already exist")
    parser.add_argument("--plot", action="store_true", help="Also write section_metrics.png")
    args = parser.parse_args(argv)

    root = resolve_project_root(args.project)
    print(f"Project: {root}")
    if args.backfill:
        counts = backfill(root, tile_focus=args.tile_focus, force=args.force)
        print("Backfilled records: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    rows = build_rows(root)
    path = write_csv(root, rows)
    print(f"Wrote {len(rows)} sections to {path}")
    if args.plot:
        plot_path = write_plot(root, rows)
        print(f"Wrote {plot_path}" if plot_path else "No metrics to plot yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
