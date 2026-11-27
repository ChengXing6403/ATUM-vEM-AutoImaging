"""Position-aware stitching for raw, equally rotated microscope tiles.

Stage coordinates remain the bounded placement prior. Optional SIFT or FAST
feature registration can refine translation inside expected, half-tile, or
full-tile search regions, while geometry masks prevent rotated black filler
from overwriting valid image data.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback

import cv2
import numpy as np

from stitch_registration import (
    OVERLAP_MODES,
    REGISTRATION_MODES,
    normalize_placements,
    refine_placements,
)


MASK_INSET_SWEEP_PX = (10, 25, 50, 100, 200)

try:
    import tifffile
except ImportError:  # pragma: no cover - reported clearly by the CLI
    tifffile = None


def _now() -> str:
    return datetime.now().isoformat()


def resolve_registration_mode(
    requested: str | None, *, mask_inset_sweep: bool = False
) -> str:
    """Apply the current operational CLI registration default."""
    if requested:
        return str(requested).strip().lower()
    return "sift"


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("tiles"), list):
        raise ValueError(f"Invalid tile manifest: {path}")
    if not manifest["tiles"]:
        raise ValueError("The manifest contains no tiles")
    return manifest


def _resolve_tile_path(manifest_path: Path, tile: dict) -> Path:
    raw = tile.get("image_path")
    if not raw:
        raise ValueError(f"Tile {tile.get('tile_index')} has no image_path")
    path = Path(str(raw))
    if not path.is_absolute():
        path = manifest_path.parent / path
    if not path.exists():
        # Manifests may move with a recoverable project copy.  The tile filename
        # remains authoritative inside the section folder.
        sibling = manifest_path.parent / Path(str(raw)).name
        if sibling.exists():
            path = sibling
    if not path.exists():
        raise FileNotFoundError(f"Missing tile image: {path}")
    return path.resolve()


def _tile_center_um(tile: dict, use_actual: bool) -> tuple[float, float, str]:
    ax = tile.get("actual_stage_x_m")
    ay = tile.get("actual_stage_y_m")
    if use_actual:
        return float(ax) * 1e6, float(ay) * 1e6, "actual"
    return float(tile["stage_x_m"]) * 1e6, float(tile["stage_y_m"]) * 1e6, "target"


def _aabb_um(tile: dict) -> tuple[float, float]:
    width = abs(float(tile["tile_w_um"]))
    height = abs(float(tile["tile_h_um"]))
    angle = math.radians(float(tile.get("tile_rot_deg", 0.0)))
    c, s = abs(math.cos(angle)), abs(math.sin(angle))
    return max(1e-9, width * c + height * s), max(1e-9, width * s + height * c)


def _inspect_image(path: Path) -> tuple[tuple[int, ...], np.dtype, int]:
    """Read raster metadata without retaining the full tile in memory."""
    if tifffile is not None and path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(str(path)) as tif:
            series = tif.series[0]
            shape = tuple(int(value) for value in series.shape)
            dtype = np.dtype(series.dtype)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"OpenCV could not read {path}")
        shape = tuple(int(value) for value in image.shape)
        dtype = image.dtype
        del image
    if len(shape) not in (2, 3):
        raise ValueError(f"Unsupported tile shape {shape} for {path}")
    channels = 1 if len(shape) == 2 else int(shape[2])
    return shape, np.dtype(dtype), channels


def inspect_manifest(manifest_path: str | Path) -> tuple[dict, list[dict], dict]:
    manifest_path = Path(manifest_path).resolve()
    manifest = _load_manifest(manifest_path)
    loaded = []
    indices = set()
    rotations = []
    scales_x, scales_y = [], []
    dtype = None
    channels = None
    use_actual_centers = all(
        tile.get("actual_stage_x_m") is not None
        and tile.get("actual_stage_y_m") is not None
        for tile in manifest["tiles"]
    )

    for tile in manifest["tiles"]:
        index = int(tile.get("tile_index", -1))
        if index < 0 or index in indices:
            raise ValueError(f"Invalid or duplicate tile_index={index}")
        indices.add(index)
        path = _resolve_tile_path(manifest_path, tile)
        image_shape, image_dtype, current_channels = _inspect_image(path)
        if dtype is None:
            dtype, channels = image_dtype, current_channels
        if image_dtype != dtype or current_channels != channels:
            raise ValueError("All tiles must have the same dtype and channel count")
        aabb_w, aabb_h = _aabb_um(tile)
        scales_x.append(image_shape[1] / aabb_w)
        scales_y.append(image_shape[0] / aabb_h)
        rotations.append(float(tile.get("tile_rot_deg", 0.0)) % 360.0)
        center_x, center_y, center_source = _tile_center_um(tile, use_actual_centers)
        loaded.append(
            {
                "tile": tile,
                "path": path,
                "image_shape": image_shape,
                "center_x_um": center_x,
                "center_y_um": center_y,
                "center_source": center_source,
            }
        )

    reference_rotation = rotations[0]
    if any(abs(((value - reference_rotation + 180.0) % 360.0) - 180.0) > 1e-6 for value in rotations[1:]):
        raise ValueError(f"Tiles do not share one acquisition angle: {rotations}")

    px_per_um_x = float(np.median(scales_x))
    px_per_um_y = float(np.median(scales_y))
    if not np.isfinite([px_per_um_x, px_per_um_y]).all() or min(px_per_um_x, px_per_um_y) <= 0:
        raise ValueError("Could not determine a valid pixel scale")

    facts = {
        "dtype": str(np.dtype(dtype)),
        "channels": channels,
        "rotation_deg": reference_rotation,
        "pixels_per_um_x": px_per_um_x,
        "pixels_per_um_y": px_per_um_y,
        "tile_count": len(loaded),
        "center_source": "actual" if use_actual_centers else "target",
    }
    return manifest, loaded, facts


def _placement(loaded: list[dict], px_x: float, px_y: float, scale: float) -> tuple[list[dict], int, int]:
    px_x *= scale
    px_y *= scale
    min_x = min(item["center_x_um"] - 0.5 * item["image_shape"][1] / (px_x / scale) for item in loaded)
    max_y = max(item["center_y_um"] + 0.5 * item["image_shape"][0] / (px_y / scale) for item in loaded)
    max_x = max(item["center_x_um"] + 0.5 * item["image_shape"][1] / (px_x / scale) for item in loaded)
    min_y = min(item["center_y_um"] - 0.5 * item["image_shape"][0] / (px_y / scale) for item in loaded)
    width = max(1, int(math.ceil((max_x - min_x) * px_x)))
    height = max(1, int(math.ceil((max_y - min_y) * px_y)))

    result = []
    for item in loaded:
        image_shape = item["image_shape"]
        target_w = max(1, int(round(image_shape[1] * scale)))
        target_h = max(1, int(round(image_shape[0] * scale)))
        x0 = int(round((item["center_x_um"] - min_x) * px_x - 0.5 * target_w))
        y0 = int(round((max_y - item["center_y_um"]) * px_y - 0.5 * target_h))
        result.append({**item, "x0": x0, "y0": y0, "target_w": target_w, "target_h": target_h})
    return result, width, height


def _geometry_mask(
    tile: dict,
    width: int,
    height: int,
    px_x: float,
    px_y: float,
    scale: float,
    inset_px: float = 0.0,
) -> np.ndarray:
    """Return a rotated validity polygon inset along every local tile edge."""
    scaled_inset = max(0.0, float(inset_px)) * scale
    content_w = abs(float(tile["tile_w_um"])) * px_x * scale - 2.0 * scaled_inset
    content_h = abs(float(tile["tile_h_um"])) * px_y * scale - 2.0 * scaled_inset
    if content_w <= 1.0 or content_h <= 1.0:
        raise ValueError(
            f"Geometry-mask inset {inset_px}px removes tile {tile.get('tile_index')}; "
            f"remaining local size would be {content_w:.2f}x{content_h:.2f}px"
        )
    angle_screen = -float(tile.get("tile_rot_deg", 0.0))
    points = cv2.boxPoints(((0.5 * width, 0.5 * height), (content_w, content_h), angle_screen))
    mask = np.zeros((height, width), dtype=np.uint8)
    # Fixed-point vertices preserve 1/256-pixel corner precision instead of
    # rounding the polygon to whole pixels before rasterization.
    subpixel_shift = 8
    fixed_points = np.round(points * (1 << subpixel_shift)).astype(np.int32)
    cv2.fillConvexPoly(mask, fixed_points, 255, cv2.LINE_8, subpixel_shift)
    return mask


def _blend_weight(mask: np.ndarray, blend: str) -> np.ndarray:
    if blend in ("average", "priority"):
        return (mask > 0).astype(np.float32)
    # distanceTransform has no finite boundary when the valid mask fills the
    # complete raster. A one-pixel zero border keeps feather weights finite.
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    np.maximum(distance, 1.0, out=distance, where=mask > 0)
    return distance


def _save_mask_qa(
    image: np.ndarray,
    mask: np.ndarray,
    output_path: Path,
    *,
    tile_index: int,
    inset_px: float,
    max_tile_dimension: int = 1400,
) -> dict:
    """Save source/binary-mask QA without modifying the analytical tile."""
    stride = max(1, int(math.ceil(max(image.shape[:2]) / max_tile_dimension)))
    sampled_image = np.asarray(image[::stride, ::stride]).copy()
    sampled_mask = np.asarray(mask[::stride, ::stride]).copy()
    display, mappings = _display_uint8(sampled_image)
    if display.ndim == 2:
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    elif display.shape[2] == 1:
        display = cv2.cvtColor(display[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif display.shape[2] == 4:
        display = cv2.cvtColor(display, cv2.COLOR_BGRA2BGR)

    boundary = display.copy()
    contours, _ = cv2.findContours(sampled_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(boundary, contours, -1, (0, 255, 0), 2)
    retained = display.copy()
    retained[sampled_mask == 0] = (255, 0, 255)
    cv2.drawContours(retained, contours, -1, (0, 255, 0), 2)

    banner_height = 78
    panel = np.zeros(
        (banner_height + display.shape[0], display.shape[1] * 2, 3), dtype=np.uint8
    )
    panel[banner_height:, :display.shape[1]] = boundary
    panel[banner_height:, display.shape[1]:] = retained
    valid_fraction = float(np.count_nonzero(mask)) / float(mask.size)
    cv2.putText(
        panel,
        f"tile {tile_index} | conservative inset={inset_px:g} source px | "
        f"retained={100.0 * valid_fraction:.2f}%",
        (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "left: source + retained boundary | right: magenta discarded, green boundary",
        (12, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), panel, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError(f"Could not save geometry-mask QA image: {output_path}")
    return {
        "tile_index": int(tile_index),
        "path": str(output_path),
        "source_shape": [int(value) for value in image.shape],
        "preview_stride": int(stride),
        "mask_valid_pixels": int(np.count_nonzero(mask)),
        "mask_total_pixels": int(mask.size),
        "mask_valid_fraction": valid_fraction,
        "contrast_mapping": mappings,
    }


def _accumulate(
    placements,
    canvas_shape,
    facts,
    scale,
    blend,
    temporary_dir: Path,
    in_memory: bool,
    *,
    mask_inset_px: float = 0.0,
    save_mask_qa: bool = False,
    mask_qa_folder: Path | None = None,
):
    height, width = canvas_shape
    channels = int(facts["channels"])
    sum_shape = (height, width) if channels == 1 else (height, width, channels)
    if in_memory:
        sums = np.zeros(sum_shape, dtype=np.float32)
        weights = np.zeros((height, width), dtype=np.float32)
    else:
        sums = np.memmap(temporary_dir / "sums.dat", mode="w+", dtype=np.float32, shape=sum_shape)
        weights = np.memmap(temporary_dir / "weights.dat", mode="w+", dtype=np.float32, shape=(height, width))
        sums[:] = 0
        weights[:] = 0

    mask_qa = []
    if save_mask_qa and mask_qa_folder is not None:
        mask_qa_folder.mkdir(parents=True, exist_ok=True)
    ordered_placements = (
        sorted(placements, key=lambda item: int(item["tile"]["tile_index"]))
        if blend == "priority"
        else placements
    )
    for item in ordered_placements:
        image = cv2.imread(str(item["path"]), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"OpenCV could not read {item['path']} during stitching")
        expected_shape = tuple(item["image_shape"])
        if tuple(image.shape) != expected_shape:
            raise ValueError(
                f"Tile shape changed after inspection: {item['path']} was "
                f"{expected_shape}, now {image.shape}"
            )
        if str(image.dtype) != str(facts["dtype"]):
            raise ValueError(
                f"Tile dtype changed after inspection: {item['path']} is {image.dtype}"
            )
        if scale != 1.0:
            image = cv2.resize(image, (item["target_w"], item["target_h"]), interpolation=cv2.INTER_AREA)
        tile_h, tile_w = image.shape[:2]
        mask = _geometry_mask(
            item["tile"], tile_w, tile_h,
            float(facts["pixels_per_um_x"]), float(facts["pixels_per_um_y"]), scale,
            inset_px=mask_inset_px,
        )
        if save_mask_qa and mask_qa_folder is not None:
            tile_index = int(item["tile"]["tile_index"])
            qa_path = mask_qa_folder / f"tile_{tile_index:04d}_mask.png"
            try:
                mask_qa.append(
                    _save_mask_qa(
                        image,
                        mask,
                        qa_path,
                        tile_index=tile_index,
                        inset_px=mask_inset_px,
                    )
                )
            except Exception as exc:
                mask_qa.append(
                    {"tile_index": tile_index, "path": str(qa_path), "error": str(exc)}
                )
        weight = _blend_weight(mask, blend)
        x0, y0 = item["x0"], item["y0"]
        x1, y1 = x0 + tile_w, y0 + tile_h
        dst_x0, dst_y0 = max(0, x0), max(0, y0)
        dst_x1, dst_y1 = min(width, x1), min(height, y1)
        if dst_x0 >= dst_x1 or dst_y0 >= dst_y1:
            continue
        src_x0, src_y0 = dst_x0 - x0, dst_y0 - y0
        src_x1, src_y1 = src_x0 + (dst_x1 - dst_x0), src_y0 + (dst_y1 - dst_y0)
        # Convert and multiply in strips so a large uint16 tile does not also
        # require full-tile float conversion and multiplication temporaries.
        strip_rows = 256
        for source_row_start in range(src_y0, src_y1, strip_rows):
            source_row_end = min(src_y1, source_row_start + strip_rows)
            destination_row_start = dst_y0 + (source_row_start - src_y0)
            destination_row_end = destination_row_start + (
                source_row_end - source_row_start
            )
            tile_strip = image[
                source_row_start:source_row_end, src_x0:src_x1
            ].astype(np.float32)
            weight_strip = weight[
                source_row_start:source_row_end, src_x0:src_x1
            ]
            destination_sums = sums[
                destination_row_start:destination_row_end, dst_x0:dst_x1
            ]
            destination_weights = weights[
                destination_row_start:destination_row_end, dst_x0:dst_x1
            ]
            if blend == "priority":
                # The lowest tile_index is the top/authoritative layer. Once
                # a valid pixel is claimed, later tiles cannot change it.
                unclaimed = (destination_weights <= 0) & (weight_strip > 0)
                if channels == 1:
                    destination_sums[unclaimed] = tile_strip[unclaimed]
                else:
                    destination_sums[unclaimed, :] = tile_strip[unclaimed, :]
                destination_weights[unclaimed] = 1.0
            else:
                if channels == 1:
                    tile_strip *= weight_strip
                else:
                    tile_strip *= weight_strip[:, :, None]
                destination_sums += tile_strip
                destination_weights += weight_strip
        del image, tile_strip, weight, weight_strip, mask
    return sums, weights, mask_qa


def _write_result(path: Path, sums, weights, dtype, channels: int, strip_rows: int = 512) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = weights.shape
    output_shape = (height, width) if channels == 1 else (height, width, channels)
    if path.suffix.lower() in (".tif", ".tiff"):
        if tifffile is None:
            raise RuntimeError("tifffile is required for TIFF/BigTIFF stitching")
        output = tifffile.memmap(str(path), shape=output_shape, dtype=dtype, bigtiff=True)
        for y0 in range(0, height, strip_rows):
            y1 = min(height, y0 + strip_rows)
            denominator = weights[y0:y1]
            if channels > 1:
                denominator = denominator[:, :, None]
            values = np.divide(
                sums[y0:y1], denominator,
                out=np.zeros_like(sums[y0:y1], dtype=np.float32),
                where=denominator > 0,
            )
            if np.issubdtype(np.dtype(dtype), np.integer):
                info = np.iinfo(dtype)
                values = np.clip(np.rint(values), info.min, info.max)
            output[y0:y1] = values.astype(dtype)
        output.flush()
        del output
        return

    denominator = weights if channels == 1 else weights[:, :, None]
    values = np.divide(sums, denominator, out=np.zeros_like(sums), where=denominator > 0)
    if np.issubdtype(np.dtype(dtype), np.integer):
        info = np.iinfo(dtype)
        values = np.clip(np.rint(values), info.min, info.max)
    if not cv2.imwrite(str(path), values.astype(dtype)):
        raise IOError(f"Could not write stitched image: {path}")


def inspect_analysis_tiff(path: str | Path) -> dict:
    """Report the storage properties that matter for lossless analysis data."""
    path = Path(path).resolve()
    if tifffile is None:
        raise RuntimeError("tifffile is required to inspect analytical TIFF files")
    with tifffile.TiffFile(str(path)) as tif:
        series = tif.series[0]
        pages = list(tif.pages)
        compression_names = sorted({page.compression.name for page in pages})
        bits_per_sample = sorted(
            {
                int(value)
                for page in pages
                for value in (
                    page.bitspersample
                    if isinstance(page.bitspersample, tuple)
                    else (page.bitspersample,)
                )
            }
        )
        return {
            "path": str(path),
            "size_bytes": int(path.stat().st_size),
            "shape": [int(value) for value in series.shape],
            "dtype": str(np.dtype(series.dtype)),
            "bits_per_sample": bits_per_sample,
            "bigtiff": bool(tif.is_bigtiff),
            "compression": compression_names,
            "uncompressed": compression_names == ["NONE"],
            "page_count": len(pages),
        }


def _display_uint8(image: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Contrast-map scientific data to 8-bit for display only."""
    image = np.asarray(image)
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    planes = [image] if channels == 1 else [image[:, :, index] for index in range(channels)]
    converted = []
    mappings = []
    for plane in planes:
        values = np.asarray(plane)
        finite = (
            values[np.isfinite(values)]
            if np.issubdtype(values.dtype, np.floating)
            else values.ravel()
        )
        nonzero = finite[finite != 0]
        contrast_values = nonzero if nonzero.size >= 100 else finite
        if contrast_values.size == 0:
            low = high = 0.0
        else:
            low, high = np.percentile(contrast_values, (0.5, 99.5))
            low, high = float(low), float(high)
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low = float(np.min(finite)) if finite.size else 0.0
            high = float(np.max(finite)) if finite.size else low
        if high > low:
            display_plane = np.clip(
                (values.astype(np.float32) - low) * (255.0 / (high - low)),
                0,
                255,
            )
            display_plane = np.rint(display_plane).astype(np.uint8)
        else:
            display_plane = np.zeros(values.shape, dtype=np.uint8)
        converted.append(display_plane)
        mappings.append(
            {"input_low": low, "input_high": high, "output_low": 0, "output_high": 255}
        )
    if channels == 1:
        return converted[0], mappings
    return np.stack(converted, axis=2), mappings


def create_native_preview(
    analysis_tiff: str | Path,
    preview_path: str | Path | None = None,
    *,
    max_dimension: int = 3000,
) -> dict:
    """Create a standard 8-bit PNG companion without altering the TIFF."""
    if tifffile is None:
        raise RuntimeError("tifffile is required to create TIFF previews")
    analysis_tiff = Path(analysis_tiff).resolve()
    if preview_path is None:
        preview_path = analysis_tiff.with_name(f"{analysis_tiff.stem}_preview.png")
    preview_path = Path(preview_path).resolve()
    max_dimension = max(256, int(max_dimension))
    source_storage = inspect_analysis_tiff(analysis_tiff)

    source = tifffile.memmap(str(analysis_tiff), mode="r")
    if source.ndim not in (2, 3):
        raise ValueError(f"Unsupported analytical TIFF shape: {source.shape}")
    stride = max(1, int(math.ceil(max(source.shape[:2]) / max_dimension)))
    sampled = np.asarray(source[::stride, ::stride]).copy()
    source_shape = [int(value) for value in source.shape]
    del source
    display, mappings = _display_uint8(sampled)

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = preview_path.with_name(
        f"{preview_path.stem}.partial-{os.getpid()}{preview_path.suffix}"
    )
    try:
        if not cv2.imwrite(
            str(temporary), display, [cv2.IMWRITE_PNG_COMPRESSION, 3]
        ):
            raise IOError(f"Could not write native preview: {temporary}")
        os.replace(temporary, preview_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    check = cv2.imread(str(preview_path), cv2.IMREAD_UNCHANGED)
    if check is None or check.dtype != np.uint8:
        raise IOError(f"Native preview validation failed: {preview_path}")
    preview_shape = [int(value) for value in check.shape]
    del check
    return {
        "status": "complete",
        "path": str(preview_path),
        "format": "PNG",
        "dtype": "uint8",
        "display_only": True,
        "source_tiff": str(analysis_tiff),
        "source_shape": source_shape,
        "source_storage": source_storage,
        "preview_shape": preview_shape,
        "sampling_stride": stride,
        "contrast_mapping": mappings,
    }


def stitch_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    preview_max_dimension: int | None = None,
    blend: str = "feather",
    dry_run: bool = False,
    overwrite: bool = False,
    create_display_preview: bool = True,
    display_preview_path: str | Path | None = None,
    display_preview_max_dimension: int = 3000,
    registration: str = "stage",
    overlap_search: str = "expected",
    save_match_qa: bool = True,
    match_qa_folder: str | Path | None = None,
    registration_scale: float = 0.35,
    registration_max_features: int = 12000,
    registration_ratio: float = 0.78,
    registration_min_matches: int = 8,
    registration_inlier_threshold_px: float = 5.0,
    registration_max_correction_px: float = 512.0,
    mask_inset_px: float = 0.0,
    save_mask_qa: bool = False,
    mask_qa_folder: str | Path | None = None,
) -> dict:
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    if output_path.exists() and not overwrite and not dry_run:
        raise FileExistsError(f"Output already exists: {output_path}")
    if blend not in ("feather", "average", "priority"):
        raise ValueError("blend must be 'feather', 'average', or 'priority'")
    registration = str(registration).strip().lower()
    requested_overlap_search = str(overlap_search).strip().lower()
    overlap_search = "half" if blend == "priority" else requested_overlap_search
    if registration not in REGISTRATION_MODES:
        raise ValueError(f"registration must be one of {REGISTRATION_MODES}")
    if requested_overlap_search not in OVERLAP_MODES:
        raise ValueError(f"overlap_search must be one of {OVERLAP_MODES}")
    mask_inset_px = float(mask_inset_px)
    if not np.isfinite(mask_inset_px) or mask_inset_px < 0.0:
        raise ValueError("mask_inset_px must be a finite, non-negative number")
    if registration != "stage":
        if not 0.0 < float(registration_scale) <= 1.0:
            raise ValueError("registration_scale must be greater than 0 and at most 1")
        if int(registration_max_features) < 2:
            raise ValueError("registration_max_features must be at least 2")
        if not 0.0 < float(registration_ratio) < 1.0:
            raise ValueError("registration_ratio must be between 0 and 1")
        if int(registration_min_matches) < 3:
            raise ValueError("registration_min_matches must be at least 3")
        if float(registration_inlier_threshold_px) <= 0.0:
            raise ValueError("registration_inlier_threshold_px must be positive")
        if float(registration_max_correction_px) <= 0.0:
            raise ValueError("registration_max_correction_px must be positive")

    manifest, loaded, facts = inspect_manifest(manifest_path)
    nominal_placements, _, _ = _placement(
        loaded, facts["pixels_per_um_x"], facts["pixels_per_um_y"], 1.0
    )
    planned_match_qa_folder = (
        Path(match_qa_folder).resolve()
        if match_qa_folder is not None
        else output_path.parent / f"{output_path.stem}_match_qa"
    )
    planned_mask_qa_folder = (
        Path(mask_qa_folder).resolve()
        if mask_qa_folder is not None
        else output_path.parent / f"{output_path.stem}_mask_qa"
    )
    registration_pairs = []
    if dry_run or registration == "stage":
        refined_placements = nominal_placements
    else:
        refined_placements, registration_pairs = refine_placements(
            nominal_placements,
            detector=registration,
            overlap_mode=overlap_search,
            qa_folder=planned_match_qa_folder,
            save_match_qa=save_match_qa,
            registration_scale=registration_scale,
            max_features=registration_max_features,
            ratio=registration_ratio,
            min_matches=registration_min_matches,
            inlier_threshold_px=registration_inlier_threshold_px,
            max_correction_px=registration_max_correction_px,
        )
    full_placements, full_width, full_height = normalize_placements(
        refined_placements, 1.0
    )
    scale = 1.0
    if preview_max_dimension and max(full_width, full_height) > int(preview_max_dimension):
        scale = float(preview_max_dimension) / max(full_width, full_height)
    placements, width, height = normalize_placements(
        refined_placements, scale
    )
    estimated_bytes = width * height * (4 * (facts["channels"] + 1))
    report = {
        "schema_version": 1,
        "section_number": int(manifest.get("section_number", 0)),
        "manifest_path": str(manifest_path),
        "output_path": str(output_path),
        "created": _now(),
        "blend": blend,
        "compositing": {
            "mode": blend,
            "overlap_rule": (
                "lowest_tile_index_first_valid_pixel_wins"
                if blend == "priority"
                else "weighted_overlap"
            ),
            "tile_priority": (
                sorted(int(item["tile"]["tile_index"]) for item in placements)
                if blend == "priority"
                else None
            ),
        },
        "geometry_mask": {
            "method": "subpixel_rotated_rectangle_inset",
            "inset_px_per_local_edge": mask_inset_px,
            "inset_coordinate_system": "source_tile_pixels",
            "subpixel_vertex_precision": "1/256 pixel",
            "qa_enabled": bool(save_mask_qa),
            "qa_folder": str(planned_mask_qa_folder) if save_mask_qa else None,
            "qa_files": [],
        },
        "registration": {
            "mode": registration,
            "overlap_search": overlap_search,
            "requested_overlap_search": requested_overlap_search,
            "overlap_search_forced_by_blend": bool(
                blend == "priority" and requested_overlap_search != "half"
            ),
            "scale": float(registration_scale),
            "max_features": int(registration_max_features),
            "ratio": float(registration_ratio),
            "min_matches": int(registration_min_matches),
            "inlier_threshold_px": float(registration_inlier_threshold_px),
            "max_correction_px": float(registration_max_correction_px),
            "match_qa_enabled": bool(save_match_qa),
            "match_qa_folder": (
                str(planned_match_qa_folder)
                if save_match_qa and registration != "stage"
                else None
            ),
            "accepted_pairs": sum(
                pair.get("status") == "accepted" for pair in registration_pairs
            ),
            "attempted_pairs": len(registration_pairs),
            "pairs": registration_pairs,
        },
        # preview_scale is retained for compatibility with older reports. It
        # describes analytical TIFF scaling, not the separate PNG preview.
        "preview_scale": scale,
        "analysis_scale": scale,
        "is_full_resolution": bool(math.isclose(scale, 1.0)),
        "full_shape": [full_height, full_width],
        "output_shape": [height, width],
        "estimated_working_bytes": estimated_bytes,
        **facts,
        "placements": [
            {
                "tile_index": int(item["tile"]["tile_index"]),
                "image_path": str(item["path"]),
                "center_source": item["center_source"],
                "center_um": [item["center_x_um"], item["center_y_um"]],
                "canvas_xy": [item["x0"], item["y0"]],
                "refined_full_resolution_canvas_xy": [
                    full_placements[index]["x0"], full_placements[index]["y0"]
                ],
                "nominal_full_resolution_canvas_xy": [
                    nominal_placements[index]["x0"], nominal_placements[index]["y0"]
                ],
                "shape": [item["target_h"], item["target_w"]],
            }
            for index, item in enumerate(placements)
        ],
    }
    planned_preview_path = (
        Path(display_preview_path).resolve()
        if display_preview_path is not None
        else output_path.with_name(f"{output_path.stem}_preview.png")
    )
    report["display_preview_path"] = (
        str(planned_preview_path) if create_display_preview else None
    )
    if dry_run:
        report["status"] = "dry_run"
        return report

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_output = output_path.with_name(
        f"{output_path.stem}.partial-{os.getpid()}-{datetime.now().strftime('%H%M%S%f')}"
        f"{output_path.suffix}"
    )
    with tempfile.TemporaryDirectory(prefix="nbif_stitch_", dir=str(output_path.parent)) as temporary:
        temporary_dir = Path(temporary)
        in_memory = estimated_bytes <= 512 * 1024 * 1024
        sums, weights, mask_qa = _accumulate(
            placements,
            (height, width),
            facts,
            scale,
            blend,
            temporary_dir,
            in_memory,
            mask_inset_px=mask_inset_px,
            save_mask_qa=save_mask_qa,
            mask_qa_folder=planned_mask_qa_folder,
        )
        report["geometry_mask"]["qa_files"] = mask_qa
        try:
            _write_result(
                partial_output,
                sums,
                weights,
                np.dtype(facts["dtype"]),
                int(facts["channels"]),
            )
            del sums, weights
            os.replace(partial_output, output_path)
        finally:
            if partial_output.exists():
                partial_output.unlink()
    storage = inspect_analysis_tiff(output_path)
    if storage["dtype"] != str(np.dtype(facts["dtype"])):
        raise IOError(
            f"Analytical TIFF dtype changed from {facts['dtype']} to {storage['dtype']}"
        )
    if not storage["uncompressed"]:
        raise IOError(
            f"Analytical TIFF unexpectedly uses compression: {storage['compression']}"
        )
    report["analysis_tiff"] = storage
    if create_display_preview:
        try:
            report["display_preview"] = create_native_preview(
                output_path,
                planned_preview_path,
                max_dimension=display_preview_max_dimension,
            )
        except Exception as exc:
            # A viewer convenience must never invalidate a correct analytical
            # TIFF or stop acquisition. The dedicated preview-only CLI remains
            # strict and returns a failure if the user explicitly invokes it.
            report["display_preview"] = {
                "status": "failed",
                "path": str(planned_preview_path),
                "display_only": True,
                "error": str(exc),
            }
    report["status"] = "complete"
    report["completed"] = _now()
    report_path = output_path.with_suffix(output_path.suffix + ".json")
    _atomic_json(report_path, report)
    return report


def _natural_sort_key(path: Path):
    import re

    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def discover_tile_images(folder: str | Path, tile_glob: str = "*") -> list[Path]:
    """Find legacy tiles while excluding outputs produced by this stitcher."""
    folder = Path(folder).resolve()
    allowed = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
    excluded_terms = ("stitched", "preview", "comparison_grid", "match_qa")
    images = [
        path
        for path in folder.glob(str(tile_glob))
        if path.is_file()
        and path.suffix.lower() in allowed
        and not any(term in path.stem.lower() for term in excluded_terms)
    ]
    images.sort(key=_natural_sort_key)
    if not images:
        raise FileNotFoundError(f"No legacy tile images found in {folder}")
    return images


def create_legacy_folder_manifest(
    folder: str | Path,
    manifest_path: str | Path,
    *,
    grid_cols: int | None = None,
    grid_rows: int | None = None,
    overlap_x_percent: float = 10.0,
    overlap_y_percent: float = 10.0,
    tile_order: str = "row-major",
    rotation_deg: float = 0.0,
    pixel_size_um: float = 1.0,
    content_width_px: float | None = None,
    content_height_px: float | None = None,
    tile_glob: str = "*",
) -> dict:
    """Build reproducible nominal geometry for an older flat tile folder."""
    folder = Path(folder).resolve()
    manifest_path = Path(manifest_path).resolve()
    paths = discover_tile_images(folder, tile_glob=tile_glob)
    tile_count = len(paths)
    if grid_cols is None and grid_rows is None:
        grid_cols = tile_count
        grid_rows = 1
    elif grid_cols is None:
        grid_rows = max(1, int(grid_rows))
        grid_cols = int(math.ceil(tile_count / grid_rows))
    elif grid_rows is None:
        grid_cols = max(1, int(grid_cols))
        grid_rows = int(math.ceil(tile_count / grid_cols))
    grid_cols, grid_rows = max(1, int(grid_cols)), max(1, int(grid_rows))
    if grid_cols * grid_rows < tile_count:
        raise ValueError(
            f"Grid {grid_cols}x{grid_rows} has fewer cells than {tile_count} tiles"
        )
    if tile_order not in ("row-major", "snake"):
        raise ValueError("tile_order must be 'row-major' or 'snake'")
    if not 0.0 <= float(overlap_x_percent) <= 100.0:
        raise ValueError("overlap_x_percent must be in [0, 100]")
    if not 0.0 <= float(overlap_y_percent) <= 100.0:
        raise ValueError("overlap_y_percent must be in [0, 100]")
    pixel_size_um = float(pixel_size_um)
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive")

    first_shape, first_dtype, first_channels = _inspect_image(paths[0])
    raw_height, raw_width = first_shape[:2]
    content_width_px = float(content_width_px or raw_width)
    content_height_px = float(content_height_px or raw_height)
    tile_width_um = content_width_px * pixel_size_um
    tile_height_um = content_height_px * pixel_size_um
    step_x_um = tile_width_um * (1.0 - float(overlap_x_percent) / 100.0)
    step_y_um = tile_height_um * (1.0 - float(overlap_y_percent) / 100.0)
    theta = math.radians(float(rotation_deg))
    cosine, sine = math.cos(theta), math.sin(theta)
    tiles = []
    for index, path in enumerate(paths):
        shape, dtype, channels = _inspect_image(path)
        if shape != first_shape or dtype != first_dtype or channels != first_channels:
            raise ValueError(
                "Legacy folder synthesis requires all tiles to have identical shape, dtype, "
                f"and channels; {path.name} differs from {paths[0].name}"
            )
        row = index // grid_cols
        ordered_col = index % grid_cols
        col = grid_cols - 1 - ordered_col if tile_order == "snake" and row % 2 else ordered_col
        local_x = col * step_x_um
        local_y = -row * step_y_um
        stage_x_um = local_x * cosine - local_y * sine
        stage_y_um = local_x * sine + local_y * cosine
        tiles.append(
            {
                "tile_index": index,
                "row": row,
                "col": col,
                "tile_w_um": tile_width_um,
                "tile_h_um": tile_height_um,
                "tile_rot_deg": float(rotation_deg),
                "stage_x_m": stage_x_um * 1e-6,
                "stage_y_m": stage_y_um * 1e-6,
                "image_path": str(path),
                "saved": True,
            }
        )
    manifest = {
        "schema_version": 2,
        "section_number": 0,
        "status": "legacy_folder_import",
        "generated": _now(),
        "source_folder": str(folder),
        "cols": grid_cols,
        "rows": grid_rows,
        "tile_count": tile_count,
        "tile_order": tile_order,
        "tile_glob": str(tile_glob),
        "overlap_x_percent": float(overlap_x_percent),
        "overlap_y_percent": float(overlap_y_percent),
        "rotation_deg": float(rotation_deg),
        "pixel_size_um": pixel_size_um,
        "content_size_px": [content_width_px, content_height_px],
        "tiles": tiles,
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def _comparison_grid(items: list[dict], output_path: Path) -> None:
    cell_width, cell_height = 600, 450
    columns = 3
    rows = max(1, int(math.ceil(len(items) / columns)))
    canvas = np.zeros((rows * cell_height, columns * cell_width, 3), dtype=np.uint8)
    for index, item in enumerate(items):
        row, col = divmod(index, columns)
        x0, y0 = col * cell_width, row * cell_height
        preview_path = item.get("preview_path")
        preview = (
            cv2.imread(str(preview_path), cv2.IMREAD_COLOR)
            if preview_path
            else None
        )
        label = item["label"]
        if item.get("status") == "complete" and "attempted_pairs" in item:
            label += (
                f"  accepted {item.get('accepted_pairs', 0)}/"
                f"{item.get('attempted_pairs', 0)}"
            )
        if preview is not None:
            available_height = cell_height - 45
            scale = min(
                (cell_width - 10) / max(1, preview.shape[1]),
                (available_height - 5) / max(1, preview.shape[0]),
            )
            resized = cv2.resize(
                preview,
                (max(1, int(preview.shape[1] * scale)), max(1, int(preview.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
            px = x0 + (cell_width - resized.shape[1]) // 2
            py = y0 + 42 + (available_height - resized.shape[0]) // 2
            canvas[py:py + resized.shape[0], px:px + resized.shape[1]] = resized
        else:
            label += " [FAILED]"
        cv2.putText(
            canvas, label, (x0 + 10, y0 + 29), cv2.FONT_HERSHEY_SIMPLEX,
            0.72, (255, 255, 255), 2, cv2.LINE_AA,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise IOError(f"Could not save comparison grid: {output_path}")


def run_all_options(manifest_path: Path, output_folder: Path, args) -> dict:
    """Run stage baseline plus SIFT and FAST using facing-half matching."""
    output_folder.mkdir(parents=True, exist_ok=True)
    configurations = [("stage", "half"), ("sift", "half"), ("fast", "half")]
    results = []
    for detector, overlap in configurations:
        label = f"{detector}_{overlap}"
        run_folder = output_folder / label
        output = run_folder / f"{label}.tif"
        try:
            report = stitch_manifest(
                manifest_path,
                output,
                # Comparison TIFFs are analytical outputs. Never downsample
                # them merely to make their display previews smaller.
                preview_max_dimension=None,
                blend=args.blend,
                overwrite=args.overwrite,
                create_display_preview=True,
                display_preview_max_dimension=args.display_preview_max_dimension,
                registration=detector,
                overlap_search=overlap,
                save_match_qa=not args.no_match_qa,
                match_qa_folder=run_folder / "match_qa",
                registration_scale=args.registration_scale,
                registration_max_features=args.registration_max_features,
                registration_ratio=args.registration_ratio,
                registration_min_matches=args.registration_min_matches,
                registration_inlier_threshold_px=args.registration_inlier_threshold_px,
                registration_max_correction_px=args.registration_max_correction_px,
                mask_inset_px=float(getattr(args, "mask_inset_px", 0.0)),
                save_mask_qa=bool(getattr(args, "save_mask_qa", False)),
                mask_qa_folder=run_folder / "mask_qa",
            )
            if report["output_shape"] != report["full_shape"]:
                raise RuntimeError(
                    f"Comparison output was not full resolution: "
                    f"{report['output_shape']} != {report['full_shape']}"
                )
            results.append(
                {
                    "label": label,
                    "status": "complete",
                    "output_path": str(output),
                    "preview_path": report.get("display_preview_path"),
                    "report_path": str(output.with_suffix(".tif.json")),
                    "accepted_pairs": report["registration"]["accepted_pairs"],
                    "attempted_pairs": report["registration"]["attempted_pairs"],
                    "full_shape": report["full_shape"],
                    "output_shape": report["output_shape"],
                    "is_full_resolution": report["is_full_resolution"],
                }
            )
        except Exception as exc:
            results.append({"label": label, "status": "failed", "error": str(exc)})
    grid_path = output_folder / "comparison_grid.png"
    _comparison_grid(results, grid_path)
    summary = {
        "status": "complete" if all(item["status"] == "complete" for item in results) else "partial",
        "created": _now(),
        "manifest_path": str(manifest_path),
        "output_folder": str(output_folder),
        "analytical_outputs": "full_resolution",
        "comparison_grid": str(grid_path),
        "results": results,
    }
    _atomic_json(output_folder / "comparison_report.json", summary)
    return summary


def run_mask_inset_sweep(manifest_path: Path, output_folder: Path, args) -> dict:
    """Stitch the five requested conservative geometry-mask inset values."""
    output_folder.mkdir(parents=True, exist_ok=True)
    registration = resolve_registration_mode(
        getattr(args, "registration", None), mask_inset_sweep=True
    )
    results = []
    for inset_px in MASK_INSET_SWEEP_PX:
        label = f"inset_{inset_px:04d}px"
        run_folder = output_folder / label
        output = run_folder / f"{label}.tif"
        try:
            report = stitch_manifest(
                manifest_path,
                output,
                preview_max_dimension=None,
                blend="priority",
                overwrite=args.overwrite,
                create_display_preview=True,
                display_preview_max_dimension=args.display_preview_max_dimension,
                registration=registration,
                overlap_search="half",
                save_match_qa=not args.no_match_qa,
                match_qa_folder=run_folder / "match_qa",
                registration_scale=args.registration_scale,
                registration_max_features=args.registration_max_features,
                registration_ratio=args.registration_ratio,
                registration_min_matches=args.registration_min_matches,
                registration_inlier_threshold_px=args.registration_inlier_threshold_px,
                registration_max_correction_px=args.registration_max_correction_px,
                mask_inset_px=inset_px,
                save_mask_qa=True,
                mask_qa_folder=run_folder / "cropped_tile_qa",
            )
            if report["output_shape"] != report["full_shape"]:
                raise RuntimeError(
                    f"Inset sweep output was not full resolution: "
                    f"{report['output_shape']} != {report['full_shape']}"
                )
            results.append(
                {
                    "label": label,
                    "status": "complete",
                    "mask_inset_px": inset_px,
                    "output_path": str(output),
                    "preview_path": report.get("display_preview_path"),
                    "report_path": str(output.with_suffix(".tif.json")),
                    "cropped_tile_qa_folder": str(run_folder / "cropped_tile_qa"),
                    "accepted_pairs": report["registration"]["accepted_pairs"],
                    "attempted_pairs": report["registration"]["attempted_pairs"],
                    "full_shape": report["full_shape"],
                    "output_shape": report["output_shape"],
                    "is_full_resolution": report["is_full_resolution"],
                }
            )
        except Exception as exc:
            results.append(
                {
                    "label": label,
                    "status": "failed",
                    "mask_inset_px": inset_px,
                    "error": str(exc),
                }
            )
    grid_path = output_folder / "mask_inset_comparison_grid.png"
    _comparison_grid(results, grid_path)
    summary = {
        "status": "complete" if all(item["status"] == "complete" for item in results) else "partial",
        "created": _now(),
        "manifest_path": str(manifest_path),
        "output_folder": str(output_folder),
        "analytical_outputs": "full_resolution",
        "blend": "priority",
        "registration": registration,
        "overlap_search": "half",
        "mask_insets_px": list(MASK_INSET_SWEEP_PX),
        "comparison_grid": str(grid_path),
        "results": results,
    }
    _atomic_json(output_folder / "mask_inset_comparison_report.json", summary)
    return summary


def _paths_from_args(args) -> tuple[Path, Path]:
    if args.job:
        job_path = Path(args.job).resolve()
        with job_path.open("r", encoding="utf-8") as stream:
            job = json.load(stream)
        return Path(job["manifest_path"]).resolve(), Path(job["output_path"]).resolve()
    if args.project:
        root = Path(args.project).resolve()
        section = int(args.section)
        manifest = root / "Aquired_ROI" / f"section_{section:05d}" / "tile_manifest.json"
        output = Path(args.output).resolve() if args.output else root / "stitched" / f"section_{section:05d}.tif"
        return manifest, output
    if args.tile_dir:
        folder = Path(args.tile_dir).resolve()
        manifest = Path(args.manifest).resolve() if args.manifest else folder / "tile_manifest.json"
        if not manifest.exists():
            generated_folder = (
                Path(args.comparison_output_dir).resolve()
                if args.comparison_output_dir
                else folder / "stitch_results"
            )
            generated_folder.mkdir(parents=True, exist_ok=True)
            manifest = generated_folder / "generated_tile_manifest.json"
            create_legacy_folder_manifest(
                folder,
                manifest,
                grid_cols=args.grid_cols,
                grid_rows=args.grid_rows,
                overlap_x_percent=args.overlap_x_percent,
                overlap_y_percent=args.overlap_y_percent,
                tile_order=args.tile_order,
                rotation_deg=args.rotation_deg,
                pixel_size_um=args.pixel_size_um,
                content_width_px=args.content_width_px,
                content_height_px=args.content_height_px,
                tile_glob=args.tile_glob,
            )
        output = (
            Path(args.output).resolve()
            if args.output
            else manifest.parent / "stitched.tif"
        )
        return manifest, output
    if args.manifest:
        manifest = Path(args.manifest).resolve()
        output = Path(args.output).resolve() if args.output else manifest.parent / "stitched.tif"
        return manifest, output
    raise ValueError("Provide --project/--section, --tile-dir, --manifest, or --job")


def _finish_job(job_path: Path, status: str, report=None, error=None) -> None:
    try:
        with job_path.open("r", encoding="utf-8") as stream:
            job = json.load(stream)
        job.update({"status": status, "updated": _now()})
        if report is not None:
            job["report"] = report
        if error is not None:
            job["error"] = str(error)
        _atomic_json(job_path, job)
        target_folder = job_path.parent.parent / ("completed" if status == "complete" else "failed")
        target_folder.mkdir(parents=True, exist_ok=True)
        shutil.move(str(job_path), str(target_folder / job_path.name))
    except Exception:
        traceback.print_exc()


def _record_job_metrics(job_path: Path, report=None, error=None) -> None:
    """Add this stitch to the project's per-section metrics (controller jobs only)."""
    try:
        import section_metrics

        with job_path.open("r", encoding="utf-8") as stream:
            job = json.load(stream)
        project_root = job_path.parent.parent.parent  # <root>/stitch_jobs/pending/<job>
        if not (project_root / "project.json").exists():
            return
        section = int(job["section_number"])
        if report is not None:
            fields = section_metrics.stitch_metrics_from_report(report)
        else:
            fields = {"status": "failed", "error": str(error)}
        if section_metrics.record(project_root, section, "stitch", **fields) is not None:
            print(f"METRICS [stitch] section={section}: {section_metrics.summary_text(fields)}")
        section_metrics.refresh_csv(project_root)
    except Exception:
        traceback.print_exc()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", help="Project root containing Aquired_ROI and stitched")
    parser.add_argument("--section", type=int, help="Section number used with --project")
    parser.add_argument(
        "--tile-dir",
        help="Tile folder; uses tile_manifest.json or synthesizes one for a legacy flat folder",
    )
    parser.add_argument("--manifest", help="Explicit tile_manifest.json")
    parser.add_argument("--output", help="Output TIFF path")
    parser.add_argument("--job", help="Controller-created stitch job JSON")
    parser.add_argument(
        "--analysis-max-dimension",
        "--preview-max-dimension",
        dest="analysis_max_dimension",
        type=int,
        default=None,
        help=(
            "Optional maximum dimension for a single analytical TIFF (downsamples data); "
            "ignored by --all-options, whose TIFFs are always full resolution. "
            "--preview-max-dimension is retained as a deprecated alias"
        ),
    )
    parser.add_argument(
        "--display-preview-max-dimension",
        type=int,
        default=3000,
        help="Maximum width/height for the native 8-bit PNG companion",
    )
    parser.add_argument(
        "--no-display-preview",
        action="store_true",
        help="Do not create the display-only PNG companion",
    )
    parser.add_argument(
        "--preview-from-tiff",
        help="Create only a native PNG preview from an existing analytical TIFF",
    )
    parser.add_argument(
        "--blend",
        choices=("feather", "average", "priority"),
        default="priority",
        help=(
            "Overlap compositor. priority makes the lowest tile_index authoritative "
            "and forces facing-half feature matching (default: priority)"
        ),
    )
    parser.add_argument(
        "--registration",
        choices=REGISTRATION_MODES,
        default=None,
        help=(
            "Placement mode: stage-only baseline, SIFT, or FAST keypoints with BRISK "
            "descriptors (default: SIFT)"
        ),
    )
    parser.add_argument(
        "--overlap-search",
        choices=OVERLAP_MODES,
        default="half",
        help=(
            "Feature search area: nominal intersection, facing halves, or complete tiles "
            "(default: half)"
        ),
    )
    parser.add_argument("--registration-scale", type=float, default=0.35)
    parser.add_argument("--registration-max-features", type=int, default=12000)
    parser.add_argument("--registration-ratio", type=float, default=0.78)
    parser.add_argument("--registration-min-matches", type=int, default=8)
    parser.add_argument("--registration-inlier-threshold-px", type=float, default=5.0)
    parser.add_argument("--registration-max-correction-px", type=float, default=512.0)
    parser.add_argument(
        "--mask-inset-px",
        type=float,
        default=100.0,
        help=(
            "Conservatively discard this many source pixels from every local rotated tile "
            "edge (default: 100)"
        ),
    )
    parser.add_argument(
        "--save-mask-qa",
        action="store_true",
        help="Save a source-versus-retained-mask PNG for every tile",
    )
    parser.add_argument("--mask-qa-folder", help="Override geometry-mask QA output folder")
    parser.add_argument(
        "--no-match-qa",
        action="store_true",
        help="Do not save per-pair accepted-match PNGs",
    )
    parser.add_argument("--match-qa-folder", help="Override per-pair match QA output folder")
    parser.add_argument("--grid-cols", type=int, help="Legacy flat-folder grid columns")
    parser.add_argument("--grid-rows", type=int, help="Legacy flat-folder grid rows")
    parser.add_argument(
        "--tile-glob",
        default="*",
        help="Filename glob used when synthesizing a legacy folder manifest",
    )
    parser.add_argument("--overlap-x-percent", type=float, default=10.0)
    parser.add_argument("--overlap-y-percent", type=float, default=10.0)
    parser.add_argument("--tile-order", choices=("row-major", "snake"), default="row-major")
    parser.add_argument("--rotation-deg", type=float, default=0.0)
    parser.add_argument("--pixel-size-um", type=float, default=1.0)
    parser.add_argument(
        "--content-width-px",
        type=float,
        help="Legacy tile content width before rotated black filler; defaults to raster width",
    )
    parser.add_argument(
        "--content-height-px",
        type=float,
        help="Legacy tile content height before rotated black filler; defaults to raster height",
    )
    comparison_modes = parser.add_mutually_exclusive_group()
    comparison_modes.add_argument(
        "--all-options",
        action="store_true",
        help="Run stage baseline plus SIFT and FAST, using facing-half matching",
    )
    comparison_modes.add_argument(
        "--mask-inset-sweep",
        action="store_true",
        help="Run full-resolution priority stitches with 10/25/50/100/200px mask insets",
    )
    parser.add_argument(
        "--comparison-output-dir",
        help="Folder for detector-comparison or mask-inset-sweep outputs and grids",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.registration = resolve_registration_mode(
        args.registration, mask_inset_sweep=args.mask_inset_sweep
    )
    job_path = Path(args.job).resolve() if args.job else None
    try:
        if args.preview_from_tiff:
            preview_output = Path(args.output).resolve() if args.output else None
            report = create_native_preview(
                args.preview_from_tiff,
                preview_output,
                max_dimension=args.display_preview_max_dimension,
            )
            print(json.dumps(report, indent=2))
            return 0
        if args.project and args.section is None:
            parser.error("--section is required with --project")
        manifest, output = _paths_from_args(args)
        if args.mask_inset_sweep:
            if args.analysis_max_dimension:
                print(
                    "Ignoring --analysis-max-dimension/--preview-max-dimension: "
                    "the mask-inset sweep always writes full-resolution analytical TIFFs.",
                    file=sys.stderr,
                )
            if args.blend != "priority":
                print(
                    "The mask-inset sweep uses priority compositing regardless of --blend.",
                    file=sys.stderr,
                )
            comparison_folder = (
                Path(args.comparison_output_dir).resolve()
                if args.comparison_output_dir
                else output.parent / "mask_inset_sweep"
            )
            report = run_mask_inset_sweep(manifest, comparison_folder, args)
            print(json.dumps(report, indent=2))
            return 0 if report["status"] == "complete" else 1
        if args.all_options:
            if args.analysis_max_dimension:
                print(
                    "Ignoring --analysis-max-dimension/--preview-max-dimension: "
                    "--all-options always writes full-resolution analytical TIFFs. "
                    "Use --display-preview-max-dimension to limit only the PNG previews.",
                    file=sys.stderr,
                )
            comparison_folder = (
                Path(args.comparison_output_dir).resolve()
                if args.comparison_output_dir
                else output.parent / "stitch_comparison"
            )
            report = run_all_options(manifest, comparison_folder, args)
            print(json.dumps(report, indent=2))
            return 0 if report["status"] == "complete" else 1
        report = stitch_manifest(
            manifest,
            output,
            preview_max_dimension=args.analysis_max_dimension,
            blend=args.blend,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            create_display_preview=not args.no_display_preview,
            display_preview_max_dimension=args.display_preview_max_dimension,
            registration=args.registration,
            overlap_search=args.overlap_search,
            save_match_qa=not args.no_match_qa,
            match_qa_folder=args.match_qa_folder,
            registration_scale=args.registration_scale,
            registration_max_features=args.registration_max_features,
            registration_ratio=args.registration_ratio,
            registration_min_matches=args.registration_min_matches,
            registration_inlier_threshold_px=args.registration_inlier_threshold_px,
            registration_max_correction_px=args.registration_max_correction_px,
            mask_inset_px=args.mask_inset_px,
            save_mask_qa=args.save_mask_qa,
            mask_qa_folder=args.mask_qa_folder,
        )
        print(json.dumps(report, indent=2))
        if job_path:
            _record_job_metrics(job_path, report=report)
            _finish_job(job_path, "complete", report=report)
        return 0
    except Exception as exc:
        if job_path:
            _record_job_metrics(job_path, error=exc)
            _finish_job(job_path, "failed", error=exc)
        print(f"Stitching failed: {exc}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
