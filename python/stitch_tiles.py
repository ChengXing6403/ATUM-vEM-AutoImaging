"""Position-aware stitching for raw, equally rotated microscope tiles.

Placement comes exclusively from ``tile_manifest.json``.  Feature detection is
intentionally not used: the microscope stage coordinates are the registration
source of truth, while a geometry-derived mask prevents rotated black filler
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
import tempfile
import traceback

import cv2
import numpy as np

try:
    import tifffile
except ImportError:  # pragma: no cover - reported clearly by the CLI
    tifffile = None


def _now() -> str:
    return datetime.now().isoformat()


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


def _geometry_mask(tile: dict, width: int, height: int, px_x: float, px_y: float, scale: float) -> np.ndarray:
    content_w = max(1.0, abs(float(tile["tile_w_um"])) * px_x * scale)
    content_h = max(1.0, abs(float(tile["tile_h_um"])) * px_y * scale)
    angle_screen = -float(tile.get("tile_rot_deg", 0.0))
    points = cv2.boxPoints(((0.5 * width, 0.5 * height), (content_w, content_h), angle_screen))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(points).astype(np.int32), 255)
    return mask


def _blend_weight(mask: np.ndarray, blend: str) -> np.ndarray:
    if blend == "average":
        return (mask > 0).astype(np.float32)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    np.maximum(distance, 1.0, out=distance, where=mask > 0)
    return distance


def _accumulate(placements, canvas_shape, facts, scale, blend, temporary_dir: Path, in_memory: bool):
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

    for item in placements:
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
            if channels == 1:
                tile_strip *= weight_strip
            else:
                tile_strip *= weight_strip[:, :, None]
            sums[
                destination_row_start:destination_row_end, dst_x0:dst_x1
            ] += tile_strip
            weights[
                destination_row_start:destination_row_end, dst_x0:dst_x1
            ] += weight_strip
        del image, tile_strip, weight, weight_strip, mask
    return sums, weights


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
) -> dict:
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    if output_path.exists() and not overwrite and not dry_run:
        raise FileExistsError(f"Output already exists: {output_path}")
    if blend not in ("feather", "average"):
        raise ValueError("blend must be 'feather' or 'average'")

    manifest, loaded, facts = inspect_manifest(manifest_path)
    full_placements, full_width, full_height = _placement(
        loaded, facts["pixels_per_um_x"], facts["pixels_per_um_y"], 1.0
    )
    scale = 1.0
    if preview_max_dimension and max(full_width, full_height) > int(preview_max_dimension):
        scale = float(preview_max_dimension) / max(full_width, full_height)
    placements, width, height = _placement(
        loaded, facts["pixels_per_um_x"], facts["pixels_per_um_y"], scale
    )
    estimated_bytes = width * height * (4 * (facts["channels"] + 1))
    report = {
        "schema_version": 1,
        "section_number": int(manifest.get("section_number", 0)),
        "manifest_path": str(manifest_path),
        "output_path": str(output_path),
        "created": _now(),
        "blend": blend,
        "preview_scale": scale,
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
                "shape": [item["target_h"], item["target_w"]],
            }
            for item in placements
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
        sums, weights = _accumulate(
            placements, (height, width), facts, scale, blend, temporary_dir, in_memory
        )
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
        output = Path(args.output).resolve() if args.output else folder / "stitched.tif"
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", help="Project root containing Aquired_ROI and stitched")
    parser.add_argument("--section", type=int, help="Section number used with --project")
    parser.add_argument("--tile-dir", help="Section tile directory containing tile_manifest.json")
    parser.add_argument("--manifest", help="Explicit tile_manifest.json")
    parser.add_argument("--output", help="Output TIFF path")
    parser.add_argument("--job", help="Controller-created stitch job JSON")
    parser.add_argument("--preview-max-dimension", type=int, default=None)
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
    parser.add_argument("--blend", choices=("feather", "average"), default="feather")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
        report = stitch_manifest(
            manifest,
            output,
            preview_max_dimension=args.preview_max_dimension,
            blend=args.blend,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            create_display_preview=not args.no_display_preview,
            display_preview_max_dimension=args.display_preview_max_dimension,
        )
        print(json.dumps(report, indent=2))
        if job_path:
            _finish_job(job_path, "complete", report=report)
        return 0
    except Exception as exc:
        if job_path:
            _finish_job(job_path, "failed", error=exc)
        print(f"Stitching failed: {exc}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
