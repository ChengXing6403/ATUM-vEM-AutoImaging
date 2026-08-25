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


def stitch_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    preview_max_dimension: int | None = None,
    blend: str = "feather",
    dry_run: bool = False,
    overwrite: bool = False,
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
    parser.add_argument("--blend", choices=("feather", "average"), default="feather")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    job_path = Path(args.job).resolve() if args.job else None
    try:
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
