"""Bounded feature-registration helpers for position-aware tile stitching."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


REGISTRATION_MODES = ("stage", "sift", "fast")
OVERLAP_MODES = ("expected", "half", "full")


def _gray_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image[:, :, 0]
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.dtype == np.uint8:
        return image
    values = (
        image[np.isfinite(image)]
        if np.issubdtype(image.dtype, np.floating)
        else image.ravel()
    )
    nonzero = values[values != 0]
    contrast = nonzero if nonzero.size >= 100 else values
    if contrast.size:
        low, high = np.percentile(contrast, (0.5, 99.5))
    else:
        low = high = 0.0
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.rint(
        np.clip((image.astype(np.float32) - float(low)) * (255.0 / (high - low)), 0, 255)
    ).astype(np.uint8)


def _clip_roi(roi, width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = roi
    x0 = max(0, min(width - 1, int(math.floor(x0))))
    y0 = max(0, min(height - 1, int(math.floor(y0))))
    x1 = max(x0 + 1, min(width, int(math.ceil(x1))))
    y1 = max(y0 + 1, min(height, int(math.ceil(y1))))
    return x0, y0, x1, y1


def search_rois(
    reference_shape,
    moving_shape,
    nominal_dx: float,
    nominal_dy: float,
    overlap_mode: str,
    expected_padding_fraction: float = 0.15,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return corresponding feature-search regions in the two local tile frames."""
    overlap_mode = str(overlap_mode).lower()
    if overlap_mode not in OVERLAP_MODES:
        raise ValueError(f"Unknown overlap mode: {overlap_mode}")
    rh, rw = reference_shape[:2]
    mh, mw = moving_shape[:2]
    if overlap_mode == "full":
        return (0, 0, rw, rh), (0, 0, mw, mh)

    if overlap_mode == "half":
        if abs(nominal_dx) >= abs(nominal_dy):
            if nominal_dx >= 0:
                return (rw // 2, 0, rw, rh), (0, 0, max(1, mw // 2), mh)
            return (0, 0, max(1, rw // 2), rh), (mw // 2, 0, mw, mh)
        if nominal_dy >= 0:
            return (0, rh // 2, rw, rh), (0, 0, mw, max(1, mh // 2))
        return (0, 0, rw, max(1, rh // 2)), (0, mh // 2, mw, mh)

    # Expected intersection from nominal stage placement, expanded enough to
    # tolerate a modest placement error without searching unrelated biology.
    ix0 = max(0.0, nominal_dx)
    iy0 = max(0.0, nominal_dy)
    ix1 = min(float(rw), nominal_dx + mw)
    iy1 = min(float(rh), nominal_dy + mh)
    if ix1 <= ix0 or iy1 <= iy0:
        return search_rois(reference_shape, moving_shape, nominal_dx, nominal_dy, "half")
    pad_x = expected_padding_fraction * min(rw, mw)
    pad_y = expected_padding_fraction * min(rh, mh)
    reference_roi = _clip_roi((ix0 - pad_x, iy0 - pad_y, ix1 + pad_x, iy1 + pad_y), rw, rh)
    moving_roi = _clip_roi(
        (ix0 - nominal_dx - pad_x, iy0 - nominal_dy - pad_y,
         ix1 - nominal_dx + pad_x, iy1 - nominal_dy + pad_y),
        mw,
        mh,
    )
    return reference_roi, moving_roi


def _detect(gray: np.ndarray, detector: str, max_features: int):
    if detector == "sift":
        engine = cv2.SIFT_create(nfeatures=max_features)
        keypoints, descriptors = engine.detectAndCompute(gray, None)
        return keypoints or [], descriptors, cv2.NORM_L2
    if detector == "fast":
        fast = cv2.FastFeatureDetector_create(threshold=10, nonmaxSuppression=True)
        keypoints = fast.detect(gray, None)
        keypoints = sorted(keypoints, key=lambda item: item.response, reverse=True)[:max_features]
        keypoints, descriptors = cv2.BRISK_create().compute(gray, keypoints)
        return keypoints or [], descriptors, cv2.NORM_HAMMING
    raise ValueError(f"Unknown feature detector: {detector}")


def _qa_image(
    reference_gray,
    moving_gray,
    reference_keypoints,
    moving_keypoints,
    matches,
    summary_lines,
) -> np.ndarray:
    shown_matches = sorted(matches, key=lambda item: item.distance)[:150]
    qa = cv2.drawMatches(
        reference_gray,
        reference_keypoints,
        moving_gray,
        moving_keypoints,
        shown_matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    banner_height = max(65, 28 * len(summary_lines) + 10)
    banner = np.zeros((banner_height, qa.shape[1], 3), dtype=np.uint8)
    for index, line in enumerate(summary_lines):
        cv2.putText(
            banner,
            str(line),
            (12, 25 + index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    result = np.vstack([banner, qa])
    scale = min(1.0, 3000.0 / result.shape[1], 1800.0 / result.shape[0])
    if scale < 1.0:
        result = cv2.resize(
            result,
            (max(1, int(result.shape[1] * scale)), max(1, int(result.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return result


def seam_inputs(gray: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Downsampled tile plus its scanned-content mask, for seam correlation."""
    from section_metrics import content_mask

    scale = float(np.clip(scale, 0.05, 1.0))
    small = gray if scale >= 1.0 else cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    return small, content_mask(small, block=8, erode_blocks=1)


def overlap_ncc(
    reference: tuple[np.ndarray, np.ndarray],
    moving: tuple[np.ndarray, np.ndarray],
    dx: float,
    dy: float,
    scale: float,
    min_pixels: int = 400,
) -> tuple[float | None, int]:
    """Seam quality: zero-mean NCC of two tiles where they overlap at offset (dx, dy).

    ``reference``/``moving`` come from :func:`seam_inputs` at ``scale``; (dx, dy) is the
    moving tile's origin in full-resolution reference-tile pixels. Only scanned content
    of both tiles is compared (the black filler around rotated scans is excluded; dark
    tissue is not). Returns (ncc, overlap pixels at full resolution); ncc is None when
    the shared content is too small to judge.
    """
    (ref_img, ref_mask), (mov_img, mov_mask) = reference, moving
    scale = float(np.clip(scale, 0.05, 1.0))
    rh, rw = ref_img.shape[:2]
    mh, mw = mov_img.shape[:2]
    ix, iy = int(round(dx * scale)), int(round(dy * scale))
    x0, y0 = max(0, ix), max(0, iy)
    x1, y1 = min(rw, ix + mw), min(rh, iy + mh)
    if x1 <= x0 or y1 <= y0:
        return None, 0
    ref = ref_img[y0:y1, x0:x1]
    mov = mov_img[y0 - iy:y1 - iy, x0 - ix:x1 - ix]
    valid = ref_mask[y0:y1, x0:x1] & mov_mask[y0 - iy:y1 - iy, x0 - ix:x1 - ix]
    count = int(np.count_nonzero(valid))
    full_count = int(round(count / (scale * scale)))
    if count < min_pixels:
        return None, full_count
    a = ref[valid].astype(np.float64)
    b = mov[valid].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if denom <= 0:
        return None, full_count
    return float(np.dot(a, b) / denom), full_count


def register_pair(
    reference_image: np.ndarray,
    moving_image: np.ndarray,
    *,
    nominal_dx: float,
    nominal_dy: float,
    detector: str,
    overlap_mode: str,
    registration_scale: float = 0.35,
    max_features: int = 12000,
    ratio: float = 0.78,
    min_matches: int = 8,
    inlier_threshold_px: float = 5.0,
    max_correction_px: float = 512.0,
) -> tuple[dict, np.ndarray]:
    """Estimate translation only; stage geometry bounds every accepted result."""
    reference_gray_full = _gray_uint8(reference_image)
    moving_gray_full = _gray_uint8(moving_image)
    reference_roi, moving_roi = search_rois(
        reference_gray_full.shape,
        moving_gray_full.shape,
        nominal_dx,
        nominal_dy,
        overlap_mode,
    )
    rx0, ry0, rx1, ry1 = reference_roi
    mx0, my0, mx1, my1 = moving_roi
    reference_crop = reference_gray_full[ry0:ry1, rx0:rx1]
    moving_crop = moving_gray_full[my0:my1, mx0:mx1]
    registration_scale = float(np.clip(registration_scale, 0.05, 1.0))
    if registration_scale < 1.0:
        reference_search = cv2.resize(
            reference_crop, None, fx=registration_scale, fy=registration_scale,
            interpolation=cv2.INTER_AREA,
        )
        moving_search = cv2.resize(
            moving_crop, None, fx=registration_scale, fy=registration_scale,
            interpolation=cv2.INTER_AREA,
        )
    else:
        reference_search, moving_search = reference_crop, moving_crop

    reference_keypoints, reference_descriptors, norm = _detect(
        reference_search, detector, max_features
    )
    moving_keypoints, moving_descriptors, _ = _detect(moving_search, detector, max_features)
    diagnostics = {
        "detector": detector,
        "overlap_mode": overlap_mode,
        "reference_roi": list(reference_roi),
        "moving_roi": list(moving_roi),
        "registration_scale": registration_scale,
        "reference_features": len(reference_keypoints),
        "moving_features": len(moving_keypoints),
        "nominal_delta_px": [float(nominal_dx), float(nominal_dy)],
        "status": "rejected",
    }
    good_matches = []
    accepted_matches = []
    if (
        reference_descriptors is not None
        and moving_descriptors is not None
        and len(reference_descriptors) >= 2
        and len(moving_descriptors) >= 2
    ):
        if norm == cv2.NORM_L2:
            matcher = cv2.FlannBasedMatcher(
                {"algorithm": 1, "trees": 5},
                {"checks": 64},
            )
            diagnostics["matcher_backend"] = "flann_kdtree"
        else:
            matcher = cv2.BFMatcher(norm, crossCheck=False)
            diagnostics["matcher_backend"] = "bf_hamming"
        pairs = matcher.knnMatch(reference_descriptors, moving_descriptors, k=2)
        good_matches = [
            pair[0]
            for pair in pairs
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
        ]
    diagnostics["ratio_matches"] = len(good_matches)

    translations = []
    candidates = []
    for match in good_matches:
        ref_pt = np.asarray(reference_keypoints[match.queryIdx].pt) / registration_scale
        mov_pt = np.asarray(moving_keypoints[match.trainIdx].pt) / registration_scale
        ref_pt += (rx0, ry0)
        mov_pt += (mx0, my0)
        delta = ref_pt - mov_pt
        correction = delta - (nominal_dx, nominal_dy)
        if float(np.linalg.norm(correction)) <= float(max_correction_px):
            translations.append(delta)
            candidates.append(match)
    diagnostics["stage_bounded_matches"] = len(candidates)

    reason = "not_enough_descriptors"
    if len(translations) >= int(min_matches):
        translations_array = np.asarray(translations, dtype=np.float32)
        center = np.median(translations_array, axis=0)
        residuals = np.linalg.norm(translations_array - center, axis=1)
        inlier_mask = residuals <= float(inlier_threshold_px)
        if int(np.count_nonzero(inlier_mask)) >= int(min_matches):
            refined = np.median(translations_array[inlier_mask], axis=0)
            correction = refined - (nominal_dx, nominal_dy)
            accepted_matches = [
                match for match, accepted in zip(candidates, inlier_mask.tolist()) if accepted
            ]
            diagnostics.update(
                {
                    "status": "accepted",
                    "measured_delta_px": [float(refined[0]), float(refined[1])],
                    "correction_px": [float(correction[0]), float(correction[1])],
                    "accepted_matches": len(accepted_matches),
                    "median_inlier_error_px": float(np.median(residuals[inlier_mask])),
                }
            )
            reason = "accepted"
        else:
            reason = "not_enough_consistent_matches"
    elif good_matches:
        reason = "not_enough_stage_bounded_matches"
    diagnostics["reason"] = reason

    measured = diagnostics.get("measured_delta_px")
    # Seam quality at the stage-only placement and at the placement actually used (a
    # rejected pair falls back to the stage placement).
    try:
        reference_seam = seam_inputs(reference_gray_full, registration_scale)
        moving_seam = seam_inputs(moving_gray_full, registration_scale)
        nominal_ncc, overlap_px = overlap_ncc(
            reference_seam, moving_seam, nominal_dx, nominal_dy, registration_scale
        )
        final_ncc = nominal_ncc
        if measured:
            final_ncc, overlap_px = overlap_ncc(
                reference_seam, moving_seam, measured[0], measured[1], registration_scale
            )
        diagnostics.update(
            {
                "seam_ncc_nominal": nominal_ncc,
                "seam_ncc_final": final_ncc,
                "seam_overlap_px": overlap_px,
            }
        )
    except Exception as exc:  # metrics must never fail a stitch
        diagnostics["seam_ncc_error"] = str(exc)
    qa_lines = [
        f"{detector.upper()} / {overlap_mode}: {diagnostics['status'].upper()}",
        f"features={len(reference_keypoints)}/{len(moving_keypoints)}  ratio={len(good_matches)}  accepted={len(accepted_matches)}",
        f"nominal dx,dy=({nominal_dx:.2f}, {nominal_dy:.2f}) px"
        + (f"  measured=({measured[0]:.2f}, {measured[1]:.2f}) px" if measured else ""),
    ]
    qa = _qa_image(
        reference_search,
        moving_search,
        reference_keypoints,
        moving_keypoints,
        accepted_matches,
        qa_lines,
    )
    return diagnostics, qa


def _overlap_area(first: dict, second: dict) -> int:
    x0 = max(first["x0"], second["x0"])
    y0 = max(first["y0"], second["y0"])
    x1 = min(first["x0"] + first["target_w"], second["x0"] + second["target_w"])
    y1 = min(first["y0"] + first["target_h"], second["y0"] + second["target_h"])
    return max(0, x1 - x0) * max(0, y1 - y0)


def _reference_index(placements, moving_index: int) -> int:
    prior = list(range(moving_index))
    overlaps = [(_overlap_area(placements[index], placements[moving_index]), index) for index in prior]
    best_overlap, best_index = max(overlaps)
    if best_overlap > 0:
        return best_index
    moving = placements[moving_index]
    return min(
        prior,
        key=lambda index: (
            placements[index]["x0"] - moving["x0"]
        ) ** 2 + (placements[index]["y0"] - moving["y0"]) ** 2,
    )


def refine_placements(
    placements: list[dict],
    *,
    detector: str,
    overlap_mode: str,
    qa_folder: str | Path | None = None,
    save_match_qa: bool = True,
    registration_scale: float = 0.35,
    max_features: int = 12000,
    ratio: float = 0.78,
    min_matches: int = 8,
    inlier_threshold_px: float = 5.0,
    max_correction_px: float = 512.0,
) -> tuple[list[dict], list[dict]]:
    if detector == "stage":
        return [dict(item) for item in placements], []
    if detector not in ("sift", "fast"):
        raise ValueError(f"Unknown registration mode: {detector}")
    refined = [dict(item) for item in placements]
    diagnostics = []
    qa_folder = Path(qa_folder).resolve() if qa_folder is not None else None
    if save_match_qa and qa_folder is not None:
        qa_folder.mkdir(parents=True, exist_ok=True)

    for moving_index in range(1, len(refined)):
        reference_index = _reference_index(placements, moving_index)
        reference = refined[reference_index]
        moving = refined[moving_index]
        nominal_dx = placements[moving_index]["x0"] - placements[reference_index]["x0"]
        nominal_dy = placements[moving_index]["y0"] - placements[reference_index]["y0"]
        reference_image = cv2.imread(str(reference["path"]), cv2.IMREAD_UNCHANGED)
        moving_image = cv2.imread(str(moving["path"]), cv2.IMREAD_UNCHANGED)
        if reference_image is None or moving_image is None:
            raise ValueError("Could not read a tile during feature registration")
        try:
            pair, qa = register_pair(
                reference_image,
                moving_image,
                nominal_dx=nominal_dx,
                nominal_dy=nominal_dy,
                detector=detector,
                overlap_mode=overlap_mode,
                registration_scale=registration_scale,
                max_features=max_features,
                ratio=ratio,
                min_matches=min_matches,
                inlier_threshold_px=inlier_threshold_px,
                max_correction_px=max_correction_px,
            )
        except Exception as exc:
            pair = {
                "detector": detector,
                "overlap_mode": overlap_mode,
                "nominal_delta_px": [float(nominal_dx), float(nominal_dy)],
                "status": "rejected",
                "reason": "registration_error",
                "error": str(exc),
            }
            qa = _qa_image(
                _gray_uint8(reference_image),
                _gray_uint8(moving_image),
                [],
                [],
                [],
                [
                    f"{detector.upper()} / {overlap_mode}: REJECTED",
                    f"registration error: {exc}",
                    "Using nominal stage placement",
                ],
            )
        pair["reference_tile_index"] = int(reference["tile"]["tile_index"])
        pair["moving_tile_index"] = int(moving["tile"]["tile_index"])
        if pair["status"] == "accepted":
            measured_dx, measured_dy = pair["measured_delta_px"]
            moving["x0"] = int(round(reference["x0"] + measured_dx))
            moving["y0"] = int(round(reference["y0"] + measured_dy))
        pair["final_canvas_xy"] = [int(moving["x0"]), int(moving["y0"])]
        if save_match_qa and qa_folder is not None:
            qa_path = qa_folder / (
                f"match_{reference_index + 1:03d}_to_{moving_index + 1:03d}_"
                f"{detector}_{overlap_mode}.png"
            )
            if cv2.imwrite(str(qa_path), qa):
                pair["qa_path"] = str(qa_path)
            else:
                pair["qa_error"] = f"Could not save match QA image: {qa_path}"
        diagnostics.append(pair)
    return refined, diagnostics


def normalize_placements(placements: list[dict], scale: float = 1.0):
    min_x = min(item["x0"] for item in placements)
    min_y = min(item["y0"] for item in placements)
    normalized = []
    for item in placements:
        target_w = max(1, int(round(item["image_shape"][1] * scale)))
        target_h = max(1, int(round(item["image_shape"][0] * scale)))
        normalized.append(
            {
                **item,
                "x0": int(round((item["x0"] - min_x) * scale)),
                "y0": int(round((item["y0"] - min_y) * scale)),
                "target_w": target_w,
                "target_h": target_h,
            }
        )
    width = max(item["x0"] + item["target_w"] for item in normalized)
    height = max(item["y0"] + item["target_h"] for item in normalized)
    return normalized, max(1, width), max(1, height)
