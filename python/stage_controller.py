#############################################################
# Controls Stage Moves and Imaging settings.
# -----------------------------------------------------------
# Humza Iqbal
# Started: December 10, 2024
#############################################################

from fix_imports import *
import RhDmsUtils as Rh
import grpc

import os, sys, json, time, re
import hashlib
import io
import subprocess
import traceback
import uuid
from contextlib import redirect_stdout
import cv2
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from skimage.metrics import structural_similarity
from RoiIdentEllPoly import (
    Normalize_Scale,
    autofocus_profile_from_rois,
    displayAcquisition_ROI,
    make_rectangle,
    resize_image_to_screen,
)
from project_management import (
    ACQUISITION_STITCH_DEFAULTS,
    STITCH_DEFAULTS_VERSION,
    ProjectManager,
    apply_acquisition_stitch_defaults,
    discard_interrupted_section,
    next_section_number as next_project_section_number,
    write_section_manifest,
)
import section_metrics
import itertools

G_CLIENT_ID = Rh.GenerateNewClientId()
metaData = []

colours = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 0, 0),      # Dark Blue
    (0, 128, 0),      # Dark Green
    (0, 0, 128),      # Dark Red
    (128, 128, 0),    # Dark Cyan
    (128, 0, 128),    # Dark Magenta
    (0, 128, 128)     # Dark Yellow
]

BUFFER4WIDTHHEIGTPERCENTAGE = 0.2
MOSAIC_ENABLED = True
DEFAULT_MOSAIC_SPLIT_X = 1
DEFAULT_MOSAIC_SPLIT_Y = 1
MOSAIC_FORCE_DEFAULT_GRID = False
PRE_OVERVIEW_STAGE_TEST_ENABLED = False
PRE_OVERVIEW_STAGE_TEST_MOVE_UM = 100.0
USE_CENTERED_OVERVIEW_AUTOFOCUS = False
CENTERED_AUTOFOCUS_SIZE_UM = 10.0
ACTIVE_PROJECT = None
PROJECT_MANAGER = None

# Import-safe defaults.  ``main`` replaces these with monitor settings on each
# callback, while keeping the geometry helpers directly testable.
UI_PARAMS = {}
FOVO = 100.0
DWELLO = 4.0
PIXELCO = 4000
FOVR = 100.0
PIXELCR = 10000
DWELLR = 4.0
MAX_ATTEMPTS = 3
HALF_RANGE_VAL = 1e-5
STEP_SIZE = 3e-6
STIG_EVERY_N = 3
MAX_ATTEMPTS_STIG = 2
RANGE_STIG = 1e-6
STEP_SIZE_STIG = 1e-6
MAX_LOOKBACK_SECTIONS = 3
MAX_SKIP_SECTIONS = 3
stig_counter_path = ""
skip_counter_path = ""
shutdown_pending_path = ""
stage_position_path = ""
tile_state_path = ""
pre_overview_reposition_state_path = ""
autofocus_region_path = ""
section_context_path = ""
event_journal_path = ""
overview_polarity_path = ""
bboxes_folder = ""
matches_folder = ""
qa_folder = ""
SIFT_PARAMS = {
    "edgeThreshold": 10,
    "sigma": 1.6,
    "contrastThreshold": 0.04,
    "nOctaveLayers": 3,
}
FEATURE_DETECTOR = "FAST_BRIEF"

# Microscope Communication

def generate_run_af_json(jsons_geo=None, logger=None, half_range_m=None, step_m=None):
    """
    Build the explicit AF command from the external overview selection.  half_range_m and
    step_m override the configured search (see plan_autofocus); None keeps af_half_range/af_step.
    """
    half_range_m = float(HALF_RANGE_VAL if half_range_m is None else half_range_m)
    step_m = float(STEP_SIZE if step_m is None else step_m)
    af_rect = (
        None if USE_CENTERED_OVERVIEW_AUTOFOCUS
        else autofocus_rectangle_real(jsons_geo, logger=logger)
    )
    if (
        af_rect is None
        and not USE_CENTERED_OVERVIEW_AUTOFOCUS
        and str(UI_PARAMS.get("autofocus_policy", "external_overview_only"))
        == "external_overview_only"
    ):
        if logger:
            logger.log(
                "Autofocus was not issued: external_overview_only requires a valid "
                "confirmed autofocus rectangle.",
                level="ERROR",
            )
        return build_fail_beam_off_response()
    if af_rect is None:
        af_size_m = float(CENTERED_AUTOFOCUS_SIZE_UM) / 1e6
        af_x_m, af_y_m = 0.0, 0.0
        af_w_m, af_h_m = af_size_m, af_size_m
        af_rot = 0.0
        if logger:
            reason = (
                "the centred-autofocus compatibility switch is enabled"
                if USE_CENTERED_OVERVIEW_AUTOFOCUS
                else "no valid saved autofocus selection was available"
            )
            logger.log(
                f"AF fallback: {reason}; using {CENTERED_AUTOFOCUS_SIZE_UM:g}x"
                f"{CENTERED_AUTOFOCUS_SIZE_UM:g} um at overview offset (0, 0).",
                level="WARN",
            )
    else:
        af_x_m = af_rect["offset_x_um"] * 1e-6
        af_y_m = af_rect["offset_y_um"] * 1e-6
        af_w_m = af_rect["width_um"] * 1e-6
        af_h_m = af_rect["height_um"] * 1e-6
        af_rot = af_rect["rotation_deg"]

    # The selected, offset rectangle must fit inside the AF scan field.
    af_fov_m = max(
        12e-6,
        2.0 * (abs(af_x_m) + 0.5 * af_w_m),
        2.0 * (abs(af_y_m) + 0.5 * af_h_m),
    )
    if logger:
        logger.log(
            "Issuing autofocus command: "
            f"offset=({af_x_m * 1e6:.3f}, {af_y_m * 1e6:.3f}) um, "
            f"area={af_w_m * 1e6:.3f}x{af_h_m * 1e6:.3f} um, "
            f"rotation={af_rot:.2f} deg, beam FOV={af_fov_m * 1e6:.3f} um, "
            f"search +/-{half_range_m * 1e6:.1f} um in {step_m * 1e6:.1f} um steps.",
            level="INFO",
        )
        logger.log(
            "Autofocus uses an offset beam geometry within the overview field; it does not "
            "issue a stage move. Mosaic stage targets remain referenced to the overview "
            "centre recorded before autofocus.",
            level="INFO",
        )
    return {
        "Status": {
            "Command": "Continue"
        },
        "AutoFocus": {
            "StackName": "Af",
            "Settings": {
                "Shape": {
                    "Beam": {"Name": "SEM", "Fov": {"Value": af_fov_m, "Unit": "m" }},
                    "Probe": {"Id": "Do not change"},
                    "Geometries": [
                        {
                            "Rectangle": {
                                "Rotation": {"Unit": "deg", "Value": af_rot},
                                "Offset": {
                                    "X": {"Unit": "m", "Value": af_x_m},
                                    "Y": {"Unit": "m", "Value": af_y_m}
                                },
                                "Width": {"Unit": "m", "Value": af_w_m},
                                "Height": {"Unit": "m", "Value": af_h_m}
                            }
                        }
                    ]
                },
                "Apply": True,
                "AutofocusSettings": {
                    "MaxAttempts": MAX_ATTEMPTS,
                    "HalfRange": {"Unit": "m", "Value": half_range_m},
                    "Step": {"Unit": "m", "Value": step_m},
                    "Mode": "Explicit"
                }
            }
        }
    }


def generate_run_as_json(jsons_geo=None, logger=None):
    mapped = autofocus_rectangle_real(jsons_geo, logger=logger) if jsons_geo is not None else None
    if mapped is not None:
        af_x_m = mapped["offset_x_um"] * 1e-6
        af_y_m = mapped["offset_y_um"] * 1e-6
        af_w_m = mapped["width_um"] * 1e-6
        af_h_m = mapped["height_um"] * 1e-6
        af_rot = mapped["rotation_deg"]
        af_fov_m = max(
            12e-6,
            2.0 * (abs(af_x_m) + 0.5 * af_w_m),
            2.0 * (abs(af_y_m) + 0.5 * af_h_m),
        )
    else:
        af_x_m = af_y_m = 0.0
        af_w_m = af_h_m = 10e-6
        af_rot = 0.0
        af_fov_m = 12e-6
    if logger:
        logger.log(
            "Issuing AutoStig at external AF geometry: "
            f"offset=({af_x_m * 1e6:.3f}, {af_y_m * 1e6:.3f}) um, "
            f"size={af_w_m * 1e6:.3f}x{af_h_m * 1e6:.3f} um, "
            f"rotation={af_rot:.2f} deg.",
            level="INFO",
        )
    return {
        "Status": {
            "Command": "Continue"
        },
        "AutoStig": {
            "StackName": "As",
            "Settings": {
                "Shape": {
                    "Beam": {"Name": "SEM", "Fov": {"Value": af_fov_m, "Unit": "m" }},
                    "Probe": {"Id": "Do not change"},
                    "Geometries": [
                        {
                            "Rectangle": {
                                "Rotation": {"Unit": "deg", "Value": af_rot},
                                "Offset": {
                                    "X": {"Unit": "m", "Value": af_x_m},
                                    "Y": {"Unit": "m", "Value": af_y_m}
                                },
                                "Width": {"Unit": "m", "Value": af_w_m},
                                "Height": {"Unit": "m", "Value": af_h_m}
                            }
                        }
                    ]
                },
                "Apply": True,
                "AutoStigSettings": {
                    "MaxAttempts": MAX_ATTEMPTS_STIG,
                    "Convergence": {"Unit": "m", "Value": RANGE_STIG},
                    "Step": {"Unit": "m", "Value": STEP_SIZE_STIG},
                    "Mode": "Explicit"
                }
            }
        }
    }


def read_stig_counter() -> int:
    try:
        with open(stig_counter_path, "r") as f:
            return int(f.read().strip())
    except Exception:
        return 0

def write_stig_counter(v: int):
    try:
        with open(stig_counter_path, "w") as f:
            f.write(str(int(v)))
    except Exception:
        pass

def should_run_stig() -> bool:
    if STIG_EVERY_N <= 0:
        return False
    return read_stig_counter() >= (STIG_EVERY_N - 1)


def read_skip_counter() -> int:
    try:
        with open(skip_counter_path, "r") as f:
            return int(f.read().strip())
    except Exception:
        return 0


def write_skip_counter(v: int):
    try:
        with open(skip_counter_path, "w") as f:
            f.write(str(int(v)))
    except Exception:
        pass


def read_shutdown_pending() -> bool:
    try:
        with open(shutdown_pending_path, "r") as f:
            return f.read().strip().lower() in ("1", "true", "yes")
    except Exception:
        return False


def write_shutdown_pending(v: bool):
    try:
        with open(shutdown_pending_path, "w") as f:
            f.write("1" if v else "0")
    except Exception:
        pass


def read_last_stage_position_m():
    """
    Returns (x_m, y_m) from the last persisted stage position, or (None, None).
    """
    try:
        with open(stage_position_path, "r") as f:
            obj = json.load(f)
        return float(obj.get("x_m")), float(obj.get("y_m"))
    except Exception:
        return None, None


def write_last_stage_position_m(x_m, y_m):
    try:
        with open(stage_position_path, "w") as f:
            json.dump({"x_m": float(x_m), "y_m": float(y_m)}, f, indent=2)
    except Exception:
        pass


def read_tile_state():
    try:
        with open(tile_state_path, "r") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {"active": False}


def write_json_atomic(path, value):
    """Replace a small state file atomically so callbacks never read half JSON."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(
            value,
            f,
            indent=2,
            default=lambda obj: obj.item() if isinstance(obj, np.generic) else obj.tolist()
            if isinstance(obj, np.ndarray) else str(obj),
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def write_tile_state(state_obj):
    try:
        write_json_atomic(tile_state_path, state_obj)
        return True
    except Exception:
        return False


def clear_tile_state():
    write_tile_state({"schema_version": 2, "active": False})


def append_acquisition_event(event_type, **fields):
    """Append a project-scoped state transition without writing to stdout."""
    path = globals().get("event_journal_path")
    if not path:
        return False
    event = {
        "timestamp": datetime.now().isoformat(),
        "event": str(event_type),
        "project_id": getattr(ACTIVE_PROJECT, "project_id", None),
        **fields,
    }
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, default=str) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return True
    except Exception:
        return False


def read_pre_overview_reposition_state():
    try:
        with open(pre_overview_reposition_state_path, "r") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {"active": False}


def write_pre_overview_reposition_state(state_obj):
    try:
        write_json_atomic(pre_overview_reposition_state_path, state_obj)
    except Exception:
        pass


def clear_pre_overview_reposition_state():
    write_pre_overview_reposition_state({"active": False})


def read_autofocus_region():
    try:
        with open(autofocus_region_path, "r") as f:
            value = json.load(f)
        if isinstance(value, dict) and int(value.get("version", 0)) == 2:
            return value
    except Exception:
        pass
    return None


def write_autofocus_region(value):
    try:
        write_json_atomic(autofocus_region_path, value)
        return True
    except Exception:
        return False


def read_section_context():
    try:
        with open(section_context_path, "r") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def write_section_context(value):
    try:
        write_json_atomic(section_context_path, value)
        return True
    except Exception:
        return False


def clear_section_context():
    try:
        if os.path.exists(section_context_path):
            os.remove(section_context_path)
    except Exception:
        pass


def build_finish_response():
    return {
        "Status": {
            "Command": "Finish",
            "Messages": [
                "All good"
            ]
        }
    }


def build_fail_beam_off_response():
    return {
        "Status": {
            "Command": "Fail"
        },
        "Microscope": {
            "StackName": "Microscope",
            "Settings": {
                "BeamState": {
                    "TargetValue": "Off"
                }
            }
        }
    }


def apply_beam_on(response, logger=None):
    """
    Ask the column to switch the beam on as part of a start-of-section response.

    Every failure path here returns BeamState Off and, historically, nothing ever turned it
    back on again: one failed section left the beam off, so every later section imaged a
    dark, signal-free field and could never match.  Re-asserting beam-on when a section
    starts makes a single failure cost one section instead of the rest of the run.

    The value is configurable because BeamState is part of the orchestrator's JSON contract
    rather than the .proto/schema set in this repo, so it cannot be validated from here.
    Set beam_on_at_section_start=false to disable if the column rejects the command.
    """
    if not bool(UI_PARAMS.get("beam_on_at_section_start", True)):
        return response
    target = str(UI_PARAMS.get("beam_on_target_value", "On"))
    response["Microscope"] = {
        "StackName": "Microscope",
        "Settings": {
            "BeamState": {
                "TargetValue": target
            }
        }
    }
    if logger:
        logger.log(
            f"Requesting BeamState '{target}' at section start so a previous failure's "
            "beam-off cannot silently darken this section.",
            level="INFO",
        )
    return response


def build_success_no_action_response():
    return {
        "Status": {
            "Command": "Success",
            "Messages": [
                "Info. no further action required at this site."
            ]
        }
    }


# Monitor Communication

def load_params_from_ui_format(params_path):
    # Defaults matching your UI defaults (merged)
    defaults = {
        "overview_fov": 100,
        "overview_pixelcount": 4000,
        "overview_dwell": 4,
        "roi_fov": 100,
        "roi_pixelcount": 10000,
        "roi_dwell": 4,
        "buffer_width_percentage": 20,
        "use_pyramids": False,
        "sift_edgeThreshold": 10,
        "sift_sigma": 1.6,
        "sift_contrastThreshold": 0.04,
        "sift_nOctaveLayers": 3,
        "FOV": 100,
        "edgeThreshold": 1000,
        "contrastThreshold": 0.04,
        "sigma": 1.6,
        "feature_detector": "FAST_BRIEF",   # ["FAST_BRIEF", "FAST_BRISK", "SIFT"]
        "use_clahe": False,
        "clahe_clip": 2.0,
        "clahe_grid_x": 8,
        "clahe_grid_y": 8,
        "use_blur": False,
        "blur_kernel": 5,
        "pyramid_levels": 3,
        "pyramid_margin_frac": 0.15,
        "af_max_attempts": 3,
        "af_half_range": 1e-5,
        "af_step": 3e-6,
        "stig_every_n": 3,
        "as_max_attempts": 2,
        "as_convergence": 1e-6,
        "as_step": 1e-6,
        "max_lookback_sections": 3,
        "max_skip_sections": 3,
        "mosaic_split_x": DEFAULT_MOSAIC_SPLIT_X,
        "mosaic_split_y": DEFAULT_MOSAIC_SPLIT_Y,
        "mosaic_overlap_x_percent": 10.0,
        "mosaic_overlap_y_percent": 10.0,
        "stage_position_tolerance_um": 2.0,
        "autofocus_policy": "external_overview_only",
        "autofocus_roi_margin_um": 0.0,
        "enable_stitching": True,
        "stitch_in_background": True,
        "stitch_blend": ACQUISITION_STITCH_DEFAULTS["stitch_blend"],
        "stitch_preview_max_dimension": 3000,
        "stitch_registration": ACQUISITION_STITCH_DEFAULTS["stitch_registration"],
        "stitch_overlap_search": ACQUISITION_STITCH_DEFAULTS["stitch_overlap_search"],
        "stitch_match_qa": True,
        "stitch_registration_scale": 0.35,
        "stitch_registration_max_features": 12000,
        "stitch_registration_ratio": 0.78,
        "stitch_registration_min_matches": 8,
        "stitch_registration_inlier_threshold_px": 5.0,
        "stitch_registration_max_correction_px": 512.0,
        "stitch_mask_inset_px": ACQUISITION_STITCH_DEFAULTS["stitch_mask_inset_px"],
        "stitch_mask_qa": False,
        "stitch_defaults_version": STITCH_DEFAULTS_VERSION,
        "remove_scale_shear": False,
        "translation_rotation_only": False,
        "matching_mode": "roi_template",
        "row_flip_180": False,
        "auto_row_flip": True,
        "match_max_rotation_delta_deg": 30.0,
        "match_min_inliers": 8,
        "match_min_inlier_ratio": 0.05,
        "match_min_inside_fraction": 0.9,
        "rotation_search_fallback": True,
        "rotation_search_step_deg": 5,
        "rotation_search_size": 512,
        "rotation_search_min_response": 0.15,
        "rotation_search_expect_flip_angles": True,
        "rotation_search_angle_tolerance_deg": 35.0,
        "overview_exposure_check": True,
        "overview_exposure_min_ratio": 0.5,
        "overview_polarity": "auto",  # ["auto", "as_grabbed", "invert"]
        "overview_polarity_min_confidence": 0.1,
        "af_host_retry": True,
        "af_retry_max_duration_s": 120.0,
        "hung_command_memory_hours": 72.0,
        "skip_af_after_hang": False,
        "af_adaptive_range": True,
        "af_reference_sections": 5,
        "af_drift_margin": 1.5,
        "af_max_half_range_um": 30.0,
        "af_min_sharpness_ratio": 0.65,
        "af_max_stig_delta_pct": 1.5,
        "af_coarse_half_range_um": 120.0,
        "af_coarse_step_um": 15.0,
        "instrument_callback_warn_minutes": 3.0,
        "tile_polarity_min_correlation": 0.5,
        "tile_polarity_min_margin": 0.15,
        "tile_polarity_work_um_per_px": 0.5,
        # Per-tile sharpness for metrics/section_metrics.* (about 1 s per 8k x 8k tile).
        "metrics_tile_focus": True,
        "beam_on_at_section_start": True,
        "beam_on_target_value": "On",
        "reference_override_for_section": 0,
        "reference_override_section": 0,
        "full_overview_scale": 0.5,
        "max_match_features": 50000,
        "bf_max_features": 12000,
    }

    if not os.path.exists(params_path):
        return defaults
    try:
        with open(params_path, "r") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            return defaults
    except (OSError, ValueError, TypeError):
        return defaults
    apply_acquisition_stitch_defaults(loaded)
    for k, v in defaults.items():
        if k not in loaded:
            loaded[k] = v
    return loaded

# Logging

class Logger:
    def __init__(self, file_name="logfile.txt", log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.file_path = os.path.join(log_dir, file_name)
        
        with open(self.file_path, 'a') as f:
            f.write(f"\n--- Logging started at {datetime.now()} ---\n")
    
    def log(self, message, level="INFO"):
        """Write a log message with a timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] [{level}] {message}\n"
        
        with open(self.file_path, 'a') as f:
            f.write(log_message)
            
    def clear(self):
        """Clear the log file."""
        with open(self.file_path, 'w') as f:
            f.write(f"--- Log cleared at {datetime.now()} ---\n")


def update_section_status(section_number, status, logger=None, **fields):
    """Persist authoritative project section progress without breaking callbacks."""
    if ACTIVE_PROJECT is None:
        return None
    try:
        value = write_section_manifest(ACTIVE_PROJECT, int(section_number), status, **fields)
        if logger:
            logger.log(
                f"Section manifest: project={ACTIVE_PROJECT.project_id}, "
                f"section={int(section_number)}, status={status}.",
                level="INFO",
            )
        return value
    except Exception as exc:
        if logger:
            logger.log(f"Could not write section manifest: {exc}", level="ERROR")
        return None


# Feature Detection functions

def detect_and_compute_sift(img1, img2, SIFT_params = None):
    """Detect keypoints and compute descriptors using SIFT."""
    if SIFT_params is None:
        edgeThreshold = 10
        sigma = 1.6
        contrastThreshold = 0.04
        nOctaveLayers = 3
    else:
        edgeThreshold = SIFT_params["edgeThreshold"] 
        sigma = SIFT_params["sigma"]
        contrastThreshold = SIFT_params["contrastThreshold"]
        nOctaveLayers = SIFT_params["nOctaveLayers"]
    sift = cv2.SIFT_create(nOctaveLayers = nOctaveLayers, edgeThreshold=edgeThreshold, sigma = sigma, contrastThreshold=contrastThreshold)
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)
    return kp1, des1, kp2, des2


def detect_and_compute_orb(img1, img2):
    """Detect keypoints and compute descriptors using ORB."""
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    return kp1, des1, kp2, des2


def detect_and_compute_fast_brief(img1, img2):
    """
    Detect keypoints using FAST, then compute descriptors using BRIEF.
    Also requires xfeatures2d from opencv-contrib-python.
    """
    # FAST for keypoint detection
    # TODO: https://stackoverflow.com/questions/63651619/why-is-fast-orb-bad-at-finding-keypoints-near-the-edge-of-an-image
    fast = cv2.FastFeatureDetector_create(threshold=30, nonmaxSuppression=True)
    kp1 = fast.detect(img1, None)
    kp2 = fast.detect(img2, None)

    # BRIEF lives in opencv-contrib, while this repository pins opencv-python.
    # Fall back to the built-in BRISK descriptor so the default mode remains
    # usable on a clean requirements.txt installation.
    if hasattr(cv2, "xfeatures2d") and hasattr(cv2.xfeatures2d, "BriefDescriptorExtractor_create"):
        descriptor = cv2.xfeatures2d.BriefDescriptorExtractor_create()
    else:
        descriptor = cv2.BRISK_create()
    kp1, des1 = descriptor.compute(img1, kp1)
    kp2, des2 = descriptor.compute(img2, kp2)
    return kp1, des1, kp2, des2


def detect_and_compute_fast_brisk(img1, img2):
    """
    Detect keypoints using FAST, then compute descriptors using BRISK.
    BRISK is available in main OpenCV (no xfeatures2d needed).
    """
    fast = cv2.FastFeatureDetector_create(threshold=30, nonmaxSuppression=True)
    kp1 = fast.detect(img1, None)
    kp2 = fast.detect(img2, None)

    # BRISK descriptor
    brisk = cv2.BRISK_create()
    kp1, des1 = brisk.compute(img1, kp1)
    kp2, des2 = brisk.compute(img2, kp2)
    return kp1, des1, kp2, des2


def compute_features_and_descriptors(gray1, gray2, feature_detector, scale_factor, logger, SIFT_params):
    kp1_full = []
    kp2_full = []
    norm_type = cv2.NORM_L2
    
    # TODO: different interpolation method?
    resize1 = cv2.resize(gray1, (0, 0), fx=scale_factor, fy=scale_factor)
    resize2 = cv2.resize(gray2, (0, 0), fx=scale_factor, fy=scale_factor)

    start = time.time()
    if feature_detector == "SIFT":
        kp1, des1, kp2, des2 = detect_and_compute_sift(resize1, resize2, SIFT_params=SIFT_params)
    elif feature_detector == "ORB":
        kp1, des1, kp2, des2 = detect_and_compute_orb(resize1, resize2)
        # ORB descriptors are binary, so NORM_HAMMING is recommended
        norm_type = cv2.NORM_HAMMING
    elif feature_detector == "FAST_BRIEF":
        kp1, des1, kp2, des2 = detect_and_compute_fast_brief(resize1, resize2)
        # ditto
        norm_type = cv2.NORM_HAMMING
    elif feature_detector == "FAST_BRISK":
        kp1, des1, kp2, des2 = detect_and_compute_fast_brisk(resize1, resize2)
        # ditto
        norm_type = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unsupported feature detector: {feature_detector}")
    end = time.time()
    logger.log(f"Feature Detection took {end - start} seconds.", level="INFO")

    if des1 is None or des2 is None:
        if des1 is None and des2 is None:
            logger.log("No descriptors found in either image.", level="BUG")
        elif des1 is None:
            logger.log("No descriptors found in first image.", level="BUG")
        else:
            logger.log("No descriptors found in second image.", level="BUG")
        return None, None, None, None, norm_type  # signal failure

    logger.log(f"Number of descriptors in template: {des1.shape if hasattr(des1,'shape') else '?'} "
            f"and in overview: {des2.shape if hasattr(des2,'shape') else '?'}")

    for kp in kp1:
        kp1_full.append(cv2.KeyPoint(kp.pt[0] / scale_factor, kp.pt[1] / scale_factor, kp.size / scale_factor, kp.angle, kp.response, kp.octave, kp.class_id))
    
    for kp in kp2:
        kp2_full.append(cv2.KeyPoint(kp.pt[0] / scale_factor, kp.pt[1] / scale_factor, kp.size / scale_factor, kp.angle, kp.response, kp.octave, kp.class_id))

    return kp1_full, kp2_full, des1, des2, norm_type


# Shape Transformations and Utilities

def constrain_affine_to_rotation_translation(M, logger=None):
    """
    Removes scale and shear from a 2x3 affine transform, leaving only rotation + translation.
    """
    if M is None or M.shape != (2, 3):
        if logger: logger.log("Affine constraint skipped: invalid matrix.", "WARN")
        return M

    A = M[:, :2].astype(np.float64)
    # Polar decomposition to extract the rotation (closest orthonormal matrix)
    U, _, Vt = np.linalg.svd(A)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    # Replace the linear part with pure rotation, keep translation
    M_rot = np.hstack([R, M[:, 2:]])
    if logger: logger.log(f"Affine constrained to rotation+translation:\n{M_rot}", "INFO")
    return M_rot


def crop_rotated_from_yup(image, tl_yup, br_yup, rotation_deg, logger=None):
    """
    Returns a rectified (rotation-aware) crop of the ROI defined by (tl, br, angle).
    - tl_yup, br_yup: (x, y_up) corners of the *unrotated* box defining width/height.
    - rotation_deg: CCW degrees.
    Output is an image of size (h, w) aligned with the ROI.
    """
    H, W = image.shape[:2]

    # width/height in your (x, y_up) space
    w = float(br_yup[0] - tl_yup[0])
    h = float(tl_yup[1] - br_yup[1])
    if w <= 0 or h <= 0:
        if logger: logger.log(f"crop_rotated_from_yup: non-positive size w={w}, h={h}", "WARN")
        return None

    # 4 ROI corners in *screen* coords (x right, y down), with rotation applied
    poly = rotated_poly_from_aabb_yup(image, tl_yup, br_yup, rotation_deg)  # shape (4,2), order [tl,tr,br,bl] in screen coords

    # Build an affine that maps the rotated ROI to an axis-aligned rectangle (0,0)-(w,h)
    # Use three points: tl -> (0,0), tr -> (w,0), br -> (w,h)
    src = np.float32([poly[0], poly[1], poly[2]])           # screen coords
    dst = np.float32([[0, 0], [w, 0], [w, h]])              # rectified coords

    M = cv2.getAffineTransform(src, dst)
    warped = cv2.warpAffine(
        image, M, (int(round(w)), int(round(h))),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    return warped


def crop_expanded_template_from_prev(prev_full_img, base_tl, base_br, prev_rotation_deg, scale_k, logger=None):
    """
    From the previous FULL image, take the base ROI (base_tl, base_br) and expand it
    by 'scale_k' around center, then rotation-rectify and return the crop.
    """
    tl_k, br_k = scale_aabb_yup_around_center(base_tl, base_br, scale_k)
    tl_k, br_k = clamp_aabb_yup_to_image(prev_full_img, tl_k, br_k)
    tmpl_k = crop_rotated_from_yup(prev_full_img, tl_k, br_k, prev_rotation_deg, logger=logger)
    if tmpl_k is None and logger:
        logger.log(f"crop_expanded_template failed for scale {scale_k}", "WARN")
    return tmpl_k, tl_k, br_k


def clamp_aabb_yup_to_image(image, tl, br):
    H, W = image.shape[:2]
    x1, y1 = tl
    x2, y2 = br
    x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W - 1, x2))
    y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H - 1, y2))
    # Ensure tl is top-left (y_up >=) and br is bottom-right (y_up <=)
    tlc = (min(x1, x2), max(y1, y2))
    brc = (max(x1, x2), min(y1, y2))
    return tlc, brc

def scale_aabb_yup_around_center(tl, br, scale):
    """
    Expand/shrink an axis-aligned (x, y_up) AABB by 'scale' about its center.
    scale=3 -> triple width & height; 1 -> same size.
    """
    cx = 0.5*(tl[0] + br[0]); cy = 0.5*(tl[1] + br[1])  # (x, y_up)
    w  = (br[0] - tl[0]);      h  = (tl[1] - br[1])
    nw = max(1e-6, w*scale);   nh = max(1e-6, h*scale)
    ntl = (cx - nw*0.5, cy + nh*0.5)
    nbr = (cx + nw*0.5, cy - nh*0.5)
    return ntl, nbr


def angle_cw_yup_to_ccw_screen(a_deg: float) -> float:
    """
    Convert your internal CW (y-up) angle to CCW (y-down) for the microscope.
    Net effect is a sign flip, then normalize into [0,360).
    """
    return (-float(a_deg)) % 360.0


def enforce_min_size_yup(tl, br, min_px=1.0):
    """
    Ensure width/height are positive to avoid zero/negative crops after clamping.
    Returns adjusted (tl, br) in (x, y_up).
    """
    x1, y1 = tl; x2, y2 = br
    if (x2 - x1) < min_px:
        cx = 0.5*(x1+x2)
        x1, x2 = cx - min_px*0.5, cx + min_px*0.5
    if (y1 - y2) < min_px:
        cy = 0.5*(y1+y2)
        y1, y2 = cy + min_px*0.5, cy - min_px*0.5
    return (x1, y1), (x2, y2)


def expand_aabb_yup(tl, br, frac, image=None):
    """
    Expand an AABB by 'frac' of its width/height on each side.
    If image is given, clamp & harden to image bounds.
    """
    frac = max(0.0, float(frac))
    scale = 1.0 + 2.0 * frac
    ntl, nbr = scale_aabb_yup_around_center(tl, br, scale)
    if image is not None:
        ntl, nbr = clamp_and_harden(image, ntl, nbr, min_px=1.0)
    return ntl, nbr


def rebase_roi_to_subimage(roi_full, sub_tl_full, sub_br_full):
    """
    Convert a full-image ROI ((x1,y1_up),(x2,y2_up)) into sub-image coords
    defined by the crop (sub_tl_full, sub_br_full) in (x, y_up).
    """
    (ftl, fbr) = roi_full
    x0, y0_up = sub_tl_full
    _, y1_up = sub_br_full  # bottom y_up of the sub-image
    stl = (ftl[0] - x0, ftl[1] - y1_up)
    sbr = (fbr[0] - x0, fbr[1] - y1_up)
    return stl, sbr


def offset_roi_from_sub_to_full(tl_sub, br_sub, sub_tl_full, sub_br_full):
    """
    Map a sub-image ROI back to full-image coords.
    """
    x0, _       = sub_tl_full
    _, y1_up    = sub_br_full
    tl_full = (tl_sub[0] + x0, tl_sub[1] + y1_up)
    br_full = (br_sub[0] + x0, br_sub[1] + y1_up)
    return tl_full, br_full


def clamp_and_harden(image, tl, br, min_px=1.0):
    tl, br = clamp_aabb_yup_to_image(image, tl, br)
    tl, br = enforce_min_size_yup(tl, br, min_px=min_px)
    return tl, br


def transform_point(matrix, point):
    """
    Partial affine transform with homogenous coordinates.
    """
    npx = matrix[0,0]*point[0] + matrix[0,1]*point[1] + matrix[0,2]
    npy = matrix[1,0]*point[0] + matrix[1,1]*point[1] + matrix[1,2]

    return (npx, npy)


def remove_reflection(matrix):
    """
    Checks if determinant of non translation part of matrix is negative, since this implies reflection.
    Also returns bool for if matrix is good match (reflection means not good match in first place)
    """
    det_non_translation = np.linalg.det(matrix[:, :2])
    if det_non_translation < 0:
        matrix[:, :2] *= -1
        return matrix, False
    return matrix, True


def bounding_box_proportion_check(pwidth, pheight, nwidth, nheight, logger):
    good_match = True
    logger.log(f"[{nwidth - pwidth}], [{pwidth * BUFFER4WIDTHHEIGTPERCENTAGE}]", level="INFO")
    logger.log(f"[{nheight - pheight}], [{pheight * BUFFER4WIDTHHEIGTPERCENTAGE}]", level="INFO")

    if abs(nwidth - pwidth) > pwidth * BUFFER4WIDTHHEIGTPERCENTAGE:
        good_match = False
    if abs(nheight - pheight) > pheight * BUFFER4WIDTHHEIGTPERCENTAGE:
        good_match = False
    
    return good_match


def make_bf(norm_type):
    # norm_type: cv2.NORM_L2 (SIFT) or cv2.NORM_HAMMING (binary)
    return cv2.BFMatcher(norm_type, crossCheck=False)

def knn_ratio_filter(matcher, des1, des2, ratio=0.75, k=2):
    raw_knn = matcher.knnMatch(des1, des2, k=k)
    good = []
    for pair in raw_knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def limit_descriptors(des, kps, max_count, rng=None):
    """
    If len(des) > max_count, randomly subsample *with* consistent kp slicing.
    Returns (des_used, kps_used, idx_map) where idx_map maps local indices -> original.
    This is for BF matcher which has max 2**18 input
    """
    N = len(des)
    max_count = max(1, int(max_count))
    if N <= max_count:
        idx = np.arange(N)
    else:
        if kps is not None and len(kps) == N:
            # Stable selection is important for overview-to-overview matching.
            responses = np.asarray([float(kp.response) for kp in kps])
            idx = np.argpartition(responses, -max_count)[-max_count:]
        else:
            if rng is None:
                rng = np.random.default_rng(0)
            idx = rng.choice(N, size=max_count, replace=False)
    idx_sorted = np.sort(idx)
    des_used = des[idx_sorted]
    if kps is None:
        kps_used = None
    else:
        # slice keypoints consistently
        kps_used = [kps[i] for i in idx_sorted]
    return des_used, kps_used, idx_sorted


def make_flann(detector, des_dtype):
    """
    Returns a configured cv2.FlannBasedMatcher for either SIFT (float32, KDTree)
    or binary descriptors (uint8, LSH).
    """
    if detector == "SIFT" or (des_dtype == np.float32):
        # KD-Tree for float descriptors
        index_params  = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE=1
        search_params = dict(checks=64)             # increase for higher recall
        return cv2.FlannBasedMatcher(index_params, search_params)
    else:
        # LSH for binary descriptors (FAST_BRIEF, FAST_BRISK, ORB, BRISK)
        # ORB/BRISK/BRIEF produce uint8 descriptors; keep that dtype
        index_params  = dict(algorithm=6,           # FLANN_INDEX_LSH=6
                             table_number=12,       # 6–30
                             key_size=20,           # 10–20
                             multi_probe_level=2)   # 0–2
        search_params = dict(checks=64)
        return cv2.FlannBasedMatcher(index_params, search_params)


def bounding_box_calculation(M, img1, img2, prev_roi, logger):
    h1, w1 = img1.shape[:2]
    H2, W2 = img2.shape[:2]

    # template of BB to transform 
    corners = np.array([[0, 0],
                        [w1, 0],
                        [w1, h1],
                        [0,  h1]], dtype=np.float64)  # 4x2

    ones = np.ones((4, 1), dtype=np.float64)
    pts1 = np.hstack([corners, ones])
    rot = (pts1 @ M.T).astype(np.float64)  # 4x2 screen coords

    # get angle, derotate to get axis aligned tl and br
    angle_deg = estimate_rotation_deg_from_affine(M)
    angle_rad = np.deg2rad(angle_deg)
    R = np.array([[np.cos(angle_rad), -np.sin(angle_rad)],
                  [np.sin(angle_rad),  np.cos(angle_rad)]], dtype=np.float64)
    R_inv = R.T  # inverse rotation

    A = M[:, :2].astype(np.float64)
    t = M[:, 2]
    cx, cy = w1 / 2.0, h1 / 2.0
    center_affine = (A @ np.array([cx, cy]) + t).astype(np.float64)

    rot_deproj = ((rot - center_affine) @ R_inv.T) + center_affine
    min_x, min_y = rot_deproj[:, 0].min(), rot_deproj[:, 1].min()
    max_x, max_y = rot_deproj[:, 0].max(), rot_deproj[:, 1].max()
    ntl = (min_x, H2 - min_y)
    nbr = (max_x, H2 - max_y)

    logger.log(f"Affine rotation: {angle_deg:.2f}", "INFO")

    nwidth  = nbr[0] - ntl[0]
    nheight = ntl[1] - nbr[1]

    ptl, pbr = prev_roi
    pwidth  = pbr[0] - ptl[0]
    pheight = ptl[1] - pbr[1]

    try:
        poly_curr = rot  # 4x2 screen
        poly_prev = rotated_poly_from_aabb_yup(img2, ptl, pbr, 0.0)  # returns screen coords
        draw_overlay(img2, "translation shown", [poly_curr, poly_prev], logger=logger)
    except Exception as e:
        if logger: logger.log(f"bbox viz error: {e}", "WARN")

    translation = (ptl[0] - ntl[0], ptl[1] - ntl[1])
    good_match  = bounding_box_proportion_check(pwidth, pheight, nwidth, nheight, logger)

    # The width/height check above is vacuous once the affine is constrained to
    # rotation+translation, because scale is then 1 by construction.  A similarity fitted
    # to a wrong correspondence cluster can therefore report perfect proportions while
    # placing the ROI far outside the search image, where clamping silently collapses it
    # into a degenerate box.  Require the matched ROI to actually sit inside the image.
    centre_x = 0.5 * (ntl[0] + nbr[0])
    centre_y_up = 0.5 * (ntl[1] + nbr[1])
    inside_fraction = aabb_inside_fraction(W2, H2, ntl, nbr)
    min_inside = float(UI_PARAMS.get("match_min_inside_fraction", 0.9))
    if not (0.0 <= centre_x < W2 and 0.0 <= centre_y_up < H2):
        good_match = False
        logger.log(
            f"Rejected match: ROI centre ({centre_x:.1f}, {centre_y_up:.1f}) lies outside "
            f"the {W2}x{H2} search image.",
            "WARN",
        )
    elif inside_fraction < min_inside:
        good_match = False
        logger.log(
            f"Rejected match: only {inside_fraction * 100:.1f}% of the matched ROI lies "
            f"inside the search image (minimum {min_inside * 100:.0f}%).",
            "WARN",
        )

    logger.log(f"Previous height and width: [{pheight}], [{pwidth}]", "INFO")
    logger.log(f"Current  height and width: [{nheight}], [{nwidth}]", "INFO")
    logger.log(f"Prev vs curr top left: [{ptl}], [{ntl}]", "INFO")
    logger.log(f"Prev vs curr bottom right: [{pbr}], [{nbr}]", "INFO")
    logger.log(f"Translation between bounding boxes: [{translation}]", "INFO")
    logger.log(f"Polygon: [{poly_curr}]", "INFO")

    return ntl, nbr, good_match, translation


def estimate_rotation_deg_from_affine(M):
    """
    Extract rotation angle (degrees, CCW) from a 2x3 affine matrix.
    Uses SVD to remove scale/shear for robustness.
    """
    A = M[:2, :2].astype(np.float64)  # [[a,b],[c,d]]
    U, _, Vt = np.linalg.svd(A)
    R = U @ Vt
    # Det sanity: if reflection slipped in, flip last axis
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    angle_rad = np.arctan2(R[1, 0], R[0, 0])
    angle_deg = np.degrees(angle_rad)
    # Normalize to [0, 360)
    if angle_deg < 0:
        angle_deg += 360.0
    return angle_deg

# General Utilities

def normalize_angle_deg(a: float) -> float:
    return float(a) % 360.0


def angular_difference_deg(a, b):
    """Smallest absolute difference between two angles, in [0, 180]."""
    delta = abs(normalize_angle_deg(a) - normalize_angle_deg(b)) % 360.0
    return float(min(delta, 360.0 - delta))


def aabb_inside_fraction(width, height, tl_yup, br_yup):
    """Fraction of an (x, y_up) axis-aligned box that lies inside a width x height image."""
    box_w = float(br_yup[0]) - float(tl_yup[0])
    box_h = float(tl_yup[1]) - float(br_yup[1])
    if box_w <= 0.0 or box_h <= 0.0:
        return 0.0
    x_lo = max(0.0, float(tl_yup[0]))
    x_hi = min(float(width), float(br_yup[0]))
    y_lo = max(0.0, float(br_yup[1]))
    y_hi = min(float(height), float(tl_yup[1]))
    inside = max(0.0, x_hi - x_lo) * max(0.0, y_hi - y_lo)
    return float(inside / (box_w * box_h))


def to_gray(image):
    """
    Converts image to gray if the image is not already gray.
    """
    if not len(image.shape) == 2:
        gray1 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = image
    
    return gray1


def apply_CLAHE(img, clip_limit=2.0, tile_grid_size=(8,8)):
    gray = to_gray(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_gaussian_blur(img, kernel_size=(5,5)):
    return cv2.GaussianBlur(img, kernel_size, 0)


def apply_preprocessing(img, params):
    """
    Apply optional CLAHE (on grayscale) and optional Gaussian blur.
    - CLAHE first (on gray) -> then blur
    Returns a grayscale image.
    """
    gray = to_gray(img)
    if params.get("use_clahe", False):
        clip = float(params.get("clahe_clip", 2.0))
        grid_x = int(params.get("clahe_grid_x", 8))
        grid_y = int(params.get("clahe_grid_y", 8))
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid_x, grid_y))
        gray = clahe.apply(gray)

    if params.get("use_blur", False):
        k = int(params.get("blur_kernel", 5))
        k = k if k % 2 == 1 else (k + 1)  # kernel must be odd
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray


def point_in_box(point, tl, br):
    if point[0] >= tl[0] and point[1] <= tl[1] and point[0] <= br[0] and point[1] >= br[1]:
        return True
    return False


def get_metrics(name, true_top_left, true_bottom_right, curr_top_left, curr_bottom_right, data, logger):
    detector = data["Feature Detector"]
    template_kp = data["Template Key Points"]
    overview_kp = data["Overview Key Points"]
    matches = data["Matches"]
    spm = data["Source Points for Matches"]
    dpm = data["Destination Points for Matches"]
    inliers = data["Inliers"]
    
    logger.log(f"Metrics for {name}: ")
    logger.log(f"Number of Key Points in Template: {len(template_kp)}")
    logger.log(f"Number of Key Points in Overview: {len(overview_kp)}")
    logger.log(f"Number of Matches: {len(matches)}")

    correct_matches = 0
    for i in dpm:
        # print(f"For {name}. Point {i[0]} is in {true_top_left, true_bottom_right}. Tot count = {count}")
        if point_in_box(i[0], true_top_left, true_bottom_right):
            correct_matches += 1
    logger.log(f"True Bounding Box Matches Count : {correct_matches}")
    incorrect_matches = len(matches) - correct_matches
    logger.log(f"False Bounding Box Matches Count : {len(matches) - correct_matches}")

    matches_used = 0
    for i in dpm:
        if point_in_box(i[0], curr_top_left, curr_bottom_right):
            matches_used += 1
    logger.log(f"Current Bounding Box Matches Count : {matches_used}")

    return (correct_matches, incorrect_matches, matches_used)


def ransac_inlier_rmse_px(M, src_pts, dst_pts, inliers):
    """RMS reprojection error of the RANSAC inliers under the final affine, in pixels."""
    try:
        if M is None or inliers is None:
            return None
        keep = np.asarray(inliers).ravel().astype(bool)
        if not keep.any():
            return None
        src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)[keep]
        dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)[keep]
        projected = src @ np.asarray(M, dtype=np.float64)[:, :2].T + np.asarray(M, dtype=np.float64)[:, 2]
        return float(np.sqrt(np.mean(np.sum((projected - dst) ** 2, axis=1))))
    except Exception:
        return None


def match_statistics(data):
    """Plain-number summary of a matcher's ``data`` dict for the metrics record."""
    if not isinstance(data, dict):
        return {}
    stats = {}
    for key, name in (
        ("Template Key Points", "keypoints_template"),
        ("Overview Key Points", "keypoints_overview"),
        ("Matches", "matches"),
    ):
        try:
            if data.get(key) is not None:
                stats[name] = int(len(data[key]))
        except TypeError:
            pass
    for key, name, cast in (
        ("Inlier Count", "inliers", int),
        ("Inlier Ratio", "inlier_ratio", float),
        ("Inlier RMSE px", "inlier_rmse_px", float),
        ("Phase Response", "phase_response", float),
    ):
        if data.get(key) is not None:
            stats[name] = cast(data[key])
    if data.get("Feature Detector"):
        stats["detector"] = str(data["Feature Detector"])
    return stats


def record_metrics(section_number, stage, logger=None, **fields):
    """Append a per-section metrics record and echo it to logs.txt. Never raises."""
    if ACTIVE_PROJECT is None:
        return None
    entry = section_metrics.record(ACTIVE_PROJECT.root, section_number, stage, **fields)
    if logger is not None:
        if entry is None:
            logger.log(f"Could not write {stage} metrics for section {section_number}.", level="WARN")
        else:
            logger.log(
                f"METRICS [{stage}] section={int(section_number)}: "
                f"{section_metrics.summary_text(fields)}",
                level="INFO",
            )
    return entry


def refresh_metrics_table(logger=None):
    """Rebuild metrics/section_metrics.csv for the active project (best effort)."""
    if ACTIVE_PROJECT is None:
        return None
    return section_metrics.refresh_csv(ACTIVE_PROJECT.root, logger)


def mark_section_context_time(key):
    """Stamp when a command was issued, so its callback can report a duration."""
    context = read_section_context()
    if isinstance(context, dict):
        context[key] = datetime.now().isoformat()
        write_section_context(context)


def _pending_command_path():
    return str(ACTIVE_PROJECT.state_file("pending_instrument_command.json")) if ACTIVE_PROJECT else ""


def record_instrument_command(operation, section_number, response):
    """
    Remember an AutoFocus/AutoStig command until its callback arrives.  Rhodium has no
    timeout or abort for these steps, so a command still recorded when the section is
    restarted is the only evidence that the instrument hung on it.
    """
    if operation not in response or not _pending_command_path():
        return
    write_json_atomic(_pending_command_path(), {
        "active": True,
        "operation": operation,
        "section_number": int(section_number),
        "issued_at": datetime.now().isoformat(),
    })


def clear_instrument_command():
    if _pending_command_path():
        write_json_atomic(_pending_command_path(), {"active": False})


def unanswered_instrument_command(section_number):
    """The AutoFocus/AutoStig command this section never got a callback for, or None."""
    try:
        with open(_pending_command_path(), "r") as f:
            pending = json.load(f)
        if not (isinstance(pending, dict) and pending.get("active")):
            return None
        if int(pending.get("section_number", -1)) != int(section_number):
            return None
        age_h = (datetime.now() - datetime.fromisoformat(pending["issued_at"])).total_seconds() / 3600.0
        max_age_h = float(UI_PARAMS.get("hung_command_memory_hours", 72.0))
        return pending if age_h <= max_age_h else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _find_metadata_value(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find_metadata_value(value, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_metadata_value(value, key)
            if found is not None:
                return found
    return None


def read_beam_state_from_dms(image_id, logger):
    """Working distance (m) and stigmation (%) Atlas recorded with an image, or None."""
    if not image_id:
        return None
    try:
        with Rh.Open_gRPC_connection_to_DMS() as dms_channel:
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)
            element = dms_stub.GetElement(
                Rh.RhodiumAcquisition.BasicIdentifier(client_id=G_CLIENT_ID, id=str(image_id))
            )
        meta = json.loads(element.json_metadata)
        focus = _find_metadata_value(meta, "Focus")
        stig = _find_metadata_value(meta, "Stig") or {}
        wd_m = float(focus["Value"] if isinstance(focus, dict) else focus)
        stig_x = stig.get("X", stig.get("x"))
        stig_y = stig.get("Y", stig.get("y"))
        stig_x = float(stig_x["Value"] if isinstance(stig_x, dict) else stig_x)
        stig_y = float(stig_y["Value"] if isinstance(stig_y, dict) else stig_y)
        return {"wd_m": wd_m, "stig_x": stig_x, "stig_y": stig_y}
    except Exception as exc:
        logger.log(f"Could not read working distance/stig from DMS image {image_id}: {exc}", level="WARN")
        return None


def overview_sharpness(image):
    """
    Fine-detail score of an overview's tissue: Laplacian variance of the textured half of
    the frame, normalized by the intensity range so brightness/contrast changes cancel.
    A defocused or astigmatic overview scores clearly below its neighbours.
    """
    gray = to_gray(np.asarray(image)).astype(np.float32)
    lo, hi = np.percentile(gray, [1, 99])
    spread = max(float(hi - lo), 1e-6)
    mean = cv2.blur(gray, (25, 25))
    local_std = np.sqrt(np.maximum(cv2.blur(gray * gray, (25, 25)) - mean * mean, 0.0))
    tissue = local_std > np.percentile(local_std, 50)
    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F)
    return float(lap[tissue].var()) / (spread * spread) * 1e4


def _focus_history_path():
    return str(ACTIVE_PROJECT.state_file("focus_history.json")) if ACTIVE_PROJECT else ""


def read_focus_history():
    try:
        with open(_focus_history_path(), "r") as f:
            value = json.load(f)
        return [r for r in value.get("sections", []) if isinstance(r, dict)]
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def write_focus_history(records):
    if _focus_history_path():
        write_json_atomic(_focus_history_path(), {
            "schema_version": 1,
            "sections": sorted(records, key=lambda r: int(r["section_number"]))[-200:],
        })


def write_focus_alert(section_number, message):
    if ACTIVE_PROJECT is not None:
        write_json_atomic(str(ACTIVE_PROJECT.state_file("focus_alert.json")), {
            "active": bool(message),
            "section_number": int(section_number),
            "message": message,
            "created": datetime.now().isoformat(),
        })


def plan_autofocus(section_number, image_id, overview_path, logger):
    """
    Choose this section's AF search from the previous sections' focus history.

    The column keeps its focus between sections, so AF always starts where the previous
    section ended; what varies is how far the surface moves per section.  The normal search
    is sized from that recent movement.  When the overview is clearly blurrier than its
    neighbours or the stigmation is far from theirs, the column state was lost (e.g. after
    an interrupted AF), so a wide coarse search is used, AutoStig is forced, and the
    operator is warned.  Returns {"half_range_m", "step_m", "mode", "force_autostig", ...}.
    """
    plan = {
        "half_range_m": float(HALF_RANGE_VAL), "step_m": float(STEP_SIZE),
        "mode": "default", "force_autostig": False, "reasons": [],
    }
    if not bool(UI_PARAMS.get("af_adaptive_range", True)):
        return plan

    beam = read_beam_state_from_dms(image_id, logger) or {}
    try:
        sharpness = overview_sharpness(cv2.imread(str(overview_path), cv2.IMREAD_GRAYSCALE))
    except Exception:
        sharpness = None
    current = {"section_number": int(section_number), "sharpness": sharpness,
               "recorded_at": datetime.now().isoformat(), **beam}
    history = [r for r in read_focus_history() if int(r["section_number"]) != int(section_number)]
    reference = [r for r in history if int(r["section_number"]) < int(section_number)
                 and not r.get("off_reference")][-int(UI_PARAMS.get("af_reference_sections", 5)):]

    if len(reference) >= 2:
        wds = [r["wd_m"] for r in reference if r.get("wd_m") is not None]
        steps = [abs(b - a) for a, b in zip(wds, wds[1:])]
        typical_um = float(np.median(steps)) * 1e6 if steps else 0.0
        min_hr_um = float(HALF_RANGE_VAL) * 1e6
        max_hr_um = float(UI_PARAMS.get("af_max_half_range_um", 30.0))
        half_range_um = float(np.clip(
            float(UI_PARAMS.get("af_drift_margin", 1.5)) * typical_um, min_hr_um, max_hr_um
        ))
        plan.update(mode="reference", half_range_m=half_range_um * 1e-6,
                    step_m=max(float(STEP_SIZE), half_range_um * 1e-6 / 4.0))
        plan["typical_wd_step_um"] = typical_um

        sharp_ref = [r["sharpness"] for r in reference if r.get("sharpness")]
        if sharpness and sharp_ref:
            ratio = sharpness / float(np.median(sharp_ref))
            plan["sharpness_ratio"] = ratio
            if ratio < float(UI_PARAMS.get("af_min_sharpness_ratio", 0.65)):
                plan["reasons"].append(
                    f"overview sharpness is {ratio:.0%} of the previous sections'"
                )
        stig_ref = [(r["stig_x"], r["stig_y"]) for r in reference if r.get("stig_x") is not None]
        if beam.get("stig_x") is not None and stig_ref:
            ref_x, ref_y = np.median(np.array(stig_ref), axis=0)
            delta = max(abs(beam["stig_x"] - ref_x), abs(beam["stig_y"] - ref_y))
            if delta > float(UI_PARAMS.get("af_max_stig_delta_pct", 1.5)):
                plan["force_autostig"] = True
                plan["reasons"].append(
                    f"stigmation ({beam['stig_x']:+.2f}, {beam['stig_y']:+.2f})% is {delta:.1f}% "
                    f"from the previous sections' ({ref_x:+.2f}, {ref_y:+.2f})%"
                )
        if beam.get("wd_m") is not None and wds:
            plan["wd_change_um"] = (beam["wd_m"] - wds[-1]) * 1e6

    if plan["reasons"]:
        plan.update(
            mode="coarse",
            half_range_m=float(UI_PARAMS.get("af_coarse_half_range_um", 120.0)) * 1e-6,
            step_m=float(UI_PARAMS.get("af_coarse_step_um", 15.0)) * 1e-6,
            force_autostig=True,
        )
        last = reference[-1]
        message = (
            f"Section {section_number}: column state differs from the previous sections ("
            + "; ".join(plan["reasons"]) + "). Using a wide AF search and forcing AutoStig. "
            f"Reference (section {last['section_number']}): WD "
            f"{(last.get('wd_m') or float('nan')) * 1e3:.4f} mm, stig "
            f"({(last.get('stig_x') or float('nan')):+.2f}, "
            f"{(last.get('stig_y') or float('nan')):+.2f})%."
        )
        logger.log(message, level="WARN")
        write_focus_alert(section_number, message)
    else:
        write_focus_alert(section_number, "")

    current["off_reference"] = bool(plan["reasons"])
    write_focus_history(history + [current])
    wd_text = f"{beam['wd_m'] * 1e3:.4f} mm" if beam.get("wd_m") is not None else "unknown"
    logger.log(
        f"AF plan for section {section_number}: {plan['mode']} search "
        f"+/-{plan['half_range_m'] * 1e6:.1f} um in {plan['step_m'] * 1e6:.1f} um steps; "
        f"WD {wd_text}, typical WD change per section "
        f"{plan.get('typical_wd_step_um', float('nan')):.1f} um, overview sharpness "
        f"{plan.get('sharpness_ratio', float('nan')):.0%} of reference.",
        level="INFO",
    )
    return plan


def start_imaging_response(jsons_geo, section_number, logger):
    """First command of the ROI imaging phase (tile loop, or a single ROI)."""
    tile_start_response = maybe_initialize_tile_loop(
        jsons_geo=jsons_geo,
        section_number=section_number,
        logger=logger,
        aq_output_folder=AQoutput_folder
    )
    if tile_start_response is not None:
        return tile_start_response
    return cordConversion_normalized_to_real(jsons_geo, FOVO)


def to_flat_match_list(matches):
    """
    Make sure matches is a flat Python list[cv2.DMatch].
    Handles tuple returns and nested lists (e.g., from knn-like APIs).
    """
    if matches is None:
        return []
    # tuple -> list
    if isinstance(matches, tuple):
        matches = list(matches)
    # If it's a list of lists (knn style), flatten once
    if matches and isinstance(matches[0], (list, tuple)):
        flat = []
        for row in matches:
            flat.extend(row)
        return flat
    return list(matches)


# template matching function

def stitch_images(img1, img2, name, prev_roi, scale_factor, feature_detector, logger, section_number, SIFT_params = None):
    """
    Stitches two images, img1 is the template, i.e. its already cropped
    """
    data = {}
    gray1 = apply_preprocessing(img1, UI_PARAMS)
    gray2 = apply_preprocessing(img2, UI_PARAMS) 
    good_match = True
    translation = (0, 0)
    
    # Use defined detector to detect and compute key points and descriptors
    if SIFT_params is None:
        SIFT_params = SIFT_PARAMS # Hard code to take settings from UI
    try:
        kp1_full, kp2_full, des1, des2, norm_type = compute_features_and_descriptors(
            gray1, gray2, feature_detector, scale_factor, logger, SIFT_params
        )
    except (cv2.error, AttributeError, ValueError) as e:
        logger.log(f"Feature detection failed safely for {feature_detector}: {e}", level="ERROR")
        return None, None, False, (0, 0), data, None

    if des1 is None or des2 is None or kp1_full is None or kp2_full is None:
        logger.log("Feature detection did not produce descriptors for both images.", level="WARN")
        return None, None, False, (0, 0), data, None

    requested_match_features = max(100, int(UI_PARAMS.get("max_match_features", 50000)))
    max_match_features = min(2**18 - 1, requested_match_features)
    if max_match_features != requested_match_features:
        logger.log(
            f"Capped match descriptors from {requested_match_features} to "
            f"{max_match_features} for OpenCV matcher index safety.",
            level="WARN",
        )
    des1, kp1_full, _ = limit_descriptors(des1, kp1_full, max_match_features)
    des2, kp2_full, _ = limit_descriptors(des2, kp2_full, max_match_features)

    data["Feature Detector"] = feature_detector
    data["Template Key Points"] = kp1_full
    data["Overview Key Points"] = kp2_full

    logger.log("Using FLANN (fallback to BF if < 3 matches)", level="INFO")
    start = time.time()

    RATIO = float(UI_PARAMS.get("matcher_ratio", 0.75))
    MIN_MATCHES_FOR_MODEL = 5
    # OpenCV encodes matcher indices in 18 bits.  The lower operational cap also
    # bounds the quadratic memory/time cost of the BF fallback on full overviews.
    BF_MAX_DESCRIPTORS = min(2**18 - 1, max(100, int(UI_PARAMS.get("bf_max_features", 12000))))
    BF_SAMPLE_SEED = 0

    # Ensure FLANN dtypes
    if feature_detector == "SIFT":
        des1_f = des1.astype(np.float32, copy=False)
        des2_f = des2.astype(np.float32, copy=False)
    else:
        des1_f = des1  # uint8
        des2_f = des2  # uint8

    # --- Try FLANN first ---
    flann = make_flann(feature_detector, des1_f.dtype)
    try:
        good_flann = knn_ratio_filter(flann, des1_f, des2_f, ratio=RATIO, k=2)
    except cv2.error as e:
        logger.log(f"FLANN matching failed: {e}", level="WARN")
        good_flann = []
    good_flann.sort(key=lambda m: m.distance)
    matches = good_flann
    backend = "FLANN"

    # By default, use the full kp arrays with FLANN
    kp1_used = kp1_full
    kp2_used = kp2_full

    logger.log(f"FLANN kept {len(matches)} matches (after ratio & cap)", level="INFO")

    # --- Fallback to BF if too few matches ---
    if len(matches) < MIN_MATCHES_FOR_MODEL:
        logger.log(
            f"FLANN produced fewer than {MIN_MATCHES_FOR_MODEL} matches; "
            "falling back to capped BF matching (no ratio filter).",
            level="WARN",
        )

        rng = np.random.default_rng(BF_SAMPLE_SEED)
        tmp_des = des2_f

        # Subsample descriptors (and corresponding keypoints) if they exceed threshold
        des1_bf, kp1_bf, idx1_map = limit_descriptors(des1_f, kp1_full, BF_MAX_DESCRIPTORS, rng=rng)
        des2_bf, kp2_bf, idx2_map = limit_descriptors(des2_f, kp2_full, BF_MAX_DESCRIPTORS, rng=rng)

        logger.log(f"Subsample for BF matcher [{len(tmp_des) / len(des2_bf)}]", level="INFO")
        logger.log(f"Features [{len(kp1_bf)}][{len(kp2_bf)}]", level="INFO")
        # Build BF matcher (no ratio test). crossCheck = BF_CROSS_CHECK (optional)
        bf = cv2.BFMatcher(norm_type, crossCheck=False)

        # NO FILTER: take all pairings via best match (one per query descriptor)
        # If crossCheck=False, bf.match gives best train for each query
        # If crossCheck=True, it keeps only mutual bests (a mild filter)
        try:
            all_bf_matches = bf.match(des1_bf, des2_bf)
        except cv2.error as e:
            logger.log(f"BF matching failed safely: {e}", level="ERROR")
            return None, None, False, (0, 0), data, None

        # Sort and cap
        all_bf_matches = to_flat_match_list(all_bf_matches)
        all_bf_matches.sort(key=lambda m: m.distance)
        matches = all_bf_matches
        backend = "BF"

        # Use the sliced kp sets for consistent indices with the subsampled descriptors
        kp1_used = kp1_bf
        kp2_used = kp2_bf

        logger.log(f"BF (no ratio) kept {len(matches)} matches (after cap)", level="INFO")
    else:
        # FLANN path kept enough matches; use full kp arrays
        kp1_used = kp1_full
        kp2_used = kp2_full


    end = time.time()
    logger.log(f"[{feature_detector}] backend={backend}, matching+model-prep took {end - start:.3f}s", level="INFO")

    if len(matches) < 3:
        logger.log("Not enough matches for affine.", level="WARN")
        return None, None, False, (0,0), data, None

    # Build points *consistent with kp1_used/kp2_used* (may be full or sliced arrays)
    src_pts = np.float32([kp1_used[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    dst_pts = np.float32([kp2_used[m.trainIdx].pt for m in matches]).reshape(-1,1,2)

    M, inliers = cv2.estimateAffinePartial2D(
        src_pts, dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.995,
        refineIters=50
    )

    if M is None:
        logger.log("RANSAC could not estimate an affine transform.", level="WARN")
        return None, None, False, (0, 0), data, None

    if bool(UI_PARAMS.get("translation_rotation_only", UI_PARAMS.get("remove_scale_shear", False))):
        M = constrain_affine_to_rotation_translation(M, logger=logger)

    data["Matches"] = matches
    data["Source Points for Matches"] = src_pts
    data["Destination Points for Matches"] = dst_pts
    data["Inliers"] = inliers

    logger.log(f"[{feature_detector}] Estimated affine matrix:\n{M}", level="INFO")
    logger.log(f"Features [{len(kp1_full)}][{len(kp2_full)}]", level="INFO")
    logger.log(f"Matches [{len(matches)}] via {backend}", level="INFO")
    logger.log(f"Matching and estimating Homography took {end - start} seconds.", level="INFO")

    ntl, nbr, good_match, translation = bounding_box_calculation(M, img1, img2, prev_roi, logger)
    inlier_count = int(np.count_nonzero(inliers)) if inliers is not None else 0
    inlier_ratio = inlier_count / max(1, len(matches))
    data["Inlier Count"] = inlier_count
    data["Inlier Ratio"] = inlier_ratio
    data["Inlier RMSE px"] = ransac_inlier_rmse_px(M, src_pts, dst_pts, inliers)
    if inlier_count < 3:
        good_match = False
        logger.log(f"Rejected affine with only {inlier_count} RANSAC inliers.", level="WARN")
    logger.log(f"Is it a good match [{good_match}]", level="INFO")

    # --- Visualization: keypoints and matches ---
    # All detected keypoints (before any filtering)
    draw_keypoints(img1, f"{feature_detector}_ALL_KP_TEMPLATE_{name}", kp1_full)
    draw_keypoints(img2, f"{feature_detector}_ALL_KP_OVERVIEW_{name}", kp2_full)

    draw_keypoints(gray1, f"{feature_detector}_ALL_KP_TEMPLATE_{name}_GRAY", kp1_full)
    draw_keypoints(gray2, f"{feature_detector}_ALL_KP_OVERVIEW_{name}_GRAY", kp2_full)

    # All raw matches (after ratio test, before model fit)
    draw_matches(
        img1, f"{feature_detector}_ALL_MATCHES_{name}",
        kp1_used, img2, kp2_used,
        matches, section_number,
        max_matches=min(500, int(UI_PARAMS.get("max_match_features", 50000))),
        logger=logger
    )

    # Matches actually *used* for affine estimation (inliers only)
    if inliers is not None:
        draw_matches(
            img1, f"{feature_detector}_USED_MATCHES_INLIERS_{name}",
            kp1_used, img2, kp2_used,
            matches, section_number,
            max_matches=min(500, int(UI_PARAMS.get("max_match_features", 50000))),
            inlier_mask=inliers,
            logger=logger
    )

    poly_true = rotated_poly_from_aabb_yup(img2, ntl, nbr, 0.0)
    draw_overlay(img2, f"TEST BB {name}", [poly_true], logger=logger)

    return ntl, nbr, good_match, translation, data, M

# Data Management

def save_features(image_path, cropped_path, roi, jsons, feature_file, row_flip=False):
    # Save arrays in a single npz file (fastest for large arrays)
    np.savez(
        feature_file, cropped_path=cropped_path, roi=roi, jsons=jsons,
        image_path=image_path, row_flip=bool(row_flip)
    )


def load_features(feature_file):
    data = np.load(feature_file, allow_pickle=True)
    roi = data['roi']
    cropped_path = data['cropped_path']
    image_path = data['image_path'].item()
    jsons = data['jsons']
    # Older metadata files predate the snake-row 180 deg flip flag.
    row_flip = bool(data['row_flip']) if 'row_flip' in data.files else False
    # out_of_bounds = data['out_of_bounds']
    return image_path, cropped_path, roi, jsons, row_flip #, out_of_bounds

# Image display functions for testing and verification
def draw_overlay(img, name, polys=None, section_number=0, logger=None, interactive=True):
    """
    Draw one or more polygons onto an image. Each polygon is an array/list of (x, y_down) points.
    Safe against None/empty inputs. Display is optional; names containing
    'BB'/'MATCHES' are auto-saved either way.
    """
    try:
        if img is None:
            if logger: logger.log(f"draw_overlay('{name}') skipped: img=None", "WARN")
            return
        im = np.asarray(img)
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        elif im.ndim == 3 and im.shape[2] == 1:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        elif im.ndim != 3 or im.shape[2] not in (3, 4):
            if logger: logger.log(f"draw_overlay('{name}') invalid image shape {im.shape}", "WARN")
            return

        H, W = im.shape[:2]
        target_h = 720
        scale = target_h / float(H) if H > 0 else 1.0
        disp = cv2.resize(im, (max(1, int(W*scale)), max(1, int(H*scale)))) if H != target_h else im.copy()

        if polys:
            for i, poly in enumerate(polys):
                try:
                    pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                    pts_disp = np.stack([pts[:,0]*scale, pts[:,1]*scale], axis=1).astype(np.int32).reshape((-1,1,2))
                    color = colours[i % len(colours)]
                    cv2.polylines(disp, [pts_disp], isClosed=True, color=color, thickness=1)
                except Exception as e:
                    if logger: logger.log(f"draw_overlay polygon error: {e}", "WARN")

        if interactive:
            try:
                cv2.imshow(name, disp)
                cv2.waitKey(1)
            except Exception as e:
                if logger: logger.log(f"draw_overlay imshow error: {e}", "WARN")

        try:
            if "BB" in name and int(section_number) >= 1:
                os.makedirs(bboxes_folder, exist_ok=True)
                out = os.path.join(bboxes_folder, f"bbox_{int(section_number)}.tif")
                cv2.imwrite(out, disp)
            elif "MATCHES" in name and int(section_number) >= 1:
                os.makedirs(matches_folder, exist_ok=True)
                out = os.path.join(matches_folder, f"match_{int(section_number)}.tif")
                cv2.imwrite(out, disp)
        except Exception as e:
            if logger: logger.log(f"draw_overlay save error: {e}", "WARN")

    except Exception as e:
        if logger: logger.log(f"draw_overlay fatal error '{name}': {e}", "ERROR")

    # To show axis
    # plt.imshow(rimg)
    # plt.axis("on")
    # plt.show()


def draw_keypoints(img, name, kp):
    """
    Draw keypoints on an image. 
    """
    try:
        out = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    except Exception as e:
        return
    draw_overlay(out, name)


def draw_matches(img1, name, kp1, img2, kp2, matches, section_number, max_matches=50, inlier_mask=None, logger=None):
    """
    Draw lines between matching keypoints in two images.
    - matches: list[cv2.DMatch]
    - inlier_mask: Nx1 or (N,) mask of {0,1}/bool from estimateAffinePartial2D
    """
    if not matches:
        if logger: logger.log(f"draw_matches('{name}') no matches.", "WARN")
        return

    # Apply inlier mask if provided
    if inlier_mask is not None:
        mask = np.asarray(inlier_mask).ravel().astype(bool)
        if mask.shape[0] != len(matches):
            if logger:
                logger.log(
                    f"draw_matches('{name}') mask len {mask.shape[0]} != matches {len(matches)}; ignoring mask.",
                    "WARN"
                )
        else:
            matches = [m for m, keep in zip(matches, mask) if keep]

    # Cap for display
    if max_matches is not None:
        matches = matches[:max_matches]

    if not matches:
        if logger: logger.log(f"draw_matches('{name}') nothing to draw after filtering.", "WARN")
        return

    vis = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    draw_overlay(vis, f"{name}_MATCHES_{section_number}", section_number=section_number, logger=logger)


# Coordinate conversion functions pixel <-> normalized -> real
# TODO: Types here dont really make sense. some are just geometry conversion but some of this converts much more

def cordConversion_normalized_to_pixel(image, item):
    """
    Convert normalized Rectangle (with rotation) to:
      - rot_corners: 4x2 array of rotated pixel corner coords (x_right, y_down)
      - tl/br: the unrotated defining box in the existing (x, y_up) convention
    """
    if image is None or not hasattr(image, 'shape'):
        return None, None, None
    if 'Rectangle' not in item:
        return None, None, None

    rect = item['Rectangle']
    try:
        offset_x   = float(rect['Offset']['X']['Value'])   # normalized
        offset_y   = float(rect['Offset']['Y']['Value'])   # normalized (Y up)
        width_n    = float(rect['Width']['Value'])         # normalized (fraction width)
        height_n   = float(rect['Height']['Value'])        # normalized (fraction height)
        rotation_d = float(rect['Rotation']['Value'])      # degrees CCW in y-up/Fibics coordinates
    except Exception:
        return None, None, None

    H, W = image.shape[:2]

    # Normalized -> pixel center/size (screen coords, y down)
    cx   = (offset_x + 0.5) * W
    cy   = (0.5 - offset_y) * H
    w_px = width_n  * W
    h_px = height_n * H
    hx, hy = 0.5 * w_px, 0.5 * h_px

    # Unrotated corners wrt center
    corners = np.array([[-hx, -hy], [hx, -hy], [hx,  hy], [-hx,  hy]], dtype=np.float32)

    # Screen Y points down, so a Fibics/y-up CCW angle has the opposite sign in
    # OpenCV screen coordinates.
    theta = np.deg2rad(angle_cw_yup_to_ccw_screen(rotation_d))
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s,  c]], dtype=np.float32)
    rot = (corners @ R.T) + np.array([cx, cy], dtype=np.float32)  # 4x2, screen (x, y_down)

    # Keep width/height independent from rotation.  Using the enclosing AABB here
    # inflated every rotated ROI; the inverse crop below needs the rectangle that
    # existed before rotation.
    aabb_tl = (cx - hx, H - (cy - hy))
    aabb_br = (cx + hx, H - (cy + hy))

    return rot, aabb_tl, aabb_br


def first_rectangle(jsons_geo):
    """Return the first rectangle dict from a list/NumPy metadata payload."""
    if jsons_geo is None:
        return None
    if isinstance(jsons_geo, np.ndarray):
        jsons_geo = jsons_geo.tolist()
    if isinstance(jsons_geo, dict):
        jsons_geo = [jsons_geo]
    for item in jsons_geo:
        if isinstance(item, dict) and isinstance(item.get("Rectangle"), dict):
            return item["Rectangle"]
    return None


def normalized_rotation_to_image_rotation(rotation_deg):
    """Convert Fibics/y-up rotation to OpenCV's y-down image convention."""
    return angle_cw_yup_to_ccw_screen(float(rotation_deg))


def save_autofocus_selection(imaging_roi, autofocus_roi, logger):
    """Persist and explicitly report one combined-selector AF choice."""
    profile = autofocus_profile_from_rois(imaging_roi, autofocus_roi)
    if profile is None:
        logger.log(
            "Combined ROI selector returned an invalid autofocus rectangle; selection was not saved.",
            level="ERROR",
        )
        return False
    profile["selected_at"] = datetime.now().isoformat()
    if not write_autofocus_region(profile):
        logger.log("Could not persist the selected autofocus region.", level="ERROR")
        return False
    logger.log(
        "Saved external autofocus region: "
        f"ROI-frame overview offsets=({profile['offset_x_overview_fraction']:.6f}, "
        f"{profile['offset_y_overview_fraction']:.6f}), overview size fractions="
        f"({profile['width_overview_fraction']:.6f}, "
        f"{profile['height_overview_fraction']:.6f}), relative rotation="
        f"{profile['relative_rotation_deg']:.2f} deg, "
        f"reference imaging ROI={profile['reference_roi_size_px'][0]}x"
        f"{profile['reference_roi_size_px'][1]} display px.",
        level="INFO",
    )
    return True


def selector_roi_from_normalized(image, jsons_geo):
    """Convert matched normalized geometry to the combined selector's display space."""
    rect = first_rectangle(jsons_geo)
    if rect is None or image is None:
        return None
    try:
        displayed = resize_image_to_screen(image)
        height, width = displayed.shape[:2]
        center = (
            (float(rect["Offset"]["X"]["Value"]) + 0.5) * width,
            (0.5 - float(rect["Offset"]["Y"]["Value"])) * height,
        )
        return make_rectangle(
            center,
            abs(float(rect["Width"]["Value"])) * width,
            abs(float(rect["Height"]["Value"])) * height,
            float(rect["Rotation"]["Value"]),
            role="imaging",
        )
    except (KeyError, TypeError, ValueError):
        return None


def selector_autofocus_from_normalized(image, jsons_geo, profile=None):
    """Convert the mapped external AF geometry to selector display pixels."""
    mapped = autofocus_rectangle_normalized(jsons_geo, profile=profile)
    if mapped is None or image is None:
        return None
    displayed = resize_image_to_screen(image)
    height, width = displayed.shape[:2]
    return make_rectangle(
        (
            (float(mapped["offset_x"]) + 0.5) * width,
            (0.5 - float(mapped["offset_y"])) * height,
        ),
        float(mapped["width"]) * width,
        float(mapped["height"]) * height,
        float(mapped["rotation_deg"]),
        role="autofocus",
    )


def prompt_and_save_autofocus_on_overview(image, jsons_geo, logger, existing_profile=None):
    """Open one combined QA/editor window around the locked matched ROI."""
    imaging_roi = selector_roi_from_normalized(image, jsons_geo)
    if imaging_roi is None:
        logger.log(
            "Cannot open autofocus selection: matched imaging rectangle is invalid.",
            level="ERROR",
        )
        return False
    autofocus_roi = selector_autofocus_from_normalized(image, jsons_geo, existing_profile)
    initial = [imaging_roi] + ([autofocus_roi] if autofocus_roi is not None else [])
    action = "review/move" if autofocus_roi is not None else "draw"
    logger.log(
        "AF QA popup opening: matched imaging ROI is green and locked; "
        f"{action} the yellow external autofocus rectangle, then press Q/Enter. "
        "The AF rectangle must be inside the overview and outside the ROI.",
        level="INFO",
    )
    selected_rois, _, _, autofocus_roi = displayAcquisition_ROI(
        "matched-overview",
        None,
        None,
        "Overview",
        1,
        image,
        overview_fov_um=FOVO,
        collect_autofocus=True,
        initial_rois=initial,
        lock_imaging_roi=True,
        autofocus_margin_um=float(UI_PARAMS.get("autofocus_roi_margin_um", 0.0)),
    )
    if not selected_rois or autofocus_roi is None:
        logger.log("Combined selector closed without both required rectangles.", level="ERROR")
        return False
    logger.log("AF QA popup accepted an external autofocus rectangle.", level="INFO")
    return save_autofocus_selection(selected_rois[0], autofocus_roi, logger)


def autofocus_rectangle_normalized(jsons_geo, profile=None):
    """Map the saved external AF rectangle using matched ROI translation/rotation."""
    rect = first_rectangle(jsons_geo)
    if rect is None:
        return None
    if profile is None:
        profile = read_autofocus_region()
    if not profile:
        return None

    try:
        roi_x = float(rect["Offset"]["X"]["Value"])
        roi_y = float(rect["Offset"]["Y"]["Value"])
        roi_rot = float(rect["Rotation"]["Value"]) % 360.0
        local_x = float(profile["offset_x_overview_fraction"])
        local_y = float(profile["offset_y_overview_fraction"])
        width = max(1e-9, float(profile["width_overview_fraction"]))
        height = max(1e-9, float(profile["height_overview_fraction"]))
        relative_rotation = float(profile.get("relative_rotation_deg", 0.0))
    except (KeyError, TypeError, ValueError):
        return None

    theta = np.deg2rad(roi_rot)
    c, s = np.cos(theta), np.sin(theta)
    return {
        "offset_x": roi_x + local_x * c - local_y * s,
        "offset_y": roi_y + local_x * s + local_y * c,
        "width": width,
        "height": height,
        "rotation_deg": (roi_rot + relative_rotation) % 360.0,
    }


def autofocus_rectangle_real(jsons_geo, logger=None):
    """Return the current AF rectangle in micrometres relative to overview centre."""
    mapped = autofocus_rectangle_normalized(jsons_geo)
    if mapped is None:
        if logger:
            logger.log("No saved external autofocus area is available.", level="ERROR")
        return None
    result = {
        "offset_x_um": mapped["offset_x"] * float(FOVO),
        "offset_y_um": mapped["offset_y"] * float(FOVO),
        "width_um": mapped["width"] * float(FOVO),
        "height_um": mapped["height"] * float(FOVO),
        "rotation_deg": mapped["rotation_deg"],
    }
    if logger:
        logger.log(
            "Mapped external autofocus area to current overview: "
            f"offset=({result['offset_x_um']:.3f}, {result['offset_y_um']:.3f}) um, "
            f"size={result['width_um']:.3f}x{result['height_um']:.3f} um, "
            f"rotation={result['rotation_deg']:.2f} deg.",
            level="INFO"
        )
    return result


def _normalized_rectangle_polygon(image, geometry):
    """Return four OpenCV screen-coordinate corners for normalized geometry."""
    height, width = image.shape[:2]
    center = (
        (float(geometry["offset_x"]) + 0.5) * width,
        (0.5 - float(geometry["offset_y"])) * height,
    )
    size = (float(geometry["width"]) * width, float(geometry["height"]) * height)
    return cv2.boxPoints((center, size, -float(geometry["rotation_deg"]))).astype(np.float32)


def _autofocus_qa_canvas(image, roi_poly, af_poly, warning_lines=None):
    """Show the complete overview/ROI/AF geometry, even when AF is off-frame."""
    display = normalize_image_for_tiff(image).copy()
    if display.dtype != np.uint8:
        display = cv2.normalize(display, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if display.ndim == 2:
        display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    elif display.ndim == 3 and display.shape[2] == 1:
        display = cv2.cvtColor(display[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif display.ndim == 3 and display.shape[2] == 4:
        display = cv2.cvtColor(display, cv2.COLOR_BGRA2BGR)

    height, width = display.shape[:2]
    overview_corners = np.asarray(
        [[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]],
        dtype=np.float32,
    )
    all_points = np.vstack([overview_corners, roi_poly, af_poly])
    minimum = np.floor(np.min(all_points, axis=0))
    maximum = np.ceil(np.max(all_points, axis=0))
    padding = max(20.0, 0.025 * float(max(maximum - minimum)))
    minimum -= padding
    maximum += padding
    extent = np.maximum(1.0, maximum - minimum)
    scale = min(1.0, 1800.0 / extent[0], 1300.0 / extent[1])
    canvas_width = max(1, int(np.ceil(extent[0] * scale)))
    canvas_height = max(1, int(np.ceil(extent[1] * scale)))
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        display,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST,
    )
    origin = np.round(-minimum * scale).astype(int)
    x0, y0 = int(origin[0]), int(origin[1])
    x1 = min(canvas_width, x0 + resized_width)
    y1 = min(canvas_height, y0 + resized_height)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = resized[: y1 - y0, : x1 - x0]

    def transform(poly):
        return np.round((np.asarray(poly, dtype=np.float32) - minimum) * scale).astype(np.int32)

    overview_draw = transform(overview_corners)
    roi_draw = transform(roi_poly)
    af_draw = transform(af_poly)
    cv2.polylines(canvas, [overview_draw], True, (255, 255, 255), 2)
    cv2.polylines(canvas, [roi_draw], True, (0, 255, 0), 3)
    cv2.polylines(canvas, [af_draw], True, (0, 255, 255), 3)
    text_lines = ["Overview (white), external AF (yellow), imaging ROI (green)"]
    text_lines.extend(warning_lines or [])
    for index, line in enumerate(text_lines):
        cv2.putText(
            canvas,
            str(line),
            (20, 35 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255) if index else (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def validate_and_save_autofocus_qa(image, jsons_geo, section_number, logger):
    """Save mapped AF QA; placement warnings never stop acquisition."""
    mapped = autofocus_rectangle_normalized(jsons_geo)
    roi = first_rectangle(jsons_geo)
    if mapped is None or roi is None:
        logger.log("AF QA failed: missing ROI or external autofocus geometry.", level="ERROR")
        return False
    roi_geometry = {
        "offset_x": float(roi["Offset"]["X"]["Value"]),
        "offset_y": float(roi["Offset"]["Y"]["Value"]),
        "width": abs(float(roi["Width"]["Value"])),
        "height": abs(float(roi["Height"]["Value"])),
        "rotation_deg": float(roi["Rotation"]["Value"]),
    }
    af_poly = _normalized_rectangle_polygon(image, mapped)
    roi_poly = _normalized_rectangle_polygon(image, roi_geometry)
    margin_um = max(0.0, float(UI_PARAMS.get("autofocus_roi_margin_um", 0.0)))
    margin_norm = margin_um / max(1e-12, float(FOVO))
    protected_roi_geometry = {
        **roi_geometry,
        "width": roi_geometry["width"] + 2.0 * margin_norm,
        "height": roi_geometry["height"] + 2.0 * margin_norm,
    }
    protected_roi_poly = _normalized_rectangle_polygon(image, protected_roi_geometry)
    height, width = image.shape[:2]
    warning_lines = []
    outside_overview = (
        np.min(af_poly[:, 0]) < 0 or np.max(af_poly[:, 0]) >= width
        or np.min(af_poly[:, 1]) < 0 or np.max(af_poly[:, 1]) >= height
    )
    if outside_overview:
        warning_lines.append("WARNING: mapped AF extends outside this overview")
        logger.log(
            f"AF QA advisory for section {section_number}: mapped AF polygon leaves the "
            f"overview, but autofocus and acquisition will continue with the saved geometry. "
            f"overview_size_px=({width}, {height}), polygon_px={af_poly.tolist()}.",
            level="WARN",
        )
    overlap_area, _ = cv2.intersectConvexConvex(af_poly, protected_roi_poly)
    if float(overlap_area) > 0.01:
        warning_lines.append("WARNING: mapped AF overlaps protected imaging ROI")
        logger.log(
            f"AF QA advisory for section {section_number}: AF overlaps the imaging ROI "
            f"plus its {margin_um:.3f} um safety margin by {float(overlap_area):.2f} px^2; "
            "autofocus and acquisition will continue with the saved geometry.",
            level="WARN",
        )

    display = _autofocus_qa_canvas(image, roi_poly, af_poly, warning_lines)
    os.makedirs(qa_folder, exist_ok=True)
    qa_path = os.path.join(qa_folder, f"af_region_{int(section_number):05d}.tif")
    if not cv2.imwrite(qa_path, display):
        logger.log(f"AF QA failed to save overlay: {qa_path}", level="ERROR")
        return False
    real = autofocus_rectangle_real(jsons_geo)
    logger.log(
        f"AF QA recorded section {int(section_number)} without a selection popup: "
        f"path={qa_path}; outside_overview={outside_overview}; "
        f"overlap_area_px={float(overlap_area):.3f}; "
        f"normalized center=({mapped['offset_x']:.6f}, {mapped['offset_y']:.6f}), "
        f"normalized size=({mapped['width']:.6f}, {mapped['height']:.6f}), "
        f"physical offset=({real['offset_x_um']:.3f}, {real['offset_y_um']:.3f}) um, "
        f"physical size={real['width_um']:.3f}x{real['height_um']:.3f} um, "
        f"rotation={real['rotation_deg']:.2f} deg, ROI safety margin={margin_um:.3f} um; "
        f"polygon_px={af_poly.tolist()}.",
        level="INFO",
    )
    return True


def build_mosaic_tiles_real(
    cx, cy, w, h, rot_deg, split_x, split_y, logger=None,
    overlap_x_percent=None, overlap_y_percent=None,
):
    """
    Build mosaic tiles from a base rectangle in real units (um).
    - split_x = 0 => 1 column, split_x = 2 => 3 columns
    - split_y = 0 => 1 row,    split_y = 2 => 3 rows
    Overlap is independently specified as a percentage of tile width/height.
    Returns list of tuples: (tile_cx, tile_cy, tile_w, tile_h, tile_rot_deg)
    """
    cols = max(1, int(split_x) + 1)
    rows = max(1, int(split_y) + 1)

    w = float(w)
    h = float(h)
    if w <= 0 or h <= 0:
        return [(cx, cy, w, h, rot_deg)]

    if overlap_x_percent is None:
        overlap_x_percent = UI_PARAMS.get("mosaic_overlap_x_percent", 10.0)
    if overlap_y_percent is None:
        overlap_y_percent = UI_PARAMS.get("mosaic_overlap_y_percent", 10.0)
    px = float(np.clip(float(overlap_x_percent) / 100.0, 0.0, 0.8))
    py = float(np.clip(float(overlap_y_percent) / 100.0, 0.0, 0.8))
    tile_w = w if cols == 1 else w / (cols - (cols - 1) * px)
    tile_h = h if rows == 1 else h / (rows - (rows - 1) * py)
    ox = tile_w * px if cols > 1 else 0.0
    oy = tile_h * py if rows > 1 else 0.0
    step_x = 0.0 if cols == 1 else (tile_w - ox)
    step_y = 0.0 if rows == 1 else (tile_h - oy)

    theta = np.deg2rad(float(rot_deg))
    c, s = np.cos(theta), np.sin(theta)

    x0 = -0.5 * w + 0.5 * tile_w
    y0 =  0.5 * h - 0.5 * tile_h

    tiles = []
    for r in range(rows):
        ly = y0 - r * step_y
        for col in range(cols):
            lx = x0 + col * step_x
            # Rotate local tile-center offsets by ROI rotation.
            gx = cx + (lx * c - ly * s)
            gy = cy + (lx * s + ly * c)
            tiles.append((gx, gy, tile_w, tile_h, float(rot_deg)))

    if logger:
        logger.log(
            f"Mosaic geometry: split_x={split_x}, split_y={split_y}, cols={cols}, rows={rows}, "
            f"tiles={len(tiles)}, common_angle={float(rot_deg):.3f} deg, "
            f"tile={tile_w:.4f}x{tile_h:.4f} um, overlap_x={px * 100:.2f}% "
            f"({ox:.4f} um), overlap_y={py * 100:.2f}% ({oy:.4f} um), "
            f"step={step_x:.4f}x{step_y:.4f} um.",
            level="INFO"
        )
    return tiles


def get_mosaic_splits():
    if not MOSAIC_ENABLED:
        return 0, 0

    if MOSAIC_FORCE_DEFAULT_GRID:
        return DEFAULT_MOSAIC_SPLIT_X, DEFAULT_MOSAIC_SPLIT_Y

    split_x = int(UI_PARAMS.get("mosaic_split_x", DEFAULT_MOSAIC_SPLIT_X))
    split_y = int(UI_PARAMS.get("mosaic_split_y", DEFAULT_MOSAIC_SPLIT_Y))

    return max(0, split_x), max(0, split_y)


def extract_real_rectangles_from_normalized(jsons_geo):
    """
    Convert normalized rectangles to real-units rectangles using FOVO.
    Returns list of tuples: (cx_um, cy_um, w_um, h_um, rot_deg).
    """
    out = []
    for item in jsons_geo:
        if "Rectangle" not in item:
            continue
        rect = item["Rectangle"]
        try:
            offset_x = float(rect["Offset"]["X"]["Value"])
            offset_y = float(rect["Offset"]["Y"]["Value"])
            width_v = float(rect["Width"]["Value"])
            height_v = float(rect["Height"]["Value"])
            rot_v = float(rect["Rotation"]["Value"])
        except Exception:
            continue

        out.append((
            offset_x * FOVO,
            offset_y * FOVO,
            width_v * FOVO,
            height_v * FOVO,
            rot_v
        ))
    return out


def build_reposition_json(stage_x_m, stage_y_m, reposition_fov_um=30.0):
    """
    Stage move command for Fibics reposition.
    NOTE: schema may be finalized by Fibics; this follows current expected shape.
    """
    return {
        "Status": {
            "Command": "Continue"
        },
        "Reposition": {
            "FOV": {
                "Unit": "um",
                "Value": float(reposition_fov_um)
            },
            "Position": {
                "X": {
                    "Unit": "m",
                    "Value": float(stage_x_m)
                },
                "Y": {
                    "Unit": "m",
                    "Value": float(stage_y_m)
                }
            }
        }
    }


def build_pre_overview_left_reposition(logger, base_x_m, base_y_m):
    """
    Test hook: before the normal overview image, move the stage left by a fixed
    offset using Fibics Reposition JSON. This should make overview content shift
    right between sections. The next callback resumes overview.
    """
    if base_x_m is None or base_y_m is None:
        logger.log(
            "Pre-overview reposition skipped because no current stage position was available.",
            level="WARN"
        )
        clear_pre_overview_reposition_state()
        return None

    target_x_m = base_x_m - (float(PRE_OVERVIEW_STAGE_TEST_MOVE_UM) * 1e-6)
    target_y_m = base_y_m
    write_pre_overview_reposition_state({
        "active": True,
        "phase": "move_requested",
        "base_stage_x_m": float(base_x_m),
        "base_stage_y_m": float(base_y_m),
        "target_stage_x_m": float(target_x_m),
        "target_stage_y_m": float(target_y_m),
        "left_move_um": float(PRE_OVERVIEW_STAGE_TEST_MOVE_UM),
        "expected_overview_shift": "right",
        "created": datetime.now().isoformat()
    })
    logger.log(
        f"Pre-overview test reposition: moving left {PRE_OVERVIEW_STAGE_TEST_MOVE_UM} um "
        f"to X={target_x_m} m, Y={target_y_m} m; expected overview content shift is right.",
        level="INFO"
    )
    return build_reposition_json(target_x_m, target_y_m)


def handle_pre_overview_reposition_callback(logger):
    state = read_pre_overview_reposition_state()
    if not bool(state.get("active", False)):
        return False
    if state.get("phase") != "move_requested":
        return False

    state["phase"] = "overview_requested"
    state["overview_requested_at"] = datetime.now().isoformat()
    write_pre_overview_reposition_state(state)
    logger.log("Pre-overview reposition completed; requesting normal overview image.", level="INFO")
    handle_first_iteration(logger)
    return True


def handle_pre_overview_grabimage_callback(logger):
    state = read_pre_overview_reposition_state()
    if not bool(state.get("active", False)):
        return False
    if state.get("phase") != "overview_requested":
        return False

    clear_pre_overview_reposition_state()
    logger.log(
        "Overview image acquired after test reposition; resuming ROI preparation before autofocus.",
        level="INFO"
    )
    return False


def build_centered_tile_roi_json(tile, acquisition_settings=None):
    """
    Build one ROI imaging command where microscope is already centered on tile.
    Geometry is centered at (0,0) with tile dimensions/rotation.
    """
    tile_w = float(tile["tile_w_um"])
    tile_h = float(tile["tile_h_um"])
    tile_rot = float(tile["tile_rot_deg"])
    acquisition_settings = acquisition_settings or {}
    tile_fov_um = float(acquisition_settings.get("roi_fov_um", FOVR))
    tile_pixel_count = int(acquisition_settings.get("roi_pixel_count", PIXELCR))
    tile_dwell_us = float(acquisition_settings.get("roi_dwell_us", DWELLR))

    af_w = min(tile_w, float(CENTERED_AUTOFOCUS_SIZE_UM))
    af_h = min(tile_h, float(CENTERED_AUTOFOCUS_SIZE_UM))
    response = {
        "Status": {
            "Command": "Continue"
        },
        "StackImage": {
            "StackName": "ROI",
            "Settings": {
                "BeamTuningSettings": {
                    "AfasMode": "FocusAndStig",
                    "AfasSearch": "Fine",
                    "CoarseTargetArea": {
                        "Rectangle": {
                            "Offset": {
                                "X": {"Unit": "um", "Value": 0.0},
                                "Y": {"Unit": "um", "Value": 0.0}
                            },
                            "Width": {"Unit": "um", "Value": af_w},
                            "Height": {"Unit": "um", "Value": af_h},
                            "Rotation": {"Unit": "deg", "Value": tile_rot}
                        }
                    },
                    "FineTargetArea": {
                        "Rectangle": {
                            "Offset": {
                                "X": {"Unit": "um", "Value": 0.0},
                                "Y": {"Unit": "um", "Value": 0.0}
                            },
                            "Width": {"Unit": "um", "Value": af_w},
                            "Height": {"Unit": "um", "Value": af_h},
                            "Rotation": {"Unit": "deg", "Value": tile_rot}
                        }
                    }
                },
                "Image": {
                    "Beam": {
                        "Name": "SEM",
                        "Fov": {"Value": tile_fov_um, "Unit": "um"},
                        "ScanRotation": {"Value": 0, "Unit": "deg"}
                    },
                    "Geometries": [
                        {
                            "Rectangle": {
                                "Offset": {
                                    "X": {"Unit": "um", "Value": 0.0},
                                    "Y": {"Unit": "um", "Value": 0.0}
                                },
                                "Width": {"Unit": "um", "Value": tile_w},
                                "Height": {"Unit": "um", "Value": tile_h},
                                "Rotation": {"Unit": "deg", "Value": tile_rot}
                            }
                        }
                    ],
                    "Protocol": {
                        "Id": "",
                        "SimpleImagingContext": {
                            "Dwell": {"Unit": "us", "Value": tile_dwell_us},
                            "PixelCount": tile_pixel_count
                        }
                    }
                }
            }
        }
    }
    policy = str(
        acquisition_settings.get(
            "autofocus_policy",
            UI_PARAMS.get("autofocus_policy", "external_overview_only"),
        )
    ).strip().lower()
    if policy != "legacy_tile_local":
        response["StackImage"]["Settings"].pop("BeamTuningSettings", None)
    return response


def maybe_initialize_tile_loop(jsons_geo, section_number, logger, aq_output_folder):
    """
    If mosaic produces multiple tiles, initialize persistent tile loop and return
    first reposition command; otherwise returns None.
    """
    if not MOSAIC_ENABLED:
        return None

    split_x, split_y = get_mosaic_splits()
    cols = split_x + 1
    rows = split_y + 1

    rects = extract_real_rectangles_from_normalized(jsons_geo)
    if not rects:
        return None

    all_tiles = []
    for roi_index, (cx_um, cy_um, w_um, h_um, rot_deg) in enumerate(rects):
        tiles = build_mosaic_tiles_real(cx_um, cy_um, w_um, h_um, rot_deg, split_x, split_y, logger=logger)
        for local_index, t in enumerate(tiles):
            row = local_index // cols
            col = local_index % cols
            all_tiles.append((roi_index, row, col, t))

    requested_angles = [float(item[3][4]) % 360.0 for item in all_tiles]
    if requested_angles and any(
        abs(((angle - requested_angles[0] + 180.0) % 360.0) - 180.0) > 1e-6
        for angle in requested_angles[1:]
    ):
        logger.log(f"Mosaic rejected: tile angles differ: {requested_angles}", level="ERROR")
        return build_fail_beam_off_response()

    if len(all_tiles) <= 1:
        return None

    base_x_m, base_y_m = read_last_stage_position_m()
    if base_x_m is None or base_y_m is None:
        logger.log(
            "No persisted stage position found; cannot initialize per-tile reposition loop safely.",
            level="ERROR"
        )
        return build_fail_beam_off_response()

    run_uuid = uuid.uuid4().hex
    tiles_payload = []
    for idx, (roi_index, row, col, tile) in enumerate(all_tiles):
        tile_cx_um, tile_cy_um, tile_w_um, tile_h_um, tile_rot_deg = tile
        roi_cx_um, roi_cy_um, roi_w_um, roi_h_um, roi_rot_deg = rects[roi_index]
        theta = np.deg2rad(float(roi_rot_deg))
        c, s = np.cos(theta), np.sin(theta)
        dx = tile_cx_um - roi_cx_um
        dy = tile_cy_um - roi_cy_um
        # Resolve stage offsets into the ROI's acquisition-local axes.
        local_x_um = dx * c + dy * s
        local_y_um = -dx * s + dy * c
        sx_m = base_x_m + (tile_cx_um * 1e-6)
        sy_m = base_y_m + (tile_cy_um * 1e-6)
        tiles_payload.append({
            "tile_index": idx,
            "roi_index": int(roi_index),
            "row": int(row),
            "col": int(col),
            "tile_cx_um": float(tile_cx_um),
            "tile_cy_um": float(tile_cy_um),
            "tile_w_um": float(tile_w_um),
            "tile_h_um": float(tile_h_um),
            "tile_rot_deg": float(tile_rot_deg),
            "tile_local_x_um": float(local_x_um),
            "tile_local_y_um": float(local_y_um),
            "roi_width_um": float(roi_w_um),
            "roi_height_um": float(roi_h_um),
            "stage_x_m": float(sx_m),
            "stage_y_m": float(sy_m),
            "status": "pending",
            "attempt": 0,
        })

    sec_dir = os.path.join(aq_output_folder, f"section_{int(section_number):05d}")
    os.makedirs(sec_dir, exist_ok=True)
    manifest_path = os.path.join(sec_dir, "tile_manifest.json")
    try:
        write_json_atomic(manifest_path, {
                "schema_version": 2,
                "project_id": getattr(ACTIVE_PROJECT, "project_id", None),
                "run_uuid": run_uuid,
                "status": "acquiring",
                "section_number": int(section_number),
                "created": datetime.now().isoformat(),
                "split_x": split_x,
                "split_y": split_y,
                "cols": cols,
                "rows": rows,
                "tile_count": len(tiles_payload),
                "expected_pixel_count": int(PIXELCR),
                "roi_fov_um": float(FOVR),
                "roi_dwell_us": float(DWELLR),
                "autofocus_policy": str(
                    UI_PARAMS.get("autofocus_policy", "external_overview_only")
                ),
                "base_stage_x_m": base_x_m,
                "base_stage_y_m": base_y_m,
                "acquisition_rotation_deg": requested_angles[0] if requested_angles else 0.0,
                "overlap_x_percent": float(UI_PARAMS.get("mosaic_overlap_x_percent", 10.0)),
                "overlap_y_percent": float(UI_PARAMS.get("mosaic_overlap_y_percent", 10.0)),
                "tiles": tiles_payload
            })
    except Exception as e:
        logger.log(f"Could not write tile manifest: {e}", level="ERROR")
        update_section_status(section_number, "failed", logger, error="tile_manifest_write_failed")
        return build_fail_beam_off_response()

    state = {
        "schema_version": 2,
        "active": True,
        "project_id": getattr(ACTIVE_PROJECT, "project_id", None),
        "run_uuid": run_uuid,
        "section_number": int(section_number),
        "phase": "await_move",
        "expected_callback": ["MoveStageXy", "Reposition"],
        "command_sequence": 1,
        "tile_index": 0,
        "tile_count": len(tiles_payload),
        "cols": cols,
        "rows": rows,
        "roi_count": len(rects),
        "expected_pixel_count": int(PIXELCR),
        "roi_fov_um": float(FOVR),
        "roi_pixel_count": int(PIXELCR),
        "roi_dwell_us": float(DWELLR),
        # Saved tiles follow the overview's inverted view; tiles are checked against it.
        **overview_reference_for_tiles(),
        "autofocus_policy": str(
            UI_PARAMS.get("autofocus_policy", "external_overview_only")
        ),
        "stage_position_tolerance_um": float(
            UI_PARAMS.get("stage_position_tolerance_um", 2.0)
        ),
        "enable_stitching": bool(UI_PARAMS.get("enable_stitching", True)),
        "stitch_in_background": bool(UI_PARAMS.get("stitch_in_background", True)),
        "stitch_blend": str(UI_PARAMS.get("stitch_blend", "priority")),
        "stitch_preview_max_dimension": int(
            UI_PARAMS.get("stitch_preview_max_dimension", 3000)
        ),
        "stitch_registration": str(UI_PARAMS.get("stitch_registration", "sift")),
        "stitch_overlap_search": str(
            UI_PARAMS.get("stitch_overlap_search", "half")
        ),
        "stitch_match_qa": bool(UI_PARAMS.get("stitch_match_qa", True)),
        "stitch_registration_scale": float(
            UI_PARAMS.get("stitch_registration_scale", 0.35)
        ),
        "stitch_registration_max_features": int(
            UI_PARAMS.get("stitch_registration_max_features", 12000)
        ),
        "stitch_registration_ratio": float(
            UI_PARAMS.get("stitch_registration_ratio", 0.78)
        ),
        "stitch_registration_min_matches": int(
            UI_PARAMS.get("stitch_registration_min_matches", 8)
        ),
        "stitch_registration_inlier_threshold_px": float(
            UI_PARAMS.get("stitch_registration_inlier_threshold_px", 5.0)
        ),
        "stitch_registration_max_correction_px": float(
            UI_PARAMS.get("stitch_registration_max_correction_px", 512.0)
        ),
        "stitch_mask_inset_px": float(UI_PARAMS.get("stitch_mask_inset_px", 100.0)),
        "stitch_mask_qa": bool(UI_PARAMS.get("stitch_mask_qa", False)),
        "base_stage_x_m": float(base_x_m),
        "base_stage_y_m": float(base_y_m),
        "acquisition_rotation_deg": requested_angles[0] if requested_angles else 0.0,
        "overlap_x_percent": float(UI_PARAMS.get("mosaic_overlap_x_percent", 10.0)),
        "overlap_y_percent": float(UI_PARAMS.get("mosaic_overlap_y_percent", 10.0)),
        "tiles": tiles_payload,
        "section_output_dir": sec_dir,
        "manifest_path": manifest_path,
        "created": datetime.now().isoformat()
    }
    tiles_payload[0]["status"] = "move_requested"
    tiles_payload[0]["move_requested_at"] = datetime.now().isoformat()
    if not write_tile_state(state):
        logger.log("Could not persist initial tile state; first stage move withheld.", level="ERROR")
        update_section_status(section_number, "failed", logger, error="tile_state_write_failed")
        return build_fail_beam_off_response()
    if not persist_tile_manifest(state, logger):
        state["phase"] = "paused_error"
        state["last_error"] = "tile_manifest_write_failed"
        write_tile_state(state)
        update_section_status(section_number, "failed", logger, error="tile_manifest_write_failed")
        return build_fail_beam_off_response()
    update_section_status(
        section_number,
        "acquiring",
        logger,
        run_uuid=run_uuid,
        tile_manifest_path=manifest_path,
        tile_count=len(tiles_payload),
    )
    first = tiles_payload[0]
    append_acquisition_event(
        "tile_move_requested",
        run_uuid=run_uuid,
        section_number=int(section_number),
        tile_index=0,
        command_sequence=1,
        target_stage_m=[first["stage_x_m"], first["stage_y_m"]],
    )
    logger.log(
        f"Initialized tile loop for section {section_number} with {len(tiles_payload)} tiles. "
        f"First stage move -> X={first['stage_x_m']} m, Y={first['stage_y_m']} m",
        level="INFO"
    )
    return build_reposition_json(first["stage_x_m"], first["stage_y_m"])


def cordConversion_normalized_to_real(jsons_geo, fov_real):
    """
    Converts normalized rectangle coordinates into real-world units and formats them into complete strucutre.

    FOV saved as global, takes only the shapes and nothing else. (only supports one shape for now)
    """ 

    # I dont define a diff detector to be used for autofunctions.
    global FOVO, FOVR, DWELLR, PIXELCR, UI_PARAMS
    real_coordinates = {
        "Status": {
            "Command": "Continue"
        },
        "StackImage": {
            "StackName": "ROI",
            "Settings": {
                "BeamTuningSettings": {
                    "AfasMode": "FocusAndStig",
                    "AfasSearch": "Fine",
                    "CoarseTargetArea": {
                    },
                    "FineTargetArea": {
                    }
                },
                "Image": {
                    "Beam": {
                        "Name": "SEM",
                        "Fov": {"Value": FOVR, "Unit": "um"},
                        "ScanRotation": {"Value": 0, "Unit": "deg"}
                    },
                    "Geometries": []
                }
            }
        }
    }
    af_base = None
    split_x = 0
    split_y = 0

    for item in jsons_geo:
        if 'Rectangle' not in item:
            # If not a rectangle, ignore and continue
            return None, None

        rect = item['Rectangle']
        offset_x = rect['Offset']['X']['Value']
        offset_y = rect['Offset']['Y']['Value']
        width_val = rect['Width']['Value']
        height_val = rect['Height']['Value']
        rotation_deg = rect['Rotation']['Value']


        # Convert to real-world units (microns)
        real_x = offset_x * FOVO
        real_y = offset_y * FOVO
        real_w = width_val * FOVO
        real_h = height_val * FOVO
        real_rot = rotation_deg

        if af_base is None:
            af_base = (real_x, real_y, real_w, real_h, real_rot)

        # Build a single rectangle or mosaic grid.
        tiles = build_mosaic_tiles_real(real_x, real_y, real_w, real_h, real_rot, split_x, split_y)
        for tile_x, tile_y, tile_w, tile_h, tile_rot in tiles:
            rectangle = {
                    "Rectangle": {
                        "Offset": {
                            "X": {"Unit": "um", "Value": tile_x},
                            "Y": {"Unit": "um", "Value": tile_y}
                        },
                        "Width": {"Unit": "um", "Value": tile_w},
                        "Height": {"Unit": "um", "Value": tile_h},
                        "Rotation": {"Unit": "deg", "Value": tile_rot}
                    }
                }

            # Append to geometries list
            real_coordinates["StackImage"]["Settings"]["Image"]["Geometries"].append(rectangle)

    if af_base is None:
        return None, None

    mapped_af = (
        None if USE_CENTERED_OVERVIEW_AUTOFOCUS
        else autofocus_rectangle_real(jsons_geo)
    )
    if USE_CENTERED_OVERVIEW_AUTOFOCUS:
        af_x = 0.0
        af_y = 0.0
        af_w = float(CENTERED_AUTOFOCUS_SIZE_UM)
        af_h = float(CENTERED_AUTOFOCUS_SIZE_UM)
        af_rot = 0.0
    elif mapped_af is not None:
        af_x = mapped_af["offset_x_um"]
        af_y = mapped_af["offset_y_um"]
        af_w = mapped_af["width_um"]
        af_h = mapped_af["height_um"]
        af_rot = mapped_af["rotation_deg"]
    else:
        af_x, af_y, af_w, af_h, af_rot = af_base

    shiftx = 0.0
    shifty = 0.0

    # Set regions for autofunctions to run, where we shift by this value.
    real_coordinates["StackImage"]["Settings"]["BeamTuningSettings"]["CoarseTargetArea"]["Rectangle"] = {
        "Offset": {
            "X": {"Unit": "um", "Value": af_x + shiftx},
            "Y": {"Unit": "um", "Value": af_y + shifty}
        },
        "Width": {"Unit": "um", "Value": af_w},
        "Height": {"Unit": "um", "Value": af_h},
        "Rotation": {"Unit": "deg", "Value": af_rot}
    }

    real_coordinates["StackImage"]["Settings"]["BeamTuningSettings"]["FineTargetArea"]["Rectangle"] = {
        "Offset": {
            "X": {"Unit": "um", "Value": af_x + shiftx},
            "Y": {"Unit": "um", "Value": af_y + shifty}
        },
        "Width": {"Unit": "um", "Value": af_w},
        "Height": {"Unit": "um", "Value": af_h},
        "Rotation": {"Unit": "deg", "Value": af_rot}
    }


    # Add imaging protocol settings
    real_coordinates["StackImage"]["Settings"]["Image"]["Protocol"] = {
        "Id": "",
        "SimpleImagingContext": {
            "Dwell": {"Unit": "us", "Value": DWELLR},
            "PixelCount": PIXELCR
        }
    }

    if str(UI_PARAMS.get("autofocus_policy", "external_overview_only")).strip().lower() != "legacy_tile_local":
        real_coordinates["StackImage"]["Settings"].pop("BeamTuningSettings", None)

    return real_coordinates


def cordConversion_pixel_to_normalized(image, tl, br, rotation_deg):
    # Only supports rectangles
    jsons = []
    H, W = image.shape[:2]

    # Convert callers' (x, y_up) into screen (x, y_down):
    tl_screen = (tl[0], H - tl[1])
    br_screen = (br[0], H - br[1])

    cx = 0.5 * (tl_screen[0] + br_screen[0])
    cy = 0.5 * (tl_screen[1] + br_screen[1])

    norm_x = (cx / W) - 0.5        # X right
    norm_y = 0.5 - (cy / H)        # Y up
    norm_w = (br_screen[0] - tl_screen[0]) / W
    norm_h = (br_screen[1] - tl_screen[1]) / H

    # normalize angle to [0, 360)
    rot = rotation_deg % 360.0

    rot = angle_cw_yup_to_ccw_screen(rot)

    jsons.append({
        "Rectangle": {
            "Offset": {
                "X": {"Value": norm_x, "Unit": "norm"},
                "Y": {"Value": norm_y, "Unit": "norm"}
            },
            "Width":  {"Value": norm_w, "Unit": "norm"},
            "Height": {"Value": norm_h, "Unit": "norm"},
            "Rotation": {"Value": rot, "Unit": "deg"}
        }
    })
    return jsons

# template (ROI) matching

def process_first_image(image_path, img_name, output_folder, section_number, logger):
    """Process the first image with ROI selection."""
    image = cv2.imread(image_path)

    global FOVO
    logger.log(
        "Opening combined ROI selector. Draw the green imaging rectangle with B, switch to "
        "autofocus mode with A, draw the yellow autofocus rectangle outside the green ROI, "
        "then press Q or Enter.",
        level="INFO",
    )
    rois, scaling_factors, img, autofocus_roi = displayAcquisition_ROI(
        "671a6ea12e87802ced00b7b1",
        None,
        None,
        "Overview",
        1,
        image,
        overview_fov_um=FOVO,
        collect_autofocus=True,
        autofocus_margin_um=float(UI_PARAMS.get("autofocus_roi_margin_um", 0.0)),
    )

    if not rois or autofocus_roi is None:
        logger.log(
            "Combined selector did not return both an imaging ROI and autofocus region.",
            level="ERROR",
        )
        return []
    logger.log("Combined selector confirmed both required rectangles.", level="INFO")

    tmp_json = []
    Normalize_Scale(tmp_json, rois, scaling_factors)
    
    rectangles = [item for item in tmp_json if isinstance(item, dict) and "Rectangle" in item]
    if not rectangles:
        logger.log("The initial ROI must be a rectangle.", level="ERROR")
        return []
    if len(rectangles) > 1:
        logger.log("Multiple rectangles were selected; matching and autofocus use the first ROI.", level="WARN")

    item = rectangles[0]
    rot, top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)
    image_rotation_deg = normalized_rotation_to_image_rotation(item["Rectangle"]["Rotation"]["Value"])
    cropped_image = crop_rotated_from_yup(
        image, top_left, bottom_right, image_rotation_deg, logger=logger
    )
    if cropped_image is None:
        logger.log("Failed to inverse-rotate the initial ROI.", level="ERROR")
        return []

    logger.log(
        "Saving the annotated imaging ROI without opening a second interactive window.",
        level="INFO",
    )
    poly = rot if rot is not None else rotated_poly_from_aabb_yup(
        image, top_left, bottom_right, image_rotation_deg
    )
    draw_overlay(
        image,
        f"BB_{section_number}",
        [poly],
        section_number=section_number,
        logger=logger,
        interactive=False,
    )

    cropped_path = os.path.join(output_folder, f"cropped_{img_name}")
    if not cv2.imwrite(cropped_path, cropped_image):
        logger.log(f"Could not save initial cropped template at {cropped_path}.", level="ERROR")
        return []
    if not save_autofocus_selection(rois[0], autofocus_roi, logger):
        return []

    # Save only the supported primary rectangle, matching the single-ROI workflow.
    primary_json = [item]
    save_features(
        image_path, cropped_path, (top_left, bottom_right), primary_json,
        os.path.join(output_folder, f"metadata_{img_name}"),
        row_flip=bool(UI_PARAMS.get("row_flip_180", False)),
    )
    return primary_json


def add_buffer_to_template(image, vertical_buffer, horizontal_buffer, top_left, bottom_right):
    s = np.shape(image)

    # Initialize new points
    new_top_left = list(top_left)
    new_bottom_right = list(bottom_right)

    new_top_left[0] = max(0, top_left[0] - vertical_buffer)
    new_bottom_right[0] = min(s[0] - 1, bottom_right[0] + vertical_buffer)
    new_top_left[1] = max(0, top_left[1] + horizontal_buffer)
    new_bottom_right[1] = min(s[1] - 1, bottom_right[1] - horizontal_buffer)

    return new_top_left, new_bottom_right


def test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings, prev_rotation_deg=0.0):
    # testing function to test matching algorithm with choosen feature detector, descriptor, matching environment, scaling
    # Returns metrics too
    name, clahe_flag, blur_flag, flip_flag, scale_factor, detector = settings

    if flip_flag:  
        template, image = apply_gaussian_blur(template), apply_gaussian_blur(image)
        template, image = apply_CLAHE(template), apply_CLAHE(image)
    else:
        if clahe_flag:
            template, image = apply_CLAHE(template), apply_CLAHE(image)
        if blur_flag:
            template, image = apply_gaussian_blur(template), apply_gaussian_blur(image)

    top_left, bottom_right, good_match, translation, data, M = stitch_images(template, image, name, prev_roi, scale_factor, detector, logger, 0)
    matching_metrics = get_metrics(name, truetop_left, truebottom_right, top_left, bottom_right, data, logger)

    logger.log("CLAHE", level="INFO")
    poly_est = rotated_poly_from_aabb_yup(image, top_left, bottom_right, prev_rotation_deg)
    draw_overlay(image, f"Estimated BtstB for {name}", [poly_est], logger=logger)

    ctop_left = closest_valid_point(image, top_left)
    cbottom_right = closest_valid_point(image, bottom_right)

    delta_theta = estimate_rotation_deg_from_affine(M)
    new_rotation_deg = normalize_angle_deg(prev_rotation_deg + delta_theta)
    logger.log(f"[{name}] prev rot {prev_rotation_deg:.2f}, diff {delta_theta:.2f}, new {new_rotation_deg:.2f}")

    cropped_image = crop_rotated_from_yup(image, ctop_left, cbottom_right, new_rotation_deg, logger=logger)

    if int(cbottom_right[1]) > int(ctop_left[1]) or int(ctop_left[0]) > int(cbottom_right[0]):
        return good_match, translation, matching_metrics

    draw_overlay(cropped_image, f"Cropped Image for {name}", logger=logger)


    jsons = cordConversion_pixel_to_normalized(image, top_left, bottom_right, new_rotation_deg)

    for item in jsons:
        rot, top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)

    cv2.destroyAllWindows() 

    return good_match, translation, matching_metrics, new_rotation_deg


def progressive_template_matching(prev_full_img, base_template_img, curr_full_img,
                                  base_prev_roi, prev_rotation_deg, section_number, logger):
    """
    Pyramid search: k = n..2..1
      - k = n: match expanded template against FULL current image
      - k < n: match smaller template against the CROPPED region found at k+1 (with margin)
    All stage results are converted/stored in FULL-image coords.
    """
    n_levels = int(UI_PARAMS.get("pyramid_levels", 3))
    n_levels = max(1, n_levels)
    margin_frac = float(UI_PARAMS.get("pyramid_margin_frac", 0.15))

    H, W = curr_full_img.shape[:2]
    full_tl = (0.0, float(H))  # (x, y_up)
    full_br = (float(W), 0.0)

    stage_boxes = []    # [{"k":k, "tl":(x,y_up), "br":(x,y_up)}] in FULL coords
    last_ntl = last_nbr = None
    last_M = None
    last_data = {}
    last_good = False
    last_good_match = False

    # Start with the full image as the search region.
    search_tl_full, search_br_full = full_tl, full_br

    # Always use the previous FINAL ROI as the reference for the FIRST (largest) stage.
    prev_roi_for_stage_full = base_prev_roi

    base_tl, base_br = base_prev_roi

    for k in range(n_levels, 0, -1):
        # Build the template for this level
        if k == 1:
            tmpl = base_template_img
            dbg_name = f"PYRAMID_k1_BASE"
        else:
            tmpl, tl_k, br_k = crop_expanded_template_from_prev(prev_full_img, base_tl, base_br,
                                                                prev_rotation_deg, k, logger=logger)
            if tmpl is None:
                if logger: logger.log(f"Skipping level k={k}: could not crop expanded template.", "WARN")
                continue
            dbg_name = f"PYRAMID_k{k}"

        # Make the current search image: crop curr_full_img to search_tl_full/search_br_full
        search_img = crop_rotated_from_yup(curr_full_img, search_tl_full, search_br_full, 0.0, logger=logger)
        if search_img is None:
            if logger: logger.log(f"k={k}: search crop failed; using full image fallback.", "WARN")
            search_img = curr_full_img
            search_tl_full, search_br_full = full_tl, full_br

        # prev_roi must match the coordinate system of 'search_img'
        if (search_tl_full, search_br_full) == (full_tl, full_br):
            prev_roi_for_stage_sub = prev_roi_for_stage_full
        else:
            prev_roi_for_stage_sub = rebase_roi_to_subimage(prev_roi_for_stage_full,
                                                            search_tl_full, search_br_full)

        # ---- MATCH (fixing earlier arg order bug) ----
        top_left_sub, bottom_right_sub, good_match, translation, data, M = stitch_images(
            tmpl, search_img, dbg_name, prev_roi_for_stage_sub, 1.0, FEATURE_DETECTOR, logger, section_number,
            SIFT_params=SIFT_PARAMS if FEATURE_DETECTOR == "SIFT" else None
        )

        if top_left_sub is None or bottom_right_sub is None:
            if logger: logger.log(f"Pyramid k={k}: match failed.", "WARN")
            continue

        # Map sub-image result back to FULL-image coords, then clamp.
        ntl_full, nbr_full = offset_roi_from_sub_to_full(
            top_left_sub, bottom_right_sub,
            search_tl_full, search_br_full
        )
        ntl_full, nbr_full = clamp_and_harden(curr_full_img, ntl_full, nbr_full, min_px=1.0)

        # Save + visualize this stage in FULL coords (use prev_rotation_deg as a placeholder)
        stage_boxes.append({"k": k, "tl": ntl_full, "br": nbr_full})
        try:
            poly_k = rotated_poly_from_aabb_yup(curr_full_img, ntl_full, nbr_full, prev_rotation_deg)
            draw_overlay(curr_full_img, f"PYR_STAGE_BB_k{k}", [poly_k], section_number=section_number, logger=logger)
        except Exception as e:
            if logger: logger.log(f"PYR visualize k={k} error: {e}", "WARN")

        # Update trackers
        last_ntl, last_nbr, last_M, last_good = ntl_full, nbr_full, M, True
        last_data = data
        last_good_match = bool(good_match)

        # Prepare next stage search area:
        #   crop current image to the matched region (optionally expanded by margin)
        search_tl_full, search_br_full = expand_aabb_yup(last_ntl, last_nbr, margin_frac, image=curr_full_img)

        # Also, at the next stage, compare against the last box, not the original one
        prev_roi_for_stage_full = (last_ntl, last_nbr)

    if not last_good:
        # Fall back to standard template matching on full image
        tl, br, dtheta, good_match, data = template_matching(base_template_img, curr_full_img, base_prev_roi, section_number, logger)
        return tl, br, dtheta, stage_boxes, good_match, data

    # Rotation estimate from the last affine
    try:
        delta_theta = estimate_rotation_deg_from_affine(last_M)
    except Exception:
        delta_theta = 0.0

    return (int(last_ntl[0]), int(last_ntl[1])), (int(last_nbr[0]), int(last_nbr[1])), delta_theta, stage_boxes, last_good_match, last_data


def template_matching(template, image, prev_roi, section_number, logger):
    """
    Trys to match with FAST. If this doesn't work then we perform grid search to find 
    optimal parameters for SIFT
    """
    # TODO: changing scale can cause some error
    # TODO: Fast breif computes features with some smaller boundry
    detector = FEATURE_DETECTOR
    name = f"{detector}_RUN"
    top_left, bottom_right, good_match, translation, data, M = stitch_images(
        template, image, name, prev_roi, 1.0, detector, logger, section_number,
        SIFT_params=SIFT_PARAMS if detector == "SIFT" else None
    )
    if top_left is None or bottom_right is None or M is None:
        logger.log("template_matching failed: insufficient matches / affine.", level="WARN")
        return None, None, 0.0, False, {}
    
    # Assume the FAST match is correct, in bounds. This is to create metrics
    truetop_left, truebottom_right = top_left, bottom_right
    get_metrics(name, truetop_left, truebottom_right, top_left, bottom_right, data, logger)
    poly_true = rotated_poly_from_aabb_yup(image, truetop_left, truebottom_right, 0.0)
    draw_overlay(image, f"True Bounding Box Based on {name}", [poly_true], logger=logger)

    delta_theta = estimate_rotation_deg_from_affine(M)

    logger.log(f"Start FASTB", level="INFO")
    cv2.destroyAllWindows() 

    # #CLAHE
    # settings = ("FASTB CLAHE", True, False, False, 1, "FAST_BRIEF")
    # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

    # # BLURRING
    # settings = ("FASTB BLUR", False, True, False, 1, "FAST_BRIEF")
    # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

    # # CLAHE Then Blur
    # settings = ("FASTB CLAHE THEN BLUR", True, True, False, 1, "FAST_BRIEF")
    # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

    # # BLUR & CLAHE
    # settings = ("FASTB BLUR THEN CLAHE", True, True, True, 1, "FAST_BRIEF")
    # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

    # if not good_match:
    reductions = [0.75]# [0.5, 0.75, 1]
    edgeThreshs = [10]
    contrastThreshs = [0.04]
    octaves = [3]
    sigmas = [1.6]
    
    for o, c, e, s, rs in itertools.product(octaves, contrastThreshs, edgeThreshs, sigmas, reductions):
        SIFT_params = {
            "edgeThreshold":e,
            "contrastThreshold":c,
            "nOctaveLayers":o,
            "sigma":s
        }
        logger.log(f"Start SIFT", level="INFO")
        cv2.destroyAllWindows() 

        # #CLAHE
        # settings = ("SIFT CLAHE", True, False, False, 1, "SIFT")
        # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

        # # BLURRING
        # settings = ("SIFT BLUR", False, True, False, 1, "SIFT")
        # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

        # # CLAHE Then Blur
        # settings = ("SIFT CLAHE THEN BLUR", True, True, False, 1, "SIFT")
        # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

        # # BLUR & CLAHE
        # settings = ("SIFT BLUR THEN CLAHE", True, True, True, 1, "SIFT")
        # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)

        # # NOTHING
        # settings = ("SIFT OG", False, False, False, 1, "SIFT")
        # good_match, translation, matching_metrics = test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings)
    
    top_left, bottom_right = truetop_left, truebottom_right
    # Ensure within image bounds before returning (safe default for all callers)
    top_left, bottom_right = clamp_and_harden(image, top_left, bottom_right, min_px=1.0)

    # Place holder false value for testing
    # good_match == False
    return (int(top_left[0]), int(top_left[1])), (int(bottom_right[0]), int(bottom_right[1])), delta_theta, bool(good_match), data



def closest_valid_point(image, point):
    """
    Find closest point to given point that is defined in image.
    Returns point and True flag if has to redefine point.
    """
    s = image.shape
    out_of_bounds = False

    if point[0] < 0:
        point = (0, point[1])
        out_of_bounds = True
    if point[1] < 0:
        point = (point[0], 0)
        out_of_bounds = True
    if point[0] >= s[1]:
        point = (s[1] - 1, point[1])
        out_of_bounds = True
    if point[1] >= s[0]:
        point = (point[0], s[0] - 1)
        out_of_bounds = True

    return point


def identify_larger_image(img1, img2):
    """Returns the larger image and the smaller image based on dimensions."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    if h1 * w1 > h2 * w2:
        return img1, img2
    else:
        return img2, img1


def crop_edges(image, crop_size=10):
    """
    Crop the edges of the image by a fixed amount.
    """
    return image[crop_size:-crop_size, crop_size:-crop_size]


def compute_ssim_heatmap(large_image, small_image):
    """
    Compute SSIM at each position where the small image can slide over the large image.
    """
    gray_large, gray_small = to_gray(large_image), to_gray(small_image)

    h_small, w_small = gray_small.shape
    h_large, w_large = gray_large.shape

    ssim_map = np.zeros((h_large - h_small + 1, w_large - w_small + 1))

    for y in range(h_large - h_small + 1):
        for x in range(w_large - w_small + 1):
            window = gray_large[y:y + h_small, x:x + w_small]
            score, _ = structural_similarity(gray_small, window, full=True)
            ssim_map[y, x] = score  # Store SSIM score at (y, x)

    return ssim_map


def plot_ssim_3d(ssim_map):
    """
    Plot SSIM values as a 3D surface.
    """
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    X = np.arange(ssim_map.shape[1])
    Y = np.arange(ssim_map.shape[0])
    X, Y = np.meshgrid(X, Y)

    ax.plot_surface(X, Y, ssim_map, cmap='viridis')
    ax.set_xlabel('X (Sliding Window Position)')
    ax.set_ylabel('Y (Sliding Window Position)')
    ax.set_zlabel('SSIM Score')
    ax.set_title('SSIM Similarity Map')

    plt.show()


def compare_imgs(old, new):
    larger, smaller = identify_larger_image(old, new)

    smaller = crop_edges(smaller, crop_size=30)

    ssim_hm = compute_ssim_heatmap(larger, smaller)

    plot_ssim_3d(ssim_hm)

    return ssim_hm


def ssim_test(template, full_image, top_left, bottom_right):
    translation = bottom_right[1] - top_left[1] + 3
    ntl = (top_left[0], top_left[1] + translation)
    nbr = (bottom_right[0], bottom_right[1] + translation)

    test_region_no_feature = full_image[int(nbr[1]):int(ntl[1]), int(ntl[0]):int(nbr[0])]

    # draw_image(full_image, "SSIM TEST", [(top_left, bottom_right), (ntl, nbr)], True)


# TODO: Perceptual HASH

def validate_ssim_match(ssim_map, threshold=0.8, min_prominence=0.1):
    max_ssim = np.max(ssim_map)  # Highest similarity score
    mean_ssim = np.mean(ssim_map)  # Average similarity score
    std_ssim = np.std(ssim_map)  # Spread of values

    # Define match criteria: Peak significantly higher than the average
    peak_strength = (max_ssim - mean_ssim) / (std_ssim + 1e-6)  # Avoid division by zero

    if max_ssim > threshold and peak_strength > 3:  # Peak is strong and distinct
        return True  # Correct match
    else:
        return False  # Incorrect match


def rotated_poly_from_aabb_yup(image, tl_yup, br_yup, rotation_deg):
    """
    Convert (tl, br) in (x, y_up) coords + rotation (deg CCW) into a 4-point polygon
    in screen coords (x right, y down).

    Returns: np.ndarray shape (4,2) with points [tl, tr, br, bl] in screen coords.
    """
    H, W = image.shape[:2]
    x1, y1_up = tl_yup
    x2, y2_up = br_yup

    # convert y_up -> y_down
    y1 = H - y1_up
    y2 = H - y2_up

    # center and size in screen coords
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w = x2 - x1
    h = y2 - y1

    # unrotated rectangle around center
    corners = np.array([[-w/2, -h/2],
                        [ w/2, -h/2],
                        [ w/2,  h/2],
                        [-w/2,  h/2]], dtype=np.float32)

    # rotate
    th = np.deg2rad(rotation_deg % 360.0)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s],
                  [s,  c]], dtype=np.float32)
    rot = corners @ R.T

    # shift to image center
    rot += np.array([cx, cy], dtype=np.float32)
    return rot


def transform_rotated_roi_by_affine(prev_image, current_image, prev_roi, prev_rotation_deg, matrix):
    """
    Transform the previous ROI through a full-overview affine.

    Unlike template matching, the affine source is the entire previous image;
    therefore the ROI's own four corners must be transformed explicitly.
    Returns the unrotated defining box, absolute image rotation, and polygon.
    """
    if matrix is None or np.asarray(matrix).shape != (2, 3):
        return None
    source_poly = rotated_poly_from_aabb_yup(
        prev_image, prev_roi[0], prev_roi[1], prev_rotation_deg
    ).astype(np.float64)
    homogeneous = np.hstack([source_poly, np.ones((4, 1), dtype=np.float64)])
    transformed = homogeneous @ np.asarray(matrix, dtype=np.float64).T

    top_vector = transformed[1] - transformed[0]
    left_vector = transformed[3] - transformed[0]
    width = float(np.linalg.norm(top_vector))
    height = float(np.linalg.norm(left_vector))
    if not np.isfinite(transformed).all() or width < 1.0 or height < 1.0:
        return None

    center_x, center_y_screen = np.mean(transformed, axis=0)
    current_h = current_image.shape[0]
    center_y_up = float(current_h) - float(center_y_screen)
    tl = (float(center_x) - 0.5 * width, center_y_up + 0.5 * height)
    br = (float(center_x) + 0.5 * width, center_y_up - 0.5 * height)
    rotation_deg = normalize_angle_deg(np.degrees(np.arctan2(top_vector[1], top_vector[0])))
    return tl, br, rotation_deg, transformed.astype(np.float32)


def full_overview_matching(prev_full_img, current_full_img, prev_roi, prev_rotation_deg,
                           section_number, logger):
    """Match complete consecutive overview images and carry the old ROI through."""
    scale = float(UI_PARAMS.get("full_overview_scale", 0.5))
    scale = min(1.0, max(0.05, scale))
    _, _, _, _, data, matrix = stitch_images(
        prev_full_img,
        current_full_img,
        "FULL_OVERVIEW",
        prev_roi,
        scale,
        FEATURE_DETECTOR,
        logger,
        section_number,
        SIFT_params=SIFT_PARAMS if FEATURE_DETECTOR == "SIFT" else None,
    )
    if matrix is None:
        return None, None, 0.0, False, {}

    transformed = transform_rotated_roi_by_affine(
        prev_full_img, current_full_img, prev_roi, prev_rotation_deg, matrix
    )
    if transformed is None:
        logger.log("Full-overview affine produced an invalid ROI.", level="WARN")
        return None, None, 0.0, False, data

    top_left, bottom_right, new_rotation_deg, poly = transformed
    old_w = float(prev_roi[1][0] - prev_roi[0][0])
    old_h = float(prev_roi[0][1] - prev_roi[1][1])
    new_w = float(bottom_right[0] - top_left[0])
    new_h = float(top_left[1] - bottom_right[1])
    good_match = bounding_box_proportion_check(old_w, old_h, new_w, new_h, logger)

    inlier_count = int(data.get("Inlier Count", 0))
    inlier_ratio = float(data.get("Inlier Ratio", 0.0))
    if inlier_count < 5 or inlier_ratio < 0.01:
        good_match = False
        logger.log(
            f"Full-overview match rejected: {inlier_count} inliers, ratio={inlier_ratio:.4f}.",
            level="WARN"
        )

    h, w = current_full_img.shape[:2]
    center_x = 0.5 * (top_left[0] + bottom_right[0])
    center_y_up = 0.5 * (top_left[1] + bottom_right[1])
    if center_x < 0 or center_x >= w or center_y_up < 0 or center_y_up >= h:
        good_match = False
        logger.log("Full-overview match placed the ROI centre outside the current image.", level="WARN")

    top_left, bottom_right = clamp_and_harden(
        current_full_img, top_left, bottom_right, min_px=1.0
    )
    draw_overlay(
        current_full_img,
        "FULL_OVERVIEW_TRANSFORMED_ROI",
        [poly],
        section_number=section_number,
        logger=logger,
    )
    logger.log(
        f"Full-overview ROI transform: rotation={new_rotation_deg:.2f} deg, "
        f"good_match={good_match}.",
        level="INFO"
    )
    return top_left, bottom_right, new_rotation_deg, bool(good_match), data


def check_overview_exposure(current_img, prev_image_path, section_number, logger):
    """
    Compare this overview's exposure with the previous section's and shout if it collapsed.

    A beam left off (any failure path returns BeamState Off and nothing turns it back on)
    produces a dark, signal-free overview in which matching cannot possibly succeed.  That
    is indistinguishable from a matching bug in the logs unless it is called out here.
    Returns a dict of stats, or None when the comparison could not be made.
    """
    try:
        prev_img = cv2.imread(str(prev_image_path), cv2.IMREAD_GRAYSCALE)
        if prev_img is None or current_img is None:
            return None
        cur_gray = to_gray(current_img)
        cur_mean = float(np.mean(cur_gray))
        prev_mean = float(np.mean(prev_img))
        cur_range = float(np.percentile(cur_gray, 99) - np.percentile(cur_gray, 1))
        prev_range = float(np.percentile(prev_img, 99) - np.percentile(prev_img, 1))
        if prev_mean <= 1.0:
            return None
        mean_ratio = cur_mean / prev_mean
        range_ratio = cur_range / prev_range if prev_range > 1.0 else 1.0
        min_ratio = float(UI_PARAMS.get("overview_exposure_min_ratio", 0.5))
        logger.log(
            f"Overview exposure: mean={cur_mean:.1f} (previous {prev_mean:.1f}, "
            f"ratio {mean_ratio:.2f}), 1-99% range={cur_range:.1f} (previous "
            f"{prev_range:.1f}, ratio {range_ratio:.2f}).",
            level="INFO",
        )
        if mean_ratio < min_ratio or range_ratio < min_ratio:
            logger.log(
                f"Section {section_number} overview is much darker/flatter than the previous "
                f"section (brightness {mean_ratio:.0%}, contrast {range_ratio:.0%} of it). "
                "This usually means the electron beam is off or blanked - every failure path "
                "in this script sends BeamState Off and nothing turns it back on. Check the "
                "beam before trusting any matching result below.",
                level="WARN",
            )
        return {"mean_ratio": mean_ratio, "range_ratio": range_ratio}
    except Exception as exc:
        logger.log(f"Overview exposure check skipped: {exc}", level="WARN")
        return None


def invert_intensity(image):
    """Intensity-invert an image while keeping its dtype (uint8: 255 - x, uint16: 65535 - x)."""
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(np.bitwise_not(arr))
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    return np.ascontiguousarray((lo + hi) - arr).astype(arr.dtype)


def estimate_overview_polarity(image, size=800, window=25):
    """
    Decide whether an overview already uses the project's display convention: bright,
    featureless substrate around darker sections (an inverted, TEM-like view).

    Bare substrate is the smoothest part of an overview and tissue the most textured,
    whichever contrast the grab used, so the comparison of their brightness does not depend
    on any earlier section.  Returns a dict with:
      score      > 0: substrate brighter than tissue (already the wanted convention),
                 < 0: grabbed uninverted.  Normalized by the 1-99% intensity range.
      spread     that 1-99% range as a fraction of the dtype's full scale.
    """
    arr = np.asarray(image)
    gray = to_gray(arr).astype(np.float32)
    h, w = gray.shape[:2]
    scale = float(size) / float(max(h, w))
    if scale < 1.0:
        gray = cv2.resize(
            gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    lo, hi = np.percentile(gray, [1, 99])
    spread = float(hi - lo)
    if np.issubdtype(arr.dtype, np.integer):
        full_scale = float(np.iinfo(arr.dtype).max - np.iinfo(arr.dtype).min)
    else:
        full_scale = max(float(np.nanmax(gray) - np.nanmin(gray)), 1e-6)

    mean = cv2.blur(gray, (window, window))
    mean_sq = cv2.blur(gray * gray, (window, window))
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    q_smooth, q_textured = np.percentile(local_std, [25, 75])
    smooth_level = float(np.median(mean[local_std <= q_smooth]))
    textured_level = float(np.median(mean[local_std >= q_textured]))
    score = (smooth_level - textured_level) / max(spread, 1e-6)
    return {
        "score": float(score),
        "spread": spread / max(full_scale, 1e-6),
        "smooth_level": smooth_level,
        "textured_level": textured_level,
    }


def read_overview_polarity_state():
    try:
        with open(overview_polarity_path, "r") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def write_overview_polarity_state(value):
    try:
        write_json_atomic(overview_polarity_path, value)
    except Exception:
        pass


def decide_overview_polarity(image, logger):
    """
    Decide whether a freshly grabbed overview must be inverted to match the project's
    bright-substrate convention.  Returns a dict with "invert", "confident" and "reason".

    The grab polarity is a microscope setting, so when a frame cannot be judged on its own
    (no visible substrate, or a flat beam-off frame) the last confident decision is reused.
    Such a decision is marked not confident so a failed match is retried inverted.
    """
    mode = str(UI_PARAMS.get("overview_polarity", "auto")).strip().lower()
    if mode == "invert":
        return {"invert": True, "confident": True, "reason": "overview_polarity=invert"}
    if mode == "as_grabbed":
        return {"invert": False, "confident": True, "reason": "overview_polarity=as_grabbed"}
    if mode != "auto":
        logger.log(f"Unknown overview_polarity '{mode}'; using auto.", level="WARN")

    try:
        stats = estimate_overview_polarity(image)
    except Exception as exc:
        logger.log(f"Overview polarity estimate failed: {exc}", level="WARN")
        stats = None

    min_confidence = float(UI_PARAMS.get("overview_polarity_min_confidence", 0.1))
    if stats is not None:
        logger.log(
            f"Overview polarity: substrate level {stats['smooth_level']:.1f}, tissue level "
            f"{stats['textured_level']:.1f}, score {stats['score']:+.3f} (> 0 means already "
            f"bright-substrate), 1-99% range {stats['spread']:.1%} of full scale.",
            level="INFO",
        )
        if stats["spread"] >= 0.02 and abs(stats["score"]) >= min_confidence:
            invert = stats["score"] < 0
            write_overview_polarity_state({
                "last_confident_invert": bool(invert),
                "score": stats["score"],
                "updated_at": datetime.now().isoformat(),
            })
            return {
                "invert": invert,
                "confident": True,
                "reason": f"auto score {stats['score']:+.3f}",
                "score": stats["score"],
            }

    previous = read_overview_polarity_state().get("last_confident_invert")
    invert = bool(previous) if previous is not None else bool(stats and stats["score"] < 0)
    logger.log(
        "Overview polarity is ambiguous (no clear substrate, or a nearly flat frame); "
        f"{'inverting' if invert else 'keeping'} it like the last confidently judged "
        "overview. A failed match will be retried with the opposite polarity.",
        level="WARN",
    )
    return {
        "invert": invert,
        "confident": False,
        "reason": "ambiguous; reused last decision",
        "score": stats["score"] if stats else None,
    }


def ensure_reference_polarity(prev_full_img, old_cropped_image, metadata_path, logger):
    """
    Bring a stored reference overview and its ROI template into the bright-substrate
    convention.  References saved before polarity normalization existed may have been
    grabbed uninverted; the template is cut from that overview, so both flip together.
    Only a confident judgement of the full overview triggers a flip.
    """
    if str(UI_PARAMS.get("overview_polarity", "auto")).strip().lower() != "auto":
        return prev_full_img, old_cropped_image
    try:
        stats = estimate_overview_polarity(prev_full_img)
    except Exception:
        return prev_full_img, old_cropped_image
    min_confidence = float(UI_PARAMS.get("overview_polarity_min_confidence", 0.1))
    if stats["spread"] >= 0.02 and stats["score"] <= -min_confidence:
        logger.log(
            f"Reference overview for '{os.path.basename(str(metadata_path))}' is stored "
            f"uninverted (score {stats['score']:+.3f}); inverting it and its ROI template "
            "for matching.",
            level="WARN",
        )
        return invert_intensity(prev_full_img), invert_intensity(old_cropped_image)
    return prev_full_img, old_cropped_image


def overview_reference_for_tiles():
    """Overview facts the tile callbacks need to keep saved tiles in the inverted view."""
    context = read_section_context() or {}
    snapshot = context.get("acquisition_settings") or {}
    return {
        "overview_path": context.get("overview_path"),
        "overview_fov_um": float(snapshot.get("overview_fov_um", FOVO)),
        "overview_inverted_from_grab": bool(context.get("overview_inverted_from_grab", False)),
    }


def _tile_fill_value(arr):
    """Value of the filler around a rotated scan (taken from the corners), or None."""
    corners = [arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]
    if arr.ndim == 3:
        corners = [c[0] if np.all(c == c[0]) else None for c in corners]
    if any(c is None for c in corners) or len({float(c) for c in corners}) != 1:
        return None
    fill = corners[0]
    full = np.iinfo(arr.dtype).max if np.issubdtype(arr.dtype, np.integer) else None
    return fill if fill == 0 or (full is not None and fill == full) else None


def invert_tile_content(image):
    """
    Invert a raw tile's scanned content while leaving the filler around a rotated scan
    black, exactly as un-inverted tiles have always been saved.  The scan is a convex
    rotated rectangle, so per row the filler is the leading and trailing run of the fill
    value; rows are processed in place to avoid full-size temporaries on large tiles.
    """
    arr = np.asarray(image)
    if not arr.flags.writeable:
        arr = arr.copy()
    if not np.issubdtype(arr.dtype, np.integer):
        fill = _tile_fill_value(arr)
        inverted = invert_intensity(arr)
        if fill is not None:
            inverted[arr == fill] = 0
        return inverted

    fill = _tile_fill_value(arr)
    if fill is None:
        np.bitwise_not(arr, out=arr)
        return arr
    for row in arr:
        content = row != fill
        if content.ndim == 2:
            content = content.any(axis=1)
        idx = np.flatnonzero(content)
        if idx.size == 0:
            row[...] = 0
            continue
        first, last = int(idx[0]), int(idx[-1]) + 1
        row[:first] = 0
        row[last:] = 0
        np.bitwise_not(row[first:last], out=row[first:last])
    return arr


def decide_tile_polarity(image, reference, logger, label="Tile"):
    """
    Decide whether a raw ROI tile must be inverted to match the saved (inverted-view)
    overview of its section.  The tile is resampled to the overview's pixel size - both
    rasters share the overview orientation - and normalized cross-correlation is run over
    the overview: a tile in the same contrast gives a strong positive peak, an inverted one
    a strong negative peak.  Weak or ambiguous evidence falls back to the decision made for
    this section's overview, since the grab contrast is a microscope setting.
    """
    fallback = bool(reference.get("overview_inverted_from_grab", False))
    mode = str(UI_PARAMS.get("overview_polarity", "auto")).strip().lower()
    if mode == "invert":
        return True, "overview_polarity=invert"
    if mode == "as_grabbed":
        return False, "overview_polarity=as_grabbed"

    try:
        overview = cv2.imread(str(reference.get("overview_path") or ""), cv2.IMREAD_GRAYSCALE)
        tile_um_px = float(reference["roi_fov_um"]) / float(reference["roi_pixel_count"])
        if overview is None or tile_um_px <= 0:
            raise ValueError("overview or tile pixel size unavailable")
        overview_um_px = float(reference["overview_fov_um"]) / float(overview.shape[1])
        work_um_px = max(overview_um_px, float(UI_PARAMS.get("tile_polarity_work_um_per_px", 0.5)))

        arr = np.asarray(image)
        fill = _tile_fill_value(arr)
        gray = to_gray(arr).astype(np.float32)
        f_tile = tile_um_px / work_um_px
        small = cv2.resize(
            gray, (max(1, int(round(gray.shape[1] * f_tile))), max(1, int(round(gray.shape[0] * f_tile)))),
            interpolation=cv2.INTER_AREA,
        )
        valid = np.ones(small.shape, dtype=np.uint8)
        if fill is not None:
            valid = (small != float(fill)).astype(np.uint8)
            valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
        f_ov = overview_um_px / work_um_px
        ov_small = cv2.resize(
            overview, (max(1, int(round(overview.shape[1] * f_ov))), max(1, int(round(overview.shape[0] * f_ov)))),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        if (
            valid.mean() < 0.2
            or min(small.shape) < 16
            or small.shape[0] >= ov_small.shape[0]
            or small.shape[1] >= ov_small.shape[1]
        ):
            raise ValueError(f"tile at overview scale is {small.shape}, overview {ov_small.shape}")

        res = cv2.matchTemplate(ov_small, small, cv2.TM_CCOEFF_NORMED, mask=valid * 255)
        res[~np.isfinite(res)] = 0.0
        same, inverted = float(res.max()), float(-res.min())
    except Exception as exc:
        logger.log(
            f"{label}: contrast check against the overview was not possible ({exc}); "
            f"{'inverting' if fallback else 'keeping'} it like this section's overview.",
            level="WARN",
        )
        return fallback, "overview decision (check unavailable)"

    min_peak = float(UI_PARAMS.get("tile_polarity_min_correlation", 0.5))
    min_margin = float(UI_PARAMS.get("tile_polarity_min_margin", 0.15))
    evidence = f"overview correlation as grabbed {same:+.3f}, inverted {inverted:+.3f}"
    if max(same, inverted) >= min_peak and abs(same - inverted) >= min_margin:
        invert = inverted > same
        if invert != fallback:
            logger.log(
                f"{label}: tile contrast differs from this section's overview grab "
                f"({evidence}); following the tile's own evidence.",
                level="WARN",
            )
        return invert, evidence
    logger.log(
        f"{label}: tile contrast is ambiguous ({evidence}); "
        f"{'inverting' if fallback else 'keeping'} it like this section's overview.",
        level="WARN",
    )
    return fallback, f"{evidence}; ambiguous, used overview decision"


def _normalized_for_correlation(img, size):
    """Downsample to size x size and zero-mean/unit-variance it for phase correlation."""
    small = cv2.resize(to_gray(img), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small - small.mean()) / (small.std() + 1e-6)


def rigid_register_rotation_search(prev_img, cur_img, logger=None):
    """
    Find the rigid transform mapping prev_img pixel coords -> cur_img pixel coords by
    sweeping rotation and using phase correlation for translation.

    SIFT descriptor matching collapses on low-contrast, self-similar EM texture once a
    large rotation is involved (measured on real sections: 61 usable matches across a
    180 deg row flip versus 1107 within a row, despite equal tissue correlation).  Whole
    image phase correlation does not depend on local descriptors, so it recovers those
    flips reliably.  Returns (matrix_2x3, angle_deg, response).
    """
    size = int(UI_PARAMS.get("rotation_search_size", 512))
    step = max(1, int(UI_PARAMS.get("rotation_search_step_deg", 5)))
    H, W = cur_img.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    ref = _normalized_for_correlation(prev_img, size)
    gray_cur = to_gray(cur_img)
    scale = float(W) / float(size)

    best_resp, best_ang, best_shift = -1.0, 0.0, (0.0, 0.0)

    def probe(angle):
        matrix = cv2.getRotationMatrix2D((cx, cy), float(angle), 1.0)
        rotated = cv2.warpAffine(gray_cur, matrix, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        return cv2.phaseCorrelate(ref, _normalized_for_correlation(rotated, size))

    for angle in range(0, 360, step):
        shift, resp = probe(angle)
        if resp > best_resp:
            best_resp, best_ang, best_shift = resp, float(angle), shift

    # Refine the winning angle on a 1 degree grid.
    for angle in np.arange(best_ang - step, best_ang + step + 0.001, 1.0):
        shift, resp = probe(angle)
        if resp > best_resp:
            best_resp, best_ang, best_shift = resp, float(angle), shift

    # cur -> prev is: rotate about the centre by best_ang, then translate by the shift.
    rotation = np.vstack([cv2.getRotationMatrix2D((cx, cy), best_ang, 1.0), [0.0, 0.0, 1.0]])
    translation = np.array([[1.0, 0.0, -best_shift[0] * scale],
                            [0.0, 1.0, -best_shift[1] * scale],
                            [0.0, 0.0, 1.0]], dtype=np.float64)
    try:
        prev_to_cur = np.linalg.inv(translation @ rotation)
    except np.linalg.LinAlgError:
        if logger:
            logger.log("Rotation search produced a singular transform.", level="WARN")
        return None, 0.0, 0.0
    return prev_to_cur[:2, :].astype(np.float64), normalize_angle_deg(best_ang), float(best_resp)


def rotation_search_matching(prev_full_img, current_full_img, prev_roi, prev_rotation_deg,
                             section_number, logger, expect_flip_angles=None):
    """
    Descriptor-free fallback: register the two overviews rigidly over all rotations and
    carry the previous ROI through the result.  Because it searches every angle, it also
    resolves snake-pattern 180 deg row flips without being told which row it is on.
    expect_flip_angles=False accepts any angle (a remounted sample can turn by any amount).
    """
    matrix, angle, response = rigid_register_rotation_search(prev_full_img, current_full_img, logger)
    if matrix is None:
        return None, None, 0.0, False, {}

    min_response = float(UI_PARAMS.get("rotation_search_min_response", 0.15))
    logger.log(
        f"Rotation search: best angle={angle:.1f} deg, phase-correlation response={response:.4f} "
        f"(minimum {min_response:.2f}).",
        level="INFO",
    )
    if response < min_response:
        logger.log("Rotation search response too weak to trust.", level="WARN")
        return None, None, 0.0, False, {"Inlier Count": 0, "Inlier Ratio": 0.0}

    # On a snake wafer consecutive sections are either upright or flipped; anything else
    # means the search locked onto the wrong peak.
    if expect_flip_angles is None:
        expect_flip_angles = bool(UI_PARAMS.get("rotation_search_expect_flip_angles", True))
    if expect_flip_angles:
        tolerance = float(UI_PARAMS.get("rotation_search_angle_tolerance_deg", 35.0))
        if min(angular_difference_deg(angle, 0.0), angular_difference_deg(angle, 180.0)) > tolerance:
            logger.log(
                f"Rotation search angle {angle:.1f} deg is not near 0 or 180 deg "
                f"(tolerance {tolerance:.0f}); rejecting.",
                level="WARN",
            )
            return None, None, 0.0, False, {"Inlier Count": 0, "Inlier Ratio": 0.0}

    transformed = transform_rotated_roi_by_affine(
        prev_full_img, current_full_img, prev_roi, prev_rotation_deg, matrix
    )
    if transformed is None:
        logger.log("Rotation search produced an invalid ROI.", level="WARN")
        return None, None, 0.0, False, {"Inlier Count": 0, "Inlier Ratio": 0.0}

    top_left, bottom_right, new_rotation_deg, poly = transformed
    H, W = current_full_img.shape[:2]
    centre_x = 0.5 * (top_left[0] + bottom_right[0])
    centre_y_up = 0.5 * (top_left[1] + bottom_right[1])
    inside = aabb_inside_fraction(W, H, top_left, bottom_right)
    min_inside = float(UI_PARAMS.get("match_min_inside_fraction", 0.9))
    good_match = True
    if not (0.0 <= centre_x < W and 0.0 <= centre_y_up < H):
        good_match = False
        logger.log("Rotation search placed the ROI centre outside the overview.", level="WARN")
    elif inside < min_inside:
        good_match = False
        logger.log(
            f"Rotation search ROI is only {inside * 100:.1f}% inside the overview "
            f"(minimum {min_inside * 100:.0f}%).",
            level="WARN",
        )

    top_left, bottom_right = clamp_and_harden(current_full_img, top_left, bottom_right, min_px=1.0)
    draw_overlay(current_full_img, "ROTATION_SEARCH_ROI", [poly],
                 section_number=section_number, logger=logger)
    logger.log(
        f"Rotation search ROI: rotation={new_rotation_deg:.2f} deg, good_match={good_match}.",
        level="INFO",
    )
    # Response is reported through the inlier fields so the caller can score passes uniformly.
    data = {
        "Inlier Count": int(round(response * 1000)),
        "Inlier Ratio": float(response),
        "Phase Response": float(response),
    }
    return top_left, bottom_right, new_rotation_deg, bool(good_match), data


def reflect_bbox_180(image_shape, tl, br):
    """
    Map an axis-aligned (x, y_up) box through a 180 deg rotation about the image center.
    Self-inverse: applying it twice returns the original box.
    """
    H, W = image_shape[:2]
    new_tl = (W - br[0], H - br[1])
    new_br = (W - tl[0], H - tl[1])
    return new_tl, new_br


def _match_pass(flip, prev_full_img, old_cropped_image, current_full_img, prev_roi,
                prev_rot_deg, mode, section_number, logger, check_rotation=True):
    """
    One matching attempt, optionally against a 180 deg rotated copy of the current image
    (snake-pattern wafers alternate row orientation).  Geometry is returned in the real
    (unrotated) current-image frame, together with the evidence used to accept or reject
    the pass.  Returns None when matching produced no bounding box at all.
    check_rotation=False drops the ROI-angle gate (reference override after a remount).
    """
    match_img = cv2.rotate(current_full_img, cv2.ROTATE_180) if flip else current_full_img

    stage_boxes = []
    top_left = bottom_right = None
    new_rotation_deg = 0.0
    good_match = False
    data = {}

    if mode in ("roi_template", "template_then_overview"):
        if bool(UI_PARAMS.get("use_pyramids", False)) and int(UI_PARAMS.get("pyramid_levels", 3)) >= 2:
            top_left, bottom_right, new_rotation_deg, stage_boxes, good_match, data = progressive_template_matching(
                prev_full_img, old_cropped_image, match_img, prev_roi, prev_rot_deg, section_number, logger
            )
        else:
            top_left, bottom_right, new_rotation_deg, good_match, data = template_matching(
                old_cropped_image, match_img, prev_roi, section_number, logger
            )

    if mode == "full_overview" or (mode == "template_then_overview" and not good_match):
        if mode == "template_then_overview":
            logger.log("ROI-template match was rejected; trying full-overview matching.", level="INFO")
        top_left, bottom_right, new_rotation_deg, good_match, data = full_overview_matching(
            prev_full_img, match_img, prev_roi, prev_rot_deg, section_number, logger
        )
        stage_boxes = []

    if top_left is None or bottom_right is None:
        return None

    # Inside the match frame both images share an orientation, so the matched ROI angle has
    # to stay close to the previous section's ROI angle.  A wrong correspondence cluster is
    # almost always off by tens of degrees - something the size check cannot see at all once
    # the affine is constrained to rotation+translation.
    rotation_error = angular_difference_deg(new_rotation_deg, prev_rot_deg)
    max_rotation_error = float(UI_PARAMS.get("match_max_rotation_delta_deg", 30.0))
    inlier_count = int(data.get("Inlier Count", 0))
    inlier_ratio = float(data.get("Inlier Ratio", 0.0))
    min_inliers = int(UI_PARAMS.get("match_min_inliers", 8))
    min_inlier_ratio = float(UI_PARAMS.get("match_min_inlier_ratio", 0.05))

    reasons = []
    if not good_match:
        reasons.append("bounding-box geometry check failed")
    angle_rejected = check_rotation and rotation_error > max_rotation_error
    if angle_rejected:
        reasons.append(
            f"ROI angle is {rotation_error:.1f} deg from the previous section's "
            f"{prev_rot_deg:.1f} deg (limit {max_rotation_error:.0f} deg)"
        )
    if inlier_count < min_inliers:
        reasons.append(f"only {inlier_count} RANSAC inliers (minimum {min_inliers})")
    if inlier_ratio < min_inlier_ratio:
        reasons.append(f"inlier ratio {inlier_ratio:.3f} below {min_inlier_ratio:.3f}")

    if flip:
        # Undo the 180 deg working rotation: map the match result and any pyramid stage
        # boxes back into current_full_img's real (unrotated) pixel coordinate frame.
        top_left, bottom_right = reflect_bbox_180(match_img.shape, top_left, bottom_right)
        new_rotation_deg = normalize_angle_deg(new_rotation_deg + 180.0)
        unflipped_stage_boxes = []
        for sb in stage_boxes:
            sb_tl, sb_br = reflect_bbox_180(match_img.shape, sb["tl"], sb["br"])
            unflipped_stage_boxes.append({**sb, "tl": sb_tl, "br": sb_br})
        stage_boxes = unflipped_stage_boxes

    return {
        "flip": bool(flip),
        "accepted": not reasons,
        "reasons": reasons,
        # Only the angle gate failed: a candidate for an independently confirmed remount.
        "rejected_for_angle_only": bool(angle_rejected and len(reasons) == 1),
        "score": float(inlier_count),
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "rotation_error_deg": float(rotation_error),
        "top_left": top_left,
        "bottom_right": bottom_right,
        "new_rotation_deg": float(new_rotation_deg),
        "stage_boxes": stage_boxes,
        "stats": match_statistics(data),
    }


def _rotation_search_confirms(candidates, tl, br, rot, current_full_img):
    """Return the angle-rejected pass whose ROI the rotation search reproduces, or None."""
    h, w = current_full_img.shape[:2]
    max_offset = float(UI_PARAMS.get("rotation_confirm_max_offset_frac", 0.05)) * max(h, w)
    max_angle = float(UI_PARAMS.get("rotation_confirm_max_angle_deg", 10.0))
    cx, cy = 0.5 * (tl[0] + br[0]), 0.5 * (tl[1] + br[1])
    best = None
    for cand in candidates:
        ccx = 0.5 * (cand["top_left"][0] + cand["bottom_right"][0])
        ccy = 0.5 * (cand["top_left"][1] + cand["bottom_right"][1])
        offset = float(np.hypot(ccx - cx, ccy - cy))
        angle = angular_difference_deg(cand["new_rotation_deg"], rot)
        if offset <= max_offset and angle <= max_angle and (best is None or cand["score"] > best["score"]):
            best = cand
    return best


def _match_current_from_metadata(metadata_path, current_full_img, section_number, logger,
                                 free_rotation=False):
    """
    Match the current overview against one historical metadata file.

    Snake-pattern wafers mount alternate rows 180 deg apart.  Rather than trusting the
    row_flip_180 switch alone, both orientations are tried (the declared one first) and the
    better accepted pass wins, so odd and even rows both align without operator input.
    Returns a dict with match results, or None when no orientation produced a trusted bbox.
    """
    try:
        prev_image_path, cropped_path, prev_roi, prev_jsons, prev_row_flip = load_features(metadata_path)
    except Exception as e:
        logger.log(f"Failed loading metadata '{metadata_path}': {e}", level="WARN")
        return None

    prev_rot_deg = 0.0
    if isinstance(prev_jsons, np.ndarray) and len(prev_jsons) > 0 and 'Rectangle' in prev_jsons.item(0):
        try:
            prev_rot_deg = normalized_rotation_to_image_rotation(
                float(prev_jsons.item(0)['Rectangle']['Rotation']['Value'])
            )
        except Exception:
            prev_rot_deg = 0.0

    prev_full_img = cv2.imread(str(prev_image_path))
    old_cropped_image = cv2.imread(str(cropped_path))
    if prev_full_img is None or old_cropped_image is None or current_full_img is None:
        logger.log(f"Could not read one of the match images for '{metadata_path}'.", level="WARN")
        return None
    prev_full_img, old_cropped_image = ensure_reference_polarity(
        prev_full_img, old_cropped_image, metadata_path, logger
    )

    mode = str(UI_PARAMS.get("matching_mode", "roi_template")).strip().lower()
    if mode not in ("roi_template", "full_overview", "template_then_overview"):
        logger.log(f"Unknown matching_mode '{mode}'; using roi_template.", level="WARN")
        mode = "roi_template"

    declared_flip = bool(UI_PARAMS.get("row_flip_180", False)) != bool(prev_row_flip)
    if bool(UI_PARAMS.get("auto_row_flip", True)):
        orientations = [declared_flip, not declared_flip]
    else:
        orientations = [declared_flip]

    if free_rotation:
        logger.log(
            "Reference override: the ROI-angle limits are lifted for this section (a "
            "remounted sample can be turned by any angle); inlier and ROI-inside gates still apply.",
            level="WARN",
        )

    best = None
    angle_only = []
    for flip in orientations:
        logger.log(
            f"Match pass: 180 deg pre-rotation {'on' if flip else 'off'} "
            f"(row settings declare {'on' if declared_flip else 'off'}).",
            level="INFO",
        )
        outcome = _match_pass(
            flip, prev_full_img, old_cropped_image, current_full_img, prev_roi,
            prev_rot_deg, mode, section_number, logger, check_rotation=not free_rotation
        )
        if outcome is None:
            logger.log(
                f"Match pass (flip {'on' if flip else 'off'}) produced no bounding box.",
                level="WARN",
            )
            continue
        if not outcome["accepted"]:
            logger.log(
                f"Rejected match pass (flip {'on' if flip else 'off'}): "
                f"{'; '.join(outcome['reasons'])}.",
                level="WARN",
            )
            if outcome.get("rejected_for_angle_only"):
                angle_only.append(outcome)
            continue
        if best is None or outcome["score"] > best["score"]:
            best = outcome

    if best is None and bool(UI_PARAMS.get("rotation_search_fallback", True)):
        logger.log(
            "All descriptor-based passes were rejected; falling back to rotation-search "
            "registration (searches every angle, so it also resolves row flips).",
            level="WARN",
        )
        # A pass that failed only the angle gate may be a genuinely rotated (remounted)
        # section.  Search every angle and accept it only if the independent search agrees.
        tl, br, rot, ok, data = rotation_search_matching(
            prev_full_img, current_full_img, prev_roi, prev_rot_deg, section_number, logger,
            expect_flip_angles=False if (free_rotation or angle_only) else None,
        )
        if tl is not None and br is not None and ok and angle_only:
            confirmed = _rotation_search_confirms(angle_only, tl, br, rot, current_full_img)
            if confirmed is not None:
                logger.log(
                    f"Accepting the descriptor match with a {confirmed['rotation_error_deg']:.1f} "
                    "deg ROI-angle change: rotation search independently places the ROI at the "
                    "same position and angle (sample remounted or turned).",
                    level="WARN",
                )
                best = {**confirmed, "matched_by": "descriptor_confirmed_by_rotation_search"}
                tl = br = None
            elif not free_rotation and min(
                angular_difference_deg(rot, prev_rot_deg),
                angular_difference_deg(rot, prev_rot_deg + 180.0),
            ) > float(UI_PARAMS.get("rotation_search_angle_tolerance_deg", 35.0)):
                logger.log(
                    "Rotation search disagrees with the angle-rejected descriptor match and is "
                    "not near 0 or 180 deg itself; rejecting both.",
                    level="WARN",
                )
                tl = br = None
        if tl is not None and br is not None and ok:
            return {
                "top_left": tl,
                "bottom_right": br,
                "new_rotation_deg": float(rot),
                "stage_boxes": [],
                "prev_rot_deg": float(prev_rot_deg),
                "good_match": True,
                # The search reports the absolute rotation between the two overviews, so a
                # result near 180 deg means this section is flipped relative to the previous.
                "row_flip_effective": bool(prev_row_flip) != bool(
                    angular_difference_deg(rot, prev_rot_deg) > 90.0
                ),
                "matched_by": "rotation_search",
                "flip": angular_difference_deg(rot, prev_rot_deg) > 90.0,
                "row_flip_autocorrected": False,
                "stats": match_statistics(data),
                "reference_crop": old_cropped_image,
            }

    if best is None:
        return None

    if best["flip"] != declared_flip:
        logger.log(
            f"Row orientation auto-corrected: the accepted match needed a 180 deg "
            f"pre-rotation {'on' if best['flip'] else 'off'}, while the row settings "
            f"declared {'on' if declared_flip else 'off'}.",
            level="WARN",
        )

    top_left, bottom_right = clamp_and_harden(
        current_full_img, best["top_left"], best["bottom_right"], min_px=1.0
    )
    logger.log(
        f"Accepted match: 180 deg pre-rotation {'on' if best['flip'] else 'off'}, "
        f"{best['inlier_count']} inliers (ratio {best['inlier_ratio']:.3f}), ROI angle "
        f"{best['rotation_error_deg']:.2f} deg from the previous section's.",
        level="INFO",
    )
    return {
        "top_left": top_left,
        "bottom_right": bottom_right,
        "new_rotation_deg": float(best["new_rotation_deg"]),
        "stage_boxes": best["stage_boxes"],
        "prev_rot_deg": float(prev_rot_deg),
        "good_match": True,
        # This section's absolute orientation relative to the first row, so the next
        # section's declared flip stays correct even when auto-detection overrode the switch.
        "row_flip_effective": bool(prev_row_flip) != bool(best["flip"]),
        "matched_by": best.get("matched_by", "descriptor"),
        "flip": bool(best["flip"]),
        "row_flip_autocorrected": bool(best["flip"] != declared_flip),
        "stats": best.get("stats", {}),
        "reference_crop": old_cropped_image,
    }


def process_next_image(image_path, img_name, output_folder, section_number, logger):
    """
    Process subsequent images using template matching with fallback lookback.
    Returns (jsons, matched_ok).
    """
    npz_files = metadata_files(output_folder)
    if not npz_files:
        logger.log("No previous metadata found.", level="WARN")
        return [], False

    image = cv2.imread(str(image_path))  # current full image
    if image is None:
        logger.log(f"Could not read current image '{image_path}'.", level="WARN")
        return [], False

    match_started = time.perf_counter()
    exposure = None
    if bool(UI_PARAMS.get("overview_exposure_check", True)):
        try:
            prev_path = load_features(os.path.join(output_folder, npz_files[-1]))[0]
            exposure = check_overview_exposure(image, prev_path, section_number, logger)
        except Exception as exc:
            logger.log(f"Could not run the overview exposure check: {exc}", level="WARN")

    max_lookback = max(0, int(UI_PARAMS.get("max_lookback_sections", 3)))

    # Manual reference override: align this one section against a specific earlier section
    # instead of the most recent one.  Scoped to a single section number on purpose, so a
    # setting left in the UI cannot silently re-point every later section as well.
    override_for = _safe_section_int(UI_PARAMS.get("reference_override_for_section", 0))
    override_ref = _safe_section_int(UI_PARAMS.get("reference_override_section", 0))
    if override_for and override_ref and int(section_number) == override_for:
        chosen = metadata_file_for_section(npz_files, override_ref)
        if chosen is None:
            available = [
                int(re.match(r"^metadata_overview_(\d+)", name, re.IGNORECASE).group(1))
                for name in npz_files
                if re.match(r"^metadata_overview_(\d+)", name, re.IGNORECASE)
            ]
            logger.log(
                f"Reference override for section {override_for} asked for section "
                f"{override_ref}, but no metadata exists for it. Available sections: "
                f"{sorted(available)}. Not falling back to the automatic reference, because "
                "an explicit override should never silently align against something else.",
                level="ERROR",
            )
            return [], False
        logger.log(
            f"Reference override active: aligning section {section_number} against section "
            f"{override_ref} ({chosen}) instead of the most recent section. This override "
            f"applies only to section {override_for}; later sections return to automatic.",
            level="WARN",
        )
        candidates = [chosen]
        override_active = True
    else:
        override_active = False
        # Try newest first, then older templates up to lookback limit.
        candidates = [npz_files[-1]]
        older = list(reversed(npz_files[:-1]))
        candidates.extend(older[:max_lookback])

    selected = None
    selected_idx = selected_meta = None
    for idx, meta_name in enumerate(candidates):
        full_path = os.path.join(output_folder, meta_name)
        logger.log(f"Match attempt {idx + 1}/{len(candidates)} using {meta_name}", level="INFO")
        result = _match_current_from_metadata(
            full_path, image, section_number, logger, free_rotation=override_active
        )
        if result is None:
            continue
        if result["good_match"]:
            selected = result
            selected_idx, selected_meta = idx, meta_name
            logger.log(f"Accepted match from {meta_name}.", level="INFO")
            break
        logger.log(f"Rejected match from {meta_name}: good_match=False.", level="WARN")

    if selected is None:
        logger.log("All lookback match attempts failed.", level="WARN")
        return [], False
    match_seconds = time.perf_counter() - match_started

    top_left = selected["top_left"]
    bottom_right = selected["bottom_right"]
    new_rot_deg = selected["new_rotation_deg"]
    stage_boxes = selected["stage_boxes"]
    prev_rot_deg = selected["prev_rot_deg"]

    logger.log("Drawing Image with Matched Box.", level="INFO")
    new_rot_deg = normalize_angle_deg(new_rot_deg)

    # --- Build QA overlay: all pyramid stage boxes + final ROI box on the SAME image ---
    qa_polys = []

    # Stage boxes (draw with the final angle for visual consistency)
    for sb in stage_boxes:
        k_tl, k_br = sb["tl"], sb["br"]
        k_tl, k_br = clamp_and_harden(image, k_tl, k_br, min_px=1.0)
        qa_polys.append(rotated_poly_from_aabb_yup(image, k_tl, k_br, new_rot_deg))

    # Final ROI box last (so it’s visible on top)
    final_poly = rotated_poly_from_aabb_yup(image, top_left, bottom_right, new_rot_deg)
    qa_polys.append(final_poly)

    draw_overlay(image, f"PYR_BB_{section_number}", qa_polys, section_number=section_number, logger=logger)

    # --- Now safe to crop with rotation (uses REPLICATE border) ---
    cropped_image = crop_rotated_from_yup(image, top_left, bottom_right, new_rot_deg, logger=logger)
    if cropped_image is None:
        logger.log("Failed to crop matched ROI.", level="WARN")
        return [], False
    draw_overlay(cropped_image, f"Cropped Image for {img_name}", logger=logger)

    # clamping done, closest valid point is redundant
    # ctop_left = closest_valid_point(image, top_left)
    # cbottom_right = closest_valid_point(image, bottom_right)

    # Splice number of rows by y value of points. Splice number of columns by x value of points.
    logger.log(f"Previous image rotation: {prev_rot_deg:.2f} deg; current image rotation: {new_rot_deg:.2f} deg")

    # compare_imgs(old_cropped_image, cropped_image)
    # ssim_hm = ssim_test(old_cropped_image, image, top_left, bottom_right)
    # logger.log(f"Valid Match: {validate_ssim_match(ssim_hm)}")

    # logger.log(f"Drawing Cropped Image. Shape of cropped image: {cropped_image.shape}")
    # draw_image(cropped_image, "Cropped Image")

    # compare_imgs_phash(old_cropped_image, cropped_image)
    # phash_test(old_cropped_image, image, top_left, bottom_right)
    # logger.log(f"Drawing Cropped Image. Shape of cropped image: {cropped_image.shape}")
    # draw_image(cropped_image, "Cropped Image")

    # TODO: Adding buffer for fast matches, create pyramid of a certain amount of levels
    # ctop_left, cbottom_right = add_buffer_to_template(image, 31, 31, ctop_left, cbottom_right)
    # cropped_image = image[int(cbottom_right[1]):int(ctop_left[1]), int(ctop_left[0]):int(cbottom_right[0])]
    # logger.log(f"Drawing Cropped Image. Shape of cropped image: {cropped_image.shape}")
    # draw_image(cropped_image, "Cropped Image")

    logger.log("Drawing Image with Matched Box Double Check after conversions.", level="INFO")
    jsons = cordConversion_pixel_to_normalized(image, top_left, bottom_right, new_rot_deg)

    cropped_path = os.path.join(output_folder, f"cropped_{img_name}")
    if not cv2.imwrite(cropped_path, cropped_image):
        logger.log(f"Could not save cropped template at {cropped_path}.", level="ERROR")
        return [], False
    save_features(
        image_path, cropped_path, (top_left, bottom_right), jsons,
        os.path.join(output_folder, f"metadata_{img_name}"),
        row_flip=bool(
            selected.get("row_flip_effective", UI_PARAMS.get("row_flip_180", False))
        ),
    )

    try:
        reference_match = re.match(r"^metadata_overview_(\d+)", str(selected_meta), re.IGNORECASE)
        um_per_px = float(FOVO) / float(image.shape[1]) if image.shape[1] else None
        roi_fields = {
            "status": "accepted",
            "method": selected.get("matched_by", "descriptor"),
            "reference_section": int(reference_match.group(1)) if reference_match else None,
            "lookback_depth": int(selected_idx),
            "candidates_available": len(candidates),
            "reference_override": bool(override_active),
            "flip_180": bool(selected.get("flip", False)),
            "row_flip_autocorrected": bool(selected.get("row_flip_autocorrected", False)),
            "matching_mode": str(UI_PARAMS.get("matching_mode", "roi_template")),
            **selected.get("stats", {}),
            "match_time_s": float(match_seconds),
        }
        if exposure:
            roi_fields["exposure_mean_ratio"] = float(exposure.get("mean_ratio"))
            roi_fields["exposure_range_ratio"] = float(exposure.get("range_ratio"))
        roi_fields.update(
            section_metrics.roi_alignment_metrics(
                selected.get("reference_crop"), cropped_image, um_per_px
            )
        )
        record_metrics(section_number, "roi_tracking", logger, **roi_fields)
    except Exception as exc:
        logger.log(f"Could not compute ROI-tracing metrics: {exc}", level="WARN")

    for item in jsons:
        rot, top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)

    return jsons, True


def dir_size(path):
    # Ensure the path is a directory
    if not os.path.isdir(path):
        raise ValueError(f"Provided path '{path}' is not a directory.")
    
    # Check if the directory list is empty
    return len(os.listdir(path))


def numbered_files(folder, prefix, suffix):
    """Return matching filenames sorted by their numeric section, not text order."""
    if not os.path.isdir(folder):
        return []
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+).*{re.escape(suffix)}$", re.IGNORECASE)
    found = []
    for filename in os.listdir(folder):
        match = pattern.match(filename)
        if match:
            found.append((int(match.group(1)), filename))
    return [filename for _, filename in sorted(found, key=lambda item: (item[0], item[1]))]


def metadata_files(output_folder):
    return numbered_files(output_folder, "metadata_overview_", ".npz")


def metadata_file_for_section(npz_files, section_number):
    """Return the metadata filename recorded for one section number, or None."""
    for name in npz_files:
        match = re.match(r"^metadata_overview_(\d+)", name, re.IGNORECASE)
        if match and int(match.group(1)) == int(section_number):
            return name
    return None


def _safe_section_int(value):
    """Parse a section number from a UI field, treating blanks/junk as 'not set'."""
    try:
        number = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


def overview_files(folder):
    return numbered_files(folder, "overview_", ".tif")


def next_section_number(output_folder):
    if ACTIVE_PROJECT is not None:
        return max(1, int(next_project_section_number(ACTIVE_PROJECT)))
    files = metadata_files(output_folder)
    if not files:
        return 1
    match = re.match(r"^metadata_overview_(\d+)", files[-1], re.IGNORECASE)
    return (int(match.group(1)) + 1) if match else (len(files) + 1)


def discard_stale_section_attempt(section_number, output_folder, logger):
    """
    A new overview for a section that already has matching metadata means an earlier
    attempt was interrupted after preparation (e.g. Rhodium never returned from AF).
    Its leftovers would otherwise become this section's own matching reference, so move
    them to project trash and match against the last completed section instead.
    """
    if ACTIVE_PROJECT is None:
        return
    if metadata_file_for_section(metadata_files(output_folder), section_number) is None:
        return
    try:
        report = discard_interrupted_section(ACTIVE_PROJECT, section_number)
    except Exception as exc:
        logger.log(
            f"Section {section_number} has leftovers from an interrupted attempt that could "
            f"not be moved aside ({exc}); use Rollback From Section {section_number}.",
            level="ERROR",
        )
        return
    append_acquisition_event(
        "interrupted_section_discarded",
        section_number=int(section_number),
        trash_path=report["trash_path"],
        moved_count=report["moved_count"],
    )
    logger.log(
        f"Section {section_number} was restarted after an interrupted attempt; moved its "
        f"{report['moved_count']} leftover file(s) to {report['trash_path']} and preparing "
        "it again from scratch against the last completed section.",
        level="WARN",
    )


def prepare_overview_section(image, section_number, overview_folder, output_folder, logger):
    """Save an overview, select/match its ROI, and persist callback context."""
    section_number = int(section_number)
    if section_number < 1:
        logger.log(
            f"Refusing to write overview_{section_number}: section numbers must start at 1.",
            level="ERROR",
        )
        return [], False
    grabbed = normalize_image_for_tiff(image)
    overview_path = os.path.abspath(os.path.join(overview_folder, f"overview_{section_number}.tif"))
    image_name = os.path.basename(overview_path)
    first_section = not metadata_files(output_folder)

    # The SEM sometimes delivers the overview uninverted (dark substrate, bright tissue).
    # Everything saved or shown - and every later section's matching reference - uses the
    # inverted, bright-substrate view, so normalize before the overview is written.
    polarity = decide_overview_polarity(grabbed, logger)
    attempts = [polarity["invert"]]
    if not polarity["confident"] and not first_section:
        attempts.append(not polarity["invert"])

    jsons_geo, matched_ok = [], False
    for attempt_idx, invert in enumerate(attempts):
        image = invert_intensity(grabbed) if invert else grabbed
        if attempt_idx > 0:
            logger.log(
                f"Retrying section {section_number} matching with the overview "
                f"{'inverted' if invert else 'as grabbed'}, because the polarity was "
                "ambiguous and the first attempt failed.",
                level="WARN",
            )
        logger.log(
            f"Writing overview: project={getattr(ACTIVE_PROJECT, 'project_id', 'unscoped')}, "
            f"section={section_number}, source={os.path.abspath(__file__)}, path={overview_path}, "
            f"polarity={'inverted from grab' if invert else 'as grabbed'} ({polarity['reason']}).",
            level="INFO",
        )
        if not cv2.imwrite(overview_path, image):
            logger.log(f"Could not save overview image at {overview_path}.", level="ERROR")
            return [], False

        if first_section:
            jsons_geo = process_first_image(
                overview_path, image_name, output_folder, section_number, logger
            )
            matched_ok = bool(jsons_geo)
        else:
            jsons_geo, matched_ok = process_next_image(
                overview_path, image_name, output_folder, section_number, logger
            )
        if matched_ok:
            if attempt_idx > 0:
                write_overview_polarity_state({
                    "last_confident_invert": bool(invert),
                    "score": polarity.get("score"),
                    "decided_by": "match_retry",
                    "updated_at": datetime.now().isoformat(),
                })
            polarity = {**polarity, "invert": bool(invert)}
            break

    if not matched_ok:
        return [], False

    current_profile = read_autofocus_region()
    if not USE_CENTERED_OVERVIEW_AUTOFOCUS and current_profile is None:
        logger.log(
            "No version-2 external autofocus region exists; selection is required before autofocus can run.",
            level="INFO",
        )
        if not prompt_and_save_autofocus_on_overview(image, jsons_geo, logger):
            return [], False
    elif not USE_CENTERED_OVERVIEW_AUTOFOCUS:
        logger.log(
            f"Section {section_number}: reusing the saved external autofocus region; "
            "no selection popup will be opened. A mapped QA overlay will be saved.",
            level="INFO",
        )

    if not USE_CENTERED_OVERVIEW_AUTOFOCUS:
        if not validate_and_save_autofocus_qa(image, jsons_geo, section_number, logger):
            return [], False

    context = {
        "section_number": int(section_number),
        "overview_path": overview_path,
        "overview_inverted_from_grab": bool(polarity["invert"]),
        "roi_geometries": jsons_geo,
        "acquisition_settings": {
            "overview_fov_um": float(FOVO),
            "roi_fov_um": float(FOVR),
            "roi_pixel_count": int(PIXELCR),
            "roi_dwell_us": float(DWELLR),
            "mosaic_split_x": int(
                UI_PARAMS.get("mosaic_split_x", DEFAULT_MOSAIC_SPLIT_X)
            ),
            "mosaic_split_y": int(
                UI_PARAMS.get("mosaic_split_y", DEFAULT_MOSAIC_SPLIT_Y)
            ),
            "mosaic_overlap_x_percent": float(
                UI_PARAMS.get("mosaic_overlap_x_percent", 10.0)
            ),
            "mosaic_overlap_y_percent": float(
                UI_PARAMS.get("mosaic_overlap_y_percent", 10.0)
            ),
            "stage_position_tolerance_um": float(
                UI_PARAMS.get("stage_position_tolerance_um", 2.0)
            ),
            "autofocus_policy": str(
                UI_PARAMS.get("autofocus_policy", "external_overview_only")
            ),
            "stig_every_n": int(STIG_EVERY_N),
            "as_max_attempts": int(MAX_ATTEMPTS_STIG),
            "as_convergence": float(RANGE_STIG),
            "as_step": float(STEP_SIZE_STIG),
            "enable_stitching": bool(UI_PARAMS.get("enable_stitching", True)),
            "stitch_in_background": bool(UI_PARAMS.get("stitch_in_background", True)),
            "stitch_blend": str(UI_PARAMS.get("stitch_blend", "priority")),
            "stitch_preview_max_dimension": int(
                UI_PARAMS.get("stitch_preview_max_dimension", 3000)
            ),
            "stitch_registration": str(UI_PARAMS.get("stitch_registration", "sift")),
            "stitch_overlap_search": str(
                UI_PARAMS.get("stitch_overlap_search", "half")
            ),
            "stitch_match_qa": bool(UI_PARAMS.get("stitch_match_qa", True)),
            "stitch_registration_scale": float(
                UI_PARAMS.get("stitch_registration_scale", 0.35)
            ),
            "stitch_registration_max_features": int(
                UI_PARAMS.get("stitch_registration_max_features", 12000)
            ),
            "stitch_registration_ratio": float(
                UI_PARAMS.get("stitch_registration_ratio", 0.78)
            ),
            "stitch_registration_min_matches": int(
                UI_PARAMS.get("stitch_registration_min_matches", 8)
            ),
            "stitch_registration_inlier_threshold_px": float(
                UI_PARAMS.get("stitch_registration_inlier_threshold_px", 5.0)
            ),
            "stitch_registration_max_correction_px": float(
                UI_PARAMS.get("stitch_registration_max_correction_px", 512.0)
            ),
            "stitch_mask_inset_px": float(UI_PARAMS.get("stitch_mask_inset_px", 100.0)),
            "stitch_mask_qa": bool(UI_PARAMS.get("stitch_mask_qa", False)),
        },
        "prepared_at": datetime.now().isoformat(),
    }
    if not write_section_context(context):
        logger.log("Could not persist the prepared section context.", level="ERROR")
        return [], False
    update_section_status(
        section_number,
        "prepared",
        logger,
        overview_path=overview_path,
        overview_inverted_from_grab=bool(polarity["invert"]),
        prepared_at=context["prepared_at"],
    )
    geometry_fields = {
        **section_metrics.roi_geometry_metrics(jsons_geo, FOVO, image.shape),
        "overview_inverted": bool(polarity["invert"]),
        "polarity_retry": bool(attempt_idx > 0),
    }
    if first_section:
        geometry_fields.update({"status": "manual_selection", "method": "manual"})
    record_metrics(section_number, "roi_tracking", logger, **geometry_fields)
    return jsons_geo, True


def get_image_from_DMS(acqId, logger):
    global G_CLIENT_ID

    try:
        with Rh.Open_gRPC_connection_to_DMS() as dms_channel:
            logger.log("getting image")
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)
            # Display the acquisition image and allow user to select ROIs
            
            captured = io.StringIO()
            with redirect_stdout(captured):
                buffer = Rh.GetAquisitionAsImageBuffer(
                    acquisitionId=acqId, dms_stub=dms_stub, clientId=G_CLIENT_ID
                )
            rhodium_text = captured.getvalue().strip()
            if rhodium_text:
                logger.log(f"Suppressed RhDmsUtils stdout: {rhodium_text}", level="WARN")
            
            if buffer is None:
                logger.log(
                    f'Could not get DMS image buffer for acquisitionId="{acqId}".',
                    level="ERROR",
                )
                return []
            logger.log("got image")
            # RhDmsUtils already returns (height, width).  Passing that tuple to
            # PIL as (width, height) transposed every non-square mosaic tile.
            return np.asarray(buffer)

    except grpc.RpcError as e:
        logger.log(f"DMS gRPC error: code={e.code()}, details={e.details()}", level="ERROR")
        return []


# Functions for different cases
def handle_first_iteration(logger):
    """
    Handles the first iteration by moving the stage and acquiring an overview image.
    """
    logger.log("Iteration 0, setting imaging settings.")

    response = {
        "Status": {
            "Command": "Continue"
        },
        "StackImage": {
            "StackName": "Overview",
            "Settings": {
                "Image": {
                    "Beam": {
                        "Name": "SEM",
                        "Fov": {"Value": FOVO, "Unit": "um"},
                        "ScanRotation": {"Value": 0, "Unit": "deg"}
                    },
                    "Protocol": {
                        "Id": "",
                        "SimpleImagingContext": {
                            "Dwell": {"Unit": "us", "Value": DWELLO},
                            "PixelCount": PIXELCO
                        }
                    }
                }
            }
        }
    }
    apply_beam_on(response, logger)
    print(json.dumps(response, indent=4))  # Returning JSON output


def handle_QA(image, section_number, logger):
    """
    Handles quality check (QA) and progressive imaging sequences.
    """
    logger.log(f"Performing QA or progressive imaging on image.")

    # Placeholder for QA check
    draw_overlay(image, f"QA_{section_number}", logger=logger)
    is_image_good = True

    return is_image_good


def _safe_argv_term(argv, idx, default=""):
    """Return argv[idx] if present, else default."""
    if idx < 0 or idx >= len(argv):
        return default
    return argv[idx]


def _normalize_operation_name(op_name: str) -> str:
    """
    Normalize operation names across legacy/new formats.
    Example: "runningAutoStig" -> "AutoStig".
    """
    if op_name is None:
        return ""
    op = str(op_name).strip()
    if op.startswith("running"):
        op = op[len("running"):]
    return op


def _parse_stage_position_m(term: str):
    """
    Parse stage position terms like '-0.028787715m.' into float meters.
    Returns None if parsing fails.
    """
    if term is None:
        return None
    s = str(term).strip()
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def handle_matching_failure_response(logger, section_number=None):
    """
    Decide whether to skip section (Finish) or stop run (Fail + beam off)
    based on consecutive mismatch attempts and MAX_SKIP_SECTIONS.
    """
    skip_cnt = read_skip_counter()
    max_skip = int(MAX_SKIP_SECTIONS)

    # max_skip <= 0 means no skipping allowed -> fail immediately.
    if max_skip <= 0 or skip_cnt >= max_skip:
        logger.log(
            f"Skip limit reached (counter={skip_cnt}, max={max_skip}). Sending Fail + beam off.",
            level="ERROR"
        )
        write_shutdown_pending(True)
        if section_number is not None:
            update_section_status(section_number, "failed", logger, error="matching_failed_skip_limit")
            record_metrics(
                section_number, "roi_tracking", logger,
                status="failed", action="run_stopped", consecutive_failures=skip_cnt + 1,
            )
            refresh_metrics_table(logger)
        return build_fail_beam_off_response()

    write_skip_counter(skip_cnt + 1)
    logger.log(
        f"Skipping current section due to mismatch (counter={skip_cnt + 1}/{max_skip}).",
        level="WARN"
    )
    if section_number is not None:
        update_section_status(section_number, "skipped", logger, reason="matching_failed")
        record_metrics(
            section_number, "roi_tracking", logger,
            status="failed", action="section_skipped", consecutive_failures=skip_cnt + 1,
        )
        refresh_metrics_table(logger)
    return build_finish_response()


def fetch_image_array_from_dms(image_id, logger):
    """
    Fetch image by DMS id and return a contiguous numpy array in HxW layout.
    Returns None on failure.
    """
    if image_id == "":
        return None
    img = get_image_from_DMS(image_id, logger)
    if img is None or (isinstance(img, (list, tuple)) and len(img) == 0):
        return None
    try:
        imageii = np.asarray(img)
        if imageii.ndim == 3 and imageii.shape[2] == 1:
            imageii = imageii[:, :, 0]
        if imageii.ndim not in (2, 3):
            return None
        return np.ascontiguousarray(imageii)
    except Exception:
        return None


def normalize_image_for_tiff(image):
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return np.ascontiguousarray(arr)


def expected_tile_content_pixel_shape(tile, pixel_count, fov_um=None):
    """Expected requested rectangle size before rotation expands the raw raster."""
    try:
        fov_um = float(FOVR if fov_um is None else fov_um)
        tile_w_um = float(tile.get("tile_w_um", 0.0))
        tile_h_um = float(tile.get("tile_h_um", 0.0))
        pixel_count = int(pixel_count)
    except Exception:
        return None, None

    if fov_um <= 0 or pixel_count <= 0 or tile_w_um <= 0 or tile_h_um <= 0:
        return None, None

    expected_w = max(1, int(round((tile_w_um / fov_um) * pixel_count)))
    expected_h = max(1, int(round((tile_h_um / fov_um) * pixel_count)))
    return expected_w, expected_h


def expected_tile_pixel_shape(tile, pixel_count, fov_um=None):
    """Expected DMS raster extent for a possibly rotated rectangular tile."""
    content_w, content_h = expected_tile_content_pixel_shape(tile, pixel_count, fov_um)
    if content_w is None or content_h is None:
        return None, None

    try:
        theta = np.deg2rad(float(tile.get("tile_rot_deg", 0.0)))
    except (TypeError, ValueError):
        theta = 0.0
    c = abs(float(np.cos(theta)))
    s = abs(float(np.sin(theta)))
    raster_w = max(1, int(round(content_w * c + content_h * s)))
    raster_h = max(1, int(round(content_w * s + content_h * c)))
    return raster_w, raster_h


def validate_tile_image_shape(
    image, tile, expected_pixel_count, logger, tile_label, expected_fov_um=None
):
    if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
        logger.log(f"{tile_label}: invalid tile image array.", level="ERROR")
        return False

    h, w = image.shape[:2]
    expected_w, expected_h = expected_tile_pixel_shape(
        tile, expected_pixel_count, expected_fov_um
    )
    if expected_w is None or expected_h is None:
        logger.log(f"{tile_label}: saved image size is {w}x{h} px.", level="INFO")
        return True

    # Fibics returns the axis-aligned raster extent around a rotated rectangle.
    # Allow a few pixels for rounding/scanner rasterization.
    tolerance_px = max(4, int(round(0.005 * max(expected_w, expected_h))))
    if abs(w - expected_w) > tolerance_px or abs(h - expected_h) > tolerance_px:
        logger.log(
            f"{tile_label}: DMS raster size {w}x{h} px differs from the rotation-aware "
            f"estimate {expected_w}x{expected_h} px; preserving the image and continuing.",
            level="WARN"
        )
        return True

    logger.log(
        f"{tile_label}: DMS raster size {w}x{h} px matches the rotation-aware "
        f"estimate {expected_w}x{expected_h} px.",
        level="INFO"
    )
    return True


def tile_filename(tile):
    roi_index = int(tile.get("roi_index", 0)) + 1
    row = int(tile.get("row", 0)) + 1
    col = int(tile.get("col", 0)) + 1
    tile_index = int(tile.get("tile_index", 0)) + 1
    return f"tile_{tile_index:03d}_roi{roi_index:02d}_r{row:02d}_c{col:02d}.tif"


def persist_tile_manifest(state, logger=None):
    manifest_path = state.get("manifest_path")
    if not manifest_path:
        return False

    try:
        write_json_atomic(manifest_path, {
                "schema_version": int(state.get("schema_version", 2)),
                "project_id": state.get("project_id"),
                "run_uuid": state.get("run_uuid"),
                "status": state.get("status", "acquiring"),
                "section_number": int(state.get("section_number", 0)),
                "created": state.get("created"),
                "updated": datetime.now().isoformat(),
                "split_x": int(state.get("cols", 1)) - 1,
                "split_y": int(state.get("rows", 1)) - 1,
                "cols": int(state.get("cols", 1)),
                "rows": int(state.get("rows", 1)),
                "roi_count": int(state.get("roi_count", 1)),
                "tile_count": int(state.get("tile_count", len(state.get("tiles", [])))),
                "expected_pixel_count": int(state.get("expected_pixel_count", 0)),
                "roi_fov_um": state.get("roi_fov_um"),
                "roi_dwell_us": state.get("roi_dwell_us"),
                "autofocus_policy": state.get("autofocus_policy"),
                "stage_position_tolerance_um": state.get("stage_position_tolerance_um"),
                "base_stage_x_m": state.get("base_stage_x_m"),
                "base_stage_y_m": state.get("base_stage_y_m"),
                "acquisition_rotation_deg": state.get("acquisition_rotation_deg"),
                "overlap_x_percent": state.get(
                    "overlap_x_percent", UI_PARAMS.get("mosaic_overlap_x_percent", 10.0)
                ),
                "overlap_y_percent": state.get(
                    "overlap_y_percent", UI_PARAMS.get("mosaic_overlap_y_percent", 10.0)
                ),
                "contact_sheet_path": state.get("contact_sheet_path"),
                "contact_sheet_display_path": state.get("contact_sheet_display_path"),
                "contact_sheet_shape": state.get("contact_sheet_shape"),
                "mosaic_paths": state.get("mosaic_paths", []),
                "stitch_settings": {
                    "enabled": bool(state.get("enable_stitching", True)),
                    "background": bool(state.get("stitch_in_background", True)),
                    "blend": state.get("stitch_blend", "priority"),
                    "preview_max_dimension": state.get(
                        "stitch_preview_max_dimension", 3000
                    ),
                    "registration": state.get("stitch_registration", "sift"),
                    "overlap_search": state.get("stitch_overlap_search", "half"),
                    "match_qa": bool(state.get("stitch_match_qa", True)),
                    "registration_scale": state.get("stitch_registration_scale", 0.35),
                    "registration_max_features": state.get(
                        "stitch_registration_max_features", 12000
                    ),
                    "registration_ratio": state.get("stitch_registration_ratio", 0.78),
                    "registration_min_matches": state.get(
                        "stitch_registration_min_matches", 8
                    ),
                    "registration_inlier_threshold_px": state.get(
                        "stitch_registration_inlier_threshold_px", 5.0
                    ),
                    "registration_max_correction_px": state.get(
                        "stitch_registration_max_correction_px", 512.0
                    ),
                    "mask_inset_px": state.get("stitch_mask_inset_px", 100.0),
                    "mask_qa": bool(state.get("stitch_mask_qa", False)),
                },
                "tiles": state.get("tiles", [])
            })
        return True
    except Exception as e:
        if logger:
            logger.log(f"Could not update tile manifest: {e}", level="ERROR")
        return False


def save_tile_image_and_update_state(state, tile_index, imagei, image_id, logger):
    tiles = state.get("tiles", [])
    tile = tiles[tile_index]
    tile_label = f"Tile {tile_index + 1}/{len(tiles)}"
    expected_pixel_count = int(state.get("expected_pixel_count", PIXELCR))
    expected_fov_um = float(state.get("roi_fov_um", FOVR))

    raw_image = normalize_image_for_tiff(imagei)
    if not validate_tile_image_shape(
        raw_image,
        tile,
        expected_pixel_count,
        logger,
        tile_label,
        expected_fov_um,
    ):
        return False
    invert, polarity_reason = decide_tile_polarity(raw_image, state, logger, tile_label)
    image_to_save = invert_tile_content(raw_image) if invert else raw_image
    tile["inverted_from_grab"] = bool(invert)
    tile["polarity_evidence"] = polarity_reason

    sec_dir = state.get("section_output_dir")
    os.makedirs(sec_dir, exist_ok=True)
    tile_path = os.path.join(sec_dir, tile_filename(tile))
    if not cv2.imwrite(tile_path, image_to_save):
        logger.log(f"{tile_label}: failed to save tile image at {tile_path}", level="ERROR")
        return False

    h, w = image_to_save.shape[:2]
    expected_w, expected_h = expected_tile_content_pixel_shape(
        tile, expected_pixel_count, expected_fov_um
    )
    expected_raw_w, expected_raw_h = expected_tile_pixel_shape(
        tile, expected_pixel_count, expected_fov_um
    )
    if expected_w is not None and expected_h is not None:
        tile["expected_image_shape"] = [int(expected_h), int(expected_w)]
    if expected_raw_w is not None and expected_raw_h is not None:
        tile["expected_raw_image_shape"] = [int(expected_raw_h), int(expected_raw_w)]
    tile["raw_image_shape"] = list(raw_image.shape)
    tile["image_path"] = tile_path
    tile["image_shape"] = [int(h), int(w)] if image_to_save.ndim == 2 else [int(h), int(w), int(image_to_save.shape[2])]
    tile["saved"] = True
    tile["status"] = "saved"
    tile["image_id"] = str(image_id)
    tile["saved_at"] = datetime.now().isoformat()
    try:
        digest = hashlib.sha256()
        with open(tile_path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        tile["sha256"] = digest.hexdigest()
    except OSError as exc:
        logger.log(f"{tile_label}: could not hash saved image: {exc}", level="WARN")
    tiles[tile_index] = tile
    state["tiles"] = tiles
    state.setdefault("consumed_image_ids", []).append(str(image_id))
    if not write_tile_state(state):
        logger.log(f"{tile_label}: tile state could not be persisted after save.", level="ERROR")
        return False
    if not persist_tile_manifest(state, logger):
        return False
    append_acquisition_event(
        "tile_saved",
        run_uuid=state.get("run_uuid"),
        section_number=state.get("section_number"),
        tile_index=tile_index,
        image_id=str(image_id),
        image_path=tile_path,
        image_shape=tile["image_shape"],
        sha256=tile.get("sha256"),
    )
    logger.log(
        f"Saved {'inverted' if invert else 'raw'} {tile_label}: image_id={image_id}, path={tile_path}, "
        f"shape={tile['image_shape']}, sha256={tile.get('sha256', 'unavailable')}, "
        f"polarity: {polarity_reason}",
        level="INFO",
    )
    record_tile_focus_metrics(state, tile, tile_index, image_to_save, logger)
    return True


def record_tile_focus_metrics(state, tile, tile_index, image, logger):
    """Image-based sharpness of a saved tile (autofocus outcome). Never blocks a tile."""
    if not bool(UI_PARAMS.get("metrics_tile_focus", True)):
        return None
    try:
        started = time.perf_counter()
        fields = section_metrics.focus_metrics(image)
        return record_metrics(
            state.get("section_number", 0), "tile", logger,
            tile_index=int(tile_index),
            row=tile.get("row"),
            col=tile.get("col"),
            stage_error_um=tile.get("stage_error_um"),
            **fields,
            metric_time_s=time.perf_counter() - started,
        )
    except Exception as exc:
        logger.log(f"Could not compute tile focus metrics: {exc}", level="WARN")
        return None


def resolved_stitch_compositing(state):
    """Return the configured compositor and its effective feature-search area."""
    blend = str(state.get("stitch_blend", UI_PARAMS.get("stitch_blend", "priority")))
    overlap_search = str(
        state.get("stitch_overlap_search", UI_PARAMS.get("stitch_overlap_search", "half"))
    )
    if blend == "priority":
        overlap_search = "half"
    return blend, overlap_search


def write_tile_contact_sheet(state, aq_output_folder, logger):
    """Create a geometry-aware QA preview from raw rotated tile rasters."""
    section_number = int(state.get("section_number", 0))
    manifest_path = state.get("manifest_path")
    if section_number < 1 or not manifest_path:
        return None
    state["status"] = "tiles_complete"
    if not persist_tile_manifest(state, logger):
        return None
    preview_path = os.path.abspath(os.path.join(aq_output_folder, f"acquired_{section_number}.tif"))
    try:
        from stitch_tiles import stitch_manifest

        stitch_blend, stitch_overlap_search = resolved_stitch_compositing(state)
        logger.log(
            f"Tile stitch compositing: mode={stitch_blend}, "
            f"overlap_search={stitch_overlap_search}, "
            + (
                "priority=lowest tile_index first; earlier valid pixels remain authoritative."
                if stitch_blend == "priority"
                else "overlap pixels use weighted blending."
            ),
            level="INFO",
        )

        report = stitch_manifest(
            manifest_path,
            preview_path,
            preview_max_dimension=int(
                state.get(
                    "stitch_preview_max_dimension",
                    UI_PARAMS.get("stitch_preview_max_dimension", 3000),
                )
            ),
            blend=stitch_blend,
            registration=str(
                state.get("stitch_registration", UI_PARAMS.get("stitch_registration", "sift"))
            ),
            overlap_search=stitch_overlap_search,
            save_match_qa=bool(
                state.get("stitch_match_qa", UI_PARAMS.get("stitch_match_qa", True))
            ),
            registration_scale=float(
                state.get(
                    "stitch_registration_scale",
                    UI_PARAMS.get("stitch_registration_scale", 0.35),
                )
            ),
            registration_max_features=int(
                state.get(
                    "stitch_registration_max_features",
                    UI_PARAMS.get("stitch_registration_max_features", 12000),
                )
            ),
            registration_ratio=float(
                state.get(
                    "stitch_registration_ratio",
                    UI_PARAMS.get("stitch_registration_ratio", 0.78),
                )
            ),
            registration_min_matches=int(
                state.get(
                    "stitch_registration_min_matches",
                    UI_PARAMS.get("stitch_registration_min_matches", 8),
                )
            ),
            registration_inlier_threshold_px=float(
                state.get(
                    "stitch_registration_inlier_threshold_px",
                    UI_PARAMS.get("stitch_registration_inlier_threshold_px", 5.0),
                )
            ),
            registration_max_correction_px=float(
                state.get(
                    "stitch_registration_max_correction_px",
                    UI_PARAMS.get("stitch_registration_max_correction_px", 512.0),
                )
            ),
            mask_inset_px=float(
                state.get("stitch_mask_inset_px", UI_PARAMS.get("stitch_mask_inset_px", 100.0))
            ),
            save_mask_qa=bool(
                state.get("stitch_mask_qa", UI_PARAMS.get("stitch_mask_qa", False))
            ),
            overwrite=True,
        )
        state["contact_sheet_path"] = preview_path
        state["contact_sheet_shape"] = report.get("output_shape")
        display_report = report.get("display_preview", {})
        state["contact_sheet_display_path"] = (
            display_report.get("path") if display_report.get("status") == "complete" else None
        )
        state["mosaic_paths"] = [preview_path]
        state["preview_report"] = report
        if not write_tile_state(state):
            logger.log("Could not persist tile state after preview stitching.", level="ERROR")
            return None
        if not persist_tile_manifest(state, logger):
            return None
        registration_report = report.get("registration", {})
        mask_report = report.get("geometry_mask", {})
        logger.log(
            "Tile conservative geometry mask: "
            f"inset_px_per_local_edge={mask_report.get('inset_px_per_local_edge')}, "
            f"method={mask_report.get('method')}, qa_folder={mask_report.get('qa_folder')}, "
            f"qa_files={len(mask_report.get('qa_files', []))}.",
            level="INFO",
        )
        logger.log(
            "Tile stitch registration: "
            f"mode={registration_report.get('mode')}, "
            f"overlap_search={registration_report.get('overlap_search')}, "
            f"accepted_pairs={registration_report.get('accepted_pairs')}/"
            f"{registration_report.get('attempted_pairs')}, "
            f"match_qa_folder={registration_report.get('match_qa_folder')}.",
            level="INFO",
        )
        for pair in registration_report.get("pairs", []):
            logger.log(
                f"Tile registration pair reference={pair.get('reference_tile_index')}, "
                f"moving={pair.get('moving_tile_index')}, status={pair.get('status')}, "
                f"reason={pair.get('reason')}, accepted_matches="
                f"{pair.get('accepted_matches', 0)}, correction_px="
                f"{pair.get('correction_px')}, qa={pair.get('qa_path')}.",
                level="INFO" if pair.get("status") == "accepted" else "WARN",
            )
        logger.log(
            f"Saved geometry-aware dtype-preserving QA tile mosaic: {preview_path}; "
            f"shape={report.get('output_shape')}, scale={report.get('preview_scale')}, "
            f"dtype={report.get('analysis_tiff', {}).get('dtype')}, "
            f"bits={report.get('analysis_tiff', {}).get('bits_per_sample')}, "
            f"compression={report.get('analysis_tiff', {}).get('compression')}, "
            f"bigtiff={report.get('analysis_tiff', {}).get('bigtiff')}.",
            level="INFO",
        )
        if display_report.get("status") == "complete":
            logger.log(
                f"Saved display-only native PNG preview: {display_report.get('path')}; "
                "this 8-bit preview is not analysis data.",
                level="INFO",
            )
        else:
            logger.log(
                f"Native PNG preview could not be created: {display_report.get('error')}. "
                "The dtype-preserving TIFF is valid and acquisition will continue.",
                level="WARN",
            )
        return preview_path
    except Exception as exc:
        logger.log(f"Failed to build geometry-aware tile preview: {exc}", level="ERROR")
        return None


def enqueue_full_stitch(state, logger):
    """Queue and optionally launch the full-resolution stitch in another process."""
    if not bool(state.get("enable_stitching", UI_PARAMS.get("enable_stitching", True))):
        logger.log("Automatic full-resolution stitching is disabled in monitor settings.", level="INFO")
        return None
    if ACTIVE_PROJECT is None:
        logger.log("Cannot queue stitching without an active project.", level="ERROR")
        return None
    section_number = int(state.get("section_number", 0))
    run_uuid = str(state.get("run_uuid") or uuid.uuid4().hex)
    manifest_path = os.path.abspath(str(state.get("manifest_path")))
    output_path = os.path.abspath(
        os.path.join(str(ACTIVE_PROJECT.stitched), f"section_{section_number:05d}.tif")
    )
    display_preview_path = os.path.abspath(
        os.path.join(str(ACTIVE_PROJECT.stitched), f"section_{section_number:05d}_preview.png")
    )
    stitch_blend, stitch_overlap_search = resolved_stitch_compositing(state)
    pending_dir = ACTIVE_PROJECT.stitch_jobs / "pending"
    pending_dir.mkdir(parents=True, exist_ok=True)
    job_path = pending_dir / f"section_{section_number:05d}_{run_uuid}.json"
    job = {
        "schema_version": 1,
        "status": "pending",
        "project_id": ACTIVE_PROJECT.project_id,
        "run_uuid": run_uuid,
        "section_number": section_number,
        "manifest_path": manifest_path,
        "output_path": output_path,
        "display_preview_path": display_preview_path,
        "display_preview_max_dimension": int(
            state.get(
                "stitch_preview_max_dimension",
                UI_PARAMS.get("stitch_preview_max_dimension", 3000),
            )
        ),
        "blend": stitch_blend,
        "registration": str(
            state.get("stitch_registration", UI_PARAMS.get("stitch_registration", "sift"))
        ),
        "overlap_search": stitch_overlap_search,
        "match_qa": bool(
            state.get("stitch_match_qa", UI_PARAMS.get("stitch_match_qa", True))
        ),
        "registration_scale": float(
            state.get(
                "stitch_registration_scale", UI_PARAMS.get("stitch_registration_scale", 0.35)
            )
        ),
        "registration_max_features": int(
            state.get(
                "stitch_registration_max_features",
                UI_PARAMS.get("stitch_registration_max_features", 12000),
            )
        ),
        "registration_ratio": float(
            state.get(
                "stitch_registration_ratio", UI_PARAMS.get("stitch_registration_ratio", 0.78)
            )
        ),
        "registration_min_matches": int(
            state.get(
                "stitch_registration_min_matches",
                UI_PARAMS.get("stitch_registration_min_matches", 8),
            )
        ),
        "registration_inlier_threshold_px": float(
            state.get(
                "stitch_registration_inlier_threshold_px",
                UI_PARAMS.get("stitch_registration_inlier_threshold_px", 5.0),
            )
        ),
        "registration_max_correction_px": float(
            state.get(
                "stitch_registration_max_correction_px",
                UI_PARAMS.get("stitch_registration_max_correction_px", 512.0),
            )
        ),
        "mask_inset_px": float(
            state.get("stitch_mask_inset_px", UI_PARAMS.get("stitch_mask_inset_px", 100.0))
        ),
        "mask_qa": bool(
            state.get("stitch_mask_qa", UI_PARAMS.get("stitch_mask_qa", False))
        ),
        "created": datetime.now().isoformat(),
    }
    write_json_atomic(str(job_path), job)
    priority_log = (
        "priority_order=lowest tile_index first, " if job["blend"] == "priority" else ""
    )
    logger.log(
        f"Queued full-resolution stitch: section={section_number}, job={job_path}, "
        f"manifest={manifest_path}, analytical_output={output_path}, "
        f"display_only_preview={display_preview_path}, "
        f"compositor={job['blend']}, registration={job['registration']}, "
        f"overlap_search={job['overlap_search']}, "
        f"{priority_log}"
        f"mask_inset_px={job['mask_inset_px']}, mask_qa={job['mask_qa']}, "
        f"match_qa={job['match_qa']}.",
        level="INFO",
    )
    append_acquisition_event(
        "stitch_queued",
        run_uuid=run_uuid,
        section_number=section_number,
        job_path=str(job_path),
        output_path=output_path,
        display_preview_path=display_preview_path,
    )

    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stitch_tiles.py")
    command = [
        sys.executable,
        script_path,
        "--job",
        str(job_path),
        "--blend",
        stitch_blend,
        "--registration",
        str(state.get("stitch_registration", UI_PARAMS.get("stitch_registration", "sift"))),
        "--overlap-search",
        stitch_overlap_search,
        "--registration-scale",
        str(
            float(
                state.get(
                    "stitch_registration_scale",
                    UI_PARAMS.get("stitch_registration_scale", 0.35),
                )
            )
        ),
        "--registration-max-features",
        str(
            int(
                state.get(
                    "stitch_registration_max_features",
                    UI_PARAMS.get("stitch_registration_max_features", 12000),
                )
            )
        ),
        "--registration-ratio",
        str(
            float(
                state.get(
                    "stitch_registration_ratio",
                    UI_PARAMS.get("stitch_registration_ratio", 0.78),
                )
            )
        ),
        "--registration-min-matches",
        str(
            int(
                state.get(
                    "stitch_registration_min_matches",
                    UI_PARAMS.get("stitch_registration_min_matches", 8),
                )
            )
        ),
        "--registration-inlier-threshold-px",
        str(
            float(
                state.get(
                    "stitch_registration_inlier_threshold_px",
                    UI_PARAMS.get("stitch_registration_inlier_threshold_px", 5.0),
                )
            )
        ),
        "--registration-max-correction-px",
        str(
            float(
                state.get(
                    "stitch_registration_max_correction_px",
                    UI_PARAMS.get("stitch_registration_max_correction_px", 512.0),
                )
            )
        ),
        "--mask-inset-px",
        str(
            float(
                state.get(
                    "stitch_mask_inset_px",
                    UI_PARAMS.get("stitch_mask_inset_px", 100.0),
                )
            )
        ),
        "--display-preview-max-dimension",
        str(
            int(
                state.get(
                    "stitch_preview_max_dimension",
                    UI_PARAMS.get("stitch_preview_max_dimension", 3000),
                )
            )
        ),
        "--overwrite",
    ]
    if not bool(state.get("stitch_match_qa", UI_PARAMS.get("stitch_match_qa", True))):
        command.append("--no-match-qa")
    if bool(state.get("stitch_mask_qa", UI_PARAMS.get("stitch_mask_qa", False))):
        command.append("--save-mask-qa")
    stitch_log_path = ACTIVE_PROJECT.logs / f"stitch_section_{section_number:05d}.log"
    try:
        log_stream = open(stitch_log_path, "a", encoding="utf-8")
        if bool(state.get("stitch_in_background", UI_PARAMS.get("stitch_in_background", True))):
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            process = subprocess.Popen(
                command,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                close_fds=False,
                creationflags=creationflags,
            )
            log_stream.close()
            logger.log(
                f"Started background stitch process pid={process.pid}; log={stitch_log_path}.",
                level="INFO",
            )
        else:
            completed = subprocess.run(
                command,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            log_stream.close()
            if completed.returncode != 0:
                logger.log(
                    f"Synchronous stitch failed with exit code {completed.returncode}; "
                    f"see {stitch_log_path}.",
                    level="ERROR",
                )
            else:
                logger.log(f"Synchronous stitch completed: {output_path}", level="INFO")
        return str(job_path)
    except Exception as exc:
        try:
            log_stream.close()
        except Exception:
            pass
        job["status"] = "launch_failed"
        job["error"] = str(exc)
        write_json_atomic(str(job_path), job)
        logger.log(f"Could not launch stitch worker: {exc}", level="ERROR")
        return None


def finalize_tile_section(state, logger, aq_output_folder, current_stage_x_m=None, current_stage_y_m=None):
    """Build QA preview, finalize manifest, and enqueue the full stitch once."""
    section_number = int(state.get("section_number", 0))
    run_uuid = state.get("run_uuid")
    tile_count = int(state.get("tile_count", len(state.get("tiles", []))))
    contact_sheet_path = write_tile_contact_sheet(state, aq_output_folder, logger)
    if contact_sheet_path is None:
        state["phase"] = "paused_error"
        state["last_error"] = "preview_stitch_failed"
        write_tile_state(state)
        update_section_status(section_number, "failed", logger, error="preview_stitch_failed")
        return build_fail_beam_off_response()

    qa_image = cv2.imread(contact_sheet_path, cv2.IMREAD_UNCHANGED)
    if qa_image is None:
        logger.log("Could not read geometry-aware tile preview for QA.", level="ERROR")
        state["phase"] = "paused_error"
        state["last_error"] = "preview_read_failed"
        write_tile_state(state)
        return build_fail_beam_off_response()

    if handle_QA(qa_image, section_number, logger):
        logger.log(
            "All tiles done; section QA passed. Stage remains at the final tile centre; "
            "no hidden return move is issued.",
            level="INFO",
        )
        state["status"] = "complete"
        state["phase"] = "complete"
        state["completed_at"] = datetime.now().isoformat()
        if not persist_tile_manifest(state, logger):
            state["phase"] = "paused_error"
            state["last_error"] = "final_manifest_write_failed"
            write_tile_state(state)
            update_section_status(
                section_number, "failed", logger, error="final_manifest_write_failed"
            )
            return build_fail_beam_off_response()
        stitch_job = enqueue_full_stitch(state, logger)
        write_stig_counter(read_stig_counter() + 1)
        write_skip_counter(0)
        clear_section_context()
        update_section_status(
            section_number,
            "complete",
            logger,
            run_uuid=run_uuid,
            tile_manifest_path=state.get("manifest_path"),
            preview_path=contact_sheet_path,
            display_preview_path=state.get("contact_sheet_display_path"),
            stitch_job=stitch_job,
            completed_at=state["completed_at"],
        )
        append_acquisition_event(
            "section_complete",
            run_uuid=run_uuid,
            section_number=section_number,
            tile_count=tile_count,
            final_stage_m=[current_stage_x_m, current_stage_y_m],
        )
        clear_tile_state()
        refresh_metrics_table(logger)
        return build_finish_response()

    logger.log("All tiles done; section QA failed. Section is retained for rollback/review.", level="ERROR")
    state["status"] = "failed"
    state["phase"] = "paused_error"
    state["last_error"] = "section_qa_failed"
    write_tile_state(state)
    persist_tile_manifest(state, logger)
    update_section_status(section_number, "failed", logger, error="section_qa_failed")
    return build_fail_beam_off_response()


def handle_active_tile_loop(
    previous_state, image_id, iteration, logger, output_folder, aq_output_folder,
    current_stage_x_m=None, current_stage_y_m=None,
):
    """
    Handle per-tile state machine when active:
      await_move  -> (MoveStageXy/Reposition callback) -> send centered tile image command
      await_image -> (GrabImage callback) -> save tile image; next move or section-finish
    Returns response dict if handled, else None.
    """
    state = read_tile_state()
    if not bool(state.get("active", False)):
        return None

    section_number = int(state.get("section_number", 0))
    run_uuid = state.get("run_uuid")
    active_project_id = getattr(ACTIVE_PROJECT, "project_id", None)
    if state.get("project_id") not in (None, active_project_id):
        logger.log(
            f"Tile state project mismatch: state={state.get('project_id')}, "
            f"active={active_project_id}. Acquisition paused without consuming callback.",
            level="ERROR",
        )
        return build_fail_beam_off_response()
    tile_index = int(state.get("tile_index", 0))
    tiles = state.get("tiles", [])
    tile_count = int(state.get("tile_count", len(tiles)))
    phase = state.get("phase", "")

    if tile_index < 0 or tile_index >= len(tiles):
        logger.log("Tile state contains an invalid index; acquisition is paused for rollback.", level="ERROR")
        state["phase"] = "paused_error"
        state["last_error"] = "invalid_tile_index"
        write_tile_state(state)
        return build_fail_beam_off_response()

    # Idempotent crash recovery: a tile recorded as saved with a valid file is
    # never reacquired merely because the process stopped before index advance.
    incomplete = [
        idx for idx, tile in enumerate(tiles)
        if not (
            bool(tile.get("saved", False))
            and tile.get("image_path")
            and os.path.exists(str(tile.get("image_path")))
        )
    ]
    if not incomplete:
        logger.log(
            f"Recovered section {section_number} with all {tile_count} raw tiles already saved; "
            "resuming final QA/stitch finalization without reacquiring a tile.",
            level="WARN",
        )
        return finalize_tile_section(
            state, logger, aq_output_folder, current_stage_x_m, current_stage_y_m
        )
    if incomplete and tile_index not in incomplete:
        tile_index = incomplete[0]
        state["tile_index"] = tile_index
        state["phase"] = "await_move"
        state["expected_callback"] = ["MoveStageXy", "Reposition"]
        tiles[tile_index]["status"] = "move_requested"
        write_tile_state(state)
        logger.log(
            f"Recovered tile journal after restart; first incomplete tile is "
            f"{tile_index + 1}/{tile_count}.",
            level="WARN",
        )
        return build_reposition_json(tiles[tile_index]["stage_x_m"], tiles[tile_index]["stage_y_m"])

    if previous_state in ("MoveStageXy", "Reposition"):
        if phase != "await_move":
            logger.log(
                f"Rejected out-of-order tile callback: operation={previous_state}, phase={phase}, "
                f"run={run_uuid}, section={section_number}, tile={tile_index + 1}.",
                level="ERROR"
            )
            state["phase"] = "paused_error"
            state["last_error"] = "out_of_order_move_callback"
            write_tile_state(state)
            return build_fail_beam_off_response()

        tile = tiles[tile_index]
        if current_stage_x_m is not None and current_stage_y_m is not None:
            tile["actual_stage_x_m"] = float(current_stage_x_m)
            tile["actual_stage_y_m"] = float(current_stage_y_m)
            dx_um = (float(current_stage_x_m) - float(tile["stage_x_m"])) * 1e6
            dy_um = (float(current_stage_y_m) - float(tile["stage_y_m"])) * 1e6
            error_um = float(np.hypot(dx_um, dy_um))
            tile["stage_error_um"] = error_um
            tolerance = float(
                state.get(
                    "stage_position_tolerance_um",
                    UI_PARAMS.get("stage_position_tolerance_um", 2.0),
                )
            )
            level = "WARN" if error_um > tolerance else "INFO"
            logger.log(
                f"Tile {tile_index + 1}/{tile_count} stage reconciliation: "
                f"target=({tile['stage_x_m']:.9f}, {tile['stage_y_m']:.9f}) m, "
                f"actual=({float(current_stage_x_m):.9f}, {float(current_stage_y_m):.9f}) m, "
                f"delta=({dx_um:.3f}, {dy_um:.3f}) um, error={error_um:.3f} um, "
                f"tolerance={tolerance:.3f} um.",
                level=level,
            )
        tile["status"] = "acquiring"
        tile["attempt"] = int(tile.get("attempt", 0)) + 1
        tile["image_command_issued_at"] = datetime.now().isoformat()
        state["tiles"][tile_index] = tile
        state["phase"] = "await_image"
        state["expected_callback"] = ["GrabImage"]
        state["command_sequence"] = int(state.get("command_sequence", 0)) + 1
        if not write_tile_state(state):
            logger.log("Could not persist await_image tile state; imaging command withheld.", level="ERROR")
            return build_fail_beam_off_response()
        if not persist_tile_manifest(state, logger):
            state["phase"] = "paused_error"
            state["last_error"] = "tile_manifest_write_failed"
            write_tile_state(state)
            return build_fail_beam_off_response()
        append_acquisition_event(
            "tile_image_requested",
            run_uuid=run_uuid,
            section_number=section_number,
            tile_index=tile_index,
            command_sequence=state["command_sequence"],
            actual_stage_m=[current_stage_x_m, current_stage_y_m],
        )
        logger.log(
            f"Tile {tile_index + 1}/{tile_count}: sending centered raw ROI imaging command; "
            f"angle={tile['tile_rot_deg']:.3f} deg, AF policy="
            f"{UI_PARAMS.get('autofocus_policy', 'external_overview_only')}, attempt={tile['attempt']}.",
            level="INFO"
        )
        return build_centered_tile_roi_json(tile, acquisition_settings=state)

    if previous_state == "GrabImage":
        if phase != "await_image":
            logger.log(
                f"Rejected out-of-order image callback: image_id={image_id}, phase={phase}, "
                f"run={run_uuid}, section={section_number}, tile={tile_index + 1}.",
                level="ERROR"
            )
            state["phase"] = "paused_error"
            state["last_error"] = "out_of_order_image_callback"
            write_tile_state(state)
            return build_fail_beam_off_response()
        if not image_id or str(image_id) in set(state.get("consumed_image_ids", [])):
            logger.log(
                f"Rejected missing/duplicate tile image ID '{image_id}' for tile "
                f"{tile_index + 1}/{tile_count}.",
                level="ERROR",
            )
            state["phase"] = "paused_error"
            state["last_error"] = "missing_or_duplicate_image_id"
            write_tile_state(state)
            return build_fail_beam_off_response()

        imagei = fetch_image_array_from_dms(image_id, logger)
        if imagei is None:
            logger.log(f"Tile {tile_index + 1}/{tile_count}: image fetch failed; state paused for recovery.", level="ERROR")
            state["phase"] = "paused_error"
            state["last_error"] = "image_fetch_failed"
            write_tile_state(state)
            return build_fail_beam_off_response()

        if not save_tile_image_and_update_state(state, tile_index, imagei, image_id, logger):
            state["phase"] = "paused_error"
            state["last_error"] = "tile_save_failed"
            write_tile_state(state)
            return build_fail_beam_off_response()

        state = read_tile_state()
        tiles = state.get("tiles", tiles)

        # Next tile move
        if tile_index + 1 < len(tiles):
            state["tile_index"] = tile_index + 1
            state["phase"] = "await_move"
            state["expected_callback"] = ["MoveStageXy", "Reposition"]
            state["command_sequence"] = int(state.get("command_sequence", 0)) + 1
            nt = tiles[state["tile_index"]]
            nt["status"] = "move_requested"
            nt["move_requested_at"] = datetime.now().isoformat()
            state["tiles"][state["tile_index"]] = nt
            if not write_tile_state(state):
                logger.log("Could not persist next-tile move state; move withheld.", level="ERROR")
                return build_fail_beam_off_response()
            if not persist_tile_manifest(state, logger):
                state["phase"] = "paused_error"
                state["last_error"] = "tile_manifest_write_failed"
                write_tile_state(state)
                return build_fail_beam_off_response()
            append_acquisition_event(
                "tile_move_requested",
                run_uuid=run_uuid,
                section_number=section_number,
                tile_index=state["tile_index"],
                command_sequence=state["command_sequence"],
                target_stage_m=[nt["stage_x_m"], nt["stage_y_m"]],
            )
            logger.log(
                f"Tile {state['tile_index'] + 1}/{tile_count}: moving to stage "
                f"X={nt['stage_x_m']} m, Y={nt['stage_y_m']} m; row={nt['row'] + 1}, "
                f"col={nt['col'] + 1}.",
                level="INFO"
            )
            return build_reposition_json(nt["stage_x_m"], nt["stage_y_m"])

        # Last tile completed: build a section-level preview, run QA once, and finish section.
        return finalize_tile_section(
            state, logger, aq_output_folder, current_stage_x_m, current_stage_y_m
        )

    logger.log(
        f"Active tile run rejected unrelated callback '{previous_state}' in phase '{phase}'.",
        level="ERROR",
    )
    return build_fail_beam_off_response()

def main():
    # Read command-line arguments
    image_id = sys.argv[1]  # First argument after script name
    iteration = int(sys.argv[2])
    previous_state = _normalize_operation_name(_safe_argv_term(sys.argv, 6, ""))
    state_status = _safe_argv_term(sys.argv, 8, "")

    # Optional stage position payload appears for stage-move messages:
    # term 10 (argv[9]) is "Current", then X at term 15 (argv[14]), Y at term 21 (argv[20]).
    current_stage_x_m = None
    current_stage_y_m = None
    if _safe_argv_term(sys.argv, 9, "").lower() == "current":
        current_stage_x_m = _parse_stage_position_m(_safe_argv_term(sys.argv, 14, ""))
        current_stage_y_m = _parse_stage_position_m(_safe_argv_term(sys.argv, 20, ""))

    global PROJECT_MANAGER, ACTIVE_PROJECT
    PROJECT_MANAGER = ProjectManager()
    ACTIVE_PROJECT = PROJECT_MANAGER.active()
    global overview_folder, output_folder, AQoutput_folder, log_output_file
    global bboxes_folder, matches_folder, qa_folder
    overview_folder = str(ACTIVE_PROJECT.overview)
    output_folder = str(ACTIVE_PROJECT.metadata)
    AQoutput_folder = str(ACTIVE_PROJECT.acquired)
    log_output_file = str(ACTIVE_PROJECT.logs)
    bboxes_folder = str(ACTIVE_PROJECT.bboxes)
    matches_folder = str(ACTIVE_PROJECT.matches)
    qa_folder = str(ACTIVE_PROJECT.qa)
    global stig_counter_path 
    stig_counter_path = str(ACTIVE_PROJECT.state_file("stig_counter.txt"))
    global skip_counter_path
    skip_counter_path = str(ACTIVE_PROJECT.state_file("skip_counter.txt"))
    global shutdown_pending_path
    shutdown_pending_path = str(ACTIVE_PROJECT.state_file("shutdown_pending.txt"))
    global stage_position_path
    stage_position_path = str(ACTIVE_PROJECT.state_file("last_stage_position.json"))
    global tile_state_path
    tile_state_path = str(ACTIVE_PROJECT.state_file("tile_state.json"))
    global pre_overview_reposition_state_path
    pre_overview_reposition_state_path = str(
        ACTIVE_PROJECT.state_file("pre_overview_reposition_state.json")
    )
    global autofocus_region_path
    autofocus_region_path = str(ACTIVE_PROJECT.state_file("autofocus_region.json"))
    global section_context_path
    section_context_path = str(ACTIVE_PROJECT.state_file("section_context.json"))
    global event_journal_path
    event_journal_path = str(ACTIVE_PROJECT.state_file("events.jsonl"))
    global overview_polarity_path
    overview_polarity_path = str(ACTIVE_PROJECT.state_file("overview_polarity.json"))


    logger = Logger(file_name="logs.txt", log_dir= log_output_file)
    logger.log(f"Program Started")
    try:
        with open(__file__, "rb") as source_stream:
            source_sha = hashlib.sha256(source_stream.read()).hexdigest()[:16]
    except OSError:
        source_sha = "unavailable"
    logger.log(
        f"Runtime identity: project={ACTIVE_PROJECT.name} ({ACTIVE_PROJECT.project_id}), "
        f"project_root={ACTIVE_PROJECT.root}, source={os.path.abspath(__file__)}, "
        f"source_sha256_prefix={source_sha}."
    )
    invalid_overviews = sorted(ACTIVE_PROJECT.overview.glob("overview_0.*"))
    if invalid_overviews:
        logger.log(
            "Found legacy section-zero overview artifact(s), which are ignored and will "
            f"never be updated: {[str(path) for path in invalid_overviews]}. "
            "Rollback from section 1 moves them to recoverable project trash.",
            level="WARN",
        )
    logger.log(f"Processing iteration {iteration} with image ID {image_id}")
    logger.log(f"System input: {sys.argv}")
    logger.log(f"Parsed previous_state='{previous_state}', state_status='{state_status}'")
    if current_stage_x_m is not None or current_stage_y_m is not None:
        logger.log(f"Parsed stage position (m): X={current_stage_x_m}, Y={current_stage_y_m}")
    if current_stage_x_m is not None and current_stage_y_m is not None:
        write_last_stage_position_m(current_stage_x_m, current_stage_y_m)

    
    params_path = str(ACTIVE_PROJECT.params)
    params = load_params_from_ui_format(params_path)
    global UI_PARAMS
    UI_PARAMS = params

    global BUFFER4WIDTHHEIGTPERCENTAGE, FOVO, DWELLO, PIXELCO, FOVR, DWELLR, PIXELCR, SIFT_PARAMS
    global ROTATION_VALUE, OFFSET_X, OFFSET_Y, WIDTH_VAL, HEIGHT_VAL
    global FEATURE_DETECTOR
    global STIG_EVERY_N, MAX_ATTEMPTS_STIG, RANGE_STIG, STEP_SIZE_STIG
    global MAX_ATTEMPTS, HALF_RANGE_VAL, STEP_SIZE
    global MAX_LOOKBACK_SECTIONS, MAX_SKIP_SECTIONS
    FEATURE_DETECTOR = params.get("feature_detector", "FAST_BRIEF")

    # Map UI param names to your internal variable names:
    BUFFER4WIDTHHEIGTPERCENTAGE = params.get("buffer_width_percentage", 20) / 100.0  # convert % to fraction
    FOVO = params.get("overview_fov", 100)
    DWELLO = params.get("overview_dwell", 100)
    PIXELCO = params.get("overview_pixelcount", 100)

    FOVR = params.get("roi_fov", 100)
    DWELLR = params.get("roi_dwell", 100)
    PIXELCR = params.get("roi_pixelcount", 100)
    SIFT_PARAMS = {
        "edgeThreshold": params.get("sift_edgeThreshold", 10),
        "sigma": params.get("sift_sigma", 1.6),
        "contrastThreshold": params.get("sift_contrastThreshold", 0.04),
        "nOctaveLayers": params.get("sift_nOctaveLayers", 3)
    }

    MAX_ATTEMPTS = params.get("af_max_attempts", 3)
    HALF_RANGE_VAL = params.get("af_half_range", 1E-5)
    STEP_SIZE = params.get("af_step", 3E-6)

    STIG_EVERY_N      = int(params.get("stig_every_n", 3))
    MAX_ATTEMPTS_STIG = int(params.get("as_max_attempts", 2))
    RANGE_STIG        = float(params.get("as_convergence", 1e-6))  # meters
    STEP_SIZE_STIG    = float(params.get("as_step", 1e-6))         # meters
    MAX_LOOKBACK_SECTIONS = int(params.get("max_lookback_sections", 3))
    MAX_SKIP_SECTIONS = int(params.get("max_skip_sections", 3))
    af_policy = str(params.get("autofocus_policy", "external_overview_only"))
    logger.log(
        f"Autofocus policy={af_policy}: one explicit external overview AF per matched section "
        f"(MaxAttempts={MAX_ATTEMPTS}); embedded per-tile AFAS="
        f"{'enabled' if af_policy == 'legacy_tile_local' else 'disabled'}; "
        f"AutoStig cadence={STIG_EVERY_N} completed sections.",
        level="INFO",
        )
    logger.log(
        "Stitch settings: "
        f"registration={params.get('stitch_registration', 'sift')}, "
        f"overlap_search={params.get('stitch_overlap_search', 'half')}, "
        f"blend={params.get('stitch_blend', 'priority')}, "
        f"match_qa={bool(params.get('stitch_match_qa', True))}, "
        f"mask_inset_px={float(params.get('stitch_mask_inset_px', 100.0)):.2f}, "
        f"mask_qa={bool(params.get('stitch_mask_qa', False))}, "
        f"registration_scale={float(params.get('stitch_registration_scale', 0.35)):.3f}, "
        f"max_features={int(params.get('stitch_registration_max_features', 12000))}, "
        f"min_matches={int(params.get('stitch_registration_min_matches', 8))}, "
        f"max_correction_px="
        f"{float(params.get('stitch_registration_max_correction_px', 512.0)):.2f}.",
        level="INFO",
    )
    logger.log(
        f"Mosaic settings: columns={int(params.get('mosaic_split_x', DEFAULT_MOSAIC_SPLIT_X)) + 1}, "
        f"rows={int(params.get('mosaic_split_y', DEFAULT_MOSAIC_SPLIT_Y)) + 1}, "
        f"horizontal overlap={float(params.get('mosaic_overlap_x_percent', 10.0)):.2f}% of tile width, "
        f"vertical overlap={float(params.get('mosaic_overlap_y_percent', 10.0)):.2f}% of tile height.",
        level="INFO",
    )

    # If we previously issued Fail + beam off, the next callback returns a terminal success notice.
    if read_shutdown_pending():
        logger.log("Shutdown pending flag detected. Returning terminal Success response.", level="INFO")
        print(json.dumps(build_success_no_action_response(), indent=4))
        write_shutdown_pending(False)
        write_skip_counter(0)
        clear_tile_state()
        clear_pre_overview_reposition_state()
        clear_section_context()
        return

    if not PRE_OVERVIEW_STAGE_TEST_ENABLED:
        clear_pre_overview_reposition_state()

    if not MOSAIC_ENABLED:
        clear_tile_state()
    else:
        # If a per-tile mosaic sequence is active, handle it before normal section state logic.
        tile_response = handle_active_tile_loop(
            previous_state=previous_state,
            image_id=image_id,
            iteration=iteration,
            logger=logger,
            output_folder=output_folder,
            aq_output_folder=AQoutput_folder,
            current_stage_x_m=current_stage_x_m,
            current_stage_y_m=current_stage_y_m,
        )
        if tile_response is not None:
            print(json.dumps(tile_response, indent=4))
            return

    if previous_state == "MoveStageXy":
        if PRE_OVERVIEW_STAGE_TEST_ENABLED:
            # Test hook: add one explicit stage reposition before the normal overview image.
            reposition_response = build_pre_overview_left_reposition(
                logger,
                current_stage_x_m,
                current_stage_y_m
            )
            if reposition_response is not None:
                print(json.dumps(reposition_response, indent=4))
                return

        # Normal flow: request an overview image at the current section.
        handle_first_iteration(logger)
    elif (
        previous_state == "Reposition"
        and PRE_OVERVIEW_STAGE_TEST_ENABLED
        and handle_pre_overview_reposition_callback(logger)
    ):
        return
    else:
        for folder in (
            overview_folder, AQoutput_folder, output_folder, bboxes_folder,
            matches_folder, qa_folder, str(ACTIVE_PROJECT.stitched),
        ):
            os.makedirs(folder, exist_ok=True)

        imagei = None
        if image_id:
            imagei = fetch_image_array_from_dms(image_id, logger)
            if imagei is None:
                logger.log("Image fetch failed for provided image ID.", level="ERROR")
                print(json.dumps(build_fail_beam_off_response(), indent=4))
                return

        logger.log(
            f"FOVO={FOVO} um, FOVR={FOVR} um, PIXELCO={PIXELCO}, "
            f"PIXELCR={PIXELCR}, DWELLO={DWELLO}, DWELLR={DWELLR}"
        )
        if previous_state == "GrabImage" and handle_pre_overview_grabimage_callback(logger):
            return

        context = read_section_context()

        # Rhodium starts a fresh Python process for every callback. Keep the
        # parameters used to prepare this section stable even if the monitor's
        # params.json is edited before AF/AS returns.
        if previous_state in ("AutoFocus", "AutoStig") and isinstance(context, dict):
            snapshot = context.get("acquisition_settings")
            if isinstance(snapshot, dict):
                FOVO = float(snapshot.get("overview_fov_um", FOVO))
                FOVR = float(snapshot.get("roi_fov_um", FOVR))
                PIXELCR = int(snapshot.get("roi_pixel_count", PIXELCR))
                DWELLR = float(snapshot.get("roi_dwell_us", DWELLR))
                STIG_EVERY_N = int(snapshot.get("stig_every_n", STIG_EVERY_N))
                MAX_ATTEMPTS_STIG = int(
                    snapshot.get("as_max_attempts", MAX_ATTEMPTS_STIG)
                )
                RANGE_STIG = float(snapshot.get("as_convergence", RANGE_STIG))
                STEP_SIZE_STIG = float(snapshot.get("as_step", STEP_SIZE_STIG))
                for setting_name in (
                    "mosaic_split_x",
                    "mosaic_split_y",
                    "mosaic_overlap_x_percent",
                    "mosaic_overlap_y_percent",
                    "stage_position_tolerance_um",
                    "autofocus_policy",
                    "enable_stitching",
                    "stitch_in_background",
                    "stitch_blend",
                    "stitch_preview_max_dimension",
                    "stitch_registration",
                    "stitch_overlap_search",
                    "stitch_match_qa",
                    "stitch_registration_scale",
                    "stitch_registration_max_features",
                    "stitch_registration_ratio",
                    "stitch_registration_min_matches",
                    "stitch_registration_inlier_threshold_px",
                    "stitch_registration_max_correction_px",
                    "stitch_mask_inset_px",
                    "stitch_mask_qa",
                ):
                    if setting_name in snapshot:
                        UI_PARAMS[setting_name] = snapshot[setting_name]
                logger.log(
                    "Restored prepared-section acquisition snapshot: "
                    f"overview_fov={FOVO:g} um, roi_fov={FOVR:g} um, "
                    f"roi_pixels={PIXELCR}, roi_dwell={DWELLR:g} us, "
                    f"grid={int(UI_PARAMS.get('mosaic_split_x', 0)) + 1}x"
                    f"{int(UI_PARAMS.get('mosaic_split_y', 0)) + 1}, "
                    f"AF policy={UI_PARAMS.get('autofocus_policy')}",
                    level="INFO",
                )

        # The overview must be matched before AF so the selected, ROI-relative
        # autofocus box can be mapped onto this section.
        if previous_state == "GrabImage" and iteration == 1:
            if imagei is None:
                logger.log("The overview callback did not include an image.", level="ERROR")
                return
            section_number = next_section_number(output_folder)
            discard_stale_section_attempt(section_number, output_folder, logger)
            jsons_geo, matched_ok = prepare_overview_section(
                imagei, section_number, overview_folder, output_folder, logger
            )
            if not matched_ok:
                clear_section_context()
                print(json.dumps(handle_matching_failure_response(logger, section_number), indent=4))
                return
            write_skip_counter(0)
            hung = unanswered_instrument_command(section_number)
            if hung:
                clear_instrument_command()
                update_section_status(
                    section_number, "prepared", logger,
                    autofocus_warning="previous_attempt_hung",
                    hung_operation=hung["operation"],
                    hung_issued_at=hung["issued_at"],
                )
                if bool(UI_PARAMS.get("skip_af_after_hang", False)):
                    # Rhodium cannot time out AF/AS, so repeating it may stall the run again.
                    logger.log(
                        f"Section {section_number}: the previous attempt's {hung['operation']} "
                        f"(issued {hung['issued_at']}) never returned a callback. Skipping "
                        "AutoFocus and AutoStig for this section (skip_af_after_hang) and "
                        "imaging with the current column state; flagged for QA review.",
                        level="WARN",
                    )
                    print(json.dumps(start_imaging_response(jsons_geo, section_number, logger), indent=4))
                    return
                logger.log(
                    f"Section {section_number}: the previous attempt's {hung['operation']} "
                    f"(issued {hung['issued_at']}) never returned a callback. Running AF again "
                    "from the focus reference, without a host-side retry.",
                    level="WARN",
                )
            context = read_section_context() or {}
            af_plan = plan_autofocus(section_number, image_id, context.get("overview_path"), logger)
            context["af_plan"] = af_plan
            context["no_af_retry"] = bool(hung)
            write_section_context(context)
            af_response = generate_run_af_json(
                jsons_geo, logger=logger,
                half_range_m=af_plan["half_range_m"], step_m=af_plan["step_m"],
            )
            mark_section_context_time("autofocus_requested_at")
            record_instrument_command("AutoFocus", section_number, af_response)
            print(json.dumps(af_response, indent=4))
            return

        if previous_state in ("AutoFocus", "AutoStig"):
            if not context or not context.get("roi_geometries"):
                logger.log(
                    "No prepared overview context was found for the autofocus callback.",
                    level="ERROR"
                )
                print(json.dumps(build_fail_beam_off_response(), indent=4))
                return
            section_number = int(context["section_number"])
            jsons_geo = context["roi_geometries"]
            clear_instrument_command()
            operation_failed = "failed" in state_status.lower()
            metrics_stage = "autofocus" if previous_state == "AutoFocus" else "autostig"
            retry_key = "af_retry_count" if previous_state == "AutoFocus" else "stig_retry_count"
            retries_used = int(context.get(retry_key, 0))
            duration_s = section_metrics.seconds_between(
                context.get(f"{metrics_stage}_requested_at"), datetime.now().isoformat()
            )
            record_metrics(
                section_number, metrics_stage, logger,
                status="failed" if operation_failed else "success",
                instrument_status=state_status,
                attempts=retries_used + 1,
                duration_s=duration_s,
            )

            # A failure reported only after minutes (e.g. a hung step aborted in Atlas) is
            # not retried: the same command is likely to hang again.
            slow_failure = (duration_s or 0.0) > float(UI_PARAMS.get("af_retry_max_duration_s", 120.0))
            if operation_failed and slow_failure:
                logger.log(
                    f"{previous_state} took {duration_s:.0f} s to fail (normally under 30 s); "
                    "not retrying it, to avoid another instrument hang.",
                    level="WARN",
                )
            if operation_failed:
                if (
                    retries_used < 1
                    and not slow_failure
                    and not context.get("no_af_retry")
                    and bool(UI_PARAMS.get("af_host_retry", True))
                ):
                    logger.log(
                        f"{previous_state} reported '{state_status}' (instrument-side attempts "
                        f"already exhausted); retrying the {previous_state} command once from "
                        "the host before continuing.",
                        level="WARN",
                    )
                    context[retry_key] = retries_used + 1
                    context[f"{metrics_stage}_requested_at"] = datetime.now().isoformat()
                    write_section_context(context)
                    if previous_state == "AutoFocus":
                        af_plan = context.get("af_plan") or {}
                        retry_response = generate_run_af_json(
                            jsons_geo, logger=logger,
                            half_range_m=af_plan.get("half_range_m"), step_m=af_plan.get("step_m"),
                        )
                    else:
                        retry_response = generate_run_as_json(jsons_geo, logger=logger)
                    record_instrument_command(previous_state, section_number, retry_response)
                    print(json.dumps(retry_response, indent=4))
                    return
                logger.log(
                    f"{previous_state} failed"
                    f"{' again after a host-side retry' if retries_used else ' (not retried)'} "
                    f"(status='{state_status}'). Flagging section {section_number} for QA "
                    "review and continuing with imaging using the current column state.",
                    level="WARN",
                )
                update_section_status(
                    section_number, "prepared", logger,
                    **{f"{previous_state.lower()}_warning": "failed_after_retry" if retries_used else "failed",
                       f"{previous_state.lower()}_last_status": state_status},
                )

            force_autostig = bool((context.get("af_plan") or {}).get("force_autostig"))
            if previous_state == "AutoFocus" and (
                (not operation_failed and should_run_stig()) or force_autostig
            ):
                logger.log(
                    "Auto-Stig forced: stigmation/sharpness differ from the previous sections."
                    if force_autostig else "Auto-Stig due: issuing AS JSON.",
                    "INFO",
                )
                as_response = generate_run_as_json(jsons_geo, logger=logger)
                mark_section_context_time("autostig_requested_at")
                record_instrument_command("AutoStig", section_number, as_response)
                print(json.dumps(as_response, indent=4))
                write_stig_counter(0)
                return

            tile_start_response = maybe_initialize_tile_loop(
                jsons_geo=jsons_geo,
                section_number=section_number,
                logger=logger,
                aq_output_folder=AQoutput_folder
            )
            if tile_start_response is not None:
                print(json.dumps(tile_start_response, indent=4))
                return

            print(json.dumps(cordConversion_normalized_to_real(jsons_geo, FOVO), indent=4))
            return

        if previous_state == "GrabImage" and iteration >= 2:
            if imagei is None:
                logger.log("The ROI imaging callback did not include an image.", level="ERROR")
                print(json.dumps(build_fail_beam_off_response(), indent=4))
                return
            section_number = (
                int(context["section_number"])
                if context else max(1, next_section_number(output_folder) - 1)
            )
            good_image_flag = handle_QA(imagei, section_number, logger)
            if good_image_flag:
                response = build_finish_response()
                write_stig_counter(read_stig_counter() + 1)
                write_skip_counter(0)
                aq_path = os.path.join(AQoutput_folder, f"acquired_{section_number}.tif")
                roi_image = normalize_image_for_tiff(imagei)
                invert, _ = decide_tile_polarity(
                    roi_image,
                    {**overview_reference_for_tiles(), "roi_fov_um": FOVR, "roi_pixel_count": PIXELCR},
                    logger,
                    f"Section {section_number} ROI",
                )
                if invert:
                    roi_image = invert_tile_content(roi_image)
                if not cv2.imwrite(aq_path, roi_image):
                    logger.log(f"Could not save acquired ROI at {aq_path}.", level="ERROR")
                    response = build_fail_beam_off_response()
                    update_section_status(section_number, "failed", logger, error="roi_save_failed")
                else:
                    logger.log(f"Saved acquired ROI: {aq_path}", level="INFO")
                    clear_section_context()
                    update_section_status(
                        section_number,
                        "complete",
                        logger,
                        acquired_path=os.path.abspath(aq_path),
                        completed_at=datetime.now().isoformat(),
                    )
                    try:
                        record_metrics(
                            section_number, "tile", logger, tile_index=0,
                            **section_metrics.focus_metrics(roi_image),
                        )
                    except Exception as exc:
                        logger.log(f"Could not compute ROI focus metrics: {exc}", level="WARN")
                    refresh_metrics_table(logger)
            else:
                logger.log("ROI QA failed; requesting the same geometry again.", level="WARN")
                npz_files = metadata_files(output_folder)
                if not npz_files:
                    print(json.dumps(build_fail_beam_off_response(), indent=4))
                    return
                full_path = os.path.join(output_folder, npz_files[-1])
                _, _, _, prev_jsons, _ = load_features(full_path)
                response = cordConversion_normalized_to_real(prev_jsons, FOVO)
            print(json.dumps(response, indent=4))
            return

        logger.log(f"Unexpected callback state={previous_state}, iteration={iteration}.", level="WARN")
        print(json.dumps(build_fail_beam_off_response(), indent=4))
        return

    logger.log("Program ended.")


def protocol_response_from_captured_stdout(captured_text):
    """Extract the controller response while quarantining incidental stdout.

    Rhodium accepts exactly one JSON document. Some vendor helpers have printed
    status text to stdout in the past, which produced the .NET error
    "Additional text encountered after finished reading JSON content". The
    entry point captures everything and emits only the first response-shaped
    JSON object.
    """
    text_value = str(captured_text or "")
    decoder = json.JSONDecoder()
    for offset, character in enumerate(text_value):
        if character != "{":
            continue
        try:
            value, length = decoder.raw_decode(text_value[offset:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("Status"), dict):
            remaining = text_value[:offset] + text_value[offset + length:]
            return value, remaining.strip()
    return None, text_value.strip()


def write_emergency_protocol_log(message, captured_text=""):
    try:
        emergency_root = (
            ACTIVE_PROJECT.logs if ACTIVE_PROJECT is not None
            else os.path.join(os.path.dirname(os.path.abspath(__file__)), "datamanagement", "logs")
        )
        os.makedirs(emergency_root, exist_ok=True)
        with open(
            os.path.join(str(emergency_root), "controller_fatal.log"),
            "a",
            encoding="utf-8",
        ) as stream:
            stream.write(f"\n[{datetime.now().isoformat()}] {message}\n")
            if captured_text:
                stream.write("Captured non-protocol stdout:\n")
                stream.write(str(captured_text))
                stream.write("\n")
    except Exception:
        pass


if __name__ == "__main__":
    captured_stdout = io.StringIO()
    protocol_response = None
    protocol_noise = ""
    try:
        with redirect_stdout(captured_stdout):
            main()
        protocol_response, protocol_noise = protocol_response_from_captured_stdout(
            captured_stdout.getvalue()
        )
        if protocol_response is None:
            protocol_response = build_fail_beam_off_response()
            write_emergency_protocol_log(
                "Controller returned without a valid Rhodium JSON response.",
                protocol_noise,
            )
        elif protocol_noise:
            write_emergency_protocol_log(
                "Suppressed incidental stdout to preserve the Rhodium JSON protocol.",
                protocol_noise,
            )
    except Exception as exc:
        protocol_response = build_fail_beam_off_response()
        write_emergency_protocol_log(
            f"Controller exception: {exc}\n{traceback.format_exc()}",
            captured_stdout.getvalue(),
        )
    sys.__stdout__.write(json.dumps(protocol_response, indent=4) + "\n")
    sys.__stdout__.flush()
