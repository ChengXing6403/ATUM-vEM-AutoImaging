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
import cv2
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from PIL import Image
from skimage.metrics import structural_similarity
from RoiIdentEllPoly import displayAcquisition_ROI, Normalize_Scale
import scipy.ndimage as ndimage
import itertools
import random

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

# Microscope Communication

def generate_run_af_json():
    return {
        "Status": {
            "Command": "Continue"
        },
        "AutoFocus": {
            "StackName": "Af",
            "Settings": {
                "Shape": {
                    "Beam": {"Name": "SEM", "Fov": {"Value": 12E-6, "Unit": "m" }},
                    "Probe": {"Id": "Do not change"},
                    "Geometries": [
                        {
                            "Rectangle": {
                                "Rotation": {"Unit": "deg", "Value": 0.0},
                                "Offset": {
                                    "X": {"Unit": "m", "Value": 0.0},
                                    "Y": {"Unit": "m", "Value": 0.0}
                                },
                                "Width": {"Unit": "m", "Value": 10E-6},
                                "Height": {"Unit": "m", "Value": 10E-6}
                            }
                        }
                    ]
                },
                "Apply": True,
                "AutofocusSettings": {
                    "MaxAttempts": MAX_ATTEMPTS,
                    "HalfRange": {"Unit": "m", "Value": HALF_RANGE_VAL},
                    "Step": {"Unit": "m", "Value": STEP_SIZE},
                    "Mode": "Explicit"
                }
            }
        }
    }


def generate_run_as_json():
    return {
        "Status": {
            "Command": "Continue"
        },
        "AutoStig": {
            "StackName": "As",
            "Settings": {
                "Shape": {
                    "Beam": {"Name": "SEM", "Fov": {"Value": 12E-6, "Unit": "m" }},
                    "Probe": {"Id": "Do not change"},
                    "Geometries": [
                        {
                            "Rectangle": {
                                "Rotation": {"Unit": "deg", "Value": 0.0},
                                "Offset": {
                                    "X": {"Unit": "m", "Value": 0.0},
                                    "Y": {"Unit": "m", "Value": 0.0}
                                },
                                "Width": {"Unit": "m", "Value": 10E-6},
                                "Height": {"Unit": "m", "Value": 10E-6}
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
        "af_off_area": False,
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
        "remove_scale_shear": False
    }

    if not os.path.exists(params_path):
        return defaults
    with open(params_path, "r") as f:
        loaded = json.load(f)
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

    # BRIEF for descriptor extraction
    brief = cv2.xfeatures2d.BriefDescriptorExtractor_create()
    kp1, des1 = brief.compute(img1, kp1)
    kp2, des2 = brief.compute(img2, kp2)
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
    if N <= max_count:
        idx = np.arange(N)
    else:
        if rng is None:
            rng = np.random.default_rng()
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
    kp1_full, kp2_full, des1, des2, norm_type = compute_features_and_descriptors(gray1, gray2, feature_detector, scale_factor, logger, SIFT_params)

    data["Feature Detector"] = feature_detector
    data["Template Key Points"] = kp1_full
    data["Overview Key Points"] = kp2_full

    logger.log("Using FLANN (fallback to BF if < 3 matches)", level="INFO")
    start = time.time()

    RATIO = float(UI_PARAMS.get("matcher_ratio", 0.75))
    MIN_MATCHES_FOR_MODEL = 5
    BF_MAX_DESCRIPTORS = 2**18
    BF_SAMPLE_SEED = None

    # Ensure FLANN dtypes
    if feature_detector == "SIFT":
        des1_f = des1.astype(np.float32, copy=False)
        des2_f = des2.astype(np.float32, copy=False)
    else:
        des1_f = des1  # uint8
        des2_f = des2  # uint8

    # --- Try FLANN first ---
    flann = make_flann(feature_detector, des1_f.dtype)
    good_flann = knn_ratio_filter(flann, des1_f, des2_f, ratio=RATIO, k=2)
    good_flann.sort(key=lambda m: m.distance)
    matches = good_flann
    backend = "FLANN"

    # By default, use the full kp arrays with FLANN
    kp1_used = kp1_full
    kp2_used = kp2_full

    logger.log(f"FLANN kept {len(matches)} matches (after ratio & cap)", level="INFO")

    # --- Fallback to BF if too few matches ---
    if len(matches) < MIN_MATCHES_FOR_MODEL:
        logger.log("FLANN produced < 3 matches falling back to BF (no ratio filter)", level="WARN")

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
        all_bf_matches = bf.match(des1_bf, des2_bf)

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

    # if bool(UI_PARAMS.get("remove_scale_shear", False)):
    #     M = constrain_affine_to_rotation_translation(M, logger=logger)

    data["Matches"] = matches
    data["Source Points for Matches"] = src_pts
    data["Destination Points for Matches"] = dst_pts
    data["Inliers"] = inliers

    logger.log(f"[{feature_detector}] Estimated affine matrix:\n{M}", level="INFO")
    logger.log(f"Features [{len(kp1_full)}][{len(kp2_full)}]", level="INFO")
    logger.log(f"Matches [{len(matches)}] via {backend}", level="INFO")
    logger.log(f"Matching and estimating Homography took {end - start} seconds.", level="INFO")

    ntl, nbr, good_match, translation = bounding_box_calculation(M, img1, img2, prev_roi, logger)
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
        kp1_full, img2, kp2_full,
        matches, section_number,
        max_matches=None,
        logger=logger
    )

    # Matches actually *used* for affine estimation (inliers only)
    if inliers is not None:
        draw_matches(
            img1, f"{feature_detector}_USED_MATCHES_INLIERS_{name}",
            kp1_full, img2, kp2_full,
            matches, section_number,
            max_matches=None,
            inlier_mask=inliers,
            logger=logger
    )

    poly_true = rotated_poly_from_aabb_yup(img2, ntl, nbr, 0.0)
    draw_overlay(img2, f"TEST BB {name}", [poly_true], logger=logger)

    return ntl, nbr, good_match, translation, data, M

# Data Management

def save_features(image_path, cropped_path, roi, jsons, feature_file):
    # Save arrays in a single npz file (fastest for large arrays)
    np.savez(feature_file, cropped_path=cropped_path, roi=roi, jsons=jsons, image_path=image_path)


def load_features(feature_file):
    data = np.load(feature_file, allow_pickle=True)
    roi = data['roi']
    cropped_path = data['cropped_path']
    image_path = data['image_path'].item()
    jsons = data['jsons']
    # out_of_bounds = data['out_of_bounds']
    return image_path, cropped_path, roi, jsons #, out_of_bounds

# Image display functions for testing and verification
def draw_overlay(img, name, polys=None, section_number=0, logger=None):
    """
    Draw one or more polygons onto an image. Each polygon is an array/list of (x, y_down) points.
    Safe against None/empty inputs. Non-blocking display; auto-saves for names containing 'BB'/'MATCHES'.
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

        try:
            cv2.imshow(name, disp)
            cv2.waitKey(0)  # non-blocking
        except Exception as e:
            if logger: logger.log(f"draw_overlay imshow error: {e}", "WARN")

        try:
            if "BB" in name:
                out = f"C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement\\bbox_images\\bbox_{section_number}.tif"
                cv2.imwrite(out, disp)
            elif "MATCHES" in name:
                out = f"C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement\\match_images\\match_{section_number}.tif"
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
      - aabb_tlbr: ((tl_x, tl_y_up), (br_x, br_y_up)) axis-aligned bbox in your existing (x, y_up) convention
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
        rotation_d = float(rect['Rotation']['Value'])      # degrees CCW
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

    # Rotate by rotation_d about center
    theta = np.deg2rad(rotation_d)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s,  c]], dtype=np.float32)
    rot = (corners @ R.T) + np.array([cx, cy], dtype=np.float32)  # 4x2, screen (x, y_down)

    # AABB in screen pixels
    min_x = float(np.min(rot[:, 0])); max_x = float(np.max(rot[:, 0]))
    min_y = float(np.min(rot[:, 1])); max_y = float(np.max(rot[:, 1]))

    # Convert to your (x, y_up) bbox convention
    aabb_tl = (min_x, H - min_y)
    aabb_br = (max_x, H - max_y)

    return rot, aabb_tl, aabb_br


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
    real_x = real_y = real_w = real_h = 0.0
    real_rot = 0.0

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

        # Define the polygon
        rectangle = {
                "Rectangle": {
                    "Offset": {
                        "X": {"Unit": "um", "Value": real_x},
                        "Y": {"Unit": "um", "Value": real_y}
                    },
                    "Width": {"Unit": "um", "Value": real_w},
                    "Height": {"Unit": "um", "Value": real_h},
                    "Rotation": {"Unit": "deg", "Value": real_rot}
                }
            }

        # Append to geometries list
        real_coordinates["StackImage"]["Settings"]["Image"]["Geometries"].append(rectangle)

    af_off = bool(UI_PARAMS.get("af_off_area", False))
    shiftx = (2.0 * real_w) if af_off else 0.0
    shifty = 0

    # Set regions for autofunctions to run, where we shift by this value.
    real_coordinates["StackImage"]["Settings"]["BeamTuningSettings"]["CoarseTargetArea"]["Rectangle"] = {
        "Offset": {
            "X": {"Unit": "um", "Value": real_x + shiftx},
            "Y": {"Unit": "um", "Value": real_y + shifty}
        },
        "Width": {"Unit": "um", "Value": real_w},
        "Height": {"Unit": "um", "Value": real_h},
        "Rotation": {"Unit": "deg", "Value": real_rot}
    }

    real_coordinates["StackImage"]["Settings"]["BeamTuningSettings"]["FineTargetArea"]["Rectangle"] = {
        "Offset": {
            "X": {"Unit": "um", "Value": real_x + shiftx},
            "Y": {"Unit": "um", "Value": real_y + shifty}
        },
        "Width": {"Unit": "um", "Value": real_w},
        "Height": {"Unit": "um", "Value": real_h},
        "Rotation": {"Unit": "deg", "Value": real_rot}
    }


    # Add imaging protocol settings
    real_coordinates["StackImage"]["Settings"]["Image"]["Protocol"] = {
        "Id": "",
        "SimpleImagingContext": {
            "Dwell": {"Unit": "us", "Value": DWELLR},
            "PixelCount": PIXELCR
        }
    }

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
    rois, scaling_factors, img = displayAcquisition_ROI("671a6ea12e87802ced00b7b1", None, None, "Overview", 1, image, overview_fov_um=FOVO)

    # TODO: Doesnt support no ROI selections
    if rois == []:
        return []

    tmp_json = []
    Normalize_Scale(tmp_json, rois, scaling_factors)
    
    # handles rectangle without rotation, only handles one. error chec that
    for item in tmp_json:
        # Check if the current dictionary has a 'Rectangle' key
        rot, top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)
        if top_left is None:
            continue

        # keypoints, descriptors = perform_sift_ROI(image, top_left, bottom_right)
        cropped_image = crop_rotated_from_yup(image, top_left, bottom_right, 0, logger=logger)

        logger.log("Drawing Image with Matched Box.", level="INFO")
        poly = rot if rot is not None else rotated_poly_from_aabb_yup(image, top_left, bottom_right, 0.0)
        draw_overlay(image, f"BB_{section_number}", [poly], section_number=section_number, logger=logger)
        draw_overlay(cropped_image, "Cropped Image", logger=logger)

        cropped_path = os.path.join(output_folder, f"cropped_{img_name}")
        cv2.imwrite(cropped_path, cropped_image)
        # Assumes user does not select out of bounds region for first image
        save_features(image_path, cropped_path, (top_left, bottom_right), tmp_json, os.path.join(output_folder, f"metadata_{img_name}"))
    
    return tmp_json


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
        last_good_match = bool(good_match)

        # Prepare next stage search area:
        #   crop current image to the matched region (optionally expanded by margin)
        search_tl_full, search_br_full = expand_aabb_yup(last_ntl, last_nbr, margin_frac, image=curr_full_img)

        # Also, at the next stage, compare against the last box, not the original one
        prev_roi_for_stage_full = (last_ntl, last_nbr)

    if not last_good:
        # Fall back to standard template matching on full image
        tl, br, dtheta, good_match = template_matching(base_template_img, curr_full_img, base_prev_roi, section_number, logger)
        return tl, br, dtheta, stage_boxes, good_match

    # Rotation estimate from the last affine
    try:
        delta_theta = estimate_rotation_deg_from_affine(last_M)
    except Exception:
        delta_theta = 0.0

    return (int(last_ntl[0]), int(last_ntl[1])), (int(last_nbr[0]), int(last_nbr[1])), delta_theta, stage_boxes, last_good_match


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
        return None, None, 0.0, False
    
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
    return (int(top_left[0]), int(top_left[1])), (int(bottom_right[0]), int(bottom_right[1])), delta_theta, bool(good_match)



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


def _match_current_from_metadata(metadata_path, current_full_img, section_number, logger):
    """
    Run template matching for current image using one historical metadata file.
    Returns a dict with match results or None if matching failed to produce a bbox.
    """
    try:
        prev_image_path, cropped_path, prev_roi, prev_jsons = load_features(metadata_path)
    except Exception as e:
        logger.log(f"Failed loading metadata '{metadata_path}': {e}", level="WARN")
        return None

    prev_rot_deg = 0.0
    if isinstance(prev_jsons, np.ndarray) and len(prev_jsons) > 0 and 'Rectangle' in prev_jsons.item(0):
        try:
            prev_rot_deg = float(prev_jsons.item(0)['Rectangle']['Rotation']['Value'])
        except Exception:
            prev_rot_deg = 0.0

    prev_full_img = cv2.imread(str(prev_image_path))
    old_cropped_image = cv2.imread(str(cropped_path))
    if prev_full_img is None or old_cropped_image is None or current_full_img is None:
        logger.log(f"Could not read one of the match images for '{metadata_path}'.", level="WARN")
        return None

    stage_boxes = []
    if bool(UI_PARAMS.get("use_pyramids", False)) and int(UI_PARAMS.get("pyramid_levels", 3)) >= 2:
        top_left, bottom_right, delta_theta, stage_boxes, good_match = progressive_template_matching(
            prev_full_img, old_cropped_image, current_full_img, prev_roi, prev_rot_deg, section_number, logger
        )
    else:
        top_left, bottom_right, delta_theta, good_match = template_matching(
            old_cropped_image, current_full_img, prev_roi, section_number, logger
        )

    if top_left is None or bottom_right is None:
        return None

    top_left, bottom_right = clamp_and_harden(current_full_img, top_left, bottom_right, min_px=1.0)
    return {
        "top_left": top_left,
        "bottom_right": bottom_right,
        "delta_theta": float(delta_theta),
        "stage_boxes": stage_boxes,
        "prev_rot_deg": float(prev_rot_deg),
        "good_match": bool(good_match),
    }


def process_next_image(image_path, img_name, output_folder, section_number, logger):
    """
    Process subsequent images using template matching with fallback lookback.
    Returns (jsons, matched_ok).
    """
    npz_files = sorted([f for f in os.listdir(output_folder) if f.startswith('metadata_') and f.endswith('.npz')])
    if not npz_files:
        logger.log("No previous metadata found.", level="WARN")
        return [], False

    image = cv2.imread(str(image_path))  # current full image
    if image is None:
        logger.log(f"Could not read current image '{image_path}'.", level="WARN")
        return [], False

    max_lookback = max(0, int(UI_PARAMS.get("max_lookback_sections", 3)))

    # Try newest first, then older templates up to lookback limit.
    candidates = [npz_files[-1]]
    older = list(reversed(npz_files[:-1]))
    candidates.extend(older[:max_lookback])

    selected = None
    for idx, meta_name in enumerate(candidates):
        full_path = os.path.join(output_folder, meta_name)
        logger.log(f"Match attempt {idx + 1}/{len(candidates)} using {meta_name}", level="INFO")
        result = _match_current_from_metadata(full_path, image, section_number, logger)
        if result is None:
            continue
        if result["good_match"]:
            selected = result
            logger.log(f"Accepted match from {meta_name}.", level="INFO")
            break
        logger.log(f"Rejected match from {meta_name}: good_match=False.", level="WARN")

    if selected is None:
        logger.log("All lookback match attempts failed.", level="WARN")
        return [], False

    top_left = selected["top_left"]
    bottom_right = selected["bottom_right"]
    delta_theta = selected["delta_theta"]
    stage_boxes = selected["stage_boxes"]
    prev_rot_deg = selected["prev_rot_deg"]

    logger.log("Drawing Image with Matched Box.", level="INFO")
    new_rot_deg = (delta_theta) % 360.0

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
    logger.log(f"Prev rotation: {prev_rot_deg:.2f} deg, New rotation: {delta_theta:.2f} deg, New: {new_rot_deg:.2f} deg")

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
    cv2.imwrite(cropped_path, cropped_image)
    save_features(image_path, cropped_path, (top_left, bottom_right), jsons, os.path.join(output_folder, f"metadata_{img_name}"))

    for item in jsons:
        rot, top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)

    return jsons, True


def dir_size(path):
    # Ensure the path is a directory
    if not os.path.isdir(path):
        raise ValueError(f"Provided path '{path}' is not a directory.")
    
    # Check if the directory list is empty
    return len(os.listdir(path))


def get_image_from_DMS(acqId, logger):
    global G_CLIENT_ID

    try:
        with Rh.Open_gRPC_connection_to_DMS() as dms_channel:
            logger.log("getting image")
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)
            # Display the acquisition image and allow user to select ROIs
            
            buffer = Rh.GetAquisitionAsImageBuffer(acquisitionId=acqId, dms_stub=dms_stub, clientId=G_CLIENT_ID)
            
            if buffer is None:
                print(f'ERROR: Could not get image buffer for name="Pic" acquisitionId="{acqId}"') # changed
                return []
            # Convert buffer to PIL Image
            imageSize = buffer.shape
            image = Image.frombuffer(mode='L', size=imageSize, data=buffer)

            logger.log("got image")
            return image

    except grpc.RpcError as e:
        Rh.handle_gRPC_error(e)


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


def handle_matching_failure_response(logger):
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
        return build_fail_beam_off_response()

    write_skip_counter(skip_cnt + 1)
    logger.log(
        f"Skipping current section due to mismatch (counter={skip_cnt + 1}/{max_skip}).",
        level="WARN"
    )
    return build_finish_response()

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

    BASE = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement"
    overview_folder = f"{BASE}\\overview_images"
    output_folder = f"{BASE}\\templates_and_metadata"
    AQoutput_folder = f"{BASE}\\Aquired_ROI"
    log_output_file = f"{BASE}\\logs"
    bboxes_folder = f"{BASE}\\bbox_images"
    matches_folder = f"{BASE}\\match_images"
    global stig_counter_path 
    stig_counter_path = f"{BASE}\\stig_counter.txt"
    global skip_counter_path
    skip_counter_path = f"{BASE}\\skip_counter.txt"
    global shutdown_pending_path
    shutdown_pending_path = f"{BASE}\\shutdown_pending.txt"


    logger = Logger(file_name="logs.txt", log_dir= log_output_file)
    logger.log(f"Program Started")
    logger.log(f"Processing iteration {iteration} with image ID {image_id}")
    logger.log(f"System input: {sys.argv}")
    logger.log(f"Parsed previous_state='{previous_state}', state_status='{state_status}'")
    if current_stage_x_m is not None or current_stage_y_m is not None:
        logger.log(f"Parsed stage position (m): X={current_stage_x_m}, Y={current_stage_y_m}")

    
    params_path = os.path.join(BASE, "params.json")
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

    # If we previously issued Fail + beam off, the next callback returns a terminal success notice.
    if read_shutdown_pending():
        logger.log("Shutdown pending flag detected. Returning terminal Success response.", level="INFO")
        print(json.dumps(build_success_no_action_response(), indent=4))
        write_shutdown_pending(False)
        write_skip_counter(0)
        return

    if previous_state == "MoveStageXy":
        # First iteration: Move stage and request an overview image
        handle_first_iteration(logger)
    else:
        if not image_id == "":
            img = get_image_from_DMS(image_id, logger)
            imageii = np.array(img)
            imagei = imageii.reshape(imageii.shape[1], imageii.shape[0], -1)

            os.makedirs(overview_folder, exist_ok=True)
            os.makedirs(AQoutput_folder, exist_ok=True)
            os.makedirs(output_folder, exist_ok=True)
            os.makedirs(bboxes_folder, exist_ok=True)
            os.makedirs(matches_folder, exist_ok=True)
        else:
            logger.log("No image ID provided.")

        section_number = (dir_size(output_folder) // 2) + 1
        logger.log(f"FOVO={FOVO} um, FOVR={FOVR} um, PIXELCO={PIXELCO}, PIXELCR={PIXELCR}, DWELLO={DWELLO}, DWELLR={DWELLR}")
        if previous_state == "AutoFocus":
            # Second iteration: Analyze overview image and request ROI imaging

            # After AF: decide whether to run Auto-Stig
            if should_run_stig():
                logger.log("Auto-Stig due: issuing AS JSON.", "INFO")
                RUN_AS_JSON = generate_run_as_json()  # uses MAX_ATTEMPTS_STIG, RANGE_STIG, STEP_SIZE_STIG
                print(json.dumps(RUN_AS_JSON, indent=4))
                write_stig_counter(0)  # reset cycle the moment we dispatch AS
                return  # we’ll come back on the Auto-Stig completion state

        
            cv2.imwrite(os.path.join(overview_folder, f"overview_{section_number}.tif"), imagei)
            overview_images_list = sorted([f for f in os.listdir(overview_folder) if f.lower().endswith(('tif'))])

            if not overview_images_list:
                print("No images found in input folder.")
                return

            # print("Processing first image...")
            if dir_size(output_folder) == 0:
                jsons_geo = process_first_image(os.path.join(overview_folder, overview_images_list[0]), overview_images_list[0], output_folder, section_number, logger)
                matched_ok = True
            else:
                # TODO: make sure this actually points to the correct image
                overview_images_list = overview_images_list[1:]  # Skip the first file
                jsons_geo, matched_ok = process_next_image(
                    os.path.join(overview_folder, overview_images_list[-1]),
                    overview_images_list[-1],
                    output_folder,
                    section_number,
                    logger
                )

            if not matched_ok:
                response = handle_matching_failure_response(logger)
                print(json.dumps(response, indent=4))
                return

            write_skip_counter(0)
            fjson = cordConversion_normalized_to_real(jsons_geo, FOVO)
            print(json.dumps(fjson, indent=4))

        elif previous_state == "AutoStig":
            # Same ROI imaging sequence as after AF:
            cv2.imwrite(os.path.join(overview_folder, f"overview_{section_number}.tif"), imagei)
            overview_images_list = sorted([f for f in os.listdir(overview_folder) if f.lower().endswith("tif")])

            if not overview_images_list:
                print("No images found in input folder.")
                return

            if dir_size(output_folder) == 0:
                jsons_geo = process_first_image(
                    os.path.join(overview_folder, overview_images_list[0]),
                    overview_images_list[0], output_folder, section_number, logger
                )
                matched_ok = True
            else:
                _ = overview_images_list[1:]
                jsons_geo, matched_ok = process_next_image(
                    os.path.join(overview_folder, overview_images_list[-1]),
                    overview_images_list[-1], output_folder, section_number, logger
                )

            if not matched_ok:
                response = handle_matching_failure_response(logger)
                print(json.dumps(response, indent=4))
                return

            write_skip_counter(0)
            fjson = cordConversion_normalized_to_real(jsons_geo, FOVO)

            print(json.dumps(fjson, indent=4))

        
        elif previous_state == "GrabImage" and iteration >= 2: 
            # We perform QA repetitivly until we pass to next section.
            # Further iterations: Perform QA or progressive imaging. Assume first image is in focus
            overview_images_list = sorted([f for f in os.listdir(overview_folder) if f.lower().endswith(('tif'))])

            good_image_flag = handle_QA(imagei, section_number, logger)
            if good_image_flag:
                logger.log("Allgood.")
                response = build_finish_response()

                cnt = read_stig_counter()
                write_stig_counter(cnt + 1)

                aq_path = os.path.join(AQoutput_folder, f"acquired_{section_number - 1}.tif")
                cv2.imwrite(aq_path, imagei)
            else:
                logger.log("Something went wrong.")

                npz_files = sorted([f for f in os.listdir(output_folder) if f.startswith('metadata_') and f.endswith('.npz')])
                if not npz_files:
                    print("No previous metadata found.")
                    return

                prev_metadata_file = npz_files[-1]
                full_path = os.path.join(output_folder, prev_metadata_file)
                _, _, _, prev_jsons = load_features(full_path)
                response = cordConversion_normalized_to_real(prev_jsons, FOVO)

            print(json.dumps(response, indent=4))  # Returning JSON output
        else:
            logger.log("Unexpected iteration number received.")

        # Move to other if statement if this works
        if previous_state == "GrabImage" and iteration == 1:
            RUN_AF_JSON = generate_run_af_json()
            print(json.dumps(RUN_AF_JSON, indent=4))

    logger.log("Program ended.")


if __name__ == "__main__":
    main()
