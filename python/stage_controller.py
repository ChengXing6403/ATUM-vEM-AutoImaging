#############################################################
# Controls Stage Moves and Imaging settings.
# -----------------------------------------------------------
# Humza Iqbal
# Started: December 10, 2024
#############################################################

from fix_imports import *
import RhDmsUtils as Rh
import grpc

import os, sys, json, time
import cv2
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from PIL import Image
from skimage.metrics import structural_similarity
from RoiIdentEllPoly import displayAcquisition_ROI, Normalize_Scale

import scipy.ndimage as ndimage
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

EDGETHRESHOLD = 1000
BUFFERBYPIXEL = 50
BUFFER4WIDTHHEIGTPERCENTAGE = 0.2
BUFFER4TRANSPERCENTAGE = 0.1
NUMBEROFSECTIONSTOCHECK = 5
AREAPERCENTAGEGOODENOUGH = 0.5

RUN_AF_JSON = {
    "Status": {
        "Command": "Continue"
    },
    "AutoFocus": {
        "StackName": "Af",
        "Settings": {
            "Shape": {
                "Beam": {
                    "Name": "SEM"
                },
                "Probe": {
                    "Id": "Do not change"
                },
                "Geometries": [
                    {
                        "Rectangle": {
                            "Rotation": {
                                "Unit": "deg",
                                "Value": 0.0
                            },
                            "Offset": {
                                "X": {
                                    "Unit": "m",
                                    "Value": 0.0
                                },
                                "Y": {
                                    "Unit": "m",
                                    "Value": 0.0
                                }
                            },
                            "Width": {
                                "Unit": "m",
                                "Value": 10E-6
                            },
                            "Height": {
                                "Unit": "m",
                                "Value": 10E-6
                            }
                        }
                    }
                ]
            },
            "Apply": True,
            "AutofocusSettings": {
                "MaxAttempts": 3,
                "HalfRange": {
                    "Unit": "m",
                    "Value": 1E-5
                },
                "Step": {
                    "Unit": "m",
                    "Value": 3E-6
                },
                "Mode": "Explicit"
            }
        }
    }
}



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
        # legacy or old keys for backward compatibility
        "FOV": 100,
        "edgeThreshold": 1000,
        "contrastThreshold": 0.04,
        "sigma": 1.6
    }

    if not os.path.exists(params_path):
        return defaults
    with open(params_path, "r") as f:
        loaded = json.load(f)
    for k, v in defaults.items():
        if k not in loaded:
            loaded[k] = v
    return loaded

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

# Shape Transformations

def transform_point(matrix, point):
    """
    Partial affine transform with homogenous coordinates.
    """
    npx = matrix[0,0]*point[0] + matrix[0,1]*point[1] + matrix[0,2]
    npy = matrix[1,0]*point[1] + matrix[1,1]*point[1] + matrix[1,2]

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


def bounding_box_calculation(M, img1, img2, prev_roi, logger):
    good_match = True

    # Transform top left and bottom right coordinates relative to cv2 coordinate system
    h, w = img1.shape[:2]

    # Transform top-left
    ntl = transform_point(M, (0, h))

    # Transform bottom-right
    nbr = transform_point(M, (w, 0))

    # TODO: figure out what causes this to happen.
    if nbr[1] > ntl[1]:
        ntl, nbr = (ntl[0], nbr[1]), (nbr[0], ntl[1])
    
    if ntl[0] > nbr[0]:
        ntl, nbr = (nbr[0], ntl[1]), (ntl[0], nbr[1])

    nheight = ntl[1] - nbr[1]
    nwidth = nbr[0] - ntl[0]

    s = img2.shape
    ptl, pbr = prev_roi
    pheight = ptl[1] - pbr[1]
    pwidth = pbr[0] - ptl[0]

    draw_image(img2, "translation shown", [(ntl, nbr), (ptl, pbr)], True)

    logger.log(f"Image shape (height, width): {s}")
    logger.log(f"Previous height and width: [{pheight}], [{pwidth}]", level="INFO")
    logger.log(f"Current height and width: [{nheight}], [{nwidth}]", level="INFO")
    logger.log(f"Prev vs curr top left: [{ptl}], [{ntl}]", level="INFO")
    logger.log(f"Prev vs curr bottom right: [{pbr}], [{nbr}]", level="INFO")
    
    # TODO: negative numbers possible, need to calc this translation casebycase
    translation = (ptl[0] - ntl[0], ptl[1] - ntl[1])
    logger.log(f"Translation between bounding boxes: [{translation}]", level="INFO")

    good_match = bounding_box_proportion_check(pwidth, pheight, nwidth, nheight, logger)

    return ntl, nbr, good_match, translation


def to_gray(image):
    """
    Converts image to gray if the image is not already gray.
    """
    if not len(image.shape) == 2:
        gray1 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = image
    
    return gray1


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

    logger.log(f"Number of descriptors in template: {des1.size} and in overview: {des2.size}")
    if des1 is None or des2 is None:
        if (des1 is None and des2 is None):
            logger.log("No descriptors found either image.", level="BUG")
        elif des1 is None:
            logger.log("No descriptors found first image.", level="BUG")
        else:
            logger.log("No descriptors found second image.", level="BUG")
        return None, None, False

    for kp in kp1:
        kp1_full.append(cv2.KeyPoint(kp.pt[0] / scale_factor, kp.pt[1] / scale_factor, kp.size / scale_factor, kp.angle, kp.response, kp.octave, kp.class_id))
    
    for kp in kp2:
        kp2_full.append(cv2.KeyPoint(kp.pt[0] / scale_factor, kp.pt[1] / scale_factor, kp.size / scale_factor, kp.angle, kp.response, kp.octave, kp.class_id))

    # des1 = np.float32(des1)
    # des2 = np.float32(des2)

    # Checks for max for brute force matcher
    # if len(kp2_full) > 2 **18:
    #     logger.log("Using flann based matcher")
    #     FLANN_INDEX_KDTREE = 1
    #     if feature_detector == "SIFT":
    #         index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
    #     else:
    #         index_params = dict(algorithm = 6, table_number = 6, key_size = 12, multi_probe_level = 1)
    #     search_params = dict(checks=50)   # or pass empty dictionary
        
    #     flann = cv2.FlannBasedMatcher(index_params,search_params)
        
    #     matches = flann.knnMatch(des1,des2,k=2)
    # else:

    # TODO: implement FLANN based matcher, make this matching stuff its own function
    if len(des2) > 2 ** 18:
        des2 = des2[: 2 ** 18 - 10]

    return kp1_full, kp2_full, des1, des2, norm_type



# template matching function
def stitch_images(img1, img2, name, prev_roi, scale_factor, feature_detector, logger, section_number, SIFT_params = None):
    """
    Stitches two images, img1 is the template, i.e. its already cropped
    """
    data = {}
    gray1, gray2 = to_gray(img1), to_gray(img2)  
    good_match = True
    translation = (0, 0)
    
    # Use defined detector to detect and compute key points and descriptors
    SIFT_params = SIFT_PARAMS # Hard code to take settings from UI
    kp1_full, kp2_full, des1, des2, norm_type = compute_features_and_descriptors(gray1, gray2, feature_detector, scale_factor, logger, SIFT_params)

    data["Feature Detector"] = feature_detector
    data["Template Key Points"] = kp1_full
    data["Overview Key Points"] = kp2_full

    logger.log("Using BF matcher")
    # Find matches between descriptors
    start = time.time()
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    data["Matches"] = matches

    # Extract locations of matched keypoints & Compute the affine transformation matrix (translation only)
    src_pts = np.float32([kp1_full[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2_full[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts) #RANSAC is default method

    data["Source Points for Matches"] = dst_pts
    data["Destination Points for Matches"] = dst_pts
    data["Inliers"] = inliers

    # M, good_match = remove_reflection(M)
    end = time.time()

    logger.log(f"[{feature_detector}] Estimated affine matrix:\n{M}", level="INFO")
    logger.log(f"Matching and estimating Homography took {end - start} seconds.", level="INFO")
    logger.log(f"Features [{len(kp1_full)}][{len(kp2_full)}]", level="INFO")
    logger.log(f"Matches [{len(matches)}]", level="INFO")

    ntl, nbr, good_match, translation = bounding_box_calculation(M, img1, img2, prev_roi, logger)
    logger.log(f"Is it a good match [{good_match}]", level="INFO")

    draw_keypoints(img1, f"{feature_detector}fortemplate with {name}", kp1_full)
    draw_keypoints(img2, f"{feature_detector}foroverview with {name}", kp2_full)
    draw_matches(img1, f"{feature_detector}formatches with {name}", kp1_full, img2, kp2_full, matches, section_number)

    return ntl, nbr, good_match, translation, data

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

def draw_image(img, name, cords = None, bounding_box_flag = False, section_number = 0):
    """
    Helper to show images. Allows for specification of some rectangular box. Aspect ratio saved, based on 720 height
    """
    # TODO: Support other shapes.
    s = np.shape(img)
    h = 720
    rimg = cv2.resize(img, (int(h * (s[1] / s[0])), h))
    sp = np.shape(rimg)
    if bounding_box_flag:
        for i, cord in enumerate(cords):
            tl, br = cord[0], cord[1]
            ntl = (int(tl[0] * (sp[0] / s[0])), int(tl[1] * (sp[1] / s[1])))
            nbr = (int(br[0] * (sp[0] / s[0])), int(br[1] * (sp[1] / s[1])))

            colour = colours[i % 12]
            cv2.rectangle(rimg, ntl, nbr, colour, 2) # blue
            
            cv2.circle(rimg, ntl, 5, colour, -1)
            cv2.circle(rimg, nbr, 5, colour, -1)

    cv2.imshow(name, rimg)
    cv2.waitKey(0)

    # To save images
    if "BB" in name:
        BB_img = f"C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement\\bbox_images\\bbox_{section_number}.tif"
        cv2.imwrite(BB_img, rimg)
    elif "MATCHES" in name:
        MATCHES_img = f"C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement\\match_images\\match_{section_number}.tif"
        cv2.imwrite(MATCHES_img, rimg)

    # To show axis
    # plt.imshow(rimg)
    # plt.axis("on")
    # plt.show()


def draw_keypoints(img, name, kp):
    """
    Draw keypoints on an image. 
    """
    out = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    draw_image(out, name)


def draw_matches(img1, name, kp1, img2, kp2, matches, section_number, max_matches=50):
    """
    Draw lines between matching keypoints in two images.
    max_matches to limit displayed matches for clarity.
    """
    # If you want to visualize all matches, remove the slicing [:max_matches].
    if max_matches == 50:
        display_matches = matches
    else: 
        display_matches = matches[:max_matches]
    matched_out = cv2.drawMatches(img1, kp1, img2, kp2, display_matches, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    draw_image(matched_out, f"{name}_MATCHES_{section_number}", cords = None, bounding_box_flag = False, section_number = section_number)


# Coordinate conversion functions pixel <-> normalized -> real
# TODO: Types here dont really make sense. some are just geometry conversion but some of this converts much more

def cordConversion_normalized_to_pixel(image, item):
    """
    Converts normalized rectangle coordinates into pixels coordinates and formats them into complete strucutre.

    FOV saved as global, takes only the shapes and nothing else. (only supports one shape for now)
    """ 
    # Only supports rectangles
    if 'Rectangle' not in item:
        # If not a rectangle, ignore and continue
        return None, None

    rect = item['Rectangle']
    offset_x = rect['Offset']['X']['Value']
    offset_y = rect['Offset']['Y']['Value']
    width_val = rect['Width']['Value']
    height_val = rect['Height']['Value']
    rotation_deg = rect['Rotation']['Value']

    s = np.shape(image)

    offset_x = (offset_x + 0.5) * s[0]
    offset_y = (offset_y + 0.5) * s[1]
    width_val = width_val * s[0]
    height_val = height_val * s[1]
    half_w = width_val / 2.0
    half_h = height_val / 2.0

    # Determine top-left and bottom-right coordinates
    top_left = (offset_x - half_w, offset_y - half_h)
    bottom_right = (offset_x + half_w, offset_y + half_h)
    top_left = (top_left[0], int(s[1] - top_left[1]))
    bottom_right = (bottom_right[0], int(s[1] - bottom_right[1]))
    
    # draw_image(image, "BB converted from JSON", [(top_left, bottom_right)], True)

    return top_left, bottom_right


def cordConversion_normalized_to_real(jsons_geo):
    """
    Converts normalized rectangle coordinates into real-world units and formats them into complete strucutre.

    FOV saved as global, takes only the shapes and nothing else. (only supports one shape for now)
    """ 

    # I dont define a diff detector to be used for autofunctions.
    global FOV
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
        real_x = offset_x * FOVR
        real_y = offset_y * FOVR
        real_w = width_val * FOVR
        real_h = height_val * FOVR

        # Define the polygon
        rectangle = {
                "Rectangle": {
                    "Offset": {
                        "X": {"Unit": "um", "Value": real_x},
                        "Y": {"Unit": "um", "Value": real_y}
                    },
                    "Width": {"Unit": "um", "Value": real_w},
                    "Height": {"Unit": "um", "Value": real_h},
                    "Rotation": {"Unit": "deg", "Value": 0}
                }
            }

        # Append to geometries list
        real_coordinates["StackImage"]["Settings"]["Image"]["Geometries"].append(rectangle)

    shiftx = real_w
    shifty = 0

    # Set regions for autofunctions to run, where we shift by this value.
    real_coordinates["StackImage"]["Settings"]["BeamTuningSettings"]["CoarseTargetArea"]["Rectangle"] = {
        "Offset": {
            "X": {"Unit": "um", "Value": real_x + shiftx},
            "Y": {"Unit": "um", "Value": real_y + shifty}
        },
        "Width": {"Unit": "um", "Value": real_w},
        "Height": {"Unit": "um", "Value": real_h},
        "Rotation": {"Unit": "deg", "Value": 0}
    }

    real_coordinates["StackImage"]["Settings"]["BeamTuningSettings"]["FineTargetArea"]["Rectangle"] = {
        "Offset": {
            "X": {"Unit": "um", "Value": real_x + shiftx},
            "Y": {"Unit": "um", "Value": real_y + shifty}
        },
        "Width": {"Unit": "um", "Value": real_w},
        "Height": {"Unit": "um", "Value": real_h},
        "Rotation": {"Unit": "deg", "Value": 0}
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


def cordConversion_pixel_to_normalized(image, tl, br):
    # Only supports rectangles
    jsons = []
    s = np.shape(image)
    scaling_factors = (1/s[0], 1/s[1])
    
    tl = (tl[0], int(s[1] - tl[1]))
    br = (br[0], int(s[1] - br[1]))
    
    center = np.mean([tl, br], axis=0)
    center = (center[0] - s[0] / 2, center[1] - s[1] / 2)
    center = (center[0] * scaling_factors[0], center[1] * scaling_factors[1])

    h = (br[1] - tl[1])
    h = h * scaling_factors[0]
    w = (br[0] - tl[0])
    w = w * scaling_factors[1]

    jsons.append({
                "Rectangle": {
                    "Offset": {
                        "X": {"Value": center[0], "Unit": "um"},
                        "Y": {"Value": center[1], "Unit": "um"}
                    },
                    "Width": {"Value": w, "Unit": "um"},
                    "Height": {"Value": h, "Unit": "um"},
                    "Rotation": {"Value": 0, "Unit": "deg"}
                }
            })
    
    return jsons

# template (ROI) matching

def process_first_image(image_path, img_name, output_folder, section_number, logger):
    """Process the first image with ROI selection."""
    image = cv2.imread(image_path)
    rois, scaling_factors, img = displayAcquisition_ROI("671a6ea12e87802ced00b7b1", None, None, "Overview", 1, image)

    # TODO: Doesnt support no ROI selections
    if rois == []:
        return tmp_json

    tmp_json = []
    Normalize_Scale(tmp_json, rois, scaling_factors)
    
    # handles rectangle without rotation, only handles one. error chec that
    for item in tmp_json:
        # Check if the current dictionary has a 'Rectangle' key
        top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)
        if top_left is None:
            continue

        # keypoints, descriptors = perform_sift_ROI(image, top_left, bottom_right)
        cropped_image = image[int(bottom_right[1]):int(top_left[1]), int(top_left[0]):int(bottom_right[0])]

        logger.log("Drawing Image with Matched Box.", level="INFO")
        draw_image(image, f"BB_{section_number}", [(top_left, bottom_right)], True, section_number)

        draw_image(cropped_image, "Cropped Image")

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

    # Vertical (row) adjustment
    new_top_left[0] = max(0, top_left[0] - vertical_buffer)
    new_bottom_right[0] = min(s[0] - 1, bottom_right[0] + vertical_buffer)

    # Horizontal (column) adjustment
    new_top_left[1] = max(0, top_left[1] + horizontal_buffer)
    new_bottom_right[1] = min(s[1] - 1, bottom_right[1] - horizontal_buffer)

    return new_top_left, new_bottom_right



def apply_CLAHE(img, clip_limit=2.0, tile_grid_size=(8,8)):
    gray = to_gray(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_gaussian_blur(img, kernel_size=(5,5)):
    return cv2.GaussianBlur(img, kernel_size, 0)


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


def test_matcher(template, image, prev_roi, truetop_left, truebottom_right, logger, settings):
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

    top_left, bottom_right, good_match, translation, data = stitch_images(template, image, name, prev_roi, scale_factor, detector, logger, 0)
    matching_metrics = get_metrics(name, truetop_left, truebottom_right, top_left, bottom_right, data, logger)

    logger.log("CLAHE", level="INFO")
    draw_image(image, f"Estimated BtstB for {name}", [(top_left, bottom_right)], True)

    ctop_left = closest_valid_point(image, top_left)
    cbottom_right = closest_valid_point(image, bottom_right)

    cropped_image = image[int(cbottom_right[1]):int(ctop_left[1]), int(ctop_left[0]):int(cbottom_right[0])]

    if int(cbottom_right[1]) > int(ctop_left[1]) or int(ctop_left[0]) > int(cbottom_right[0]):
        return good_match, translation, matching_metrics

    draw_image(cropped_image, f"Cropped Image for {name}")

    jsons = cordConversion_pixel_to_normalized(image, top_left, bottom_right)

    for item in jsons:
        top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)

    cv2.destroyAllWindows() 

    return good_match, translation, matching_metrics



def template_matching(template, image, prev_roi, section_number, logger):
    """
    Trys to match with FAST. If this doesn't work then we perform grid search to find 
    optimal parameters for SIFT
    """
    # TODO: changing scale can cause some error
    # TODO: Fast breif computes features with some smaller boundry
    name = "FASTB OG"
    top_left, bottom_right, good_match, translation, data = stitch_images(template, image, name, prev_roi, 1, "FAST_BRIEF", logger, section_number)
    
    # Assume the FAST match is correct, in bounds. This is to create metrics
    truetop_left, truebottom_right = top_left, bottom_right
    get_metrics(name, truetop_left, truebottom_right, top_left, bottom_right, data, logger)
    draw_image(image, f"True Bounding Box Based on {name}", [(truetop_left, truebottom_right)], True)
    cropped_image = image[int(truebottom_right[1]):int(truetop_left[1]), int(truetop_left[0]):int(truebottom_right[0])]
    draw_image(cropped_image, f"True Cropped Image for {name}")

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
    
    return (int(top_left[0]), int(top_left[1])), (int(bottom_right[0]), int(bottom_right[1]))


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

    draw_image(full_image, "SSIM TEST", [(top_left, bottom_right), (ntl, nbr)], True)

     


# def perceptual_hash(image):
#     """Compute the perceptual hash (pHash) of an image."""
#     return imagehash.phash(Image.fromarray(image))

# def compute_phash_heatmap(large_image, small_image):
#     """
#     Compute perceptual hash (pHash) similarity at each position where 
#     the small image can slide over the large image.
#     """
#     gray_large, gray_small = to_gray(large_image), to_gray(small_image)

#     h_small, w_small = gray_small.shape
#     h_large, w_large = gray_large.shape

#     phash_map = np.zeros((h_large - h_small + 1, w_large - w_small + 1))

#     small_hash = perceptual_hash(gray_small)

#     for y in range(h_large - h_small + 1):
#         for x in range(w_large - w_small + 1):
#             window = gray_large[y:y + h_small, x:x + w_small]
#             window_hash = perceptual_hash(window)

#             # Compute normalized similarity (1 - Hamming distance)
#             similarity = 1 - (small_hash - window_hash) / len(small_hash.hash)**2
#             phash_map[y, x] = similarity  # Store similarity score

#     return phash_map

# def plot_phash_3d(phash_map):
#     """Plot perceptual hash similarity values as a 3D surface."""
#     fig = plt.figure(figsize=(10, 7))
#     ax = fig.add_subplot(111, projection='3d')

#     X = np.arange(phash_map.shape[1])
#     Y = np.arange(phash_map.shape[0])
#     X, Y = np.meshgrid(X, Y)

#     ax.plot_surface(X, Y, phash_map, cmap='viridis')
#     ax.set_xlabel('X (Sliding Window Position)')
#     ax.set_ylabel('Y (Sliding Window Position)')
#     ax.set_zlabel('pHash Similarity')
#     ax.set_title('pHash Similarity Map')

#     plt.show()

# def compare_imgs_phash(old, new):
#     larger, smaller = identify_larger_image(old, new)

#     smaller = crop_edges(smaller, crop_size=30)

#     phash_hm = compute_phash_heatmap(larger, smaller)

#     plot_phash_3d(phash_hm)

# def phash_test(template, full_image, top_left, bottom_right):
#     translation = bottom_right[1] - top_left[1] + 3
#     ntl = (top_left[0], top_left[1] + translation)
#     nbr = (bottom_right[0], bottom_right[1] + translation)

#     test_region_no_feature = full_image[int(nbr[1]):int(ntl[1]), int(ntl[0]):int(nbr[0])]

#     draw_image(full_image, "Phash TEST", [(top_left, bottom_right), (ntl, nbr)], True)

#     compare_imgs_phash(template, test_region_no_feature)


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


def process_next_image(image_path, img_name, output_folder, section_number, logger):
    """Process subsequent images using SIFT stitching."""
    npz_files = sorted([f for f in os.listdir(output_folder) if f.startswith('metadata_') and f.endswith('.npz')])
    if not npz_files:
        print("No previous metadata found.")
        return
    
    # NUMBEROFSECTIONSTOCHECK = 5
    # AREAPERCENTAGEGOODENOUGH = 0.5

    # for i in range(min(NUMBEROFSECTIONSTOCHECK, len(npz_files))):
    #     prev_metadata_file = npz_files[-1 -i]
    #     full_path = os.path.join(output_folder, prev_metadata_file)
    #     prev_image_path, cropped_path, prev_roi, prev_out_of_bounds = load_features(full_path)


    prev_metadata_file = npz_files[-1]
    full_path = os.path.join(output_folder, prev_metadata_file)
    prev_image_path, cropped_path, prev_roi, prev_jsons = load_features(full_path)

    old_cropped_image = cv2.imread(str(cropped_path))
    image = cv2.imread(str(image_path))
    
    top_left, bottom_right = template_matching(old_cropped_image, image, prev_roi, section_number, logger)

    if top_left is None or bottom_right is None:
        # error in stitching
        return []

    logger.log("Drawing Image with Matched Box.", level="INFO")
    draw_image(image, f"BB_{section_number}", [(top_left, bottom_right)], True, section_number)

    ctop_left = closest_valid_point(image, top_left)
    cbottom_right = closest_valid_point(image, bottom_right)

    # Splice number of rows by y value of points. Splice number of columns by x value of points.
    cropped_image = image[int(cbottom_right[1]):int(ctop_left[1]), int(ctop_left[0]):int(cbottom_right[0])]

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
    jsons = cordConversion_pixel_to_normalized(image, top_left, bottom_right)

    cropped_path = os.path.join(output_folder, f"cropped_{img_name}")
    cv2.imwrite(cropped_path, cropped_image)
    save_features(image_path, cropped_path, (top_left, bottom_right), jsons, os.path.join(output_folder, f"metadata_{img_name}"))

    for item in jsons:
        top_left, bottom_right = cordConversion_normalized_to_pixel(image, item)

    return jsons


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
                },
                "BeamTuningSettings": {
                    "AfasMode" : "None",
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
    draw_image(image, f"QA_{section_number}")
    is_image_good = True

    return is_image_good

def main():
    if not (len(sys.argv) == 3 or len(sys.argv) == 2): # removed 2 check
        print("Usage: script.py <image_id> <iteration>")
        sys.exit(1)

    # Read command-line arguments
    image_id = sys.argv[1]  # First argument after script name
    iteration = int(sys.argv[2])

    BASE = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement"
    overview_folder = f"{BASE}\\overview_images"
    output_folder = f"{BASE}\\templates_and_metadata"
    AQoutput_folder = f"{BASE}\\Aquired_ROI"
    log_output_file = f"{BASE}\\logs"
    bboxes_folder = f"{BASE}\\bbox_images"
    matches_folder = f"{BASE}\\match_images"

    logger = Logger(file_name="logs.txt", log_dir= log_output_file)
    logger.log(f"Program Started")
    logger.log(f"Processing iteration {iteration} with image ID {image_id}")

    
    params_path = os.path.join(BASE, "params.json")
    params = load_params_from_ui_format(params_path)

    global BUFFER4WIDTHHEIGTPERCENTAGE, FOVO, DWELLO, PIXELCO, FOVR, DWELLR, PIXELCR, SIFT_PARAMS

    # Map UI param names to your internal variable names:
    BUFFER4WIDTHHEIGTPERCENTAGE = params.get("buffer_width_percentage", 20) / 100.0  # convert % to fraction
    FOVO = params.get("overview_fov", 100)
    DWELLO = params.get("overview_pixelcount", 100)
    PIXELCO = params.get("overview_dwell", 100)

    FOVR = params.get("roi_fov", 100)
    DWELLR = params.get("roi_pixelcount", 100)
    PIXELCR = params.get("roi_dwell", 100)
    SIFT_PARAMS = {
        "edgeThreshold": params.get("sift_edgeThreshold", 10),
        "sigma": params.get("sift_sigma", 1.6),
        "contrastThreshold": params.get("sift_contrastThreshold", 0.04),
        "nOctaveLayers": params.get("sift_nOctaveLayers", 3)
    }

    if iteration == 0:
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

        skipp = 1

        autofocus_flag_path = os.path.join(BASE, "autofocus_flag.txt")
        autofocus_json_path = os.path.join(BASE, "last_autofocus_output.json")

        if os.path.exists(autofocus_flag_path):
            with open(autofocus_flag_path, "r") as f:
                autofocus_flag = f.read().strip()
                if autofocus_flag == "1":
                    skipp = 0

        if iteration == 1:
            # own_data = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement"
            # for filename in os.listdir(own_data):
            #     file_path = os.path.join(own_data, filename)
            #     if filename == "logs":
            #         continue
            #     if os.path.isfile(file_path) or os.path.islink(file_path):
            #         os.remove(file_path)  # Remove files and symbolic links
            #     elif os.path.isdir(file_path):
            #         for root, dirs, files in os.walk(file_path, topdown=False):
            #             for name in files:
            #                 os.remove(os.path.join(root, name))
            #             for name in dirs:
            #                 os.rmdir(os.path.join(root, name))
            #         os.rmdir(file_path)  # Remove the now-empty directory
            
            # os.makedirs(overview_folder, exist_ok=True)
            # os.makedirs(output_folder, exist_ok=True)

            # Second iteration: Analyze overview image and request ROI imaging
            if skipp:
                cv2.imwrite(os.path.join(overview_folder, f"overview_{section_number}.tif"), imagei)
                overview_images_list = sorted([f for f in os.listdir(overview_folder) if f.lower().endswith(('tif'))])

                if not overview_images_list:
                    print("No images found in input folder.")
                    return

                # print("Processing first image...")
                if dir_size(output_folder) == 0:
                    jsons_geo = process_first_image(os.path.join(overview_folder, overview_images_list[0]), overview_images_list[0], output_folder, section_number, logger)
                    fjson = cordConversion_normalized_to_real(jsons_geo)
                    # print(json.dumps(fjson, indent=4))
                else:
                    # TODO: make sure this actually points to the correct image
                    overview_images_list = overview_images_list[1:]  # Skip the first file
                    jsons_geo = process_next_image(os.path.join(overview_folder, overview_images_list[-1]), overview_images_list[-1], output_folder, section_number, logger)
                    fjson = cordConversion_normalized_to_real(jsons_geo)
                    # print(json.dumps(fjson, indent=4))

        elif iteration >= 2: 
            # We perform QA repetitivly until we pass to next section.
            # Further iterations: Perform QA or progressive imaging. Assume first image is in focus
            overview_images_list = sorted([f for f in os.listdir(overview_folder) if f.lower().endswith(('tif'))])

            good_image_flag = handle_QA(imagei, section_number, logger)
            if good_image_flag:
                logger.log("Allgood.")
                response = {
                    "Status": {
                        "Command": "Finish",
                        "Messages": [
                            "All good"
                        ]
                    }
                }

                aq_path = os.path.join(AQoutput_folder, f"acquired_{section_number}.tif")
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
                response = cordConversion_normalized_to_real(prev_jsons)

            print(json.dumps(response, indent=4))  # Returning JSON output
        else:
            logger.log("Unexpected iteration number received.")

        # runas_json_path = os.path.join(BASE, "RunAs.json")

        if os.path.exists(autofocus_flag_path):
            with open(autofocus_flag_path, "r") as f:
                autofocus_flag = f.read().strip()
        else:
            autofocus_flag = "0"

        if autofocus_flag == "0":
            # Autofocus not yet run — print RunAs.json, save fjson, set flag
            with open(autofocus_json_path, "w") as f:
                json.dump(fjson, f, indent=4)

            with open(autofocus_flag_path, "w") as f:
                f.write("1")

            with open("C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\run_af.json", "r") as f:
                run_af_data = json.load(f)

            print(json.dumps(run_af_data, indent=4))
        else:
            if os.path.exists(autofocus_json_path):
                with open(autofocus_json_path, "r") as f:
                    saved_fjson = json.load(f)
                print(json.dumps(saved_fjson, indent=4))
            else:
                logger.log("Warning: Flag is set but no saved fjson found.")
                print(json.dumps({"Status": {"Command": "Error", "Messages": ["Missing saved autofocus output"]}}, indent=4))

            with open(autofocus_flag_path, "w") as f:
                f.write("0")

    logger.log("Program ended.")


if __name__ == "__main__":
    main()
