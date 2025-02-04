#############################################################
#  works on microscope!!
# -----------------------------------------------------------
# Humza Iqbal
# Started: December 10, 2024
#############################################################

from fix_imports import *
import RhDmsUtils as Rh
import grpc

import os
import json
import cv2
import sys
import time
from datetime import datetime
from PIL import Image
import numpy as np
from RoiIdentEllPoly import displayAcquisition_ROI
from RoiIdentEllPoly import Normalize_Scale


G_CLIENT_ID = Rh.GenerateNewClientId()
metaData = []

EDGETHRESHOLD = 1000
BUFFERBYPIXEL = 50
BUFFER4WIDTHHEIGTPERCENTAGE = 0.2
BUFFER4TRANSPERCENTAGE = 0.1

FOV = 50

def detect_and_compute_sift(img1, img2, edgeThreshold = 10):
    """Detect keypoints and compute descriptors using SIFT."""
    sift = cv2.SIFT_create(edgeThreshold)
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


def draw_keypoints(img, name, kp):
    """
    Draw keypoints on an image. 
    cv2.DRAW_MATCHES_FLAGS_DEFAULT or others can be used.
    """
    out = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
    draw_fitted_img(out, name, None, None, False, False, None, None)

def draw_matches(img1, name, kp1, img2, kp2, matches, max_matches=50):
    """
    Draw lines between matching keypoints in two images.
    max_matches to limit displayed matches for clarity.
    """
    # If you want to visualize all matches, remove the slicing [:max_matches].
    display_matches = matches[:max_matches]
    matched_out = cv2.drawMatches(img1, kp1, img2, kp2, display_matches, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    draw_fitted_img(matched_out, name, None, None, False, False, None, None)


def stitch_images(img1, img2, prev_roi, scale_factor, feature_detector, logger):
    """
    Stitches two images, img1 is the template, i.e. its already cropped
    """
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    good_match = True
    
    # Use SIFT to detect and compute key points and descriptors
    kp1_full = []
    kp2_full = []
    norm_type = cv2.NORM_L2

    resize1 = cv2.resize(gray1, (0, 0), fx=scale_factor, fy=scale_factor)
    resize2 = cv2.resize(gray2, (0, 0), fx=scale_factor, fy=scale_factor)

    start = time.time()
    if feature_detector == "SIFT":
        kp1, des1, kp2, des2 = detect_and_compute_sift(resize1, resize2, edgeThreshold = EDGETHRESHOLD)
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
            logger.log("No descriptors found either image.", level="BUG")
        elif des1 is None:
            logger.log("No descriptors found first image.", level="BUG")
        else:
            logger.log("No descriptors found second image.", level="BUG")
        return None, None

    for kp in kp1:
        kp1_full.append(cv2.KeyPoint(kp.pt[0] / scale_factor, kp.pt[1] / scale_factor, kp.size / scale_factor, kp.angle, kp.response, kp.octave, kp.class_id))
    
    for kp in kp2:
        kp2_full.append(cv2.KeyPoint(kp.pt[0] / scale_factor, kp.pt[1] / scale_factor, kp.size / scale_factor, kp.angle, kp.response, kp.octave, kp.class_id))

    # Find matches between descriptors
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    # Extract locations of matched keypoints & Compute the affine transformation matrix (translation only)
    src_pts = np.float32([kp1_full[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2_full[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts) #RANSAC is default method
    endend = time.time()
    logger.log(f"[{feature_detector}] Estimated affine matrix:\n{M}", level="INFO")
    logger.log(f"Feature Detection, Matching and estimating Homography took {endend - end} seconds.", level="INFO")

    logger.log(f"Features [{len(kp1_full)}][{len(kp2_full)}]", level="INFO")
    logger.log(f"Matches [{len(matches)}]", level="INFO")

    # Top-left corner (0,0)
    # Bottom-right corner (w,h)
    h, w = img1.shape[:2]

    # Transform top-left
    ntl_x = M[0,0]*0 + M[0,1]*0 + M[0,2]
    ntl_y = M[1,0]*0 + M[1,1]*0 + M[1,2]
    ntl = (ntl_x, ntl_y)

    # Transform bottom-right
    nbr_x = M[0,0]*w + M[0,1]*h + M[0,2]
    nbr_y = M[1,0]*w + M[1,1]*h + M[1,2]
    nbr = (nbr_x, nbr_y)

    nheight = nbr_y - ntl_y
    nwidth = nbr_x - ntl_x

    s = img2.shape
    ptl, pbr = prev_roi
    pheight = ptl[1] - pbr[1]
    pwidth = pbr[0] - ptl[0]
    
    if abs(ptl[0] - ntl_x) > s[0] * BUFFER4TRANSPERCENTAGE:
        good_match = False
    if abs(ptl[1] - ntl_y) > s[1] * BUFFER4TRANSPERCENTAGE:
        good_match = False

    if abs(nwidth - pwidth) > s[0] * BUFFER4WIDTHHEIGTPERCENTAGE:
        good_match = False
    if abs(nheight - pheight) > s[1] * BUFFER4WIDTHHEIGTPERCENTAGE:
        good_match = False

    draw_keypoints(img1, f"{feature_detector}", kp1_full)
    draw_keypoints(img2, f"{feature_detector}", kp2_full)
    draw_matches(img1, f"{feature_detector}", kp1_full, img2, kp2_full, matches)

    logger.log(f"Image dimensions [{s[0]}] & [{s[1]}]", level="INFO")
    logger.log(f"Previous width and height [{pwidth}] & [{pheight}]", level="INFO")
    logger.log(f"New width and height [{nwidth}] & [{nheight}]", level="INFO")
    logger.log(f"Is it a good match [{good_match}]", level="INFO")
    logger.log(f"Translation diff x [{ptl[0] - ntl_x}]", level="INFO")
    logger.log(f"Translation diff y [{ptl[1] - ntl_y}]", level="INFO")
    return ntl, nbr, good_match


def save_features(image_path, cropped_path, roi, feature_file):
    # Save arrays in a single npz file (fastest for large arrays)
    np.savez(feature_file, cropped_path=cropped_path, roi=roi, image_path=image_path)


def load_features(feature_file):
    data = np.load(feature_file, allow_pickle=True)
    roi = data['roi']
    cropped_path = data['cropped_path']
    image_path = data['image_path'].item()
    return image_path, cropped_path, roi, 

def fibics_to_CV(image, item, flag):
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
    
    draw_fitted_img(image, "BB converted from JSON", top_left, bottom_right, True, False, None, None)

    return top_left, bottom_right


def draw_fitted_img(img, name, tl, br, cropped_img_flag, second_shape_flag, tl2, br2):
    # Helper to show imgs throughout process and testing.
    s = np.shape(img)
    w = 920 # this is kinda messed up, squishes images sometimes.
    rimg = cv2.resize(img, (w, int(w * (s[1] / s[0]))))
    sp = np.shape(rimg)
    if cropped_img_flag:
        ntl = (int(tl[0] * (sp[0] / s[0])), int(tl[1] * (sp[1] / s[1])))
        nbr = (int(br[0] * (sp[0] / s[0])), int(br[1] * (sp[1] / s[1])))

        cv2.rectangle(rimg, ntl, nbr, (255, 0, 0), 2) # blue

    if second_shape_flag:
        ntl2 = (int(tl2[0] * (sp[0] / s[0])), int(tl2[1] * (sp[1] / s[1])))
        nbr2 = (int(br2[0] * (sp[0] / s[0])), int(br2[1] * (sp[1] / s[1])))

        cv2.rectangle(rimg, ntl2, nbr2, (0, 255, 0), 2) # green

    cv2.imshow(name, rimg)
    cv2.waitKey(0)


def convert_rect_to_fibics(image, tl, br):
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
                        "X": {"Value": center[0], "Unit": "px"},
                        "Y": {"Value": center[1], "Unit": "px"}
                    },
                    "Width": {"Value": w, "Unit": "px"},
                    "Height": {"Value": h, "Unit": "px"},
                    "Rotation": {"Value": 0, "Unit": "deg"}
                }
            })
    
    return jsons


def process_first_image(image_path, img_name, output_folder, logger):
    """Process the first image with ROI selection."""
    image = cv2.imread(image_path)
    rois, scaling_factors, img = displayAcquisition_ROI("671a6ea12e87802ced00b7b1", None, None, "Overview", 1, image)

    if not rois[0]:
        print("No ROI selected.")
        return

    tmp_json = []
    Normalize_Scale(tmp_json, rois, scaling_factors)
    
    # handles rectangle without rotation, only handles one. error chec that
    for item in tmp_json:
        # Check if the current dictionary has a 'Rectangle' key
        top_left, bottom_right = fibics_to_CV(image, item, 1)
        if top_left is None:
            continue

        # keypoints, descriptors = perform_sift_ROI(image, top_left, bottom_right)
        cropped_image = image[int(bottom_right[1]):int(top_left[1]), int(top_left[0]):int(bottom_right[0])]

        draw_fitted_img(cropped_image, "Cropped Image", None, None, False, False, None, None)

        cropped_path = os.path.join(output_folder, f"cropped_{img_name}")
        cv2.imwrite(cropped_path, cropped_image)
        save_features(image_path, cropped_path, (top_left, bottom_right), os.path.join(output_folder, f"metadata_{img_name}"))
    
    return tmp_json


def process_next_image(image_path, img_name, output_folder, logger):
    """Process subsequent images using SIFT stitching."""
    npz_files = sorted([f for f in os.listdir(output_folder) if f.startswith('metadata_') and f.endswith('.npz')])
    if not npz_files:
        print("No previous metadata found.")
        return

    prev_metadata_file = npz_files[-1]
    full_path = os.path.join(output_folder, prev_metadata_file)
    prev_image_path, cropped_path, prev_roi = load_features(full_path)

    old_cropped_image = cv2.imread(str(cropped_path))
    image = cv2.imread(str(image_path))
    
    top_left, bottom_right, good_match_SIFT = stitch_images(old_cropped_image, image, prev_roi, 0.75, "SIFT", logger)

    top_left1, bottom_right1, good_match_FB = stitch_images(old_cropped_image, image, prev_roi, 0.25, "FAST_BRIEF", logger)

    if top_left is None or bottom_right is None:
        # error in stitching
        return []

    s = np.shape(image)
    # no reflection done
    top_left = (top_left[0], int(top_left[1]))
    bottom_right = (bottom_right[0], int(bottom_right[1]))

    top_left1 = (top_left1[0], int(top_left1[1]))
    bottom_right1 = (bottom_right1[0], int(bottom_right1[1]))

    draw_fitted_img(image, "Estimated BB", top_left, bottom_right, True, True, top_left1, bottom_right1)

    buffer = BUFFERBYPIXEL # move so it only affects the image taken
    if top_left[0] - buffer > 0:
        top_left = (top_left[0] - buffer, top_left[1])
    if top_left[1] - buffer > 0:
        top_left = (top_left[0], top_left[1] - buffer)
    if bottom_right[0] + buffer < s[0]:
        bottom_right = (bottom_right[0] + buffer, bottom_right[1])
    if bottom_right[1] + buffer < s[1]:
        bottom_right = (bottom_right[0], bottom_right[1] + buffer)
    
    if top_left1[0] - buffer > 0:
        top_left1 = (top_left1[0] - buffer, top_left1[1])
    if top_left1[1] - buffer > 0:
        top_left1 = (top_left1[0], top_left1[1] - buffer)
    if bottom_right1[0] + buffer < s[0]:
        bottom_right1 = (bottom_right1[0] + buffer, bottom_right1[1])
    if bottom_right1[1] + buffer < s[1]:
        bottom_right1 = (bottom_right1[0], bottom_right1[1] + buffer)

    logger.log("Drawing Image with Matched Box.", level="INFO")
    draw_fitted_img(image, "Estimated BB", top_left, bottom_right, True, True, top_left1, bottom_right1)

    cropped_image = image[int(top_left[1]):int(bottom_right[1]), int(top_left[0]):int(bottom_right[0])]

    logger.log("Drawing Cropped Image.")
    draw_fitted_img(cropped_image, "Cropped Image", None, None, False, False, None, None)

    cropped_path = os.path.join(output_folder, f"cropped_{img_name}")
    cv2.imwrite(cropped_path, cropped_image)
    save_features(image_path, cropped_path, (top_left, bottom_right), os.path.join(output_folder, f"metadata_{img_name}"))

    logger.log("Drawing Image with Matched Box Double Check after conversions.", level="INFO")
    jsons = convert_rect_to_fibics(image, top_left, bottom_right)

    for item in jsons:
        top_left, bottom_right = fibics_to_CV(image, item, 0)

    return jsons


def dir_size(path):
    # Ensure the path is a directory
    if not os.path.isdir(path):
        raise ValueError(f"Provided path '{path}' is not a directory.")
    
    # Check if the directory list is empty
    return len(os.listdir(path))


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


# def main():
#     #print("lol")
#     if len(sys.argv) != 2:
#         print("Usage: script.py <input1>") # added a testing flag
#         sys.exit(1)

#     global G_CLIENT_ID

#     try:
#         acqId = sys.argv[1]

#         with Rh.Open_gRPC_connection_to_DMS() as dms_channel:
#             dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)
#             # Display the acquisition image and allow user to select ROIs
            
#             buffer = Rh.GetAquisitionAsImageBuffer(acquisitionId=acqId, dms_stub=dms_stub, clientId=G_CLIENT_ID)
            
#             if buffer is None:
#                 print(f'ERROR: Could not get image buffer for name="Pic" acquisitionId="{acqId}"') # changed
#                 return []
#             # Convert buffer to PIL Image
#             imageSize = buffer.shape
#             image = Image.frombuffer(mode='L', size=imageSize, data=buffer)

#             # cv2.imshow("Select ROI", image)
#             # cv2.waitKey(0)

#             input_folder = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\img_for_mic"
#             output_folder = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\processed_images"
#             log_output_file = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\logs"

#             imagei = np.array(image)

#             cv2.imwrite(os.path.join(input_folder, f"tif_{(dir_size(output_folder) // 2) + 1}.tif"), imagei)
#             os.makedirs(output_folder, exist_ok=True)
#             logger = Logger(file_name="logs.txt", log_dir= log_output_file)

#             logger.log("Program started.")

#             image_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(('tif'))])

#             if not image_files:
#                 print("No images found in input folder.")
#                 return

#             # print("Processing first image...")
#             if dir_size(output_folder) == 0:
#                 jsons = process_first_image(os.path.join(input_folder, image_files[0]), image_files[0], output_folder, logger)
#                 print(json.dumps(jsons, indent=4))
#             else:
#                 image_files = image_files[1:]  # Skip the first file
#                 jsons = process_next_image(os.path.join(input_folder, image_files[-1]), image_files[-1], output_folder, logger)
#                 print(json.dumps(jsons, indent=4))

#                 # for image_file in image_files:
#                 #     # print(f"Processing next image: {image_file}")
#                 #     jsons = process_next_image(os.path.join(input_folder, image_file), image_file, output_folder, logger)
#                 #     print(json.dumps(jsons, indent=4))

#             logger.log("Program ended.")

#     except grpc.RpcError as e:
#         Rh.handle_gRPC_error(e)

def get_image(acqId, logger):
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

def main():
    # if len(sys.argv) != 2:
    #     print("Usage: script.py '<json_string>' iteration") 
    #     sys.exit(1)

    # moved logger, reading cmd args instead of json. 

    # input_json = sys.argv[1]

    # try:
    #     data = json.loads(input_json)
    # except json.JSONDecodeError:
    #     print("Invalid JSON input")
    #     sys.exit(1)

    # iteration = data.get("Iteration", 0)
    # image_id = data.get("ImageId", "")

    if not (len(sys.argv) == 3 or len(sys.argv) == 2):
        print("Usage: script.py <image_id> <iteration>")
        sys.exit(1)

    # Read command-line arguments
    image_id = sys.argv[1]  # First argument after script name
    iteration = int(sys.argv[2])
    # stage_position = data.get("StagePosition", None)  # Optional

    input_folder = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\img_for_mic"
    output_folder = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\processed_images"
    log_output_file = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\logs"

    logger = Logger(file_name="logs.txt", log_dir= log_output_file)
    logger.log(f"Program Started")
    logger.log(f"Processing iteration {iteration} with image ID {image_id}")

    if iteration == 0:
        # First iteration: Move stage and request an overview image
        handle_first_iteration(logger)
    else:
        if not image_id == "":
            img = get_image(image_id, logger)
            imagei = np.array(img)

            os.makedirs(output_folder, exist_ok=True)
            os.makedirs(input_folder, exist_ok=True)
        else:
            logger.log("No image ID provided.")

        if iteration == 1:
            # Second iteration: Analyze overview image and request ROI imaging
            cv2.imwrite(os.path.join(input_folder, f"tif_{(dir_size(output_folder) // 2) + 1}.tif"), imagei)
            image_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(('tif'))])

            if not image_files:
                print("No images found in input folder.")
                return

            # print("Processing first image...")
            if dir_size(output_folder) == 0:
                jsons_geo = process_first_image(os.path.join(input_folder, image_files[0]), image_files[0], output_folder, logger)
                fjson = convert_fibnorm_to_fibmum(jsons_geo)
                print(json.dumps(fjson, indent=4))
            else:
                image_files = image_files[1:]  # Skip the first file
                jsons_geo = process_next_image(os.path.join(input_folder, image_files[-1]), image_files[-1], output_folder, logger)
                fjson = convert_fibnorm_to_fibmum(jsons_geo)
                print(json.dumps(fjson, indent=4))

        elif iteration == 2:
            # Further iterations: Perform QA or progressive imaging
            handle_qa_or_progressive(imagei, iteration, logger)

        else:
            logger.log("Unexpected iteration number received.")
    
    logger.log("Program ended.")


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
                        "Fov": {
                            "Value": FOV,
                            "Unit": "um"
                        },
                        "ScanRotation": {
                            "Value": 0,
                            "Unit": "deg"
                        }
                    },
                    "Protocol": {
                        "Id": "",
                        "SimpleImagingContext": {
                            "Dwell": {
                                "Unit": "us",
                                "Value": 4
                            },
                            "PixelCount": 2000
                        }
                    }
                }
            }
        }
    }
    print(json.dumps(response, indent=4))  # Returning JSON output

def convert_fibnorm_to_fibmum(jsons_geo):
    """
    Converts normalized rectangle coordinates into real-world units and formats them into complete strucutre.

    FOV saved as global, takes only the shapes and nothing else. (only supports one shape for now)
    """ 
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
                    "AfasSearch": "Fine"
                },
                "Image": {
                    "Beam": {
                        "Name": "SEM",
                        "Fov": {
                            "Value": FOV,
                            "Unit": "um"
                        },
                        "ScanRotation": {
                            "Value": 0,
                            "Unit": "deg"
                        }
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
        real_x = offset_x * FOV
        real_y = offset_y * FOV
        real_w = width_val * FOV
        real_h = height_val * FOV

        # Define the polygon
        rectangle = {
                "Rectangle": {
                    "Offset": {
                        "X": {"Value": real_x, "Unit": "px"},
                        "Y": {"Value": real_y, "Unit": "px"}
                    },
                    "Width": {"Value": real_w, "Unit": "px"},
                    "Height": {"Value": real_h, "Unit": "px"},
                    "Rotation": {"Value": 0, "Unit": "deg"}
                }
            }

        # Append to geometries list
        real_coordinates["StackImage"]["Settings"]["Image"]["Geometries"].append(rectangle)

    # Add imaging protocol settings
    real_coordinates["StackImage"]["Settings"]["Image"]["Protocol"] = {
        "Id": "",
        "SimpleImagingContext": {
            "Dwell": {
                "Unit": "us",
                "Value": 4
            }
        },
        "PixelCount": 10000
    }

    return json.dumps(real_coordinates, indent=4)


def handle_qa_or_progressive(dms_stub, image_id, iteration, logger):
    """
    Handles quality check (QA) and progressive imaging sequences.
    """
    logger.log(f"Performing QA or progressive imaging on image {image_id} at iteration {iteration}.")

    # Placeholder for QA check

    draw_fitted_img(image_id, "QA Image", None, None, False, False, None, None)
    is_image_good = True

    if is_image_good:
        response = {
            "Status": {
                "Command": "Continue",
                "Messages": [
                    "All good"
                ]
            }
        }
    else:
        response = {}

    print(json.dumps(response, indent=4))  # Returning JSON output

if __name__ == "__main__":
    main()
