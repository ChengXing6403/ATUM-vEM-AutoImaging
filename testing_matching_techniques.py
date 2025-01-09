import cv2
import numpy as np
import time


def detect_and_compute_sift(img_gray):
    """Detect keypoints and compute descriptors using SIFT."""
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(img_gray, None)
    return kp, des

def detect_and_compute_orb(img_gray):
    """Detect keypoints and compute descriptors using ORB."""
    orb = cv2.ORB_create()
    kp, des = orb.detectAndCompute(img_gray, None)
    return kp, des

def detect_and_compute_fast_brief(img_gray):
    """
    Detect keypoints using FAST, then compute descriptors using BRIEF.
    Also requires xfeatures2d from opencv-contrib-python.
    """
    # FAST for keypoint detection
    fast = cv2.FastFeatureDetector_create(threshold=30, nonmaxSuppression=True)
    kp = fast.detect(img_gray, None)

    # BRIEF for descriptor extraction
    brief = cv2.xfeatures2d.BriefDescriptorExtractor_create()
    kp, des = brief.compute(img_gray, kp)
    return kp, des

def detect_and_compute_fast_brisk(img_gray):
    """
    Detect keypoints using FAST, then compute descriptors using BRISK.
    BRISK is available in main OpenCV (no xfeatures2d needed).
    """
    fast = cv2.FastFeatureDetector_create(threshold=30, nonmaxSuppression=True)
    kp = fast.detect(img_gray, None)

    # BRISK descriptor
    brisk = cv2.BRISK_create()
    kp, des = brisk.compute(img_gray, kp)
    return kp, des

def match_keypoints(des1, des2, norm_type=cv2.NORM_L2):
    """Match descriptors using BFMatcher with crossCheck=True."""
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = bf.match(des1, des2)
    # Sort by distance so best matches come first
    matches = sorted(matches, key=lambda x: x.distance)
    return matches

def estimate_partial_affine(kp1, kp2, matches):
    """Estimate partial affine transform (translation + rotation + scale)."""
    if len(matches) < 3:
        return None  # Not enough points for a valid transform
    
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return M, inliers

def draw_keypoints(img, kp):
    """
    Draw keypoints on an image. 
    cv2.DRAW_MATCHES_FLAGS_DEFAULT or others can be used.
    """
    out = cv2.drawKeypoints(img, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
    return out

def draw_matches(img1, kp1, img2, kp2, matches, max_matches=50):
    """
    Draw lines between matching keypoints in two images.
    max_matches to limit displayed matches for clarity.
    """
    # If you want to visualize all matches, remove the slicing [:max_matches].
    display_matches = matches[:max_matches]
    matched_out = cv2.drawMatches(img1, kp1, img2, kp2, display_matches, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return matched_out

def phase_correlation_alignment(img1_gray, img2_gray):
    """
    Phase correlation works best for pure translations. 
    Returns shift in (dx, dy).
    """
    # Convert images to float32 for phaseCorrelate
    # If images are big, you might want to do windowing or padding.
    f1 = np.float32(img1_gray)
    f2 = np.float32(img2_gray)
    (shift_x, shift_y), response = cv2.phaseCorrelate(f1, f2)
    return shift_x, shift_y, response

def template_matching_alignment(img1_gray, img2_gray):
    """
    Use template matching to find the best location of img2 inside img1.
    Returns top-left corner (x, y) of matched region.
    """
    # For template matching, ensure img2 <= size of img1, or handle otherwise
    res = cv2.matchTemplate(img1_gray, img2_gray, cv2.TM_CCOEFF_NORMED)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    # For TM_CCOEFF_NORMED, max_loc is best match
    return max_loc, max_val

def demo_feature_methods(img1, img2, method_name="SIFT"):
    """
    Given two images and a method name, detect/compute keypoints, match, 
    estimate transform, and visualize.
    Return a dictionary containing results.
    """
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)



    if method_name == "SIFT":
        kp1, des1 = detect_and_compute_sift(img1_gray)
        print("done one")
        kp2, des2 = detect_and_compute_sift(img2_gray)
        norm_type = cv2.NORM_L2
    elif method_name == "ORB":
        kp1, des1 = detect_and_compute_orb(img1_gray)
        kp2, des2 = detect_and_compute_orb(img2_gray)
        # ORB descriptors are binary, so NORM_HAMMING is recommended
        norm_type = cv2.NORM_HAMMING
    elif method_name == "FAST_BRIEF":
        kp1, des1 = detect_and_compute_fast_brief(img1_gray)
        kp2, des2 = detect_and_compute_fast_brief(img2_gray)
        # BRIEF is binary, use NORM_HAMMING
        norm_type = cv2.NORM_HAMMING
    elif method_name == "FAST_BRISK":
        kp1, des1 = detect_and_compute_fast_brisk(img1_gray)
        kp2, des2 = detect_and_compute_fast_brisk(img2_gray)
        # BRISK is binary, use NORM_HAMMING
        norm_type = cv2.NORM_HAMMING
    else:
        raise ValueError("Unknown method name")

    print("Got features")

    # Guard: if no descriptors found
    if des1 is None or des2 is None:
        print(f"[{method_name}] No descriptors found for one of the images.")
        return None

    matches = match_keypoints(des1, des2, norm_type=norm_type)

    # Estimate partial affine transform
    M, inliers = estimate_partial_affine(kp1, kp2, matches)
    if M is None:
        print(f"[{method_name}] Not enough matches to compute transform.")
    else:
        print(f"[{method_name}] Estimated affine matrix:\n{M}")

    # Draw keypoints individually
    out_kp1 = draw_keypoints(img1, kp1)
    out_kp2 = draw_keypoints(img2, kp2)

    # Draw best matches
    out_matches = draw_matches(img1, kp1, img2, kp2, matches)

    return {
        "keypoints_img1": out_kp1,
        "keypoints_img2": out_kp2,
        "matches_visual": out_matches,
        "affine_matrix": M
    }

def main():
    # Load two images (adjust paths)
    # img1 = cv2.imread("C:\\Users\\humza\\OneDrive\\Desktop\\Auto-Pumping-SickKids\\ImageStitching\\imgs\\img0.jpg")
    # img2 = cv2.imread("C:\\Users\\humza\\OneDrive\\Desktop\\Auto-Pumping-SickKids\\ImageStitching\\imgs\\img1.jpg")
    img1 = cv2.imread("NBIF-precision-imaging\\python\\img_for_testing\\1.tif")
    img2 = cv2.imread("NBIF-precision-imaging\\python\\img_for_testing\\2.tif")
    
    img1 = cv2.resize(img1, (0, 0), fx = 0.1, fy = 0.1)
    img2 = cv2.resize(img2, (0, 0), fx = 0.1, fy = 0.1)

    if img1 is None or img2 is None:
        print("Error: Could not load images.")
        return

    # Demonstrate feature methods
    methods = ["SIFT", "ORB", "FAST_BRIEF", "FAST_BRISK"]
    results = {}
    for m in methods:
        try:
            print(f"\n===== {m} =====")
            start = time.time()
            res = demo_feature_methods(img1, img2, m)
            end = time.time()
            print(f"Time for method {m}: {end - start}")
            if res is not None:
                results[m] = res
        except cv2.error as e:
            print(f"OpenCV error with {m}: {e}")
        except Exception as ex:
            print(f"Some error with {m}: {ex}")

    # Show results in windows (for demonstration).
    # Press any key to move to next window.
    for m, res in results.items():
        cv2.imshow(f"{m} Keypoints Image1", res["keypoints_img1"])
        cv2.imshow(f"{m} Keypoints Image2", res["keypoints_img2"])
        cv2.imshow(f"{m} Matches", res["matches_visual"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ---- Phase Correlation ----
    print("\n===== Phase Correlation =====")
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    start = time.time()
    dx, dy, resp = phase_correlation_alignment(img1_gray, img2_gray)
    end = time.time()
    print(end - start)
    print(f"Phase correlation shift: dx={dx:.2f}, dy={dy:.2f}, response={resp:.4f}")
    # For pure translation, you could visualize by shifting img2 and overlaying it on img1, etc.

    # ---- Template Matching ----
    print("\n===== Template Matching =====")
    # If img2 is smaller or about the same size as img1
    start = time.time()
    top_left, score = template_matching_alignment(img1_gray, img2_gray)
    end = time.time()
    print(end - start)
    print(f"Template Matching best location: {top_left}, score={score:.4f}")
    # We can draw a rectangle on img1 to show the matched region
    h2, w2 = img2_gray.shape
    match_vis = img1.copy()
    cv2.rectangle(match_vis, top_left, (top_left[0] + w2, top_left[1] + h2), (0, 0, 255), 2)
    cv2.imshow("Template Matching Visualization", match_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Possible next steps: 
    #  - Actually apply the estimated transformations to stitch or overlay images.
    #  - Fine-tune thresholds, etc.
    #  - Convert to a function or class-based approach, etc.

if __name__ == "__main__":
    main()
