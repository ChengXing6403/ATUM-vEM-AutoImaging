#############################################################
#  Takes the DMS ID of the image aquisition
#  Allows for user to select High Resolution areas with a variety or shape options and other settings.
# -----------------------------------------------------------
# Humza Iqbal
# Started: November 15, 2024
#############################################################

from fix_imports import *
import RhDmsUtils as Rh

import json
import sys
import cv2
import grpc
import numpy as np
from PIL import Image
# import matplotlib.pyplot as plt


# REFERENCE roi_selection_doc.txt for code documentation

G_CLIENT_ID = Rh.GenerateNewClientId()

# Global variables for user interaction
points = []
drawing = False
mode = "ellipse"
prev_mode = mode
selected_rois = []
ellipse_center = None
ellipse_axes = None
rectangle_start = None
circle_center = None
circle_radius = 0
tmp = None
img_center = (0,0)

draw_clr = (0, 255, 0)
select_clr = (0, 0, 255)

# Add a new global variable for the drag-and-drop feature
tmpangle = None
strangle = None
selected_shape = None
selected_shapes = []
drag_offset = (0, 0)  # Offset between the shape's position and the mouse click point

# ------------ UI/label styling + layout ------------
LABEL_FONT_SCALE     = 0.4   # <--- make text smaller/larger here
LABEL_TEXT_THICKNESS = 1     # <--- text thickness
SHAPE_THICKNESS      = 1     # <--- line thickness for shapes

SIDEBAR_W            = 280   # <--- width of right sidebar (px)
OVERVIEW_FOV_UM      = None  # set by displayAcquisition_ROI(...)
SCREEN_W, SCREEN_H   = 0, 0  # size of the displayed image (no sidebar)

def main():
    if len(sys.argv) != 2:
        print("Usage: script.py <input1>") # added a testing flag
        sys.exit(1)

    global G_CLIENT_ID

    try:
        acqId = sys.argv[1]

        with Rh.Open_gRPC_connection_to_DMS() as dms_channel:
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)

            # Display the acquisition image and allow user to select ROIs
            rois, scaling_factors, img = displayAcquisition_ROI(acqId, dms_stub, G_CLIENT_ID, "Overview", 0, None, overview_fov_um=None)
            
            # Prepare JSON output with selected ROIs
            json_output = []
            
            Normalize_Scale(json_output, rois, scaling_factors)

            # Print the JSON output
            print(json.dumps(json_output, indent=4))

    except grpc.RpcError as e:
        Rh.handle_gRPC_error(e)

def Normalize_Scale(json_output, rois, scaling_factors):
    global img_center

    for roi in rois:
        rotation_angle = float(roi.get("rotation_angle", 0.0)) % 360.0
        # Scale helper function - to scale to [-0.5, 0.5]^2 normalized cords
        def scale_to_original(x, y):
            sx, sy = scaling_factors
            return x * sx, y * sy

        # shapes to JSON. rotation_angle is contained in [0, 360]. we also move the origin of the image from top left to center
        if roi["shape"] == "ellipse":
            scaled_center = scale_to_original(roi["center"][0], roi["center"][1])
            scaled_center = (scaled_center[0] - img_center[0], -(scaled_center[1] - img_center[1]))
            scaled_axes = (roi["axes"][0] * scaling_factors[0],
                            roi["axes"][1] * scaling_factors[1])
            json_output.append({
                "Ellipse": {
                    "Offset": {
                        "X": {"Value": scaled_center[0], "Unit": "px"},
                        "Y": {"Value": scaled_center[1], "Unit": "px"}
                    },
                    "Width": {"Value": scaled_axes[0] * 2, "Unit": "px"},
                    "Height": {"Value": scaled_axes[1] * 2, "Unit": "px"},
                    "Rotation": {"Value": rotation_angle, "Unit": "deg"}
                }
            })
        elif roi["shape"] == "rectangle":
            scaled_center = scale_to_original(roi["center"][0], roi["center"][1])
            scaled_center = (scaled_center[0] - img_center[0], -(scaled_center[1] - img_center[1]))
            scaled_start = scale_to_original(roi["start"][0], roi["start"][1])
            scaled_end = scale_to_original(roi["end"][0], roi["end"][1])
            json_output.append({
                "Rectangle": {
                    "Offset": {
                        "X": {"Value": scaled_center[0], "Unit": "px"},
                        "Y": {"Value": scaled_center[1], "Unit": "px"}
                    },
                    "Width": {"Value": abs(scaled_end[0] - scaled_start[0]), "Unit": "px"},
                    "Height": {"Value": abs(scaled_end[1] - scaled_start[1]), "Unit": "px"},
                    "Rotation": {"Value": rotation_angle, "Unit": "deg"}
                }
            })
        elif roi["shape"] == "polygon":
            scaled_center = scale_to_original(roi["center"][0], roi["center"][1])
            scaled_center = (scaled_center[0] - img_center[0], -(scaled_center[1] - img_center[1]))
            scaled_points = [scale_to_original(point[0], point[1]) for point in roi["points"]]
            json_output.append({
                "Polygon": {
                    "Offset": {
                        "X": {"Value": scaled_center[0], "Unit": "px"},
                        "Y": {"Value": scaled_center[1], "Unit": "px"}
                    },
                    "Nodes": [
                        {"X": {"Value": point[0], "Unit": "px"}, "Y": {"Value": point[1], "Unit": "px"}}
                        for point in scaled_points
                    ],
                    "Rotation": {"Value": rotation_angle, "Unit": "deg"}
                }
            })
        elif roi["shape"] == "circle":
            scaled_center = scale_to_original(roi["center"][0], roi["center"][1])
            scaled_center = (scaled_center[0] - img_center[0], -(scaled_center[1] - img_center[1]))
            scaled_radius = roi["radius"] * scaling_factors[0]  # Assuming uniform scaling
            json_output.append({
                "Ellipse": {
                    "Offset": {
                        "X": {"Value": scaled_center[0], "Unit": "px"},
                        "Y": {"Value": scaled_center[1], "Unit": "px"}
                    },
                    "Width": {"Value": scaled_radius * 2, "Unit": "px"},
                    "Height": {"Value": scaled_radius * 2, "Unit": "px"},
                    "Rotation": {"Value": rotation_angle, "Unit": "deg"}
                }
            })


def displayAcquisition_ROI(acquisitionId, dms_stub, clientId, name, testing, img_N, overview_fov_um=None):
    global img_center, OVERVIEW_FOV_UM, selected_rois, selected_shapes, selected_shape
    OVERVIEW_FOV_UM = overview_fov_um
    # This module is also used as a library.  Do not leak selections if more than
    # one selection dialog is opened in the same Python process.
    selected_rois.clear()
    selected_shapes.clear()
    selected_shape = None
    if testing == 0:
        buffer = Rh.GetAquisitionAsImageBuffer(acquisitionId=acquisitionId, dms_stub=dms_stub, clientId=clientId)
        if buffer is None:
            print(f'ERROR: Could not get image buffer for name="{name}" acquisitionId="{acquisitionId}"')
            return []

        # Convert buffer to PIL Image
        imageSize = buffer.shape
        image = Image.frombuffer(mode='L', size=imageSize, data=buffer)
    elif testing == 1:
        image = img_N
        
    scaling_factors = (1.0, 1.0)
    
    img_cv = np.array(image)
    if len(img_cv.shape) == 2:  # If grayscale, convert to BGR
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2BGR)

    # set global values so we can resize to normalized cords later
    img_center = (0.5, 0.5)
    resized_img_cv = resize_image_to_screen(img_cv)
    h, w = resized_img_cv.shape[:2]
    # Normalize X by displayed width and Y by displayed height.  The old order
    # only went unnoticed for square overview images.
    scaling_factors = (1.0 / w, 1.0 / h)
    global SCREEN_W, SCREEN_H
    SCREEN_H, SCREEN_W = resized_img_cv.shape[0], resized_img_cv.shape[1]

    # The callback will receive the *base image*; we will draw on a canvas per frame.
    cv2.imshow("Select ROI", create_canvas_with_sidebar(resized_img_cv))
    cv2.setMouseCallback("Select ROI", draw_shape, param=resized_img_cv)

    while True:
        # start from base image copy
        base = resized_img_cv.copy()
        # draw shapes & overlays onto base
        draw_all_shapes(base)
        # compose into canvas with sidebar
        canvas = create_canvas_with_sidebar(base)
        draw_sidebar(canvas)

        cv2.imshow("Select ROI", canvas)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('e') or key == ord('E'):
            set_mode("ellipse")
        elif key == ord('p') or key == ord('P'):
            set_mode("polygon")
        elif key == ord('c') or key == ord('C'):
            set_mode("circle")
        elif key == ord('b') or key == ord('B'):
            set_mode("rectangle")
        elif key == ord('w') or key == ord('W'):  # Reset all shapes
            reset_shapes()
        elif key == ord('s') or key == ord('S'):  # Reset all shapes
            set_mode("select")
        elif key == ord('m') or key == ord('M'):
           set_mode("move")
        elif key == ord('r') or key == ord('R'):  # Enter rotation mode
            set_mode("rotate")
        elif key == ord('d') or key == ord('D'):  # Delete selected shapes
            delete_shapes()
        elif key == ord('q') or key == ord('Q'):
            break
    
    cv2.destroyAllWindows()
    return selected_rois, scaling_factors, image


def select_autofocus_bbox(image, window_name="Select autofocus area"):
    """
    Open a dedicated rectangle-selection popup for the autofocus target.

    Returns ``(x, y, width, height)`` in the original image's screen-pixel
    coordinates, or ``None`` when the selection is cancelled.  The caller stores
    these values relative to the ROI, so the same area follows matched sections.
    """
    if image is None or not hasattr(image, "shape") or image.size == 0:
        return None

    source_h, source_w = image.shape[:2]
    max_w, max_h = 1400.0, 900.0
    scale = min(1.0, max_w / max(1, source_w), max_h / max(1, source_h))
    if scale < 1.0:
        display = cv2.resize(
            image,
            (max(1, int(round(source_w * scale))), max(1, int(round(source_h * scale)))),
            interpolation=cv2.INTER_AREA
        )
    else:
        display = image.copy()

    title = f"{window_name} - drag a box, then press ENTER/SPACE"
    try:
        # Rhodium treats the controller's complete stdout stream as its JSON
        # response.  OpenCV otherwise prints "Select a ROI..." to stdout, which
        # is appended after the valid JSON and makes Rhodium reject it.
        x, y, w, h = cv2.selectROI(
            title,
            display,
            showCrosshair=True,
            fromCenter=False,
            printNotice=False,
        )
    finally:
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass

    if w <= 0 or h <= 0:
        return None

    inv_scale = 1.0 / scale
    return (
        float(x) * inv_scale,
        float(y) * inv_scale,
        min(float(source_w), float(x + w) * inv_scale) - float(x) * inv_scale,
        min(float(source_h), float(y + h) * inv_scale) - float(y) * inv_scale,
    )

def resize_image_to_screen(img):
    # HARD coded, can use lib to fix this
    global scaling_factors
    max_height = int(920 * 0.8)
    
    if img.shape[0] > max_height:
        new_width = int(img.shape[1] * max_height / img.shape[0])
        return cv2.resize(img, (new_width, max_height))
    
    return img


def draw_command_bar(img):
    """Draw a bar showing all commands at the bottom of the screen."""
    commands = [
        "Commands:",
        "'e' - Draw Ellipse",
        "'p' - Draw Polygon (right click to lock final edge)",
        "'c' - Draw Circle",
        "'b' - Draw Box",
        "'w' - Delete All Shapes",
        "'s' - Enter Select Mode (left click to select, right click to deselect all shapes)",
        "'d' - Delete Selected Shapes",
        "'m' - Move Shape",
        "'r' - Rotate Shape",
        "'q' - Quit"
    ]

    bar_height = 10 + 20 * len(commands)  # Calculate bar height based on number of commands
    overlay = img.copy()

    # Draw the background bar
    cv2.rectangle(overlay, (0, img.shape[0] - bar_height), (img.shape[1], img.shape[0]), (50, 50, 50), -1)

    # Add commands text
    y_start = img.shape[0] - bar_height + 20
    for i, command in enumerate(commands):
        y_position = y_start + i * 20
        cv2.putText(
            overlay, command, (10, y_position),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )

    mode_text = f"Mode: {mode.capitalize()}"
    text_size = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    text_x = img.shape[1] - text_size[0] - 10  # 10px padding from the right edge
    text_y = img.shape[0] - 10  # 10px padding from the bottom edge
    cv2.putText(
        overlay, mode_text, (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )


    # Blend the overlay with the original image
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

# draws shapes
def draw_shape(event, x, y, flags, param):
    global points, drawing, selected_rois, ellipse_center, ellipse_axes, rectangle_start, circle_center, circle_radius, selected_shape, drag_offset, selected_shapes, prev_mode

    img_copy = param.copy()  # Create a copy of the image for dynamic drawing

    if prev_mode == "select" and (mode != "select"):
        selected_shapes.clear()
    prev_mode = mode
    
    if mode == "move":
        handle_move(event, x, y)
    elif mode == "rotate":
        handle_rotation(event, x, y)
    elif mode == "select":
        handle_select(event, x, y)
    elif mode == "ellipse":
        handle_ellipse(event, x, y, img_copy)
    elif mode == "polygon":
        handle_polygon(event, x, y, img_copy)
    elif mode == "circle":
        handle_circle(event, x, y, img_copy)
    elif mode == "rectangle":
        handle_rectangle(event, x, y, img_copy)

    draw_all_shapes(img_copy)  # Draw existing shapes
    canvas = create_canvas_with_sidebar(img_copy)
    draw_sidebar(canvas)
    cv2.imshow("Select ROI", canvas)


def create_canvas_with_sidebar(img):
    """
    Returns a canvas with the original image on the left and a sidebar on the right.
    Mouse events use the full canvas; we will ignore clicks inside the sidebar.
    """
    h, w = img.shape[:2]
    canvas = np.zeros((h, w + SIDEBAR_W, 3), dtype=np.uint8)
    canvas[:, :w] = img
    canvas[:, w:] = (50, 50, 50)  # sidebar background
    return canvas

def draw_sidebar(canvas):
    """Draw command instructions in the right sidebar (no overlap)."""
    h, w = canvas.shape[:2]
    x0 = w - SIDEBAR_W + 12
    y0 = 20
    dy = 22

    lines = [
        "Commands:",
        "E - Ellipse",
        "P - Polygon (R-click to close)",
        "C - Circle",
        "B - Box",
        "S - Select, D - Delete",
        "M - Move, R - Rotate",
        "W - Clear All",
        "Q - Quit",
        "",
        f"Mode: {mode.capitalize()}"
    ]

    for i, text in enumerate(lines):
        y = y0 + i*dy
        cv2.putText(canvas, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)


# handles shape movement
def handle_move(event, x, y):
    global selected_shape, drag_offset

    if x >= SCREEN_W:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        # Check if any shape is clicked
        selected_shape = select_shape(x, y)
        if selected_shape:
            shape_type, shape_data = selected_shape
            drag_offset = (x - shape_data["center"][0], y - shape_data["center"][1])

    elif event == cv2.EVENT_MOUSEMOVE and selected_shape:
        # Drag the selected shape
        shape_type, shape_data = selected_shape
        dx = x - drag_offset[0]
        dy = y - drag_offset[1]
        shape_data["center"] = (dx, dy)

    elif event == cv2.EVENT_LBUTTONUP and selected_shape:
        # Release the dragged shape
        selected_shape = None

def handle_select(event, x, y):
    global selected_shapes

    if x >= SCREEN_W:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        # Select all the shapes
        shape = select_shape(x, y)
        if shape:
            selected_shapes.append(shape)
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Deselect shapes
        selected_shapes.clear()

# Handled as rotation around origin, since points are stoed with respect to shape centers
def rotate_point_around_center(point, angle):
    px, py = point
    s, c = np.sin(angle), np.cos(angle)
    new_x = px * c - py * s # rotation mat app
    new_y = px * s + py * c
    return new_x, new_y

# handles rotation
def handle_rotation(event, x, y):
    global selected_shape, tmpangle, strangle

    if x >= SCREEN_W:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        selected_shape = select_shape(x, y)  # Select the shape
        if selected_shape is not None:
            shape_type, shape_data = selected_shape
            center = shape_data["center"]
            strangle = shape_data["rotation_angle"]
            tmpangle = np.arctan2(-(y - center[1]), x - center[0])
    elif event == cv2.EVENT_MOUSEMOVE and selected_shape:
        shape_type, shape_data = selected_shape  # Unpack the tuple
        center = shape_data["center"]  # Get center point of the shape
        rotation_angle = np.arctan2(-(y - center[1]), x - center[0]) * (180 / np.pi) - tmpangle  * (180 / np.pi)  # Convert to degrees
        if rotation_angle < 0:
            rotation_angle = 360 + rotation_angle
        shape_data["rotation_angle"] = (strangle + rotation_angle) % 360.0
    elif event == cv2.EVENT_LBUTTONUP:
        selected_shape = None  # Deselect
        tmpangle = 0
        strangle = 0

def adjust_angle(angle):
    """Convert a y-up/Fibics angle to OpenCV's y-down screen convention."""
    return (-float(angle)) % 360.0
    
def delete_shapes():
    """Delete the currently selected shape."""
    global selected_shapes, selected_rois, selected_shape

    for shape in selected_shapes:
        _, shape_data = shape
        # Use a manual search to find the matching shape and remove it
        selected_rois = [roi for roi in selected_rois if not are_shapes_equal(roi, shape_data)]
    selected_shapes.clear()
    selected_shape = None

def reset_shapes():
    """Delete all shapes."""
    global selected_rois, selected_shapes, selected_shape, points, drawing
    selected_rois.clear()
    selected_shapes.clear()
    selected_shape = None
    points.clear()
    drawing = False
    # print("All shapes have been reset.")  # Debugging message

# Selecting Shape 
def select_shape(x, y):
    """Detect if a shape is clicked based on the cursor position."""
    for roi in reversed(selected_rois):  # Reverse to prioritize last-drawn shapes
        if roi["shape"] == "ellipse":
            if is_point_in_ellipse((x, y), roi["center"], roi["axes"], adjust_angle(roi["rotation_angle"])): # We dont adjust angle for ellipse, bec we want to make neg rotation to check
                return ("ellipse", roi)
        elif roi["shape"] == "circle":
            if is_point_in_circle((x, y), roi["center"], roi["radius"]):
                return ("circle", roi)
        elif roi["shape"] == "rectangle":
            rotp = [rotate_point_around_center(point, np.deg2rad(adjust_angle(roi["rotation_angle"]))) for point in roi["points"]]
            wrtocenter = [(point[0] + roi["center"][0], point[1] + roi["center"][1]) for point in rotp]
            if is_point_in_polygon((x, y), wrtocenter):
                return ("rectangle", roi)
        elif roi["shape"] == "polygon":
            rotp = [rotate_point_around_center(point, np.deg2rad(adjust_angle(roi["rotation_angle"]))) for point in roi["points"]]
            wrtocenter = [(point[0] + roi["center"][0], point[1] + roi["center"][1]) for point in rotp]
            if is_point_in_polygon((x, y), wrtocenter):
                return ("polygon", roi)
    return None

# Problem for these shapes, add some preprocessing before sent.
def is_point_in_ellipse(point, center, axes, angle):
    x, y = point
    cx, cy = center
    rx, ry = axes
    
    translated_x, translated_y = x - cx, y - cy
    rotated_x, rotated_y = rotate_point_around_center((translated_x, translated_y), np.deg2rad(-angle))

    # x = np.linspace(-100.0, 100.0, 1000)
    # y = np.linspace(-100.0, 100.0, 1000)
    # X, Y = np.meshgrid(x,y)
    # F = X**2 / rx ** 2 + Y**2 / ry **2 
    # plt.contour(X, Y, F, levels=[1], colors='blue', label="Axis-Aligned Ellipse")
    # plt.scatter([0],[0], color='green', label="Point")
    # plt.scatter([translated_x], [translated_y], color='red', label="Point")
    # plt.scatter([rotated_x], [rotated_y], color='green', label="Point")
    # plt.show()

    return (rotated_x**2) / rx**2 + (rotated_y**2) / ry**2 <= 1

def is_point_in_circle(point, center, radius):
    x, y = point
    cx, cy = center
    return (x - cx)**2 + (y - cy)**2 <= radius**2

def is_point_in_polygon(point, vertices):
    polygon = np.array(vertices, np.int32)
    return cv2.pointPolygonTest(polygon, point, False) >= 0

# Setting Mode 

def set_mode(new_mode):
    global mode, selected_shape
    mode = new_mode
    selected_shape = None  # Clear any selected shape when changing modes

# Draw Functions

def handle_ellipse(event, x, y, img_copy):
    global ellipse_center, drawing, ellipse_axes, draw_clr

    if x >= SCREEN_W:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        ellipse_center = (x, y) # This is still the center, but also the offset
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        ellipse_axes = (abs(x - ellipse_center[0]), abs(y - ellipse_center[1]))
        cv2.ellipse(img_copy, ellipse_center, ellipse_axes, 0, 0, 360, draw_clr, 2)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        ellipse_axes = (abs(x - ellipse_center[0]), abs(y - ellipse_center[1]))
        if ellipse_axes[0] > 0 and ellipse_axes[1] > 0:
            selected_rois.append({"shape": "ellipse", "center": ellipse_center, "axes": ellipse_axes, "rotation_angle": 0})
        drawing = False

# make changes for ellipse only and all the pixel stuff is good. Also add in rotations. Then push code. Add rectangle later.

def handle_polygon(event, x, y, img_copy):
    global points, drawing, tmp, draw_clr

    if x >= SCREEN_W:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        tmp = (x, y)
        points.append((x, y))
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.line(img_copy, tmp, (x,y), draw_clr, 2)
    elif event == cv2.EVENT_RBUTTONDOWN and len(points) > 2 and drawing == True:
        center = np.mean(points, axis=0)
        wrtcenter = [(point[0] - center[0], point[1] - center[1]) for point in points]
        selected_rois.append({"shape": "polygon", "center": center, "points": wrtcenter.copy(),"rotation_angle": 0})
        points.clear()
        drawing = False

    if len(points) > 1:
        cv2.polylines(img_copy, [np.array(points)], isClosed=False, color=draw_clr, thickness=2)

def handle_circle(event, x, y, img_copy):
    global circle_center, circle_radius, drawing, draw_clr

    if x >= SCREEN_W:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        circle_center = (x, y)
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        circle_radius = int(np.sqrt((x - circle_center[0]) ** 2 + (y - circle_center[1]) ** 2))
        cv2.circle(img_copy, circle_center, circle_radius, draw_clr, 2)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        circle_radius = int(np.sqrt((x - circle_center[0]) ** 2 + (y - circle_center[1]) ** 2))
        if circle_radius > 0:
            selected_rois.append({"shape": "circle", "center": circle_center, "radius": circle_radius, "rotation_angle": 0})
        drawing = False


def _draw_size_label(img, tl, br, fov_um, screen_w, screen_h, size_px=None):
    x1, y1 = tl; x2, y2 = br
    if size_px is None:
        w_px = abs(x2 - x1); h_px = abs(y2 - y1)
    else:
        w_px, h_px = [abs(float(value)) for value in size_px]

    text_um = ""
    if fov_um is not None and screen_w > 0 and screen_h > 0:
        w_um = (w_px / float(screen_w)) * float(fov_um)
        h_um = (h_px / float(screen_h)) * float(fov_um)
        text_um = f"{w_um:.1f}x{h_um:.1f} um"
        label = f"{text_um}"
    else:
        label = f"{w_px}x{h_px} px{text_um}"

    pad = 4
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, LABEL_TEXT_THICKNESS)
    bx1, by1 = min(x1, x2), min(y1, y2)
    bx2, by2 = max(x1, x2), max(y1, y2)
    tx = bx2 - tw - 2*pad if (bx2 - bx1) >= (tw + 2*pad) else bx1 + pad
    ty = by2 - pad         if (by2 - by1) >= (th + 2*pad) else by1 + th + pad

    cv2.rectangle(img, (tx - pad, ty - th - pad), (tx + tw + pad, ty + pad), (0, 0, 0), -1)
    cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, (255, 255, 255), LABEL_TEXT_THICKNESS, cv2.LINE_AA)


def _rect_rotated_screen_pts(roi):
    """
    Return 4 polygon points (screen coords) for a rectangle ROI:
    roi["center"], roi["points"] (relative to center), roi["rotation_angle"] in deg.
    Works for rotated rectangles (and is robust while moving).
    """
    rotp = [rotate_point_around_center(p, np.deg2rad(adjust_angle(roi["rotation_angle"])))
            for p in roi["points"]]
    return [(p[0] + roi["center"][0], p[1] + roi["center"][1]) for p in rotp]

def _aabb_from_pts(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (int(min(xs)), int(min(ys))), (int(max(xs)), int(max(ys)))


def handle_rectangle(event, x, y, img_copy):
    global rectangle_start, drawing, draw_clr

    if x >= SCREEN_W:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        rectangle_start = (x, y)
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        top_left = (min(rectangle_start[0], x), min(rectangle_start[1], y))
        bottom_right = (max(rectangle_start[0], x), max(rectangle_start[1], y))
        cv2.rectangle(img_copy, top_left, bottom_right, draw_clr, SHAPE_THICKNESS)
        _draw_size_label(img_copy, top_left, bottom_right, OVERVIEW_FOV_UM, SCREEN_W, SCREEN_H)

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        top_left = (min(rectangle_start[0], x), min(rectangle_start[1], y))
        top_right = (min(rectangle_start[0], x), max(rectangle_start[1], y))
        bottom_right = (max(rectangle_start[0], x), max(rectangle_start[1], y))
        bottom_left = (max(rectangle_start[0], x), min(rectangle_start[1], y))
        center = np.mean([top_left, bottom_right], axis=0)
        pt = [top_left, top_right, bottom_right, bottom_left]
        ps = [(point[0] - center[0], point[1] - center[1]) for point in pt]

        if bottom_right[0] - top_left[0] > 0 and bottom_right[1] - top_left[1] > 0:
            selected_rois.append({
                "shape": "rectangle",
                "center": center,
                "start": top_left,
                "end": bottom_right,
                "points": ps,
                "rotation_angle": 0
            })

        # OPTIONAL: draw final label once on release too
        cv2.rectangle(img_copy, top_left, bottom_right, draw_clr, SHAPE_THICKNESS)
        _draw_size_label(img_copy, top_left, bottom_right, OVERVIEW_FOV_UM, SCREEN_W, SCREEN_H)

        drawing = False


# update Img with all shapes

def are_shapes_equal(roi, selected_shape):
    if roi.keys() != selected_shape.keys():
        return False
    for key in roi:
        if isinstance(roi[key], np.ndarray) and isinstance(selected_shape[key], np.ndarray):
            if not np.array_equal(roi[key], selected_shape[key]):
                return False
        elif isinstance(roi[key], np.ndarray) or isinstance(selected_shape[key], np.ndarray):
            # Handle cases where one is a NumPy array and the other is not
            return False
        elif roi[key] != selected_shape[key]:
            return False
    return True


def draw_all_shapes(img):
    global draw_clr, select_clr

    for roi in selected_rois:
        color = select_clr if (selected_shape is not None and are_shapes_equal(roi, selected_shape[1])) else draw_clr  # Red for selected
        for i in selected_shapes:
            if (are_shapes_equal(roi, i[1])):
                color = select_clr
                break

        if roi["shape"] == "ellipse":
            cv2.ellipse(img, roi["center"], roi["axes"], adjust_angle(roi["rotation_angle"]), 0, 360, color, SHAPE_THICKNESS)
        elif roi["shape"] == "rectangle":
            pts = _rect_rotated_screen_pts(roi)
            points_array = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [points_array], isClosed=True, color=color, thickness=SHAPE_THICKNESS)

            # Label from the axis-aligned bounding box of the rotated rect
            tl, br = _aabb_from_pts(pts)
            roi_size = (
                roi["end"][0] - roi["start"][0],
                roi["end"][1] - roi["start"][1]
            )
            _draw_size_label(
                img, tl, br, OVERVIEW_FOV_UM, SCREEN_W, SCREEN_H,
                size_px=roi_size
            )
        elif roi["shape"] == "polygon":
            rotp = [rotate_point_around_center(point, np.deg2rad(adjust_angle(roi["rotation_angle"]))) for point in roi["points"]]
            wrtocenter = [(point[0] + roi["center"][0], point[1] + roi["center"][1]) for point in rotp]
            points_array = np.array(wrtocenter, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [points_array], isClosed=True, color=color, thickness=SHAPE_THICKNESS)
        elif roi["shape"] == "circle":
            cv2.circle(img, roi["center"], roi["radius"], color, SHAPE_THICKNESS)

if __name__ == "__main__":
    main()
