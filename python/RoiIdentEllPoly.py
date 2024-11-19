from fix_imports import *
import RhDmsUtils as Rh

import json
import sys
import cv2
from screeninfo import get_monitors
import grpc
import numpy as np
from PIL import Image

# REFERENCE roi_selection_doc.txt for code documentation

G_CLIENT_ID = Rh.GenerateNewClientId()

p = False

# Global variables for user interaction
points = []
drawing = False
mode = "ellipse"
selected_rois = []
ellipse_center = None
ellipse_axes = None
rectangle_start = None
circle_center = None
circle_radius = 0

# Add a new global variable for the drag-and-drop feature
selected_shape = None
drag_offset = (0, 0)  # Offset between the shape's position and the mouse click point

def main():
    if len(sys.argv) != 2:
        print("Usage: script.py <input1>")
        sys.exit(1)

    global G_CLIENT_ID

    try:
        acqId = sys.argv[1]

        with Rh.Open_gRPC_connection_to_DMS() as dms_channel:
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)

            # Display the acquisition image and allow user to select ROIs
            rois = displayAcquisition_ROI(acqId, dms_stub, G_CLIENT_ID, "Overview")
            
            # Prepare JSON output with selected ROIs
            json_output = []
            for roi in rois:
                if roi["shape"] == "ellipse":
                    json_output.append({
                        "Ellipse": {
                            "Offset": {
                                "X": {"Value": roi["center"][0], "Unit": "px"},
                                "Y": {"Value": roi["center"][1], "Unit": "px"}
                            },
                            "Width": {"Value": roi["axes"][0] * 2, "Unit": "px"},
                            "Height": {"Value": roi["axes"][1] * 2, "Unit": "px"},
                            "Rotation": {"Value": 0, "Unit": "deg"}
                        }
                    })
                elif roi["shape"] == "rectangle":
                    json_output.append({
                        "Rectangle": {
                            "Offset": {
                                "X": {"Value": roi["start"][0], "Unit": "px"},
                                "Y": {"Value": roi["start"][1], "Unit": "px"}
                            },
                            "Width": {
                                "Value": abs(roi["end"][0] - roi["start"][0]),
                                "Unit": "px"
                            },
                            "Height": {
                                "Value": abs(roi["end"][1] - roi["start"][1]),
                                "Unit": "px"
                            },
                            "Rotation": {"Value": 0, "Unit": "deg"}
                        }
                    })
                elif roi["shape"] == "polygon":
                    json_output.append({
                        "Polygon": {
                            "Offset": {
                                "X": {"Value": roi["points"][0][0], "Unit": "px"},
                                "Y": {"Value": roi["points"][0][1], "Unit": "px"}
                            },
                            "Nodes": [
                                {"X": {"Value": point[0], "Unit": "px"}, "Y": {"Value": point[1], "Unit": "px"}}
                                for point in roi["points"]
                            ],
                            "Rotation": {"Value": 0, "Unit": "deg"}
                        }
                    })
                elif roi["shape"] == "circle":
                    json_output.append({
                        "Ellipse": {
                            "Offset": {
                                "X": {"Value": roi["center"][0], "Unit": "px"},
                                "Y": {"Value": roi["center"][1], "Unit": "px"}
                            },
                            "Width": {"Value": roi["radius"] * 2, "Unit": "px"},
                            "Height": {"Value": roi["radius"] * 2, "Unit": "px"},
                            "Rotation": {"Value": 0, "Unit": "deg"}
                        }
                    })

            # Print the JSON output
            print(json.dumps(json_output, indent=4))

    except grpc.RpcError as e:
        Rh.handle_gRPC_error(e)

def displayAcquisition_ROI(acquisitionId, dms_stub, clientId, name):
    global p
    buffer = Rh.GetAquisitionAsImageBuffer(acquisitionId=acquisitionId, dms_stub=dms_stub, clientId=clientId)
    if buffer is None:
        print(f'ERROR: Could not get image buffer for name="{name}" acquisitionId="{acquisitionId}"')
        return []

    # Convert buffer to PIL Image
    imageSize = buffer.shape
    image = Image.frombuffer(mode='L', size=imageSize, data=buffer)
    
    img_cv = np.array(image)
    resized_img_cv = resize_image_to_screen(img_cv)
    
    cv2.imshow("Select ROI", resized_img_cv)
    cv2.setMouseCallback("Select ROI", draw_shape, param=resized_img_cv)

    while True:
        img_copy = resized_img_cv.copy()
        draw_all_shapes(img_copy)
        draw_command_bar(img_copy)
        if p == True:
            cv2.imshow("Select ROI", img_copy)
            p = False
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('e'):
            set_mode("ellipse")
        elif key == ord('p'):
            set_mode("polygon")
        elif key == ord('c'):
            set_mode("circle")
        elif key == ord('r'):
            set_mode("rectangle")
        elif key == ord('w'):  # Reset all shapes
            reset_shapes()
        elif key == ord('m'):
            set_mode("move")
        elif key == ord('t'):  # Enter rotation mode
            set_mode("rotate")
        elif key == ord('d'):  # Delete selected shape
            delete_selected_shape()
        elif key == ord('q'):
            break

    cv2.destroyAllWindows()
    return selected_rois

def get_screen_size():
    monitor = get_monitors()[0]
    return monitor.width, monitor.height


def resize_image_to_screen(img):
    screen_width, screen_height = get_screen_size()
    max_height = int(screen_height * 0.8)
    
    if img.shape[0] > max_height:
        new_width = int(img.shape[1] * max_height / img.shape[0])
        return cv2.resize(img, (new_width, max_height))
    return img

def draw_command_bar(img):
    """Draw a bar showing all commands at the bottom of the screen."""
    commands = [
        "Commands:",
        "'e' - Draw Ellipse",
        "'p' - Draw Polygon",
        "'c' - Draw Circle",
        "'r' - Draw Rectangle",
        "'w' - Reset All Shapes",
        "'m' - Move Shape",
        "'d' - Delete Selected Shape",
        "'q' - Quit"
    ]

    bar_height = 30 + 20 * len(commands)  # Calculate bar height based on number of commands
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

    # Blend the overlay with the original image
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)


def draw_shape(event, x, y, flags, param):
    global points, drawing, selected_rois, ellipse_center, ellipse_axes, rectangle_start, circle_center, circle_radius, selected_shape, drag_offset

    img_copy = param.copy()  # Create a copy of the image for dynamic drawing

    if mode == "move":
        handle_move(event, x, y)
    elif mode == "rotate":
        handle_rotation(event, x, y)
    elif mode == "ellipse":
        handle_ellipse(event, x, y, img_copy)
    elif mode == "polygon":
        handle_polygon(event, x, y, img_copy)
    elif mode == "circle":
        handle_circle(event, x, y, img_copy)
    elif mode == "rectangle":
        handle_rectangle(event, x, y, img_copy)

    draw_command_bar(img_copy)
    draw_all_shapes(img_copy)  # Draw existing shapes
    cv2.imshow("Select ROI", img_copy)  # Show updated image in real-time

def handle_move(event, x, y):
    global selected_shape, drag_offset

    if event == cv2.EVENT_LBUTTONDOWN:
        # Check if any shape is clicked
        selected_shape = select_shape(x, y)
        if selected_shape:
            shape_type, shape_data = selected_shape
            if shape_type in ["ellipse", "circle"]:
                # For ellipse and circle, calculate offset from center
                drag_offset = (x - shape_data["center"][0], y - shape_data["center"][1])
            elif shape_type == "rectangle":
                # For rectangle, calculate offset from top-left corner
                drag_offset = (x - shape_data["start"][0], y - shape_data["start"][1])
            elif shape_type == "polygon":
                # For polygon, store initial click position and points
                drag_offset = (x, y)
                shape_data["initial_points"] = shape_data["points"].copy()

    elif event == cv2.EVENT_MOUSEMOVE and selected_shape:
        # Drag the selected shape
        shape_type, shape_data = selected_shape
        if shape_type == "ellipse":
            shape_data["center"] = (x - drag_offset[0], y - drag_offset[1])
        elif shape_type == "circle":
            shape_data["center"] = (x - drag_offset[0], y - drag_offset[1])
        elif shape_type == "rectangle":
            dx = x - drag_offset[0]
            dy = y - drag_offset[1]
            width = shape_data["end"][0] - shape_data["start"][0]
            height = shape_data["end"][1] - shape_data["start"][1]
            shape_data["start"] = (dx, dy)
            shape_data["end"] = (dx + width, dy + height)
        elif shape_type == "polygon":
            dx = x - drag_offset[0]
            dy = y - drag_offset[1]
            # Update all points based on displacement
            shape_data["points"] = [(px + dx, py + dy) for px, py in shape_data["initial_points"]]

    elif event == cv2.EVENT_LBUTTONUP and selected_shape:
        # Release the dragged shape
        if selected_shape[0] == "polygon" and "initial_points" in selected_shape[1]:
            del selected_shape[1]["initial_points"]  # Clean up temporary data
        selected_shape = None

def rotate_shape(shape, angle):
    center = get_shape_center(shape)
    if shape["shape"] == "polygon":
        shape["points"] = [rotate_point(center, point, np.deg2rad(angle)) for point in shape["points"]]
    elif shape["shape"] == "rectangle":
        points = [
            shape["start"], 
            (shape["start"][0], shape["end"][1]),
            shape["end"], 
            (shape["end"][0], shape["start"][1])
        ]
        rotated_points = [rotate_point(center, p, np.deg2rad(angle)) for p in points]
        shape["rotated_points"] = rotated_points  # Store rotated rectangle

def rotate_point(center, point, angle):
    cx, cy = center
    px, py = point
    s, c = np.sin(angle), np.cos(angle)
    px, py = px - cx, py - cy
    new_x = px * c - py * s + cx # rotation mat app
    new_y = px * s + py * c + cy
    return int(new_x), int(new_y)

def handle_rotation(event, x, y):
    global selected_shape

    if event == cv2.EVENT_LBUTTONDOWN:
        selected_shape = select_shape(x, y)  # Select the shape
    elif event == cv2.EVENT_MOUSEMOVE and selected_shape:
        shape_type, shape_data = selected_shape  # Unpack the tuple
        center = get_shape_center(shape_data)  # Get center point of the shape
        rotation_angle = np.arctan2(y - center[1], x - center[0]) * (180 / np.pi)  # Convert to degrees
        shape_data["rotation_angle"] = rotation_angle  # Update rotation
    elif event == cv2.EVENT_LBUTTONUP:
        selected_shape = None  # Deselect

def get_shape_center(shape_data):
    if shape_data["shape"] == "ellipse" or shape_data["shape"] == "circle":
        return shape_data["center"]
    elif shape_data["shape"] == "rectangle":
        x1, y1 = shape_data["start"]
        x2, y2 = shape_data["end"]
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    elif shape_data["shape"] == "polygon":
        points = np.array(shape_data["points"])
        return tuple(np.mean(points, axis=0).astype(int))

def get_rotated_rectangle(rect):
    if "rotated_points" in rect:
        return np.array(rect["rotated_points"], np.int32)
    return np.array([
        rect["start"], 
        (rect["start"][0], rect["end"][1]),
        rect["end"], 
        (rect["end"][0], rect["start"][1])
    ], np.int32)

def delete_selected_shape():
    """Delete the currently selected shape."""
    global selected_shape, selected_rois
    if selected_shape:
        shape_type, shape_data = selected_shape
        if shape_data in selected_rois:
            selected_rois.remove(shape_data)  # Remove the shape from the list
            print(f"Deleted {shape_type}: {shape_data}")  # Debugging message
        selected_shape = None  # Clear the current selection

def reset_shapes():
    """Delete all shapes."""
    global selected_rois, selected_shape, p
    selected_rois.clear()
    selected_shape = None  # Clear any current selection
    p = True
    print("All shapes have been reset.")  # Debugging message


def select_shape(x, y):
    """Detect if a shape is clicked based on the cursor position."""
    for roi in reversed(selected_rois):  # Reverse to prioritize last-drawn shapes
        if roi["shape"] == "ellipse":
            if is_point_in_ellipse((x, y), roi["center"], roi["axes"]):
                return ("ellipse", roi)
        elif roi["shape"] == "circle":
            if is_point_in_circle((x, y), roi["center"], roi["radius"]):
                return ("circle", roi)
        elif roi["shape"] == "rectangle":
            if is_point_in_rectangle((x, y), roi["start"], roi["end"]):
                return ("rectangle", roi)
        elif roi["shape"] == "polygon":
            if is_point_in_polygon((x, y), roi["points"]):
                return ("polygon", roi)
    return None

def is_point_in_ellipse(point, center, axes):
    x, y = point
    cx, cy = center
    rx, ry = axes
    return ((x - cx)**2) / rx**2 + ((y - cy)**2) / ry**2 <= 1

def is_point_in_circle(point, center, radius):
    x, y = point
    cx, cy = center
    return (x - cx)**2 + (y - cy)**2 <= radius**2

def is_point_in_rectangle(point, start, end):
    x, y = point
    x1, y1 = start
    x2, y2 = end
    return x1 <= x <= x2 and y1 <= y <= y2

def is_point_in_polygon(point, vertices):
    polygon = np.array(vertices, np.int32)
    return cv2.pointPolygonTest(polygon, point, False) >= 0

def set_mode(new_mode):
    global mode, selected_shape
    print(f"Mode set to {new_mode}")
    mode = new_mode
    selected_shape = None  # Clear any selected shape when changing modes

def handle_ellipse(event, x, y, img_copy):
    global ellipse_center, drawing, ellipse_axes

    if event == cv2.EVENT_LBUTTONDOWN:
        ellipse_center = (x, y)
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        ellipse_axes = (abs(x - ellipse_center[0]), abs(y - ellipse_center[1]))
        cv2.ellipse(img_copy, ellipse_center, ellipse_axes, 0, 0, 360, (0, 255, 0), 2)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        ellipse_axes = (abs(x - ellipse_center[0]), abs(y - ellipse_center[1]))
        selected_rois.append({"shape": "ellipse", "center": ellipse_center, "axes": ellipse_axes})
        drawing = False

def handle_polygon(event, x, y, img_copy):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and len(points) > 2:
        selected_rois.append({"shape": "polygon", "points": points.copy()})
        points.clear()

    if len(points) > 1:
        cv2.polylines(img_copy, [np.array(points)], isClosed=False, color=(0, 255, 0), thickness=2)

def handle_circle(event, x, y, img_copy):
    global circle_center, circle_radius, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        circle_center = (x, y)
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        circle_radius = int(np.sqrt((x - circle_center[0]) ** 2 + (y - circle_center[1]) ** 2))
        cv2.circle(img_copy, circle_center, circle_radius, (0, 255, 0), 2)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        circle_radius = int(np.sqrt((x - circle_center[0]) ** 2 + (y - circle_center[1]) ** 2))
        selected_rois.append({"shape": "circle", "center": circle_center, "radius": circle_radius})
        drawing = False

def handle_rectangle(event, x, y, img_copy):
    global rectangle_start, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        rectangle_start = (x, y)
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        top_left = (min(rectangle_start[0], x), min(rectangle_start[1], y))
        bottom_right = (max(rectangle_start[0], x), max(rectangle_start[1], y))
        cv2.rectangle(img_copy, top_left, bottom_right, (0, 255, 0), 2)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        top_left = (min(rectangle_start[0], x), min(rectangle_start[1], y))
        bottom_right = (max(rectangle_start[0], x), max(rectangle_start[1], y))
        selected_rois.append({"shape": "rectangle", "start": top_left, "end": bottom_right})
        drawing = False

def draw_all_shapes(img):
    for roi in selected_rois:
        color = (0, 0, 255) if roi == selected_shape else (0, 255, 0)  # Red for selected
        if roi["shape"] == "ellipse":
            cv2.ellipse(img, roi["center"], roi["axes"], roi.get("rotation_angle", 0), 0, 360, color, 2)
        elif roi["shape"] == "rectangle":
            rotated_rect = get_rotated_rectangle(roi)
            cv2.polylines(img, [rotated_rect], isClosed=True, color=color, thickness=2)
        elif roi["shape"] == "polygon":
            points = np.array(roi["points"], np.int32)
            cv2.polylines(img, [points], isClosed=True, color=color, thickness=2)
        elif roi["shape"] == "circle":
            cv2.circle(img, roi["center"], roi["radius"], color, 2)


def set_mode(new_mode):
    global mode
    print(f"Mode set to {new_mode}")
    mode = new_mode

if __name__ == "__main__":
    main()
