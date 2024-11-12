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
            
            # Prepare JSON output with selected ROIs - to change when give JSON format
            json_rois = []
            for roi in rois:
                if roi['shape'] == 'ellipse':
                    json_rois.append({
                        "Shape": "Ellipse",
                        "Center": {"X": roi['center'][0], "Y": roi['center'][1]},
                        "Axes": {"Major": roi['axes'][0], "Minor": roi['axes'][1]}
                    })
                elif roi['shape'] == 'polygon':
                    json_rois.append({
                        "Shape": "Polygon",
                        "Vertices": [{"X": x, "Y": y} for x, y in roi['points']]
                    })
                elif roi['shape'] == 'circle':
                    json_rois.append({
                        "Shape": "Circle",
                        "Center": {"X": roi['center'][0], "Y": roi['center'][1]},
                        "Radius": roi['radius']
                    })
                elif roi['shape'] == 'rectangle':
                    json_rois.append({
                        "Shape": "Rectangle",
                        "Start": {"X": roi['start'][0], "Y": roi['start'][1]},
                        "End": {"X": roi['end'][0], "Y": roi['end'][1]}
                    })
            
            print(json.dumps({"Regions": json_rois}, indent=4))

    except grpc.RpcError as e:
        Rh.handle_gRPC_error(e)

def displayAcquisition_ROI(acquisitionId, dms_stub, clientId, name):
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
        cv2.imshow("Select ROI", img_copy)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('e'):
            set_mode("ellipse")
        elif key == ord('p'):
            set_mode("polygon")
        elif key == ord('c'):
            set_mode("circle")
        elif key == ord('r'):
            set_mode("rectangle")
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

def draw_shape(event, x, y, flags, param):
    global points, drawing, selected_rois, ellipse_center, ellipse_axes, rectangle_start, circle_center, circle_radius

    img_copy = param.copy()  # Create a copy of the image for dynamic drawing

    if mode == "ellipse":
        handle_ellipse(event, x, y, img_copy)
    elif mode == "polygon":
        handle_polygon(event, x, y, img_copy)
    elif mode == "circle":
        handle_circle(event, x, y, img_copy)
    elif mode == "rectangle":
        handle_rectangle(event, x, y, img_copy)

    draw_all_shapes(img_copy)  # Draw existing shapes
    cv2.imshow("Select ROI", img_copy)  # Show updated image in real-time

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
        rectangle_end = (x, y)
        cv2.rectangle(img_copy, rectangle_start, rectangle_end, (0, 255, 0), 2)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        rectangle_end = (x, y)
        selected_rois.append({"shape": "rectangle", "start": rectangle_start, "end": rectangle_end})
        drawing = False

def draw_all_shapes(img):
    for roi in selected_rois:
        if roi["shape"] == "ellipse":
            cv2.ellipse(img, roi["center"], roi["axes"], 0, 0, 360, (0, 255, 0), 2)
        elif roi["shape"] == "polygon":
            points = np.array(roi["points"], np.int32)
            cv2.polylines(img, [points], isClosed=True, color=(0, 255, 0), thickness=2)
        elif roi["shape"] == "circle":
            cv2.circle(img, roi["center"], roi["radius"], (0, 255, 0), 2)
        elif roi["shape"] == "rectangle":
            cv2.rectangle(img, roi["start"], roi["end"], (0, 255, 0), 2)

def set_mode(new_mode):
    global mode
    print(f"Mode set to {new_mode}")
    mode = new_mode

if __name__ == "__main__":
    main()
