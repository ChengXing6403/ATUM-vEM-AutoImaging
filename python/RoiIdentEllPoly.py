#############################################################
# Rectangle ROI and autofocus-region selector.
# -----------------------------------------------------------
# Humza Iqbal
# Started: November 15, 2024
#############################################################

from fix_imports import *
import RhDmsUtils as Rh

import copy
import json
import sys

import cv2
import grpc
import numpy as np


G_CLIENT_ID = Rh.GenerateNewClientId()

# One imaging rectangle and, when requested, one autofocus rectangle share the
# same window.  Keeping the state here also preserves the module's legacy API.
mode = "rectangle"
selected_rois = []
selected_shape = None
selected_shapes = []
drawing = False
rectangle_start = None
draw_preview = None
transform_state = None
img_center = (0.0, 0.0)
ui_message = ""

COLLECT_AUTOFOCUS = False
LOCK_IMAGING_ROI = False

DRAW_COLOUR = (0, 255, 0)
AF_COLOUR = (0, 255, 255)
SELECT_COLOUR = (0, 0, 255)
LABEL_FONT_SCALE = 0.4
LABEL_TEXT_THICKNESS = 1
SHAPE_THICKNESS = 2
HANDLE_RADIUS = 5
MIN_RECT_SIZE_PX = 6.0
SIDEBAR_W = 320
OVERVIEW_FOV_UM = None
SCREEN_W, SCREEN_H = 0, 0
WINDOW_NAME = "Select imaging and autofocus regions"


def main():
    if len(sys.argv) != 2:
        print("Usage: script.py <input1>")
        sys.exit(1)

    try:
        acquisition_id = sys.argv[1]
        with Rh.Open_gRPC_connection_to_DMS() as dms_channel:
            dms_stub = Rh.RhodiumDataModel_grpc.ModelManagementStub(dms_channel)
            rois, scaling_factors, _ = displayAcquisition_ROI(
                acquisition_id, dms_stub, G_CLIENT_ID, "Overview", 0, None
            )
            json_output = []
            Normalize_Scale(json_output, rois, scaling_factors)
            print(json.dumps(json_output, indent=4))
    except grpc.RpcError as exc:
        Rh.handle_gRPC_error(exc)


def Normalize_Scale(json_output, rois, scaling_factors):
    """Convert displayed imaging rectangles to normalized overview geometry."""
    sx, sy = scaling_factors
    for roi in rois:
        if roi.get("shape") != "rectangle" or roi.get("role", "imaging") != "imaging":
            continue
        width, height = rectangle_size(roi)
        json_output.append({
            "Rectangle": {
                "Offset": {
                    "X": {"Value": float(roi["center"][0]) * sx - img_center[0], "Unit": "px"},
                    "Y": {"Value": -(float(roi["center"][1]) * sy - img_center[1]), "Unit": "px"},
                },
                "Width": {"Value": width * sx, "Unit": "px"},
                "Height": {"Value": height * sy, "Unit": "px"},
                "Rotation": {
                    "Value": float(roi.get("rotation_angle", 0.0)) % 360.0,
                    "Unit": "deg",
                },
            }
        })


def autofocus_profile_from_rois(imaging_roi, autofocus_roi):
    """Return AF geometry as fractions in the imaging ROI's rotated local frame."""
    if imaging_roi is None or autofocus_roi is None:
        return None
    main_w, main_h = rectangle_size(imaging_roi)
    af_w, af_h = rectangle_size(autofocus_roi)
    if min(main_w, main_h, af_w, af_h) <= 0:
        return None

    local_x, local_y_screen = screen_point_to_local(
        imaging_roi, autofocus_roi["center"][0], autofocus_roi["center"][1]
    )
    return {
        "version": 1,
        "roi_index": 0,
        "coordinate_system": "roi_local_fraction_y_up",
        "offset_x_fraction": float(local_x / main_w),
        "offset_y_fraction": float(-local_y_screen / main_h),
        "width_fraction": float(af_w / main_w),
        "height_fraction": float(af_h / main_h),
        "reference_roi_size_px": [int(round(main_w)), int(round(main_h))],
    }


def displayAcquisition_ROI(
    acquisitionId,
    dms_stub,
    clientId,
    name,
    testing,
    img_N,
    overview_fov_um=None,
    collect_autofocus=False,
    initial_rois=None,
    lock_imaging_roi=False,
):
    """Display the combined rectangle selector and return its chosen regions."""
    global img_center, OVERVIEW_FOV_UM, SCREEN_W, SCREEN_H
    global COLLECT_AUTOFOCUS, LOCK_IMAGING_ROI, mode, ui_message
    global selected_shape, drawing, draw_preview, transform_state

    OVERVIEW_FOV_UM = overview_fov_um
    COLLECT_AUTOFOCUS = bool(collect_autofocus)
    LOCK_IMAGING_ROI = bool(lock_imaging_roi)
    selected_rois.clear()
    selected_shapes.clear()
    if initial_rois:
        selected_rois.extend(copy.deepcopy(initial_rois))
    selected_shape = None
    drawing = False
    draw_preview = None
    transform_state = None

    if testing == 0:
        buffer = Rh.GetAquisitionAsImageBuffer(
            acquisitionId=acquisitionId, dms_stub=dms_stub, clientId=clientId
        )
        if buffer is None:
            empty = ([], (1.0, 1.0), None)
            return (*empty, None) if COLLECT_AUTOFOCUS else empty
        image = np.asarray(buffer)
    elif testing == 1:
        image = img_N
    else:
        empty = ([], (1.0, 1.0), None)
        return (*empty, None) if COLLECT_AUTOFOCUS else empty

    if image is None or not hasattr(image, "shape") or image.size == 0:
        empty = ([], (1.0, 1.0), image)
        return (*empty, None) if COLLECT_AUTOFOCUS else empty

    img_cv = np.asarray(image)
    if img_cv.ndim == 2:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2BGR)
    elif img_cv.ndim == 3 and img_cv.shape[2] == 1:
        img_cv = cv2.cvtColor(img_cv[:, :, 0], cv2.COLOR_GRAY2BGR)

    img_center = (0.5, 0.5)
    resized = resize_image_to_screen(img_cv)
    SCREEN_H, SCREEN_W = resized.shape[:2]
    scaling_factors = (1.0 / SCREEN_W, 1.0 / SCREEN_H)

    if COLLECT_AUTOFOCUS and get_role_roi("imaging") is not None:
        mode = "autofocus"
        ui_message = "Draw the autofocus region (yellow), then press Q to confirm."
    else:
        mode = "rectangle"
        ui_message = "Draw the imaging ROI (green)."

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except (AttributeError, cv2.error):
        pass
    cv2.setMouseCallback(WINDOW_NAME, draw_shape, param=resized)
    while True:
        frame = resized.copy()
        draw_all_shapes(frame)
        canvas = create_canvas_with_sidebar(frame)
        draw_sidebar(canvas)
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord("b"), ord("B")):
            if LOCK_IMAGING_ROI:
                ui_message = "The matched imaging ROI is locked; draw AF with A."
            else:
                set_mode("rectangle")
        elif key in (ord("a"), ord("A")) and COLLECT_AUTOFOCUS:
            if get_role_roi("imaging") is None:
                ui_message = "Draw the imaging ROI first with B."
            else:
                set_mode("autofocus")
        elif key in (ord("m"), ord("M")):
            set_mode("move")
        elif key in (ord("r"), ord("R")):
            set_mode("rotate")
        elif key in (ord("x"), ord("X")):
            set_mode("resize")
        elif key in (ord("d"), ord("D")):
            set_mode("delete")
        elif key in (ord("w"), ord("W")):
            reset_shapes(keep_locked=LOCK_IMAGING_ROI)
        elif key in (ord("q"), ord("Q"), 13):
            if get_role_roi("imaging") is None:
                ui_message = "Cannot confirm: draw an imaging ROI with B."
                continue
            if COLLECT_AUTOFOCUS and get_role_roi("autofocus") is None:
                ui_message = "Cannot confirm: draw an autofocus region with A."
                continue
            break

    try:
        cv2.destroyWindow(WINDOW_NAME)
    except cv2.error:
        pass

    imaging_rois = [r for r in selected_rois if r.get("role", "imaging") == "imaging"]
    result = (imaging_rois, scaling_factors, image)
    return (*result, get_role_roi("autofocus")) if COLLECT_AUTOFOCUS else result


def resize_image_to_screen(img):
    scale = min(1.0, int(920 * 0.8) / img.shape[0], 1400 / img.shape[1])
    if scale >= 1.0:
        return img.copy()
    return cv2.resize(
        img,
        (max(1, int(round(img.shape[1] * scale))), max(1, int(round(img.shape[0] * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def rectangle_size(roi):
    return (
        abs(float(roi["end"][0]) - float(roi["start"][0])),
        abs(float(roi["end"][1]) - float(roi["start"][1])),
    )


def update_rectangle_size(roi, width, height):
    width = max(MIN_RECT_SIZE_PX, float(width))
    height = max(MIN_RECT_SIZE_PX, float(height))
    cx, cy = [float(v) for v in roi["center"]]
    roi["start"] = (cx - width / 2.0, cy - height / 2.0)
    roi["end"] = (cx + width / 2.0, cy + height / 2.0)
    roi["points"] = [
        (-width / 2.0, -height / 2.0),
        (-width / 2.0, height / 2.0),
        (width / 2.0, height / 2.0),
        (width / 2.0, -height / 2.0),
    ]


def make_rectangle(center, width, height, rotation_angle=0.0, role="imaging"):
    roi = {
        "shape": "rectangle",
        "role": role,
        "center": (float(center[0]), float(center[1])),
        "start": (0.0, 0.0),
        "end": (0.0, 0.0),
        "points": [],
        "rotation_angle": float(rotation_angle) % 360.0,
    }
    update_rectangle_size(roi, width, height)
    return roi


def get_role_roi(role):
    for roi in selected_rois:
        if roi.get("role", "imaging") == role:
            return roi
    return None


def replace_role_roi(role, roi):
    global selected_rois
    selected_rois = [r for r in selected_rois if r.get("role", "imaging") != role]
    selected_rois.append(roi)


def rotate_point_around_center(point, angle):
    px, py = point
    s, c = np.sin(angle), np.cos(angle)
    return px * c - py * s, px * s + py * c


def adjust_angle(angle):
    return (-float(angle)) % 360.0


def screen_point_to_local(roi, x, y):
    delta = (float(x) - float(roi["center"][0]), float(y) - float(roi["center"][1]))
    return rotate_point_around_center(delta, np.deg2rad(float(roi["rotation_angle"])))


def local_point_to_screen(roi, local_x, local_y):
    dx, dy = rotate_point_around_center(
        (local_x, local_y), np.deg2rad(adjust_angle(roi["rotation_angle"]))
    )
    return float(roi["center"][0]) + dx, float(roi["center"][1]) + dy


def constrain_autofocus_to_imaging(autofocus_roi):
    """Keep AF size and centre inside the imaging rectangle's rotated axes."""
    imaging_roi = get_role_roi("imaging")
    if imaging_roi is None or autofocus_roi is None:
        return
    main_w, main_h = rectangle_size(imaging_roi)
    af_w, af_h = rectangle_size(autofocus_roi)
    af_w = min(main_w, af_w)
    af_h = min(main_h, af_h)
    local_x, local_y = screen_point_to_local(
        imaging_roi, autofocus_roi["center"][0], autofocus_roi["center"][1]
    )
    local_x = float(np.clip(local_x, -0.5 * (main_w - af_w), 0.5 * (main_w - af_w)))
    local_y = float(np.clip(local_y, -0.5 * (main_h - af_h), 0.5 * (main_h - af_h)))
    autofocus_roi["center"] = local_point_to_screen(imaging_roi, local_x, local_y)
    autofocus_roi["rotation_angle"] = float(imaging_roi["rotation_angle"])
    update_rectangle_size(autofocus_roi, af_w, af_h)


def _rect_rotated_screen_pts(roi):
    return [local_point_to_screen(roi, point[0], point[1]) for point in roi["points"]]


def select_shape(x, y):
    for roi in reversed(selected_rois):
        polygon = np.asarray(_rect_rotated_screen_pts(roi), dtype=np.float32)
        if cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0:
            return "rectangle", roi
    return None


def shape_is_editable(shape):
    return shape is not None and not (
        LOCK_IMAGING_ROI and shape[1].get("role", "imaging") == "imaging"
    )


def set_mode(new_mode):
    global mode, selected_shape, drawing, draw_preview, transform_state, ui_message
    mode = new_mode
    selected_shape = None
    drawing = False
    draw_preview = None
    transform_state = None
    ui_message = {
        "rectangle": "Draw/replace imaging ROI.",
        "autofocus": "Draw/replace autofocus region.",
        "move": "Drag a rectangle to move it.",
        "rotate": "Drag the imaging ROI to rotate it; AF follows.",
        "resize": "Drag inside a rectangle to stretch it in its rotated axes.",
        "delete": "Click a rectangle to delete it.",
    }.get(new_mode, "")


def draw_shape(event, x, y, flags, param):
    if x >= SCREEN_W:
        return
    if mode in ("rectangle", "autofocus"):
        handle_rectangle_draw(event, x, y)
    elif mode == "move":
        handle_move(event, x, y)
    elif mode == "rotate":
        handle_rotation(event, x, y)
    elif mode == "resize":
        handle_resize(event, x, y)
    elif mode == "delete" and event == cv2.EVENT_LBUTTONDOWN:
        delete_shape_at(x, y)

    frame = param.copy()
    draw_all_shapes(frame)
    canvas = create_canvas_with_sidebar(frame)
    draw_sidebar(canvas)
    cv2.imshow(WINDOW_NAME, canvas)


def handle_rectangle_draw(event, x, y):
    global rectangle_start, drawing, draw_preview, ui_message, selected_rois
    role = "autofocus" if mode == "autofocus" else "imaging"
    main_roi = get_role_roi("imaging")
    if role == "autofocus" and main_roi is None:
        ui_message = "Draw the imaging ROI first with B."
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        rectangle_start = (float(x), float(y))
        drawing = True
    elif event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and drawing:
        if role == "imaging":
            x1, y1 = rectangle_start
            raw_width = abs(x - x1)
            raw_height = abs(y - y1)
            preview = make_rectangle(
                ((x1 + x) / 2.0, (y1 + y) / 2.0), raw_width, raw_height, 0.0, role
            )
        else:
            start_local = screen_point_to_local(main_roi, *rectangle_start)
            end_local = screen_point_to_local(main_roi, x, y)
            local_center = (
                (start_local[0] + end_local[0]) / 2.0,
                (start_local[1] + end_local[1]) / 2.0,
            )
            raw_width = abs(end_local[0] - start_local[0])
            raw_height = abs(end_local[1] - start_local[1])
            preview = make_rectangle(
                local_point_to_screen(main_roi, *local_center),
                raw_width,
                raw_height,
                main_roi["rotation_angle"],
                role,
            )
            constrain_autofocus_to_imaging(preview)
        draw_preview = preview
        if event == cv2.EVENT_LBUTTONUP:
            drawing = False
            if min(raw_width, raw_height) < MIN_RECT_SIZE_PX:
                draw_preview = None
                ui_message = "Rectangle was too small; drag a larger box."
                return
            if role == "imaging":
                selected_rois = [r for r in selected_rois if r.get("role") != "autofocus"]
            replace_role_roi(role, preview)
            draw_preview = None
            ui_message = (
                "Imaging ROI set. Press A to draw autofocus."
                if role == "imaging" and COLLECT_AUTOFOCUS
                else f"{role.capitalize()} rectangle set."
            )


def _dependent_af_snapshot(main_roi):
    af_roi = get_role_roi("autofocus")
    if af_roi is None:
        return None
    main_w, main_h = rectangle_size(main_roi)
    af_w, af_h = rectangle_size(af_roi)
    return {
        "roi": af_roi,
        "local": screen_point_to_local(main_roi, *af_roi["center"]),
        "center": tuple(af_roi["center"]),
        "rotation": float(af_roi["rotation_angle"]),
        "main_width": main_w,
        "main_height": main_h,
        "width_fraction": af_w / main_w,
        "height_fraction": af_h / main_h,
    }


def handle_move(event, x, y):
    global selected_shape, transform_state
    if event == cv2.EVENT_LBUTTONDOWN:
        shape = select_shape(x, y)
        if not shape_is_editable(shape):
            return
        selected_shape = shape
        roi = shape[1]
        transform_state = {
            "mouse": (float(x), float(y)),
            "center": tuple(roi["center"]),
            "dependent_af": _dependent_af_snapshot(roi) if roi.get("role") == "imaging" else None,
        }
    elif event == cv2.EVENT_MOUSEMOVE and selected_shape and transform_state:
        roi = selected_shape[1]
        dx = float(x) - transform_state["mouse"][0]
        dy = float(y) - transform_state["mouse"][1]
        roi["center"] = (transform_state["center"][0] + dx, transform_state["center"][1] + dy)
        if roi.get("role") == "autofocus":
            constrain_autofocus_to_imaging(roi)
        dependent = transform_state.get("dependent_af")
        if dependent:
            dependent["roi"]["center"] = (
                dependent["center"][0] + dx,
                dependent["center"][1] + dy,
            )
    elif event == cv2.EVENT_LBUTTONUP:
        selected_shape = None
        transform_state = None


def handle_rotation(event, x, y):
    global selected_shape, transform_state, ui_message
    if event == cv2.EVENT_LBUTTONDOWN:
        shape = select_shape(x, y)
        if not shape_is_editable(shape):
            return
        if shape[1].get("role") == "autofocus":
            ui_message = "Autofocus rotation follows the imaging ROI. Rotate the green ROI."
            return
        selected_shape = shape
        roi = shape[1]
        transform_state = {
            "pointer_angle": np.degrees(np.arctan2(-(y - roi["center"][1]), x - roi["center"][0])),
            "rotation": float(roi["rotation_angle"]),
            "dependent_af": _dependent_af_snapshot(roi),
        }
    elif event == cv2.EVENT_MOUSEMOVE and selected_shape and transform_state:
        roi = selected_shape[1]
        current = np.degrees(np.arctan2(-(y - roi["center"][1]), x - roi["center"][0]))
        delta = current - transform_state["pointer_angle"]
        roi["rotation_angle"] = (transform_state["rotation"] + delta) % 360.0
        dependent = transform_state.get("dependent_af")
        if dependent:
            dependent["roi"]["center"] = local_point_to_screen(roi, *dependent["local"])
            dependent["roi"]["rotation_angle"] = (dependent["rotation"] + delta) % 360.0
    elif event == cv2.EVENT_LBUTTONUP:
        selected_shape = None
        transform_state = None


def handle_resize(event, x, y):
    global selected_shape, transform_state
    if event == cv2.EVENT_LBUTTONDOWN:
        shape = select_shape(x, y)
        if not shape_is_editable(shape):
            return
        selected_shape = shape
        roi = shape[1]
        transform_state = {
            "dependent_af": _dependent_af_snapshot(roi) if roi.get("role") == "imaging" else None,
        }
    elif event == cv2.EVENT_MOUSEMOVE and selected_shape:
        roi = selected_shape[1]
        local_x, local_y = screen_point_to_local(roi, x, y)
        update_rectangle_size(roi, 2.0 * abs(local_x), 2.0 * abs(local_y))
        if roi.get("role") == "autofocus":
            constrain_autofocus_to_imaging(roi)
        dependent = transform_state.get("dependent_af") if transform_state else None
        if dependent:
            main_w, main_h = rectangle_size(roi)
            fx = dependent["local"][0] / max(1e-9, dependent["main_width"])
            fy = dependent["local"][1] / max(1e-9, dependent["main_height"])
            dependent["roi"]["center"] = local_point_to_screen(roi, fx * main_w, fy * main_h)
            update_rectangle_size(
                dependent["roi"],
                dependent["width_fraction"] * main_w,
                dependent["height_fraction"] * main_h,
            )
            dependent["roi"]["rotation_angle"] = roi["rotation_angle"]
    elif event == cv2.EVENT_LBUTTONUP:
        selected_shape = None
        transform_state = None


def delete_shape_at(x, y):
    global selected_rois, selected_shape, ui_message
    shape = select_shape(x, y)
    if shape is None:
        return
    roi = shape[1]
    role = roi.get("role", "imaging")
    if LOCK_IMAGING_ROI and role == "imaging":
        ui_message = "The matched imaging ROI is locked in this AF-only selection."
        return
    selected_rois = [r for r in selected_rois if r is not roi]
    if role == "imaging":
        selected_rois = [r for r in selected_rois if r.get("role") != "autofocus"]
    selected_shape = None
    ui_message = f"Deleted {role} rectangle."


def delete_shapes():
    """Compatibility helper for callers that populate ``selected_shapes``."""
    global selected_rois, selected_shape
    deleted_main = any(s[1].get("role", "imaging") == "imaging" for s in selected_shapes)
    targets = {id(s[1]) for s in selected_shapes}
    selected_rois = [r for r in selected_rois if id(r) not in targets]
    if deleted_main:
        selected_rois = [r for r in selected_rois if r.get("role") != "autofocus"]
    selected_shapes.clear()
    selected_shape = None


def reset_shapes(keep_locked=False):
    global selected_rois, selected_shape, drawing, draw_preview, transform_state, ui_message
    if keep_locked:
        selected_rois = [r for r in selected_rois if r.get("role", "imaging") == "imaging"]
        ui_message = "Autofocus region cleared; draw it again with A."
    else:
        selected_rois.clear()
        ui_message = "All rectangles cleared; draw the imaging ROI with B."
    selected_shapes.clear()
    selected_shape = None
    drawing = False
    draw_preview = None
    transform_state = None


def _aabb_from_pts(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (int(min(xs)), int(min(ys))), (int(max(xs)), int(max(ys)))


def _draw_size_label(img, top_left, bottom_right, size_px):
    width, height = [abs(float(v)) for v in size_px]
    if OVERVIEW_FOV_UM is not None and SCREEN_W > 0 and SCREEN_H > 0:
        label = (
            f"{width / SCREEN_W * float(OVERVIEW_FOV_UM):.1f}x"
            f"{height / SCREEN_H * float(OVERVIEW_FOV_UM):.1f} um"
        )
    else:
        label = f"{width:.0f}x{height:.0f} px"
    pad = 4
    (text_w, text_h), _ = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, LABEL_TEXT_THICKNESS
    )
    tx = int(min(top_left[0], bottom_right[0]))
    ty = max(text_h + pad, int(min(top_left[1], bottom_right[1])) - pad)
    cv2.rectangle(img, (tx, ty - text_h - 2 * pad), (tx + text_w + 2 * pad, ty + pad), (0, 0, 0), -1)
    cv2.putText(
        img, label, (tx + pad, ty), cv2.FONT_HERSHEY_SIMPLEX,
        LABEL_FONT_SCALE, (255, 255, 255), LABEL_TEXT_THICKNESS, cv2.LINE_AA
    )


def draw_one_rectangle(img, roi, selected=False):
    role = roi.get("role", "imaging")
    color = SELECT_COLOUR if selected else (AF_COLOUR if role == "autofocus" else DRAW_COLOUR)
    points = _rect_rotated_screen_pts(roi)
    cv2.polylines(
        img, [np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))],
        isClosed=True, color=color, thickness=SHAPE_THICKNESS
    )
    top_left, bottom_right = _aabb_from_pts(points)
    _draw_size_label(img, top_left, bottom_right, rectangle_size(roi))
    cv2.putText(
        img,
        "AUTOFOCUS" if role == "autofocus" else "IMAGING ROI",
        (top_left[0], min(SCREEN_H - 5, bottom_right[1] + 18)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
    )
    if mode == "resize" and not (LOCK_IMAGING_ROI and role == "imaging"):
        for px, py in points:
            cv2.rectangle(
                img,
                (int(px) - HANDLE_RADIUS, int(py) - HANDLE_RADIUS),
                (int(px) + HANDLE_RADIUS, int(py) + HANDLE_RADIUS),
                color,
                -1,
            )


def draw_all_shapes(img):
    for roi in selected_rois:
        draw_one_rectangle(img, roi, selected_shape is not None and selected_shape[1] is roi)
    if draw_preview is not None:
        draw_one_rectangle(img, draw_preview)


def create_canvas_with_sidebar(img):
    height, width = img.shape[:2]
    canvas = np.zeros((height, width + SIDEBAR_W, 3), dtype=np.uint8)
    canvas[:, :width] = img
    canvas[:, width:] = (50, 50, 50)
    return canvas


def draw_sidebar(canvas):
    height, width = canvas.shape[:2]
    x0 = width - SIDEBAR_W + 12
    lines = [
        "Rectangle selector", "", "B - Draw imaging ROI", "A - Draw autofocus ROI",
        "M - Move", "R - Rotate imaging ROI", "X - Stretch / resize",
        "D - Delete by click", "W - Clear", "Q / Enter - Confirm", "",
        "Green: imaging ROI", "Yellow: autofocus ROI", "Red: active edit", "",
        f"Mode: {mode}",
    ]
    for index, text in enumerate(lines):
        cv2.putText(
            canvas, text, (x0, 22 + index * 22), cv2.FONT_HERSHEY_SIMPLEX,
            0.52, (255, 255, 255), 1, cv2.LINE_AA,
        )

    words = ui_message.split()
    rows, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > 35:
            rows.append(current)
            current = word
        else:
            current = candidate
    if current:
        rows.append(current)
    y = max(22 + len(lines) * 22, height - 22 * (len(rows) + 1))
    for row in rows:
        cv2.putText(
            canvas, row, (x0, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (0, 220, 255), 1, cv2.LINE_AA,
        )
        y += 22


if __name__ == "__main__":
    main()
