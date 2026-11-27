import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from tkinter import simpledialog
from PIL import Image, ImageTk
import os
import json
from datetime import datetime
import cv2
import numpy as np
import re
import subprocess
import sys
import tifffile

from project_management import (
    ACQUISITION_STITCH_DEFAULTS,
    STITCH_DEFAULTS_VERSION,
    ProjectManager,
    apply_acquisition_stitch_defaults,
    rollback_candidates,
    rollback_from_section,
)

ORCHESTRATION_LOG = r"C:\ProgramData\Fibics\Rhodium\logs\Rh.OrchestrationManager.log"


def atlas_tuning_service_error(log_path=ORCHESTRATION_LOG, tail_bytes=2_000_000):
    """
    Describe an Atlas AutoFocus/AutoStig service left in its Error state, or "".
    Rhodium only calls the controller back on Finished states, so a granule that ends in
    Error (e.g. after an AtlasEngine access violation) stalls the run with no callback,
    and every later request to that service is silently ignored until Atlas is restarted.
    """
    try:
        with open(log_path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - tail_bytes))
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    states = list(re.finditer(r"Granule (RhOrcAutofocus|RhOrcAutostig) state changed from \w+ to (\w+)", text))
    if not states or states[-1].group(2) != "Error":
        return ""
    name = "AutoFocus" if states[-1].group(1) == "RhOrcAutofocus" else "AutoStig"
    crashed = "Access violation" in text[max(0, states[-1].start() - 20000):]
    return (
        f"Atlas's {name} service is in an error state"
        + (" after an Atlas Engine access violation (crash)" if crashed else "")
    )


PROJECT_MANAGER = ProjectManager()
ACTIVE_PROJECT = PROJECT_MANAGER.active()


def configure_project_paths(project):
    """Keep the legacy monitor methods on one shared project path mapping."""
    global ACTIVE_PROJECT, BASE, overview_folder, acquired_folder, match_folder
    global bbox_folder, meta_folder, qa_folder, stitched_folder, params_path
    global stig_counter_path, skip_counter_path, shutdown_pending_path
    global stage_position_path, tile_state_path, pre_overview_reposition_state_path
    global autofocus_region_path, section_context_path
    ACTIVE_PROJECT = project.ensure()
    BASE = str(ACTIVE_PROJECT.root)
    overview_folder = str(ACTIVE_PROJECT.overview)
    acquired_folder = str(ACTIVE_PROJECT.acquired)
    match_folder = str(ACTIVE_PROJECT.matches)
    bbox_folder = str(ACTIVE_PROJECT.bboxes)
    meta_folder = str(ACTIVE_PROJECT.metadata)
    qa_folder = str(ACTIVE_PROJECT.qa)
    stitched_folder = str(ACTIVE_PROJECT.stitched)
    params_path = str(ACTIVE_PROJECT.params)
    stig_counter_path = str(ACTIVE_PROJECT.state_file("stig_counter.txt"))
    skip_counter_path = str(ACTIVE_PROJECT.state_file("skip_counter.txt"))
    shutdown_pending_path = str(ACTIVE_PROJECT.state_file("shutdown_pending.txt"))
    stage_position_path = str(ACTIVE_PROJECT.state_file("last_stage_position.json"))
    tile_state_path = str(ACTIVE_PROJECT.state_file("tile_state.json"))
    pre_overview_reposition_state_path = str(
        ACTIVE_PROJECT.state_file("pre_overview_reposition_state.json")
    )
    autofocus_region_path = str(ACTIVE_PROJECT.state_file("autofocus_region.json"))
    section_context_path = str(ACTIVE_PROJECT.state_file("section_context.json"))


configure_project_paths(ACTIVE_PROJECT)


def load_display_rgb(image_path, max_source_dimension=1800):
    """Load a monitor preview without materializing a huge BigTIFF in RAM."""
    extension = os.path.splitext(str(image_path))[1].lower()
    if extension in (".tif", ".tiff"):
        try:
            source = tifffile.memmap(image_path)
            if source.ndim not in (2, 3):
                raise ValueError(f"Unsupported TIFF shape: {source.shape}")
            stride = max(
                1,
                int(np.ceil(max(source.shape[:2]) / max(1, int(max_source_dimension)))),
            )
            image = np.asarray(source[::stride, ::stride]).copy()
            del source
        except (OSError, ValueError, tifffile.TiffFileError):
            # OpenCV-written compressed TIFFs may not be memory-mappable; they
            # are the smaller overview/QA products, so a normal read is safe.
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError("Neither tifffile nor OpenCV could read the TIFF")
    else:
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("OpenCV could not read the selected image")

    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    raise ValueError(f"Unsupported image channel count: {image.shape}")

# --- UI Class ---
class PersistentMonitorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Microscope Persistent Monitor")
        self.root.geometry("1600x950")

        self.current_section = 1
        self.display_modes = ["overview", "bbox", "match", "af_qa", "acquired", "stitched"]
        self.display_mode = tk.StringVar(value=self.display_modes[0])
        self.image_label = None

        self.params = self.load_params()
        self.section_count = self.detect_sections()
        self.entries = {}  # For param inputs
        self.use_pyramids_var = tk.BooleanVar()
        self.use_clahe_var = tk.BooleanVar()
        self.use_blur_var = tk.BooleanVar()
        self.translation_rotation_only_var = tk.BooleanVar()
        self.row_flip_180_var = tk.BooleanVar()
        self.auto_row_flip_var = tk.BooleanVar()
        self.enable_stitching_var = tk.BooleanVar()
        self.background_stitching_var = tk.BooleanVar()
        self.stitch_match_qa_var = tk.BooleanVar()
        self.stitch_mask_qa_var = tk.BooleanVar()
        self.setup_ui()

        self.root.bind("<Up>", self.cycle_display_mode_up)
        self.root.bind("<Down>", self.cycle_display_mode_down)
        self.root.bind("<Left>", self.cycle_section_left)
        self.root.bind("<Right>", self.cycle_section_right)
        self.root.after(2000, self.check_instrument_watchdog)

    def check_instrument_watchdog(self):
        """Warn when Atlas has not returned from an AutoFocus/AutoStig command."""
        message = ""
        try:
            path = ACTIVE_PROJECT.state_file("pending_instrument_command.json")
            pending = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if pending.get("active"):
                waited_s = (datetime.now() - datetime.fromisoformat(pending["issued_at"])).total_seconds()
                limit_s = 60.0 * float(self.params.get("instrument_callback_warn_minutes", 3.0))
                if waited_s >= limit_s:
                    service_error = atlas_tuning_service_error()
                    if service_error:
                        message = (
                            f"Atlas has not returned from {pending['operation']} on section "
                            f"{pending['section_number']} for {waited_s / 60.0:.0f} min. {service_error}: "
                            "the step will never finish. Stop the run, close Atlas 5 completely "
                            "(check AtlasEngine.exe is gone), restart it, then restart the sequence; "
                            "the section is redone automatically."
                        )
                    else:
                        message = (
                            f"Atlas has not returned from {pending['operation']} on section "
                            f"{pending['section_number']} for {waited_s / 60.0:.0f} min (normally under "
                            "30 s): it is probably hung. Abort that step in Atlas, or restart the "
                            "sequence; the section is redone automatically."
                        )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        focus_message = ""
        try:
            alert_path = ACTIVE_PROJECT.state_file("focus_alert.json")
            alert = json.loads(alert_path.read_text(encoding="utf-8")) if alert_path.exists() else {}
            age_s = (datetime.now() - datetime.fromisoformat(alert["created"])).total_seconds()
            if alert.get("active") and age_s < 2 * 3600:
                focus_message = alert["message"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        if message:
            self.watchdog_label.config(text=message, bg="#b00020", fg="white")
        elif focus_message:
            self.watchdog_label.config(text=focus_message, bg="#f2a900", fg="black")
        else:
            self.watchdog_label.config(text="", bg=self.watchdog_default_bg)
        self.root.after(15000, self.check_instrument_watchdog)

    def refresh_data(self):
        self.section_count = self.detect_sections()
        last_selectable = max(1, self.section_count)
        self.section_slider.config(to=last_selectable)
        self.current_section = min(max(1, self.current_section), last_selectable)

        self.section_slider.set(self.current_section)
        self.render_image()

    def detect_sections(self):
        if not os.path.isdir(overview_folder):
            return 0
        section_numbers = []
        for filename in os.listdir(overview_folder):
            match = re.match(r"^overview_(\d+)\.(?:png|jpg|jpeg|tif|tiff)$", filename, re.IGNORECASE)
            if match:
                section_numbers.append(int(match.group(1)))
        return max(section_numbers, default=0)

    def load_params(self):
        # Provide defaults for all ROIUI + old params
        defaults = {
            "overview_fov": 100,
            "overview_pixelcount": 4000,
            "overview_dwell": 4,
            "roi_fov": 100,
            "roi_pixelcount": 10000,
            "roi_dwell": 4,
            "buffer_width_percentage": 20,
            "use_pyramids": False,
            "pyramid_levels": 3,          # >= 1
            "pyramid_margin_frac": 0.15,  # 0.0–0.5 is typical
            "matcher_ratio": 0.75,        # Lowe's ratio for KNN (0.6–0.9 typical)
            "sift_edgeThreshold": 10,
            "sift_sigma": 1.6,
            "sift_contrastThreshold": 0.04,
            "sift_nOctaveLayers": 3,
            # Also keep old params keys for backward compatibility
            "FOV": 100,
            "edgeThreshold": 1000,
            "contrastThreshold": 0.04,
            "sigma": 1.6,
            "af_max_attempts": 3,
            "af_half_range": 1e-5,
            "af_step": 3e-6,
            "feature_detector": "FAST_BRIEF",  # ["FAST_BRIEF","FAST_BRISK","SIFT"]
            "use_clahe": False,
            "clahe_clip": 2.0,
            "clahe_grid_x": 8,
            "clahe_grid_y": 8,
            "use_blur": False,
            "blur_kernel": 5,
            # Auto-Stig
            "stig_every_n": 3,        # run AS every n sections
            "as_max_attempts": 2,
            "as_convergence": 1e-6,   # meters
            "as_step": 1e-6,          # meters
            "max_lookback_sections": 3,
            "max_skip_sections": 3,
            "mosaic_split_x": 1,
            "mosaic_split_y": 1,
            "mosaic_overlap_x_percent": 10.0,
            "mosaic_overlap_y_percent": 10.0,
            "stage_position_tolerance_um": 2.0,
            "autofocus_policy": "external_overview_only",
            "autofocus_roi_margin_um": 0.0,
            "translation_rotation_only": False,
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
            "overview_polarity": "auto",
            "overview_polarity_min_confidence": 0.1,
            "tile_polarity_min_correlation": 0.5,
            "tile_polarity_min_margin": 0.15,
            "tile_polarity_work_um_per_px": 0.5,
            "beam_on_at_section_start": True,
            "beam_on_target_value": "On",
            "reference_override_for_section": 0,
            "reference_override_section": 0,
            "matching_mode": "roi_template",
            "full_overview_scale": 0.5,
            "max_match_features": 50000,
            "bf_max_features": 12000,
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
        }
        if not os.path.exists(params_path):
            return defaults
        try:
            with open(params_path, "r") as f:
                loaded = json.load(f)
        except (OSError, ValueError, TypeError) as exc:
            messagebox.showwarning(
                "Parameters",
                f"Could not read project parameters; defaults will be used.\n\n{exc}",
            )
            return defaults
        apply_acquisition_stitch_defaults(loaded)
        for k, v in defaults.items():
            if k not in loaded:
                loaded[k] = v
        return loaded

    def save_params(self):
        try:
            # Update params from entries
            for key, entry in self.entries.items():
                val = entry.get()
                if val == "":
                    continue
                # Determine if float or int
                if '.' in val or 'e' in val.lower():
                    self.params[key] = float(val)
                else:
                    self.params[key] = int(val)

            # Update booleans & dropdowns
            self.params["use_pyramids"] = self.use_pyramids_var.get()
            self.params["use_clahe"] = self.use_clahe_var.get()
            self.params["use_blur"] = self.use_blur_var.get()
            self.params["feature_detector"] = self.feature_detector_var.get()
            self.params["translation_rotation_only"] = self.translation_rotation_only_var.get()
            self.params["row_flip_180"] = self.row_flip_180_var.get()
            self.params["auto_row_flip"] = self.auto_row_flip_var.get()
            self.params["matching_mode"] = self.matching_mode_var.get()
            self.params["overview_polarity"] = self.overview_polarity_var.get()
            self.params["autofocus_policy"] = self.autofocus_policy_var.get()
            self.params["enable_stitching"] = self.enable_stitching_var.get()
            self.params["stitch_in_background"] = self.background_stitching_var.get()
            self.params["stitch_blend"] = self.stitch_blend_var.get()
            self.params["stitch_registration"] = self.stitch_registration_var.get()
            self.params["stitch_overlap_search"] = self.stitch_overlap_search_var.get()
            self.params["stitch_match_qa"] = self.stitch_match_qa_var.get()
            self.params["stitch_mask_qa"] = self.stitch_mask_qa_var.get()
            if self.params["stitch_blend"] == "priority":
                self.params["stitch_overlap_search"] = "half"
                self.stitch_overlap_search_var.set("half")

            for key in ("mosaic_overlap_x_percent", "mosaic_overlap_y_percent"):
                overlap = float(self.params.get(key, 10.0))
                if overlap < 0.0 or overlap > 80.0:
                    raise ValueError(f"{key} must be between 0 and 80 percent")
            if int(self.params.get("mosaic_split_x", 0)) < 0 or int(self.params.get("mosaic_split_y", 0)) < 0:
                raise ValueError("Mosaic split counts cannot be negative")
            registration_scale = float(self.params.get("stitch_registration_scale", 0.35))
            if registration_scale <= 0.0 or registration_scale > 1.0:
                raise ValueError("stitch_registration_scale must be greater than 0 and at most 1")
            registration_ratio = float(self.params.get("stitch_registration_ratio", 0.78))
            if registration_ratio <= 0.0 or registration_ratio >= 1.0:
                raise ValueError("stitch_registration_ratio must be between 0 and 1")
            if int(self.params.get("stitch_registration_max_features", 12000)) < 2:
                raise ValueError("stitch_registration_max_features must be at least 2")
            if int(self.params.get("stitch_registration_min_matches", 8)) < 3:
                raise ValueError("stitch_registration_min_matches must be at least 3")
            if float(self.params.get("stitch_registration_inlier_threshold_px", 5.0)) <= 0:
                raise ValueError("stitch_registration_inlier_threshold_px must be positive")
            if float(self.params.get("stitch_registration_max_correction_px", 512.0)) <= 0:
                raise ValueError("stitch_registration_max_correction_px must be positive")
            if float(self.params.get("stitch_mask_inset_px", 100.0)) < 0:
                raise ValueError("stitch_mask_inset_px cannot be negative")

            os.makedirs(os.path.dirname(params_path), exist_ok=True)
            temporary_path = params_path + ".tmp"
            with open(temporary_path, "w") as f:
                json.dump(self.params, f, indent=4)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary_path, params_path)
            messagebox.showinfo("Saved", "Parameters saved successfully.")
        except ValueError as exc:
            messagebox.showerror("Invalid Input", str(exc))

    def clear_datamanagement(self):
        section = simpledialog.askinteger(
            "Rollback project",
            "Restart from section number (that section and everything later will be moved to project trash):",
            parent=self.root,
            minvalue=1,
            initialvalue=max(1, self.current_section),
        )
        if section is None:
            return
        candidates = rollback_candidates(ACTIVE_PROJECT, section)
        sample = "\n".join(f"  {path}" for path in candidates[:15])
        if len(candidates) > 15:
            sample += f"\n  ... and {len(candidates) - 15} more"
        preview = (
            f"Project: {ACTIVE_PROJECT.name}\n"
            f"Rollback is inclusive from section {section}.\n\n"
            "Overview, metadata, tiles, QA, stitch outputs/jobs, and section state at that "
            "number or later will be moved to a timestamped trash folder. This is recoverable.\n\n"
            f"Section artifacts found: {len(candidates)}\n{sample or '  (no numbered artifacts found)'}"
        )
        if not messagebox.askyesno("Confirm rollback", preview, parent=self.root):
            return
        try:
            report = rollback_from_section(ACTIVE_PROJECT, section)
            self.current_section = max(1, int(report["next_section"]) - 1)
            self.refresh_data()
            messagebox.showinfo(
                "Rollback complete",
                f"Moved {report['moved_count']} artifacts to:\n{report['trash_path']}\n\n"
                f"The next acquisition section is {report['next_section']}.",
                parent=self.root,
            )
        except Exception as exc:
            messagebox.showerror("Rollback failed", str(exc), parent=self.root)

    def project_choices(self):
        return {project.name: project for project in PROJECT_MANAGER.list_projects()}

    def refresh_project_menu(self):
        choices = self.project_choices()
        names = list(choices) or [ACTIVE_PROJECT.name]
        menu = self.project_dropdown["menu"]
        menu.delete(0, "end")
        for name in names:
            menu.add_command(label=name, command=tk._setit(self.project_var, name, self.switch_project))
        self.project_var.set(ACTIVE_PROJECT.name)

    def create_project(self):
        name = simpledialog.askstring("New project", "Project name:", parent=self.root)
        if not name:
            return
        try:
            project = PROJECT_MANAGER.create(name)
            configure_project_paths(project)
            self.project_path_var.set(f"Project: {project.root}")
            self.params = self.load_params()
            self.refresh_project_menu()
            self.apply_params_to_widgets()
            self.current_section = 1
            self.refresh_data()
            messagebox.showinfo("Project created", f"Active project:\n{project.root}", parent=self.root)
        except Exception as exc:
            messagebox.showerror("Project", str(exc), parent=self.root)

    def switch_project(self, selected_name):
        project = self.project_choices().get(selected_name)
        if project is None or project.project_id == ACTIVE_PROJECT.project_id:
            return
        try:
            project = PROJECT_MANAGER.set_active(project.project_id)
            configure_project_paths(project)
            self.project_path_var.set(f"Project: {project.root}")
            self.params = self.load_params()
            self.apply_params_to_widgets()
            self.current_section = 1
            self.refresh_data()
        except Exception as exc:
            self.project_var.set(ACTIVE_PROJECT.name)
            messagebox.showerror("Project", str(exc), parent=self.root)

    def apply_params_to_widgets(self):
        for key, entry in self.entries.items():
            entry.delete(0, tk.END)
            entry.insert(0, str(self.params.get(key, "")))
        self.use_pyramids_var.set(bool(self.params.get("use_pyramids", False)))
        self.use_clahe_var.set(bool(self.params.get("use_clahe", False)))
        self.use_blur_var.set(bool(self.params.get("use_blur", False)))
        self.translation_rotation_only_var.set(bool(self.params.get("translation_rotation_only", False)))
        self.row_flip_180_var.set(bool(self.params.get("row_flip_180", False)))
        self.auto_row_flip_var.set(bool(self.params.get("auto_row_flip", True)))
        self.enable_stitching_var.set(bool(self.params.get("enable_stitching", True)))
        self.background_stitching_var.set(bool(self.params.get("stitch_in_background", True)))
        self.stitch_match_qa_var.set(bool(self.params.get("stitch_match_qa", True)))
        self.stitch_mask_qa_var.set(bool(self.params.get("stitch_mask_qa", False)))
        self.feature_detector_var.set(self.params.get("feature_detector", "FAST_BRIEF"))
        self.matching_mode_var.set(self.params.get("matching_mode", "roi_template"))
        self.overview_polarity_var.set(self.params.get("overview_polarity", "auto"))
        self.autofocus_policy_var.set(self.params.get("autofocus_policy", "external_overview_only"))
        selected_blend = self.params.get("stitch_blend", "priority")
        self.stitch_blend_var.set(selected_blend)
        self.stitch_registration_var.set(self.params.get("stitch_registration", "sift"))
        self.stitch_overlap_search_var.set(
            "half" if selected_blend == "priority" else self.params.get("stitch_overlap_search", "half")
        )

    def reset_autofocus_region(self):
        try:
            if os.path.exists(autofocus_region_path):
                os.remove(autofocus_region_path)
            messagebox.showinfo(
                "Autofocus area",
                "The combined ROI popup will reopen for the next prepared section. "
                "The matched imaging ROI will be locked in green; draw the new autofocus "
                "region in yellow using A mode."
            )
        except OSError as e:
            messagebox.showerror("Autofocus area", f"Could not reset the saved area: {e}")

    def setup_ui(self):
        # Full-width banner for an AutoFocus/AutoStig step Atlas never returned from.
        self.watchdog_label = tk.Label(self.root, text="", anchor="w", justify="left", padx=10,
                                       wraplength=1550, font=("Segoe UI", 11, "bold"))
        self.watchdog_label.pack(side=tk.TOP, fill=tk.X)
        self.watchdog_default_bg = self.watchdog_label.cget("bg")

        # ---- Layout: Left Controls | Center Image | Right Controls ----
        def make_scrollable_panel(side):
            outer = tk.Frame(self.root, width=330)
            outer.pack(side=side, fill=tk.Y, padx=10, pady=10)
            outer.pack_propagate(False)
            canvas = tk.Canvas(outer, highlightthickness=0, width=305)
            scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
            controls = tk.Frame(canvas)
            window_id = canvas.create_window((0, 0), window=controls, anchor="nw")
            controls.bind(
                "<Configure>",
                lambda _event, target=canvas: target.configure(
                    scrollregion=target.bbox("all")
                ),
            )
            canvas.bind(
                "<Configure>",
                lambda event, target=canvas, item=window_id: target.itemconfigure(
                    item, width=event.width
                ),
            )
            canvas.configure(yscrollcommand=scrollbar.set)
            canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            return controls

        left_controls = make_scrollable_panel(tk.LEFT)

        center_frame = tk.Frame(self.root)
        center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=10)

        right_controls = make_scrollable_panel(tk.RIGHT)

        # Helpers
        def make_section(parent, title):
            frame = ttk.LabelFrame(parent, text=title)
            frame.pack(fill="x", pady=5)
            return frame

        def make_param_input(parent, label, key, width=10):
            row = ttk.Frame(parent)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label).pack(side=tk.LEFT)
            entry = ttk.Entry(row, width=width)
            entry.insert(0, str(self.params.get(key, "")))
            entry.pack(side=tk.RIGHT)
            self.entries[key] = entry

        # -------------------- PROJECT CONTROLS --------------------
        project_frame = make_section(left_controls, "Project")
        self.project_var = tk.StringVar(value=ACTIVE_PROJECT.name)
        project_names = list(self.project_choices()) or [ACTIVE_PROJECT.name]
        self.project_dropdown = ttk.OptionMenu(
            project_frame,
            self.project_var,
            self.project_var.get(),
            *project_names,
            command=self.switch_project,
        )
        self.project_dropdown.pack(fill="x", pady=2)
        self.project_path_var = tk.StringVar(value=f"Project: {ACTIVE_PROJECT.root}")
        ttk.Label(project_frame, textvariable=self.project_path_var, wraplength=290).pack(fill="x", pady=2)
        ttk.Button(project_frame, text="New Project", command=self.create_project).pack(fill="x", pady=2)

        # -------------------- RIGHT CONTROLS --------------------
        # Overview Params
        overview_frame = make_section(right_controls, "Overview Image Parameters")
        make_param_input(overview_frame, "FOV (μm)", "overview_fov")
        make_param_input(overview_frame, "Pixel Count", "overview_pixelcount")
        make_param_input(overview_frame, "Dwell Time (μs)", "overview_dwell")

        # ROI Params
        roi_frame = make_section(right_controls, "ROI Image Parameters")
        make_param_input(roi_frame, "FOV (μm)", "roi_fov")
        make_param_input(roi_frame, "Pixel Count", "roi_pixelcount")
        make_param_input(roi_frame, "Dwell Time (μs)", "roi_dwell")

        # Snake-pattern wafer row orientation
        row_flip_frame = make_section(right_controls, "Wafer Row Orientation (snake layout)")
        ttk.Label(
            row_flip_frame,
            text="Row flips are handled automatically.\nNothing to click when you change rows.",
            wraplength=290,
            justify="left",
            font=("TkDefaultFont", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        self.auto_row_flip_var.set(self.params.get("auto_row_flip", True))
        ttk.Checkbutton(
            row_flip_frame,
            text="Auto-detect 180° row flip",
            variable=self.auto_row_flip_var,
        ).pack(anchor="w")
        ttk.Label(
            row_flip_frame,
            text=(
                "Every section is matched both upright and rotated 180°, and the "
                "better-scoring result wins. If both fail, a rotation search sweeps all "
                "angles and recovers the flip on its own. The orientation that is actually "
                "detected is what gets recorded for the next section, so this stays correct "
                "by itself across a whole snake wafer."
            ),
            wraplength=290,
            justify="left",
            foreground="gray30",
        ).pack(anchor="w", pady=(1, 6))

        self.row_flip_180_var.set(self.params.get("row_flip_180", False))
        ttk.Checkbutton(
            row_flip_frame,
            text="Hint: try 180° first   (optional)",
            variable=self.row_flip_180_var,
        ).pack(anchor="w")
        ttk.Label(
            row_flip_frame,
            text=(
                "Only changes which orientation is tested first — a small speed saving on "
                "reversed rows. A wrong hint cannot mis-align a section. Leave it alone if "
                "unsure. Click Confirm to apply any change."
            ),
            wraplength=290,
            justify="left",
            foreground="gray30",
        ).pack(anchor="w", pady=(1, 0))

        # Manual alignment reference override
        ref_frame = make_section(right_controls, "Alignment Reference Override")
        ttk.Label(
            ref_frame,
            text=(
                "Normally each section aligns to the most recent one. Use this to align "
                "ONE section against a specific earlier section instead."
            ),
            wraplength=290,
            justify="left",
            foreground="gray30",
        ).pack(anchor="w", pady=(0, 4))
        make_param_input(ref_frame, "Apply to section #", "reference_override_for_section")
        make_param_input(ref_frame, "Align against section #", "reference_override_section")
        ttk.Label(
            ref_frame,
            text=(
                "Example: to image section 71 but align it to section 29, enter 71 and 29. "
                "Set both to 0 to disable.\n\n"
                "It applies only to the section number you name, so a value left here cannot "
                "silently re-point later sections. If the named reference has no saved "
                "metadata, that section is refused rather than quietly aligned to something "
                "else. Click Confirm to apply."
            ),
            wraplength=290,
            justify="left",
            foreground="gray30",
        ).pack(anchor="w", pady=(2, 0))

        # Match acceptance gates
        gate_frame = make_section(right_controls, "Match Acceptance")
        make_param_input(gate_frame, "Max ROI angle change (°)", "match_max_rotation_delta_deg")
        make_param_input(gate_frame, "Min RANSAC inliers", "match_min_inliers")
        make_param_input(gate_frame, "Min inlier ratio", "match_min_inlier_ratio")
        make_param_input(gate_frame, "Min ROI inside overview", "match_min_inside_fraction")

        # Misc Settings
        misc_frame = make_section(right_controls, "Other Settings")
        make_param_input(misc_frame, "Buffer % Width/Height", "buffer_width_percentage")
        self.use_pyramids_var.set(self.params.get("use_pyramids", False))
        ttk.Checkbutton(misc_frame, text="Use Pyramids", variable=self.use_pyramids_var).pack(anchor="w")

        row_mm = ttk.Frame(misc_frame); row_mm.pack(fill="x", pady=2)
        ttk.Label(row_mm, text="Matching mode").pack(side=tk.LEFT)
        self.matching_mode_var = tk.StringVar(value=self.params.get("matching_mode", "roi_template"))
        matching_modes = ["roi_template", "full_overview", "template_then_overview"]
        ttk.OptionMenu(
            row_mm, self.matching_mode_var, self.matching_mode_var.get(), *matching_modes
        ).pack(side=tk.RIGHT, fill="x", expand=True)

        # Saved images use the inverted view (bright substrate); "auto" detects each grab's contrast.
        row_op = ttk.Frame(misc_frame); row_op.pack(fill="x", pady=2)
        ttk.Label(row_op, text="EM image polarity").pack(side=tk.LEFT)
        self.overview_polarity_var = tk.StringVar(value=self.params.get("overview_polarity", "auto"))
        ttk.OptionMenu(
            row_op, self.overview_polarity_var, self.overview_polarity_var.get(),
            "auto", "as_grabbed", "invert"
        ).pack(side=tk.RIGHT, fill="x", expand=True)

        # (If you want to hide these when 'Use Pyramids' is unchecked, you can later add a trace on the checkbox.)
        row_pl = ttk.Frame(misc_frame); row_pl.pack(fill="x", pady=2)
        ttk.Label(row_pl, text="Pyramid Levels").pack(side=tk.LEFT)
        entry_pl = ttk.Entry(row_pl, width=8)
        entry_pl.insert(0, str(self.params.get("pyramid_levels", 3)))
        entry_pl.pack(side=tk.RIGHT)
        self.entries["pyramid_levels"] = entry_pl

        # --- Matcher settings ---
        row_mr = ttk.Frame(misc_frame); row_mr.pack(fill="x", pady=2)
        ttk.Label(row_mr, text="Matcher Ratio (0.6–0.9)").pack(side=tk.LEFT)
        entry_mr = ttk.Entry(row_mr, width=8)
        entry_mr.insert(0, str(self.params.get("matcher_ratio", 0.75)))
        entry_mr.pack(side=tk.RIGHT)
        self.entries["matcher_ratio"] = entry_mr

        make_param_input(misc_frame, "Full overview scale", "full_overview_scale")
        make_param_input(misc_frame, "Max match features", "max_match_features")
        make_param_input(misc_frame, "BF fallback features", "bf_max_features")

        row_lb = ttk.Frame(misc_frame); row_lb.pack(fill="x", pady=2)
        ttk.Label(row_lb, text="Max number of lookback sections").pack(side=tk.LEFT)
        entry_lb = ttk.Entry(row_lb, width=8)
        entry_lb.insert(0, str(self.params.get("max_lookback_sections", 3)))
        entry_lb.pack(side=tk.RIGHT)
        self.entries["max_lookback_sections"] = entry_lb

        row_sk = ttk.Frame(misc_frame); row_sk.pack(fill="x", pady=2)
        ttk.Label(row_sk, text="Max number of skip sections").pack(side=tk.LEFT)
        entry_sk = ttk.Entry(row_sk, width=8)
        entry_sk.insert(0, str(self.params.get("max_skip_sections", 3)))
        entry_sk.pack(side=tk.RIGHT)
        self.entries["max_skip_sections"] = entry_sk

        row_mx = ttk.Frame(misc_frame); row_mx.pack(fill="x", pady=2)
        ttk.Label(row_mx, text="Mosaic X split").pack(side=tk.LEFT)
        entry_mx = ttk.Entry(row_mx, width=8)
        entry_mx.insert(0, str(self.params.get("mosaic_split_x", 0)))
        entry_mx.pack(side=tk.RIGHT)
        self.entries["mosaic_split_x"] = entry_mx

        row_my = ttk.Frame(misc_frame); row_my.pack(fill="x", pady=2)
        ttk.Label(row_my, text="Mosaic Y split").pack(side=tk.LEFT)
        entry_my = ttk.Entry(row_my, width=8)
        entry_my.insert(0, str(self.params.get("mosaic_split_y", 0)))
        entry_my.pack(side=tk.RIGHT)
        self.entries["mosaic_split_y"] = entry_my

        make_param_input(misc_frame, "Horizontal tile overlap (%)", "mosaic_overlap_x_percent")
        make_param_input(misc_frame, "Vertical tile overlap (%)", "mosaic_overlap_y_percent")
        make_param_input(misc_frame, "Stage tolerance (um)", "stage_position_tolerance_um")

        self.translation_rotation_only_var.set(self.params.get("translation_rotation_only", False))
        ttk.Checkbutton(
            misc_frame,
            text="Restrict Affine: Translation + Rotation only",
            variable=self.translation_rotation_only_var
        ).pack(anchor="w")

        # Confirm Save
        ttk.Button(right_controls, text="Confirm", command=self.save_params).pack(pady=10, fill="x")

        # Section Navigation
        tk.Label(right_controls, text="Section #").pack()
        self.section_slider = tk.Scale(right_controls, from_=1, to=max(1, self.section_count), orient=tk.HORIZONTAL,
                                       command=self.update_section)
        self.section_slider.pack(fill="x")

        # View Selection
        tk.Label(right_controls, text="Display Mode").pack()
        view_opts = self.display_modes
        self.view_dropdown = ttk.OptionMenu(right_controls, self.display_mode, view_opts[0], *view_opts, command=lambda _: self.render_image())
        self.view_dropdown.pack(fill="x")

        # Refresh / Reset
        button_frame = tk.Frame(right_controls)
        button_frame.pack(pady=10, fill="x")
        ttk.Button(button_frame, text="Refresh", command=self.refresh_data).pack(side=tk.LEFT, expand=True, fill="x", padx=(0, 5))
        ttk.Button(button_frame, text="Rollback From Section...", command=self.clear_datamanagement).pack(side=tk.LEFT, expand=True, fill="x", padx=(5, 0))
        ttk.Button(
            right_controls,
            text="Reselect Autofocus Area Next Section",
            command=self.reset_autofocus_region,
        ).pack(fill="x", pady=(0, 10))

        # -------------------- LEFT CONTROLS --------------------
        # Feature & Preprocessing
        features_frame = make_section(left_controls, "Feature & Preprocessing")

        # Feature detector dropdown
        row_fd = ttk.Frame(features_frame); row_fd.pack(fill="x", pady=2)
        ttk.Label(row_fd, text="Feature Detector").pack(side=tk.LEFT)
        self.feature_detector_var = tk.StringVar(value=self.params.get("feature_detector", "FAST_BRIEF"))
        fd_opts = ["FAST_BRIEF", "FAST_BRISK", "SIFT"]
        ttk.OptionMenu(row_fd, self.feature_detector_var, self.feature_detector_var.get(), *fd_opts).pack(side=tk.RIGHT, fill="x", expand=True)

        # CLAHE toggle + params
        self.use_clahe_var.set(bool(self.params.get("use_clahe", False)))
        ttk.Checkbutton(features_frame, text="Use CLAHE", variable=self.use_clahe_var).pack(anchor="w")

        row_cc = ttk.Frame(features_frame); row_cc.pack(fill="x", pady=2)
        ttk.Label(row_cc, text="CLAHE clip").pack(side=tk.LEFT)
        entry_cc = ttk.Entry(row_cc, width=8)
        entry_cc.insert(0, str(self.params.get("clahe_clip", 2.0)))
        entry_cc.pack(side=tk.RIGHT)
        self.entries["clahe_clip"] = entry_cc

        row_cg = ttk.Frame(features_frame); row_cg.pack(fill="x", pady=2)
        ttk.Label(row_cg, text="CLAHE grid (x,y)").pack(side=tk.LEFT)
        sub = ttk.Frame(row_cg); sub.pack(side=tk.RIGHT)
        entry_cx = ttk.Entry(sub, width=6); entry_cx.insert(0, str(self.params.get("clahe_grid_x", 8))); entry_cx.pack(side=tk.LEFT)
        ttk.Label(sub, text=" x ").pack(side=tk.LEFT)
        entry_cy = ttk.Entry(sub, width=6); entry_cy.insert(0, str(self.params.get("clahe_grid_y", 8))); entry_cy.pack(side=tk.LEFT)
        self.entries["clahe_grid_x"] = entry_cx
        self.entries["clahe_grid_y"] = entry_cy

        # Blur toggle + kernel
        self.use_blur_var.set(bool(self.params.get("use_blur", False)))
        ttk.Checkbutton(features_frame, text="Use Gaussian Blur", variable=self.use_blur_var).pack(anchor="w")
        row_bk = ttk.Frame(features_frame); row_bk.pack(fill="x", pady=2)
        ttk.Label(row_bk, text="Blur kernel (odd)").pack(side=tk.LEFT)
        entry_bk = ttk.Entry(row_bk, width=8)
        entry_bk.insert(0, str(self.params.get("blur_kernel", 5)))
        entry_bk.pack(side=tk.RIGHT)
        self.entries["blur_kernel"] = entry_bk

        # SIFT Parameters
        sift_frame = make_section(left_controls, "SIFT Parameters")
        make_param_input(sift_frame, "Edge Threshold", "sift_edgeThreshold")
        make_param_input(sift_frame, "Sigma", "sift_sigma")
        make_param_input(sift_frame, "Contrast Threshold", "sift_contrastThreshold")
        make_param_input(sift_frame, "Octave Layers", "sift_nOctaveLayers")

        # Autofocus Parameters
        af_frame = make_section(left_controls, "Autofocus Parameters")
        make_param_input(af_frame, "Max Attempts", "af_max_attempts")
        make_param_input(af_frame, "Half Range (m)", "af_half_range")
        make_param_input(af_frame, "Step Size (m)", "af_step")
        make_param_input(af_frame, "ROI safety margin (um)", "autofocus_roi_margin_um")
        row_af_policy = ttk.Frame(af_frame); row_af_policy.pack(fill="x", pady=2)
        ttk.Label(row_af_policy, text="AF policy").pack(side=tk.LEFT)
        self.autofocus_policy_var = tk.StringVar(
            value=self.params.get("autofocus_policy", "external_overview_only")
        )
        ttk.OptionMenu(
            row_af_policy,
            self.autofocus_policy_var,
            self.autofocus_policy_var.get(),
            "external_overview_only",
            "legacy_tile_local",
        ).pack(side=tk.RIGHT, fill="x", expand=True)
        stitch_frame = make_section(left_controls, "Stitching")
        self.enable_stitching_var.set(bool(self.params.get("enable_stitching", True)))
        self.background_stitching_var.set(bool(self.params.get("stitch_in_background", True)))
        self.stitch_match_qa_var.set(bool(self.params.get("stitch_match_qa", True)))
        self.stitch_mask_qa_var.set(bool(self.params.get("stitch_mask_qa", False)))
        ttk.Checkbutton(
            stitch_frame, text="Enable automatic full stitch", variable=self.enable_stitching_var
        ).pack(anchor="w")
        ttk.Checkbutton(
            stitch_frame, text="Run stitch in background", variable=self.background_stitching_var
        ).pack(anchor="w")
        make_param_input(stitch_frame, "Preview max dimension", "stitch_preview_max_dimension")
        row_blend = ttk.Frame(stitch_frame); row_blend.pack(fill="x", pady=2)
        ttk.Label(row_blend, text="Overlap compositor").pack(side=tk.LEFT)
        initial_stitch_blend = self.params.get("stitch_blend", "priority")
        self.stitch_blend_var = tk.StringVar(value=initial_stitch_blend)
        ttk.OptionMenu(
            row_blend,
            self.stitch_blend_var,
            self.stitch_blend_var.get(),
            "feather",
            "average",
            "priority",
            command=self._on_stitch_blend_changed,
        ).pack(side=tk.RIGHT)
        row_registration = ttk.Frame(stitch_frame); row_registration.pack(fill="x", pady=2)
        ttk.Label(row_registration, text="Registration").pack(side=tk.LEFT)
        self.stitch_registration_var = tk.StringVar(
            value=self.params.get("stitch_registration", "sift")
        )
        ttk.OptionMenu(
            row_registration,
            self.stitch_registration_var,
            self.stitch_registration_var.get(),
            "stage",
            "sift",
            "fast",
        ).pack(side=tk.RIGHT)
        row_overlap_search = ttk.Frame(stitch_frame); row_overlap_search.pack(fill="x", pady=2)
        ttk.Label(row_overlap_search, text="Feature search area").pack(side=tk.LEFT)
        self.stitch_overlap_search_var = tk.StringVar(
            value=(
                "half"
                if initial_stitch_blend == "priority"
                else self.params.get("stitch_overlap_search", "half")
            )
        )
        ttk.OptionMenu(
            row_overlap_search,
            self.stitch_overlap_search_var,
            self.stitch_overlap_search_var.get(),
            "expected",
            "half",
            "full",
        ).pack(side=tk.RIGHT)
        ttk.Checkbutton(
            stitch_frame,
            text="Save accepted-match QA for every new tile",
            variable=self.stitch_match_qa_var,
        ).pack(anchor="w")
        ttk.Label(
            stitch_frame,
            text="priority: lowest tile number is on top; matching uses facing halves",
        ).pack(anchor="w")
        make_param_input(stitch_frame, "Conservative mask inset (source px)", "stitch_mask_inset_px")
        ttk.Checkbutton(
            stitch_frame,
            text="Save cropped-tile geometry-mask QA",
            variable=self.stitch_mask_qa_var,
        ).pack(anchor="w")
        make_param_input(stitch_frame, "Registration scale", "stitch_registration_scale")
        make_param_input(
            stitch_frame, "Registration max features", "stitch_registration_max_features"
        )
        make_param_input(
            stitch_frame, "Registration minimum matches", "stitch_registration_min_matches"
        )
        make_param_input(stitch_frame, "Registration ratio", "stitch_registration_ratio")
        make_param_input(
            stitch_frame,
            "Registration inlier threshold (px)",
            "stitch_registration_inlier_threshold_px",
        )
        make_param_input(
            stitch_frame, "Registration max correction (px)",
            "stitch_registration_max_correction_px"
        )
        ttk.Button(
            stitch_frame, text="Stitch Selected Section", command=self.stitch_selected_section
        ).pack(fill="x", pady=2)
        ttk.Button(
            stitch_frame,
            text="Create Preview From Existing Stitch",
            command=self.preview_selected_stitch,
        ).pack(fill="x", pady=2)
        ttk.Button(
            stitch_frame,
            text="Open Full-Resolution TIFF Viewer",
            command=self.open_full_resolution_tiff_viewer,
        ).pack(fill="x", pady=2)

        # Auto-Stig Parameters
        stig_frame = make_section(left_controls, "Auto-Stig")
        make_param_input(stig_frame, "Run AS every n sections", "stig_every_n")
        make_param_input(stig_frame, "AS Max Attempts", "as_max_attempts")
        make_param_input(stig_frame, "AS Convergence (m)", "as_convergence")
        make_param_input(stig_frame, "AS Step (m)", "as_step")

        # -------------------- CENTER IMAGE --------------------
        self.image_label = tk.Label(center_frame)
        self.image_label.pack(expand=True)

        self.render_image()

    def stitch_selected_section(self):
        section = int(self.current_section)
        manifest = os.path.join(acquired_folder, f"section_{section:05d}", "tile_manifest.json")
        if not os.path.exists(manifest):
            messagebox.showerror(
                "Stitching", f"No tile manifest exists for section {section}:\n{manifest}", parent=self.root
            )
            return
        output = os.path.join(stitched_folder, f"section_{section:05d}.tif")
        log_path = os.path.join(str(ACTIVE_PROJECT.logs), f"manual_stitch_section_{section:05d}.log")
        selected_blend = self.stitch_blend_var.get()
        selected_overlap_search = (
            "half" if selected_blend == "priority" else self.stitch_overlap_search_var.get()
        )
        command = [
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "stitch_tiles.py"),
            "--manifest", manifest,
            "--output", output,
            "--blend", selected_blend,
            "--registration", self.stitch_registration_var.get(),
            "--overlap-search", selected_overlap_search,
            "--registration-scale",
            str(self._live_numeric_param("stitch_registration_scale", 0.35)),
            "--registration-max-features",
            str(int(self._live_numeric_param("stitch_registration_max_features", 12000))),
            "--registration-min-matches",
            str(int(self._live_numeric_param("stitch_registration_min_matches", 8))),
            "--registration-ratio",
            str(self._live_numeric_param("stitch_registration_ratio", 0.78)),
            "--registration-inlier-threshold-px",
            str(self._live_numeric_param("stitch_registration_inlier_threshold_px", 5.0)),
            "--registration-max-correction-px",
            str(self._live_numeric_param("stitch_registration_max_correction_px", 512.0)),
            "--mask-inset-px",
            str(self._live_numeric_param("stitch_mask_inset_px", 100.0)),
            "--display-preview-max-dimension", str(self._stitch_preview_max_dimension()),
            "--overwrite",
        ]
        if not self.stitch_match_qa_var.get():
            command.append("--no-match-qa")
        if self.stitch_mask_qa_var.get():
            command.append("--save-mask-qa")
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            log_stream = open(log_path, "a", encoding="utf-8")
            process = subprocess.Popen(
                command,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                close_fds=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            log_stream.close()
            registration = self.stitch_registration_var.get()
            if registration == "stage":
                match_qa_text = "Match QA: not applicable for stage-only placement\n"
            elif self.stitch_match_qa_var.get():
                match_qa_text = f"Match QA: {os.path.splitext(output)[0]}_match_qa\n"
            else:
                match_qa_text = "Match QA: disabled\n"
            compositor_text = f"Compositor: {selected_blend}"
            if selected_blend == "priority":
                compositor_text += " (lowest tile number wins)"
            mask_qa_text = (
                f"Mask inset: {self._live_numeric_param('stitch_mask_inset_px', 100.0):g}px; "
                + (
                    f"QA: {os.path.splitext(output)[0]}_mask_qa\n"
                    if self.stitch_mask_qa_var.get()
                    else "QA: disabled\n"
                )
            )
            messagebox.showinfo(
                "Stitching",
                f"Started section {section} stitch (PID {process.pid}).\n\n"
                f"Analysis TIFF: {output}\n"
                f"Display preview: {os.path.splitext(output)[0]}_preview.png\n"
                f"Registration: {registration} / {selected_overlap_search}\n"
                f"{compositor_text}\n"
                f"{mask_qa_text}"
                f"{match_qa_text}"
                f"Log: {log_path}",
                parent=self.root,
            )
        except Exception as exc:
            messagebox.showerror("Stitching", str(exc), parent=self.root)

    def _stitch_preview_max_dimension(self):
        """Read the live field without requiring a separate Save click first."""
        try:
            value = self.entries["stitch_preview_max_dimension"].get()
            return max(256, int(float(value)))
        except (KeyError, TypeError, ValueError):
            return max(256, int(self.params.get("stitch_preview_max_dimension", 3000)))

    def _live_numeric_param(self, name, default):
        try:
            return float(self.entries[name].get())
        except (KeyError, TypeError, ValueError):
            return float(self.params.get(name, default))

    def _on_stitch_blend_changed(self, selected_blend=None):
        if (selected_blend or self.stitch_blend_var.get()) == "priority":
            self.stitch_overlap_search_var.set("half")

    def open_full_resolution_tiff_viewer(self):
        """Launch the memory-mapped TIFF viewer on this project's stitches."""
        viewer_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiff_viewer.py")
        try:
            subprocess.Popen(
                [sys.executable, viewer_path, stitched_folder],
                stdin=subprocess.DEVNULL,
                close_fds=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            messagebox.showerror("TIFF Viewer", str(exc), parent=self.root)

    def preview_selected_stitch(self):
        """Create a native-viewable companion for an already stitched TIFF."""
        section = int(self.current_section)
        analysis_tiff = os.path.join(stitched_folder, f"section_{section:05d}.tif")
        if not os.path.exists(analysis_tiff):
            messagebox.showerror(
                "Stitching",
                f"No analytical stitch exists for section {section}:\n{analysis_tiff}",
                parent=self.root,
            )
            return
        preview_path = os.path.join(stitched_folder, f"section_{section:05d}_preview.png")
        log_path = os.path.join(
            str(ACTIVE_PROJECT.logs), f"manual_preview_section_{section:05d}.log"
        )
        command = [
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "stitch_tiles.py"),
            "--preview-from-tiff", analysis_tiff,
            "--output", preview_path,
            "--display-preview-max-dimension", str(self._stitch_preview_max_dimension()),
        ]
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as log_stream:
                completed = subprocess.run(
                    command,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Preview creation failed with exit code {completed.returncode}. "
                    f"See {log_path}"
                )
            self.render_image()
            messagebox.showinfo(
                "Stitching",
                f"Created display-only 8-bit PNG:\n{preview_path}\n\n"
                f"The analytical TIFF was not modified.\nLog: {log_path}",
                parent=self.root,
            )
        except Exception as exc:
            messagebox.showerror("Stitching", str(exc), parent=self.root)

    def cycle_display_mode_up(self, event=None):
        idx = self.display_modes.index(self.display_mode.get())
        idx = (idx + 1) % len(self.display_modes)
        self.display_mode.set(self.display_modes[idx])
        self.view_dropdown.set_menu(self.display_modes[idx], *self.display_modes)
        self.render_image()

    def cycle_display_mode_down(self, event=None):
        idx = self.display_modes.index(self.display_mode.get())
        idx = (idx - 1) % len(self.display_modes)
        self.display_mode.set(self.display_modes[idx])
        self.view_dropdown.set_menu(self.display_modes[idx], *self.display_modes)
        self.render_image()

    def cycle_section_left(self, event=None):
        if self.section_count == 0:
            return
        self.current_section -= 1
        if self.current_section < 1:
            self.current_section = self.section_count
        self.section_slider.set(self.current_section)
        self.render_image()

    def cycle_section_right(self, event=None):
        if self.section_count == 0:
            return
        self.current_section += 1
        if self.current_section > self.section_count:
            self.current_section = 1
        self.section_slider.set(self.current_section)
        self.render_image()

    def get_image_path(self):
        idx = self.current_section
        display = self.display_mode.get()
        folder_map = {
            "overview": overview_folder,
            "bbox": bbox_folder,
            "match": match_folder,
            "acquired": acquired_folder,
            "af_qa": qa_folder,
            "stitched": stitched_folder,
        }
        folder = folder_map.get(display)
        if not folder:
            return None

        if display == "stitched":
            filenames = [
                f"section_{idx:05d}_preview.png",
                f"section_{idx:05d}.tif",
                f"section_{idx:05d}.tiff",
            ]
        elif display == "acquired":
            filenames = [
                f"acquired_{idx}_preview.png",
                f"acquired_{idx}.tif",
                f"acquired_{idx}.tiff",
            ]
        else:
            prefix = {
                "af_qa": f"af_region_{idx:05d}",
            }.get(display, f"{display}_{idx}")
            filenames = [
                f"{prefix}{ext}" for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']
            ]
        for filename in filenames:
            candidate = os.path.join(folder, filename)
            if os.path.exists(candidate):
                return candidate
        return None

    def update_section(self, val):
        self.current_section = int(val)
        self.render_image()

    def render_image(self):
        img_path = self.get_image_path()
        if not img_path:
            self.image_label.config(image='', text="Image not found")
            return
        try:
            img = load_display_rgb(img_path)

            # --- Keep aspect ratio ---
            max_size = 900
            h, w = img.shape[:2]
            scale = min(max_size / w, max_size / h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # --- Convert to Tkinter ---
            img = ImageTk.PhotoImage(Image.fromarray(img))
            self.image_label.configure(image=img, text='')
            self.image_label.image = img
        except Exception as e:
            self.image_label.config(image='', text=f"Error: {e}")


# --- Launch ---
if __name__ == "__main__":
    os.makedirs(os.path.dirname(params_path), exist_ok=True)
    root = tk.Tk()
    app = PersistentMonitorUI(root)
    root.mainloop()

# turn off popups
# read and set params. require img and AFS region logic.
# docs and clean code
# test imgs are populated and correct, parameters are changes.
# add fast scrolling for sections and useable UI
