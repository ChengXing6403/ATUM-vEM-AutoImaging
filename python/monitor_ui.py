import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from PIL import Image, ImageTk
import os
import json
import cv2
import re

# --- Folder paths (absolute or relative) ---
BASE = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement"
overview_folder = os.path.join(BASE, "overview_images")
acquired_folder = os.path.join(BASE, "Aquired_ROI")
match_folder = os.path.join(BASE, "match_images")
bbox_folder = os.path.join(BASE, "bbox_images")
meta_folder =  os.path.join(BASE, "templates_and_metadata")
straightened_folder = os.path.join(BASE, "straightened_ROI")
params_path = os.path.join(BASE, "params.json")
autofocus_flag_path = os.path.join(BASE, "autofocus_flag.txt")
stig_counter_path = os.path.join(BASE, "stig_counter.txt")
skip_counter_path = os.path.join(BASE, "skip_counter.txt")
shutdown_pending_path = os.path.join(BASE, "shutdown_pending.txt")
stage_position_path = os.path.join(BASE, "last_stage_position.json")
tile_state_path = os.path.join(BASE, "tile_state.json")
pre_overview_reposition_state_path = os.path.join(BASE, "pre_overview_reposition_state.json")
autofocus_region_path = os.path.join(BASE, "autofocus_region.json")
section_context_path = os.path.join(BASE, "section_context.json")

# --- UI Class ---
class PersistentMonitorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Microscope Persistent Monitor")
        self.root.geometry("1500x800")

        self.current_section = 1
        self.display_modes = ["overview", "bbox", "match", "acquired", "straightened"]
        self.display_mode = tk.StringVar(value=self.display_modes[0])
        self.image_label = None

        self.params = self.load_params()
        self.section_count = self.detect_sections()
        self.entries = {}  # For param inputs
        self.use_pyramids_var = tk.BooleanVar()
        self.use_clahe_var = tk.BooleanVar()
        self.use_blur_var = tk.BooleanVar()
        self.af_off_var = tk.BooleanVar()
        self.translation_rotation_only_var = tk.BooleanVar()
        self.save_straightened_var = tk.BooleanVar()
        self.setup_ui()

        self.root.bind("<Up>", self.cycle_display_mode_up)
        self.root.bind("<Down>", self.cycle_display_mode_down)
        self.root.bind("<Left>", self.cycle_section_left)
        self.root.bind("<Right>", self.cycle_section_right)

    def refresh_data(self):
        self.section_count = self.detect_sections()
        self.section_slider.config(to=max(1, self.section_count))

        if self.current_section > self.section_count:
            self.current_section = self.section_count
        elif self.current_section < 1:
            self.current_section = 1

        self.section_slider.set(self.current_section)
        self.render_image()

    def detect_sections(self):
        if not os.path.isdir(overview_folder):
            return 0
        section_numbers = []
        for filename in os.listdir(overview_folder):
            match = re.match(r"^overview_(\d+)\.(?:png|jpg|jpeg|tif)$", filename, re.IGNORECASE)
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
            # AF burn protection (shift AF/AS area)
            "af_off_area": False,
            "translation_rotation_only": False,
            "matching_mode": "roi_template",
            "full_overview_scale": 0.5,
            "max_match_features": 50000,
            "bf_max_features": 12000,
            "save_straightened_roi": True
        }
        if not os.path.exists(params_path):
            return defaults
        with open(params_path, "r") as f:
            loaded = json.load(f)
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
            self.params["af_off_area"] = self.af_off_var.get()
            self.params["feature_detector"] = self.feature_detector_var.get()
            self.params["translation_rotation_only"] = self.translation_rotation_only_var.get()
            self.params["matching_mode"] = self.matching_mode_var.get()
            self.params["save_straightened_roi"] = self.save_straightened_var.get()

            with open(params_path, "w") as f:
                json.dump(self.params, f, indent=4)
            messagebox.showinfo("Saved", "Parameters saved successfully.")
        except ValueError:
            messagebox.showerror("Invalid Input", "Ensure all values are numeric.")

    def clear_datamanagement(self):
        confirm = messagebox.askyesno("Confirm", "Are you sure you want to delete all data folders (except logs)? This will also force autofocus rerun.")
        if not confirm:
            return

        folders_to_clear = [
            overview_folder, acquired_folder, match_folder, bbox_folder,
            meta_folder, straightened_folder
        ]
        for folder in folders_to_clear:
            if os.path.exists(folder):
                for root, dirs, files in os.walk(folder, topdown=False):
                    for file in files:
                        try:
                            os.remove(os.path.join(root, file))
                        except Exception as e:
                            print(f"Error removing file {file}: {e}")
                    for dir in dirs:
                        try:
                            os.rmdir(os.path.join(root, dir))
                        except Exception as e:
                            print(f"Error removing directory {dir}: {e}")

        with open(autofocus_flag_path, "w") as f:
            f.write("False")

        self.section_count = 0
        self.section_slider.config(to=1)
        self.image_label.config(image='', text="Folders cleared", fg="gray")
        try:
            with open(stig_counter_path, "w") as f:
                f.write("0")
        except Exception as e:
            print(f"Warning: could not reset stig counter: {e}")
        try:
            with open(skip_counter_path, "w") as f:
                f.write("0")
            with open(shutdown_pending_path, "w") as f:
                f.write("0")
            with open(tile_state_path, "w") as f:
                json.dump({"active": False}, f, indent=2)
            with open(pre_overview_reposition_state_path, "w") as f:
                json.dump({"active": False}, f, indent=2)
            if os.path.exists(stage_position_path):
                os.remove(stage_position_path)
            for state_path in (autofocus_region_path, section_context_path):
                if os.path.exists(state_path):
                    os.remove(state_path)
        except Exception as e:
            print(f"Warning: could not reset mismatch state files: {e}")
        messagebox.showinfo("Done", "Data folders cleared (except logs).")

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
        # ---- Layout: Left Controls | Center Image | Right Controls ----
        left_controls = tk.Frame(self.root, width=320)
        left_controls.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        left_controls.pack_propagate(False)

        center_frame = tk.Frame(self.root)
        center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=10)

        right_controls = tk.Frame(self.root, width=320)
        right_controls.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        right_controls.pack_propagate(False)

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

        self.af_off_var.set(self.params.get("af_off_area", False))
        ttk.Checkbutton(
            misc_frame,
            text="AF off area (shift ROI-imaging AF target 2x right)",
            variable=self.af_off_var,
        ).pack(anchor="w")

        self.translation_rotation_only_var.set(self.params.get("translation_rotation_only", False))
        ttk.Checkbutton(
            misc_frame,
            text="Restrict Affine: Translation + Rotation only",
            variable=self.translation_rotation_only_var
        ).pack(anchor="w")

        self.save_straightened_var.set(self.params.get("save_straightened_roi", True))
        ttk.Checkbutton(
            misc_frame,
            text="Save straightened ROI images",
            variable=self.save_straightened_var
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
        ttk.Button(button_frame, text="Reset Data Folders", command=self.clear_datamanagement).pack(side=tk.LEFT, expand=True, fill="x", padx=(5, 0))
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
            "straightened": straightened_folder
        }
        folder = folder_map.get(display)
        if not folder:
            return None

        for ext in ['.png', '.jpg', '.jpeg', '.tif']:
            candidate = os.path.join(folder, f"{display}_{idx}{ext}")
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
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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
