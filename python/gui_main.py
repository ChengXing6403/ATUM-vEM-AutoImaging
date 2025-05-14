import tkinter as tk
from tkinter import simpledialog, messagebox
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np

class ROIUI:
    def __init__(self, master, pil_image):
        self.master = master
        self.master.title("Microscope ROI UI")
        self.params = {}

        pil_image = pil_image.copy()
        target_height = 600
        aspect_ratio = pil_image.width / pil_image.height
        target_width = int(target_height * aspect_ratio)
        pil_image_resized = pil_image.resize((target_width, target_height), Image.LANCZOS)

        self.tk_image = ImageTk.PhotoImage(pil_image_resized)
        self.canvas = tk.Canvas(master, width=target_width, height=target_height)
        self.canvas.pack(side=tk.LEFT)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        self.canvas.bind("<Button-1>", self.get_template_coords)

        right_frame = tk.Frame(master)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)

        # --- Overview Params ---
        self.overview_frame = self.make_section(right_frame, "Overview Image Parameters")
        self.ov_fov = self.make_param_input(self.overview_frame, "FOV (μm)", "100")
        self.ov_pix = self.make_param_input(self.overview_frame, "Pixel Count", "4000")
        self.ov_dwell = self.make_param_input(self.overview_frame, "Dwell Time (μs)", "4")

        # --- ROI Params ---
        self.roi_frame = self.make_section(right_frame, "ROI Image Parameters")
        self.roi_fov = self.make_param_input(self.roi_frame, "FOV (μm)", "100")
        self.roi_pix = self.make_param_input(self.roi_frame, "Pixel Count", "10000")
        self.roi_dwell = self.make_param_input(self.roi_frame, "Dwell Time (μs)", "4")

        # --- Misc Settings ---
        self.misc_frame = self.make_section(right_frame, "Other Settings")
        self.buf_width_pct = self.make_param_input(self.misc_frame, "Buffer % Width/Height", "20")
        self.use_pyramids = tk.BooleanVar()
        ttk.Checkbutton(self.misc_frame, text="Use Pyramids", variable=self.use_pyramids).pack(anchor="w")

        # --- SIFT Settings ---
        self.sift_frame = self.make_section(right_frame, "SIFT Parameters")
        self.edge_thresh = self.make_param_input(self.sift_frame, "Edge Threshold", "10")
        self.sigma = self.make_param_input(self.sift_frame, "Sigma", "1.6")
        self.contrast_thresh = self.make_param_input(self.sift_frame, "Contrast Threshold", "0.04")
        self.n_octaves = self.make_param_input(self.sift_frame, "Octave Layers", "3")

        ttk.Button(right_frame, text="Confirm", command=self.on_confirm).pack(pady=10)

    def make_section(self, parent, title):
        frame = ttk.LabelFrame(parent, text=title)
        frame.pack(fill="x", pady=5)
        return frame

    def make_param_input(self, parent, label, default=""):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side=tk.LEFT)
        entry = ttk.Entry(row)
        entry.insert(0, default)
        entry.pack(side=tk.RIGHT, expand=True, fill="x")
        return entry

    def get_template_coords(self, event):
        self.params["template_coords"] = (event.x, event.y)
        messagebox.showinfo("Template Selected", f"Selected coordinates: {event.x}, {event.y}")

    def on_confirm(self):
        self.params.update({
            "overview_fov": int(self.ov_fov.get()),
            "overview_pixelcount": int(self.ov_pix.get()),
            "overview_dwell": float(self.ov_dwell.get()),

            "roi_fov": int(self.roi_fov.get()),
            "roi_pixelcount": int(self.roi_pix.get()),
            "roi_dwell": float(self.roi_dwell.get()),

            "buffer_width_percentage": int(self.buf_width_pct.get()),
            "use_pyramids": self.use_pyramids.get(),

            "sift_edgeThreshold": int(self.edge_thresh.get()),
            "sift_sigma": float(self.sigma.get()),
            "sift_contrastThreshold": float(self.contrast_thresh.get()),
            "sift_nOctaveLayers": int(self.n_octaves.get()),
        })
        self.master.destroy()

def open_roi_ui(pil_img):
    if isinstance(pil_img, np.ndarray):
        pil_img = Image.fromarray(pil_img)
        
    root = tk.Tk()
    app = ROIUI(root, pil_img)
    root.mainloop()
    return app.params
