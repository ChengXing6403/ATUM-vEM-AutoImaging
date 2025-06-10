import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from PIL import Image, ImageTk
import os
import json
import cv2

# --- Folder paths (absolute or relative) ---
BASE = "C:\\code\\GitHub\\NBIF\\NBIF-precision-imaging\\python\\datamanagement"
overview_folder = os.path.join(BASE, "overview_images")
acquired_folder = os.path.join(BASE, "Aquired_ROI")
match_folder = os.path.join(BASE, "match_images")
bbox_folder = os.path.join(BASE, "bbox_images")
params_path = os.path.join(BASE, "templates_and_metadata", "params.json")

# --- UI Class ---
class PersistentMonitorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Microscope Persistent Monitor")
        self.root.geometry("1300x750")

        self.current_section = 0
        self.display_mode = tk.StringVar(value="overview")
        self.image_label = None

        self.params = self.load_params()
        self.section_count = self.detect_sections()
        self.setup_ui()

    def detect_sections(self):
        return len([f for f in os.listdir(overview_folder) if f.endswith(('.png', '.jpg'))])

    def load_params(self):
        if not os.path.exists(params_path):
            return {"FOV": 100, "edgeThreshold": 1000, "contrastThreshold": 0.04, "sigma": 1.6}
        with open(params_path, "r") as f:
            return json.load(f)

    def save_params(self):
        try:
            for key, entry in self.entries.items():
                val = float(entry.get()) if '.' in entry.get() else int(entry.get())
                self.params[key] = val
            with open(params_path, "w") as f:
                json.dump(self.params, f, indent=4)
            messagebox.showinfo("Saved", "Parameters saved successfully.")
        except ValueError:
            messagebox.showerror("Invalid Input", "Ensure all values are numeric.")
    
    def clear_datamanagement(self):
        confirm = messagebox.askyesno("Confirm", "Are you sure you want to delete all data folders (except logs)?")
        if not confirm:
            return

        for filename in os.listdir(BASE):
            file_path = os.path.join(BASE, filename)
            if filename == "logs":
                continue
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.remove(file_path)
            elif os.path.isdir(file_path):
                for root, dirs, files in os.walk(file_path, topdown=False):
                    for name in files:
                        os.remove(os.path.join(root, name))
                    for name in dirs:
                        os.rmdir(os.path.join(root, name))
                os.rmdir(file_path)

        # Recreate empty folders
        for folder in [overview_folder, acquired_folder, match_folder, bbox_folder,
                       os.path.join(BASE, "templates_and_metadata")]:
            os.makedirs(folder, exist_ok=True)

        self.section_count = 0
        self.section_slider.config(to=0)
        self.canvas.delete("all")
        self.canvas.create_text(350, 350, text="Folders cleared", fill="gray", font=("Arial", 16))
        messagebox.showinfo("Done", "All data folders cleared (except logs).")


    def setup_ui(self):
        left_frame = tk.Frame(self.root)
        left_frame.pack(side=tk.LEFT, padx=10, pady=10)

        right_frame = tk.Frame(self.root)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # --- Parameter Entries ---
        self.entries = {}
        row = 0
        for label, key in [("FOV (um):", "FOV"), ("Edge Threshold:", "edgeThreshold"),
                           ("Contrast Threshold:", "contrastThreshold"), ("Sigma:", "sigma")]:
            tk.Label(right_frame, text=label).grid(row=row, column=0, sticky=tk.W)
            e = tk.Entry(right_frame)
            e.insert(0, str(self.params.get(key, "")))
            e.grid(row=row, column=1)
            self.entries[key] = e
            row += 1

        tk.Button(right_frame, text="Confirm", command=self.save_params).grid(row=row, column=0, columnspan=2, pady=10)

        # --- Section Navigation ---
        tk.Label(right_frame, text="Section #").grid(row=row+1, column=0)
        self.section_slider = tk.Scale(right_frame, from_=0, to=self.section_count - 1, orient=tk.HORIZONTAL,
                                       command=self.update_section)
        self.section_slider.grid(row=row+1, column=1)

        # --- View Selection ---
        tk.Label(right_frame, text="Display Mode").grid(row=row+2, column=0)
        view_opts = ["overview", "bbox", "match", "acquired"]
        self.view_dropdown = ttk.OptionMenu(right_frame, self.display_mode, view_opts[0], *view_opts, command=lambda _: self.render_image())
        self.view_dropdown.grid(row=row+2, column=1, sticky=tk.EW)

        # --- Image Display ---
        self.image_label = tk.Label(left_frame)
        self.image_label.pack()

        ttk.Button(right_frame, text="Clear Data Folders", command=self.clear_datamanagement).pack(pady=10)

        self.render_image()

    def get_image_path(self):
        idx = self.current_section
        # to check
        if display == "overview":
            idx = idx * 2
        display = self.display_mode.get()

        folder_map = {
            "overview": overview_folder,
            "bbox": bbox_folder,
            "match": match_folder,
            "acquired": acquired_folder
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
            img = cv2.resize(img, (700, 700))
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


# double check correct entry, all paramaters, turn off popups
# if doesnt exist, ex matching, ignore image
# read and set params. require img and AFS region logic.
# docs and clean code

# test imgs are populated and correct, parameters are changes.
# add fast scrolling for sections and useable UI
