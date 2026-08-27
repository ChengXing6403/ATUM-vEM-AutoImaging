"""Interactive, memory-efficient viewer for full-resolution stitched TIFF files.

The analytical TIFF is opened as a read-only memory map. Only the visible source
rectangle is sampled and converted to an 8-bit display image, so viewing never
changes the TIFF and does not require loading a multi-gigabyte stitch into RAM.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import tifffile
from PIL import Image, ImageTk


TIFF_SUFFIXES = {".tif", ".tiff"}


def _natural_parts(value):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(value))
    ]


def _natural_sort_key(path: Path):
    return _natural_parts(path.name), _natural_parts(path.parent)


def discover_tiffs(inputs, recursive: bool = True) -> list[Path]:
    """Resolve TIFF files from any mixture of files and directories."""
    discovered: dict[str, Path] = {}
    for value in inputs:
        path = Path(value).expanduser().resolve()
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = path.rglob("*") if recursive else path.glob("*")
        else:
            continue
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.casefold() in TIFF_SUFFIXES:
                resolved = candidate.resolve()
                discovered[str(resolved).casefold()] = resolved
    return sorted(discovered.values(), key=_natural_sort_key)


def _display_window(channel: np.ndarray, low_percentile: float, high_percentile: float):
    values = np.asarray(channel).reshape(-1)
    if np.issubdtype(values.dtype, np.floating):
        values = values[np.isfinite(values)]
    nonzero = values[values != 0]
    contrast_values = nonzero if nonzero.size >= 100 else values
    if contrast_values.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(contrast_values, (low_percentile, high_percentile))
    low, high = float(low), float(high)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.min(contrast_values))
        high = float(np.max(contrast_values))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        high = low + 1.0
    return low, high


def _to_uint8(channel: np.ndarray, low: float, high: float) -> np.ndarray:
    scaled = (np.asarray(channel, dtype=np.float32) - low) * (255.0 / (high - low))
    return np.rint(np.clip(scaled, 0, 255)).astype(np.uint8)


class TiffImageSource:
    """Read-only TIFF metadata and viewport renderer independent of Tk."""

    def __init__(self, path: str | Path, low_percentile=0.5, high_percentile=99.5):
        self.path = Path(path).resolve()
        self._mapped = None
        self.array = None
        self.is_bigtiff = False
        self.compression = []
        self.photometric = ""
        self.windows: list[tuple[float, float]] = []
        self.low_percentile = float(low_percentile)
        self.high_percentile = float(high_percentile)
        if not 0.0 <= self.low_percentile < self.high_percentile <= 100.0:
            raise ValueError("Display percentiles must satisfy 0 <= low < high <= 100")
        self._open()

    def _open(self):
        try:
            mapped = tifffile.memmap(str(self.path), mode="r")
        except (OSError, ValueError, tifffile.TiffFileError) as exc:
            raise ValueError(
                "This TIFF cannot be memory-mapped. The full-resolution stitch viewer "
                "expects the uncompressed TIFF written by stitch_tiles.py."
            ) from exc

        array = mapped
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim == 3 and array.shape[-1] not in (1, 3, 4):
            if array.shape[0] in (3, 4):
                array = np.moveaxis(array, 0, -1)
            else:
                self._close_mapping(mapped)
                raise ValueError(f"Unsupported multi-page or volumetric TIFF shape: {array.shape}")
        if array.ndim not in (2, 3):
            self._close_mapping(mapped)
            raise ValueError(f"Unsupported TIFF shape: {array.shape}")

        try:
            with tifffile.TiffFile(str(self.path)) as tif:
                self.is_bigtiff = bool(tif.is_bigtiff)
                self.compression = sorted({page.compression.name for page in tif.pages})
                self.photometric = tif.pages[0].photometric.name
        except Exception:
            self.is_bigtiff = False
            self.compression = []
            self.photometric = ""

        self._mapped = mapped
        self.array = array
        self.height, self.width = (int(value) for value in array.shape[:2])
        self.channels = 1 if array.ndim == 2 else int(array.shape[2])
        self.dtype = np.dtype(array.dtype)
        self.recompute_windows(self.low_percentile, self.high_percentile)

    @staticmethod
    def _close_mapping(mapped):
        mmap_handle = getattr(mapped, "_mmap", None)
        if mmap_handle is not None:
            try:
                mmap_handle.close()
            except Exception:
                pass

    def close(self):
        mapped = self._mapped
        self.array = None
        self._mapped = None
        if mapped is not None:
            self._close_mapping(mapped)

    def recompute_windows(self, low_percentile=0.5, high_percentile=99.5):
        low_percentile = float(low_percentile)
        high_percentile = float(high_percentile)
        if not 0.0 <= low_percentile < high_percentile <= 100.0:
            raise ValueError("Display percentiles must satisfy 0 <= low < high <= 100")
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        target_pixels = 1_000_000
        stride = max(1, int(math.ceil(math.sqrt(self.width * self.height / target_pixels))))
        sample = np.asarray(self.array[::stride, ::stride]).copy()
        if sample.ndim == 2:
            self.windows = [_display_window(sample, low_percentile, high_percentile)]
        else:
            visible_channels = min(3, sample.shape[2])
            self.windows = [
                _display_window(sample[:, :, index], low_percentile, high_percentile)
                for index in range(visible_channels)
            ]

    def render_region(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        target_width: int,
        target_height: int,
        *,
        smooth: bool = True,
    ) -> Image.Image:
        """Render a clipped source rectangle to an RGB PIL display image."""
        ix0 = max(0, min(self.width - 1, int(math.floor(x0))))
        iy0 = max(0, min(self.height - 1, int(math.floor(y0))))
        ix1 = max(ix0 + 1, min(self.width, int(math.ceil(x1))))
        iy1 = max(iy0 + 1, min(self.height, int(math.ceil(y1))))
        target_width = max(1, int(target_width))
        target_height = max(1, int(target_height))

        # Keep roughly two source samples per destination pixel when reducing.
        ratio_x = (ix1 - ix0) / (2.0 * target_width)
        ratio_y = (iy1 - iy0) / (2.0 * target_height)
        stride = max(1, int(math.ceil(max(ratio_x, ratio_y))))
        region = np.asarray(self.array[iy0:iy1:stride, ix0:ix1:stride]).copy()
        if region.ndim == 2:
            low, high = self.windows[0]
            display = _to_uint8(region, low, high)
            display = np.repeat(display[:, :, None], 3, axis=2)
        else:
            display_channels = []
            for index in range(min(3, region.shape[2])):
                low, high = self.windows[index]
                display_channels.append(_to_uint8(region[:, :, index], low, high))
            if len(display_channels) == 1:
                display_channels *= 3
            display = np.stack(display_channels[:3], axis=2)

        image = Image.fromarray(display, mode="RGB")
        if image.size != (target_width, target_height):
            reducing = image.width > target_width or image.height > target_height
            if not smooth:
                resampling = Image.Resampling.NEAREST
            elif reducing:
                resampling = Image.Resampling.LANCZOS
            else:
                resampling = Image.Resampling.BICUBIC
            image = image.resize((target_width, target_height), resampling)
        return image

    def pixel_value(self, x: int, y: int):
        if not 0 <= x < self.width or not 0 <= y < self.height:
            return None
        value = np.asarray(self.array[y, x])
        if value.ndim == 0:
            return value.item()
        return tuple(item.item() for item in value.reshape(-1))

    @property
    def description(self) -> str:
        bits = self.dtype.itemsize * 8
        storage = "BigTIFF" if self.is_bigtiff else "TIFF"
        compression = ",".join(self.compression) if self.compression else "unknown compression"
        return (
            f"{self.width:,} x {self.height:,} px | {self.dtype} ({bits}-bit) | "
            f"{self.channels} channel(s) | {storage} | {compression}"
        )


class FullResolutionTiffViewer:
    MIN_SCALE = 1.0 / 1024.0
    MAX_SCALE = 64.0

    def __init__(self, root: tk.Tk, initial_inputs=None, recursive=True):
        self.root = root
        self.root.title("Full-resolution stitched TIFF viewer")
        self.root.geometry("1500x900")
        self.root.minsize(900, 600)
        self.recursive = bool(recursive)
        self.paths: list[Path] = []
        self.visible_paths: list[Path] = []
        self.current_path: Path | None = None
        self.source: TiffImageSource | None = None
        self.photo = None
        self.image_item = None
        self.render_after = None
        self.scale = 1.0
        self.center_x = 0.0
        self.center_y = 0.0
        self.drag_start = None
        self.cursor_text = ""

        self.search_var = tk.StringVar()
        self.low_percentile_var = tk.StringVar(value="0.5")
        self.high_percentile_var = tk.StringVar(value="99.5")
        self.smooth_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Add TIFF files or a folder to begin.")
        self._build_ui()
        self._bind_events()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if initial_inputs:
            self.add_inputs(initial_inputs, recursive=self.recursive)

    def _build_ui(self):
        toolbar = ttk.Frame(self.root, padding=(6, 6, 6, 3))
        toolbar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(toolbar, text="Add TIFF Files...", command=self.choose_files).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Add Folder...", command=self.choose_folder).pack(
            side=tk.LEFT, padx=(5, 0)
        )
        ttk.Button(toolbar, text="Remove", command=self.remove_selected).pack(
            side=tk.LEFT, padx=(5, 0)
        )
        ttk.Button(toolbar, text="Clear", command=self.clear_files).pack(
            side=tk.LEFT, padx=(5, 12)
        )
        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5)
        ttk.Button(toolbar, text="Previous", command=self.previous_file).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Next", command=self.next_file).pack(
            side=tk.LEFT, padx=(5, 12)
        )
        ttk.Button(toolbar, text="Fit", command=self.fit_image).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="1:1", command=self.actual_size).pack(side=tk.LEFT, padx=(5, 0))
        ttk.Button(toolbar, text="Zoom -", command=lambda: self.zoom(1 / 1.25)).pack(
            side=tk.LEFT, padx=(12, 0)
        )
        ttk.Button(toolbar, text="Zoom +", command=lambda: self.zoom(1.25)).pack(
            side=tk.LEFT, padx=(5, 0)
        )

        contrast = ttk.Frame(self.root, padding=(6, 3, 6, 5))
        contrast.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(contrast, text="Display percentiles:").pack(side=tk.LEFT)
        ttk.Entry(contrast, textvariable=self.low_percentile_var, width=7).pack(
            side=tk.LEFT, padx=(5, 2)
        )
        ttk.Label(contrast, text="to").pack(side=tk.LEFT)
        ttk.Entry(contrast, textvariable=self.high_percentile_var, width=7).pack(
            side=tk.LEFT, padx=(2, 5)
        )
        ttk.Button(contrast, text="Apply contrast", command=self.apply_contrast).pack(side=tk.LEFT)
        ttk.Checkbutton(
            contrast,
            text="Smooth display",
            variable=self.smooth_var,
            command=self.schedule_render,
        ).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Label(
            contrast,
            text="Display conversion only; analytical TIFF data is never modified.",
        ).pack(side=tk.LEFT, padx=(18, 0))

        panes = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True)
        file_panel = ttk.Frame(panes, padding=(6, 4, 4, 4), width=390)
        view_panel = ttk.Frame(panes, padding=(4, 4, 6, 4))
        panes.add(file_panel, weight=0)
        panes.add(view_panel, weight=1)

        ttk.Label(file_panel, text="Search loaded TIFFs:").pack(anchor=tk.W)
        self.search_entry = ttk.Entry(file_panel, textvariable=self.search_var)
        self.search_entry.pack(fill=tk.X, pady=(2, 5))
        self.search_var.trace_add("write", lambda *_: self.refresh_file_list())

        list_frame = ttk.Frame(file_panel)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.file_list = tk.Listbox(list_frame, exportselection=False, width=52)
        file_y = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.file_list.yview)
        file_x = ttk.Scrollbar(list_frame, orient=tk.HORIZONTAL, command=self.file_list.xview)
        self.file_list.configure(yscrollcommand=file_y.set, xscrollcommand=file_x.set)
        self.file_list.grid(row=0, column=0, sticky="nsew")
        file_y.grid(row=0, column=1, sticky="ns")
        file_x.grid(row=1, column=0, sticky="ew")
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)
        self.count_label = ttk.Label(file_panel, text="0 TIFF files")
        self.count_label.pack(anchor=tk.W, pady=(5, 0))

        view_panel.rowconfigure(0, weight=1)
        view_panel.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            view_panel,
            background="#171717",
            highlightthickness=0,
            cursor="fleur",
        )
        self.horizontal = ttk.Scrollbar(
            view_panel, orient=tk.HORIZONTAL, command=self.horizontal_scroll
        )
        self.vertical = ttk.Scrollbar(
            view_panel, orient=tk.VERTICAL, command=self.vertical_scroll
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vertical.grid(row=0, column=1, sticky="ns")
        self.horizontal.grid(row=1, column=0, sticky="ew")

        status = ttk.Label(
            self.root,
            textvariable=self.status_var,
            anchor=tk.W,
            padding=(7, 4),
        )
        status.pack(side=tk.BOTTOM, fill=tk.X)

    def _bind_events(self):
        self.file_list.bind("<<ListboxSelect>>", self.on_file_selected)
        self.canvas.bind("<Configure>", lambda _event: self.schedule_render(40))
        self.canvas.bind("<ButtonPress-1>", self.start_pan)
        self.canvas.bind("<B1-Motion>", self.drag_pan)
        self.canvas.bind("<ButtonRelease-1>", lambda _event: setattr(self, "drag_start", None))
        self.canvas.bind("<MouseWheel>", self.mousewheel_zoom)
        self.canvas.bind("<Button-4>", lambda event: self.zoom_at(1.25, event.x, event.y))
        self.canvas.bind("<Button-5>", lambda event: self.zoom_at(1 / 1.25, event.x, event.y))
        self.canvas.bind("<Motion>", self.update_cursor_status)
        self.root.bind("<Control-o>", lambda _event: self.choose_files())
        self.root.bind("<Control-f>", self.focus_search)
        self.root.bind("<Control-Key-0>", lambda _event: self.fit_image())
        self.root.bind("<KeyPress-plus>", lambda _event: self.zoom(1.25))
        self.root.bind("<KeyPress-minus>", lambda _event: self.zoom(1 / 1.25))
        self.root.bind("<Next>", lambda _event: self.next_file())
        self.root.bind("<Prior>", lambda _event: self.previous_file())

    def focus_search(self, _event=None):
        self.search_entry.focus_set()
        self.search_entry.selection_range(0, tk.END)
        return "break"

    def choose_files(self):
        filenames = filedialog.askopenfilenames(
            parent=self.root,
            title="Add full-resolution TIFF files",
            filetypes=[("TIFF images", "*.tif *.tiff"), ("All files", "*.*")],
        )
        if filenames:
            self.add_inputs(filenames, recursive=False)

    def choose_folder(self):
        folder = filedialog.askdirectory(parent=self.root, title="Search a folder for TIFF files")
        if folder:
            self.add_inputs([folder], recursive=True)

    def add_inputs(self, inputs, recursive=True):
        self.status_var.set("Searching for TIFF files...")
        self.root.update_idletasks()
        found = discover_tiffs(inputs, recursive=recursive)
        existing = {str(path).casefold(): path for path in self.paths}
        for path in found:
            existing[str(path).casefold()] = path
        self.paths = sorted(existing.values(), key=_natural_sort_key)
        self.refresh_file_list()
        if not found:
            self.status_var.set("No TIFF files were found in the selected location.")
            return
        if self.current_path is None and self.visible_paths:
            self.select_visible_index(0)
        else:
            self.status_var.set(f"Added {len(found)} TIFF file(s).")

    def refresh_file_list(self):
        query = self.search_var.get().strip().casefold()
        selected = self.current_path
        self.visible_paths = [
            path for path in self.paths if not query or query in str(path).casefold()
        ]
        self.file_list.delete(0, tk.END)
        for path in self.visible_paths:
            self.file_list.insert(tk.END, str(path))
        self.count_label.configure(
            text=f"{len(self.visible_paths)} shown / {len(self.paths)} loaded TIFF files"
        )
        if selected in self.visible_paths:
            index = self.visible_paths.index(selected)
            self.file_list.selection_set(index)
            self.file_list.see(index)

    def select_visible_index(self, index: int):
        if not self.visible_paths:
            return
        index %= len(self.visible_paths)
        self.file_list.selection_clear(0, tk.END)
        self.file_list.selection_set(index)
        self.file_list.activate(index)
        self.file_list.see(index)
        self.load_path(self.visible_paths[index])

    def on_file_selected(self, _event=None):
        selection = self.file_list.curselection()
        if selection:
            path = self.visible_paths[int(selection[0])]
            if path != self.current_path:
                self.load_path(path)

    def previous_file(self):
        if not self.visible_paths:
            return
        index = self.visible_paths.index(self.current_path) if self.current_path in self.visible_paths else 0
        self.select_visible_index(index - 1)

    def next_file(self):
        if not self.visible_paths:
            return
        index = self.visible_paths.index(self.current_path) if self.current_path in self.visible_paths else -1
        self.select_visible_index(index + 1)

    def remove_selected(self):
        selection = self.file_list.curselection()
        if not selection:
            return
        remove_path = self.visible_paths[int(selection[0])]
        self.paths = [path for path in self.paths if path != remove_path]
        if self.current_path == remove_path:
            self._close_source()
        self.refresh_file_list()
        if self.visible_paths and self.current_path is None:
            self.select_visible_index(min(int(selection[0]), len(self.visible_paths) - 1))

    def clear_files(self):
        self._close_source()
        self.paths = []
        self.visible_paths = []
        self.refresh_file_list()
        self.canvas.delete("all")
        self.status_var.set("File list cleared.")

    def _close_source(self):
        if self.source is not None:
            self.source.close()
        self.source = None
        self.current_path = None
        self.photo = None
        self.image_item = None

    def load_path(self, path: Path):
        try:
            low = float(self.low_percentile_var.get())
            high = float(self.high_percentile_var.get())
            new_source = TiffImageSource(path, low, high)
        except Exception as exc:
            messagebox.showerror("Cannot open TIFF", f"{path}\n\n{exc}", parent=self.root)
            self.status_var.set(f"Could not open {path.name}: {exc}")
            return
        old_source = self.source
        self.source = new_source
        self.current_path = path
        if old_source is not None:
            old_source.close()
        self.root.title(f"{path.name} - Full-resolution stitched TIFF viewer")
        self.center_x = new_source.width / 2.0
        self.center_y = new_source.height / 2.0
        self.root.after_idle(self.fit_image)

    def apply_contrast(self):
        if self.source is None:
            return
        try:
            self.source.recompute_windows(
                float(self.low_percentile_var.get()),
                float(self.high_percentile_var.get()),
            )
        except ValueError as exc:
            messagebox.showerror("Invalid contrast", str(exc), parent=self.root)
            return
        self.schedule_render()

    def fit_image(self):
        if self.source is None:
            return
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        self.scale = min(
            1.0,
            canvas_width / self.source.width,
            canvas_height / self.source.height,
        )
        self.scale = max(self.MIN_SCALE, self.scale)
        self.center_x = self.source.width / 2.0
        self.center_y = self.source.height / 2.0
        self.schedule_render()

    def actual_size(self):
        if self.source is None:
            return
        self.scale = 1.0
        self._clamp_center()
        self.schedule_render()

    def zoom(self, factor: float):
        self.zoom_at(factor, self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2)

    def zoom_at(self, factor: float, canvas_x: float, canvas_y: float):
        if self.source is None:
            return
        old_scale = self.scale
        new_scale = max(self.MIN_SCALE, min(self.MAX_SCALE, old_scale * factor))
        source_x = self.center_x + (canvas_x - self.canvas.winfo_width() / 2) / old_scale
        source_y = self.center_y + (canvas_y - self.canvas.winfo_height() / 2) / old_scale
        self.center_x = source_x - (canvas_x - self.canvas.winfo_width() / 2) / new_scale
        self.center_y = source_y - (canvas_y - self.canvas.winfo_height() / 2) / new_scale
        self.scale = new_scale
        self._clamp_center()
        self.schedule_render()

    def mousewheel_zoom(self, event):
        if event.delta:
            self.zoom_at(1.25 if event.delta > 0 else 1 / 1.25, event.x, event.y)
        return "break"

    def start_pan(self, event):
        self.canvas.focus_set()
        self.drag_start = (event.x, event.y, self.center_x, self.center_y)

    def drag_pan(self, event):
        if self.source is None or self.drag_start is None:
            return
        start_x, start_y, center_x, center_y = self.drag_start
        self.center_x = center_x - (event.x - start_x) / self.scale
        self.center_y = center_y - (event.y - start_y) / self.scale
        self._clamp_center()
        self.schedule_render(15)

    def _visible_span(self):
        if self.source is None:
            return 1.0, 1.0
        return (
            min(float(self.source.width), self.canvas.winfo_width() / self.scale),
            min(float(self.source.height), self.canvas.winfo_height() / self.scale),
        )

    def _clamp_center(self):
        if self.source is None:
            return
        span_x, span_y = self._visible_span()
        if span_x >= self.source.width:
            self.center_x = self.source.width / 2.0
        else:
            self.center_x = min(
                self.source.width - span_x / 2.0,
                max(span_x / 2.0, self.center_x),
            )
        if span_y >= self.source.height:
            self.center_y = self.source.height / 2.0
        else:
            self.center_y = min(
                self.source.height - span_y / 2.0,
                max(span_y / 2.0, self.center_y),
            )

    def horizontal_scroll(self, *args):
        self._scroll_axis("x", *args)

    def vertical_scroll(self, *args):
        self._scroll_axis("y", *args)

    def _scroll_axis(self, axis: str, *args):
        if self.source is None or not args:
            return
        span_x, span_y = self._visible_span()
        dimension = self.source.width if axis == "x" else self.source.height
        span = span_x if axis == "x" else span_y
        center = self.center_x if axis == "x" else self.center_y
        if args[0] == "moveto":
            center = float(args[1]) * dimension + span / 2.0
        elif args[0] == "scroll":
            units = int(args[1])
            amount = span * (0.8 if args[2] == "pages" else 0.1)
            center += units * amount
        if axis == "x":
            self.center_x = center
        else:
            self.center_y = center
        self._clamp_center()
        self.schedule_render()

    def schedule_render(self, delay=5):
        if self.render_after is not None:
            self.root.after_cancel(self.render_after)
        self.render_after = self.root.after(delay, self.render)

    def render(self):
        self.render_after = None
        if self.source is None:
            return
        self._clamp_center()
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        left = max(0.0, self.center_x - canvas_width / (2.0 * self.scale))
        top = max(0.0, self.center_y - canvas_height / (2.0 * self.scale))
        right = min(float(self.source.width), self.center_x + canvas_width / (2.0 * self.scale))
        bottom = min(float(self.source.height), self.center_y + canvas_height / (2.0 * self.scale))
        # Expand to integer source-pixel boundaries. At 1:1 this guarantees
        # exactly one display pixel per source pixel with no interpolation.
        sample_left = max(0, int(math.floor(left)))
        sample_top = max(0, int(math.floor(top)))
        sample_right = min(self.source.width, int(math.ceil(right)))
        sample_bottom = min(self.source.height, int(math.ceil(bottom)))
        target_width = max(1, int(round((sample_right - sample_left) * self.scale)))
        target_height = max(1, int(round((sample_bottom - sample_top) * self.scale)))
        canvas_x = int(round(canvas_width / 2 + (sample_left - self.center_x) * self.scale))
        canvas_y = int(round(canvas_height / 2 + (sample_top - self.center_y) * self.scale))
        try:
            display = self.source.render_region(
                sample_left,
                sample_top,
                sample_right,
                sample_bottom,
                target_width,
                target_height,
                smooth=self.smooth_var.get(),
            )
        except Exception as exc:
            self.status_var.set(f"Rendering failed: {exc}")
            return
        self.photo = ImageTk.PhotoImage(display)
        if self.image_item is None:
            self.image_item = self.canvas.create_image(
                canvas_x, canvas_y, anchor=tk.NW, image=self.photo, tags=("image",)
            )
        else:
            self.canvas.coords(self.image_item, canvas_x, canvas_y)
            self.canvas.itemconfigure(self.image_item, image=self.photo)
        self._update_scrollbars(left, top, right, bottom)
        self._update_status()

    def _update_scrollbars(self, left, top, right, bottom):
        self.horizontal.set(left / self.source.width, right / self.source.width)
        self.vertical.set(top / self.source.height, bottom / self.source.height)

    def update_cursor_status(self, event):
        if self.source is None:
            return
        source_x = int(self.center_x + (event.x - self.canvas.winfo_width() / 2) / self.scale)
        source_y = int(self.center_y + (event.y - self.canvas.winfo_height() / 2) / self.scale)
        value = self.source.pixel_value(source_x, source_y)
        self.cursor_text = (
            f" | cursor x={source_x:,}, y={source_y:,}, value={value}"
            if value is not None
            else ""
        )
        self._update_status()

    def _update_status(self):
        if self.source is None:
            return
        self.status_var.set(
            f"{self.current_path.name} | {self.source.description} | "
            f"zoom {self.scale * 100:.2f}%{self.cursor_text} | "
            "drag to pan; wheel to zoom; PageUp/PageDown changes file"
        )

    def close(self):
        if self.render_after is not None:
            self.root.after_cancel(self.render_after)
            self.render_after = None
        self._close_source()
        self.root.destroy()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help="TIFF files or folders to search recursively at startup",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only search the top level of startup folders",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    root = tk.Tk()
    FullResolutionTiffViewer(root, args.paths, recursive=not args.no_recursive)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
