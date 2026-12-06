"""Interactive explorer for the visiometry tools.

    python -m visiometry.gui [image]
    visiometry-gui [image]

Needs matplotlib (``pip install "visiometry[gui]"``) and Tkinter (bundled with the
python.org installers).

Pick a tool (circle / line), load an image or generate a synthetic one with a known
shape, set the search region with the mouse and run. The image shows the search
region, every caliper, the edge points (inliers / outliers) and the fit. Click a
caliper to see its intensity profile, derivative, threshold and subpixel peak.
"""

from __future__ import annotations

import math
import sys
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, ttk

import numpy as np

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Ellipse, Polygon
except ImportError as e:  # pragma: no cover
    raise ImportError("the GUI needs matplotlib: pip install 'visiometry[gui]'") from e

from .circle import measure_circle
from .edges import INTERPS, POLARITIES, SELECTS, SUBPIXELS
from .ellipse import ellipse_frame, measure_ellipse
from .fit import rectangle_corners
from .io import imread
from .line import measure_line
from .rectangle import measure_rectangle
from .synthetic import (
    make_circle_image,
    make_ellipse_image,
    make_line_image,
    make_rectangle_image,
)

CURV = ("auto (estimate)", "off", "known σ")
TOOLS = (("Circle", "circle"), ("Ellipse", "ellipse"), ("Line", "line"),
         ("Rectangle", "rectangle"))  # fmt: skip
CURVED = ("circle", "ellipse")  # tools with iterations and curvature correction
# synthetic shape parameters: (label, default) per shape
GEN_PARAMS = {
    "circle": [("center x", "100.3"), ("center y", "99.7"), ("radius", "40")],
    "ellipse": [("center x", "100.3"), ("center y", "99.7"), ("semi-axis a", "60"),
                ("semi-axis b", "35"), ("angle°", "20")],
    "line": [("point x", "100.3"), ("point y", "99.7"), ("angle°", "12")],
    "rectangle": [("center x", "100.3"), ("center y", "99.7"), ("width", "110"),
                  ("height", "60"), ("angle°", "15")],
}  # fmt: skip
HINTS = {
    "circle": "Left click: center · right click: radius (keeps the ring width).",
    "ellipse": "Left click: center · right click: semi-axis a and its angle · "
    "Shift + right click: semi-axis b.",
    "line": "Left click: start · right click: end. The arrow shows the search direction "
    "(right-hand side); polarity refers to it.",
    "rectangle": "Left click: center · right click: a corner (sets width and height) · "
    "Shift + right click: angle of the width side.",
}

# colours
BG, CARD, BORDER = "#f3f4f6", "#ffffff", "#e2e5ea"
TEXT, MUTED = "#1f2937", "#6b7280"
ACCENT, ACCENT_DARK = "#2563eb", "#1d4ed8"
OK_FG, OK_BG, BAD_FG, BAD_BG = "#15803d", "#dcfce7", "#b91c1c", "#fee2e2"
# overlay colours on the image (readable on dark and bright images)
C_ROI, C_CAL, C_SEL = "#facc15", "#60a5fa", "#e879f9"
C_IN, C_OUT, C_FIT, C_TRUE = "#22c55e", "#ef4444", "#22d3ee", "#fb7185"

TIPS = {
    "open": "PNG, JPEG, TIFF, BMP, PGM or .npy. Colour images are converted to gray.",
    "gen": "Exact parameters of the synthetic shape [px, deg]. Angles: 0° = +x, clockwise "
    "on screen.",
    "g_w": "Image width [px]",
    "g_h": "Image height [px]",
    "g_blur": "Gaussian blur σ of the optics [px]",
    "g_noise": "Gaussian noise σ [gray levels]",
    "g_clutter": "Number of random blobs near the edge (dirt, burrs)",
    "g_seed": "Random seed for noise and clutter",
    "cx": "Rough circle center x [px]. Left-click the image to set it.",
    "cy": "Rough circle center y [px]. Left-click the image to set it.",
    "r_min": "Inner radius of the search ring [px]. Right-click sets the radius, keeping the "
    "ring width.",
    "r_max": "Outer radius of the search ring [px]. Right-click sets the radius, keeping the "
    "ring width.",
    "a0": "Measure only an arc: start angle [deg]. 0° = +x (right), clockwise on screen.",
    "a1": "Measure only an arc: end angle [deg]. 0..360 = full circle.",
    "x0": "Nominal line start x [px]. Left-click the image to set the start.",
    "y0": "Nominal line start y [px]. Left-click the image to set the start.",
    "x1": "Nominal line end x [px]. Right-click the image to set the end.",
    "y1": "Nominal line end y [px]. Right-click the image to set the end.",
    "search": "Each caliper searches this many px to both sides of the nominal line.",
    "e_cx": "Rough ellipse center x [px]. Left-click the image to set it.",
    "e_cy": "Rough ellipse center y [px]. Left-click the image to set it.",
    "e_a": "Rough semi-axis a [px]. Right-click sets a and its angle.",
    "e_b": "Rough semi-axis b [px]. Shift + right-click sets it.",
    "e_ang": "Direction of the a axis [deg]. 0° = +x, clockwise on screen.",
    "e_search": "Each caliper searches this many px inside and outside the nominal ellipse.",
    "q_cx": "Rough rectangle center x [px]. Left-click the image to set it.",
    "q_cy": "Rough rectangle center y [px]. Left-click the image to set it.",
    "q_w": "Rough width [px] (along the angle). Right-click a corner to set width and height.",
    "q_h": "Rough height [px]. Right-click a corner to set width and height.",
    "q_ang": "Direction of the width side [deg]. Shift + right-click sets it.",
    "q_search": "Each caliper searches this many px inside and outside every side.",
    "interp": "bspline: cubic B-spline, no sub-pixel phase error. bilinear: about 2x faster "
    "but up to ~0.03 px error on edges parallel to the pixel grid.",
    "subpixel": "gauss: log-parabola, exact for a blurred edge. parabola: up to ~0.02 px "
    "phase error.",
    "n": "Number of calipers. Empty = automatic (about 1 per px of arc, 1 per 2 px of line).",
    "width": "Samples averaged along the edge per caliper, 1 px apart. More = less noise.",
    "smooth": "σ of the Gaussian derivative across the edge [px]. 1–2 is typical; larger "
    "suppresses noise.",
    "rel": "Ignore edges weaker than this × the median edge strength.",
    "polarity": "Intensity change across the edge, walking outwards (circle) or in the arrow "
    "direction (line).",
    "select": "Which edge to take when a caliper sees several.",
    "threshold": "RANSAC inlier distance [px]. Tightened automatically to 3× the measured "
    "edge noise.",
    "iterations": "Maximum passes (circle, ellipse). Calipers are re-placed on the fitted "
    "shape if it moved more than 0.2 px.",
    "curv": "Corrects the inward bias σ²κ/2 of a blurred curved edge (circle, ellipse). "
    "'auto' estimates σ from the edge width.",
    "sigma": "Known blur σ [px], used when curvature correction is 'known σ'.",
}


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return repr(v)


def _code(func: str, args: list[str], kw: dict) -> str:
    parts = args + [f"{k}={_fmt(v)}" for k, v in kw.items()]
    return f"res = vm.{func}(\n    " + ",\n    ".join(parts) + ",\n)"


# ------------------------------------------------------------------ widgets
class Tooltip:
    """Small help text that appears when the pointer rests on a widget."""

    def __init__(self, widget, text: str, delay: int = 450):
        self.widget, self.text, self.delay = widget, text, delay
        self._job = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _=None):
        self._hide()
        self._job = self.widget.after(self.delay, self._show)

    def _show(self):
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self._tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(tw, text=self.text, bg="#111827", fg="white", padx=8, pady=5, justify="left",
                 wraplength="3.1i", font=("Segoe UI", 9)).pack()  # fmt: skip

    def _hide(self, _=None):
        if self._job:
            self.widget.after_cancel(self._job)
            self._job = None
        if self._tip:
            self._tip.destroy()
            self._tip = None


class ScrollFrame(ttk.Frame):
    """Vertically scrollable container; put children into ``.body``."""

    def __init__(self, parent, width: int):
        super().__init__(parent, style="Side.TFrame")
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, width=width)
        self.bar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas, style="Side.TFrame")
        self._win = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.bar.pack(side=tk.RIGHT, fill=tk.Y)
        self.body.bind("<Configure>", self._sync)
        self.canvas.bind("<Configure>", self._sync)
        self.canvas.bind("<Enter>", lambda _: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda _: self.canvas.unbind_all("<MouseWheel>"))

    def _sync(self, _=None):
        self.canvas.itemconfigure(self._win, width=self.canvas.winfo_width())
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        fits = self.body.winfo_reqheight() <= self.canvas.winfo_height()
        if fits:
            self.canvas.yview_moveto(0)

    def _wheel(self, ev):
        if self.body.winfo_reqheight() > self.canvas.winfo_height():
            self.canvas.yview_scroll(int(-ev.delta / 120), "units")


def _setup_style(root: tk.Tk) -> None:
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name).configure(family="Segoe UI", size=10)
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=BG, foreground=TEXT, bordercolor=BORDER, lightcolor=CARD,
                 darkcolor=BORDER, troughcolor=BG, focuscolor=ACCENT)  # fmt: skip
    st.configure("Side.TFrame", background=BG)
    st.configure("Card.TFrame", background=CARD, bordercolor=BORDER, relief="solid", borderwidth=1)
    st.configure("Inner.TFrame", background=CARD)
    st.configure("Card.TLabel", background=CARD)
    st.configure("Section.TLabel", background=CARD, font=("Segoe UI Semibold", 11))
    st.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
    st.configure("Metric.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
    st.configure("Value.TLabel", background=CARD, font=("Segoe UI Semibold", 13))
    st.configure("Ok.TLabel", background=OK_BG, foreground=OK_FG, padding=(12, 4),
                 font=("Segoe UI Semibold", 10))  # fmt: skip
    st.configure("Bad.TLabel", background=BAD_BG, foreground=BAD_FG, padding=(12, 4),
                 font=("Segoe UI Semibold", 10))  # fmt: skip
    st.configure("Status.TLabel", background="#e5e7eb", foreground=MUTED, padding=(12, 4))
    st.configure("StatusErr.TLabel", background=BAD_BG, foreground=BAD_FG, padding=(12, 4))

    st.configure("TEntry", fieldbackground=CARD, padding=(6, 3), bordercolor=BORDER,
                 lightcolor=BORDER, darkcolor=BORDER)  # fmt: skip
    st.map("TEntry", bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
           fieldbackground=[("disabled", BG)], foreground=[("disabled", MUTED)])  # fmt: skip
    st.configure("TCombobox", fieldbackground=CARD, background=CARD, padding=(6, 3),
                 bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, arrowcolor=MUTED,
                 selectbackground=CARD, selectforeground=TEXT)  # fmt: skip
    st.map("TCombobox", fieldbackground=[("readonly", CARD), ("disabled", BG)],
           foreground=[("disabled", MUTED)], bordercolor=[("focus", ACCENT)],
           selectbackground=[("readonly", CARD)],
           selectforeground=[("readonly", TEXT)])  # fmt: skip
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 10))

    st.configure("TButton", background="#eef0f3", padding=(10, 5), bordercolor="#d5d9e0",
                 lightcolor="#eef0f3", darkcolor="#eef0f3", relief="flat")  # fmt: skip
    st.map("TButton", background=[("pressed", "#d5d9e0"), ("active", "#e2e5ea")],
           lightcolor=[("active", "#e2e5ea")], darkcolor=[("active", "#e2e5ea")],
           bordercolor=[("active", "#c3c8d0")])  # fmt: skip
    st.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT,
                 lightcolor=ACCENT, darkcolor=ACCENT, padding=(12, 8),
                 font=("Segoe UI Semibold", 11))  # fmt: skip
    st.map("Accent.TButton", background=[("pressed", ACCENT_DARK), ("active", ACCENT_DARK)],
           lightcolor=[("active", ACCENT_DARK)], darkcolor=[("active", ACCENT_DARK)],
           bordercolor=[("active", ACCENT_DARK)])  # fmt: skip

    for w in ("TCheckbutton", "TRadiobutton"):
        st.configure(w, background=CARD, indicatorbackground=CARD, indicatormargin=(0, 0, 6, 0))
        st.map(w, background=[("active", CARD)],
               indicatorbackground=[("selected", ACCENT), ("active", "#eef2ff")],
               indicatorforeground=[("selected", "white")])  # fmt: skip
    # segmented control built from Toolbutton-style radio buttons
    st.layout("Seg.TRadiobutton", st.layout("Toolbutton"))
    st.configure("Seg.TRadiobutton", background="#eef0f3", foreground=TEXT, padding=(4, 5),
                 anchor="center", relief="flat", borderwidth=0)  # fmt: skip
    st.map("Seg.TRadiobutton", background=[("selected", ACCENT), ("active", "#e2e5ea")],
           foreground=[("selected", "white")])  # fmt: skip

    st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 4, 0, 0))
    st.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(14, 5),
                 bordercolor=BORDER, lightcolor=BG)  # fmt: skip
    st.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", TEXT)],
           lightcolor=[("selected", CARD)])  # fmt: skip
    st.configure("TPanedwindow", background=BG)
    st.configure("Sash", sashthickness=6, gripcount=0, background=BG)
    st.configure("Vertical.TScrollbar", background="#d1d5db", troughcolor=BG, bordercolor=BG,
                 arrowcolor=MUTED, lightcolor="#d1d5db", darkcolor="#d1d5db")  # fmt: skip


def _style_axes(ax, title: str = "", xlabel: str = "") -> None:
    ax.set_facecolor(CARD)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cbd0d8")
    ax.tick_params(labelsize=8, colors=MUTED, length=3)
    ax.grid(True, color="#eef0f3", lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)


# ----------------------------------------------------------------------- app
class App:
    def __init__(self, root: tk.Tk, image_path: str | None = None):
        self.root = root
        root.title("visiometry explorer")
        root.configure(bg=BG)
        root.minsize(1100, 680)
        if sys.platform == "win32":
            root.state("zoomed")
        else:
            root.geometry("1500x900")
        # pixel sizes below are for 96 dpi; scale them on high-DPI screens
        self.s = max(1.0, root.winfo_fpixels("1i") / 96.0)
        _setup_style(root)
        self.img: np.ndarray | None = None
        self.truth: dict | None = None
        self.res = None
        self.dbg: dict = {}
        self.sel: int | None = None
        self._reset_view = True
        self._dragging = False
        self._ms = 0.0
        self.v: dict[str, tk.Variable] = {}
        self._curved_only: list = []
        self._build_ui()
        if image_path:
            self._safe(lambda: self.load_image(image_path))()
        else:
            self._safe(self.generate)()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        r = self.root
        r.columnconfigure(1, weight=1)
        r.rowconfigure(0, weight=1)

        side = ttk.Frame(r, style="Side.TFrame", padding=(10, 10, 4, 6))
        side.grid(row=0, column=0, sticky="ns")
        side.rowconfigure(0, weight=1)
        sf = ScrollFrame(side, width=int(330 * self.s))
        sf.grid(row=0, column=0, sticky="nsew")
        body = sf.body
        self._build_image_card(body)
        self._build_tool_card(body)
        self._build_edge_card(body)
        self._build_fit_card(body)
        self._build_view_card(body)
        run = ttk.Button(side, text="Measure", style="Accent.TButton", command=self._safe(self.run))
        run.grid(row=1, column=0, sticky="ew", pady=(8, 0), padx=(0, 14))
        Tooltip(run, "Run the measurement (Enter). It also runs after every ROI click.")

        main = ttk.Frame(r, style="Side.TFrame", padding=(6, 10, 10, 6))
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)
        self._build_summary(main)
        pw = ttk.Panedwindow(main, orient=tk.VERTICAL)
        pw.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        pw.add(self._build_figure(pw), weight=5)
        pw.add(self._build_details(pw), weight=1)

        self.status = ttk.Label(r, style="Status.TLabel", anchor="w")
        self.status.grid(row=1, column=0, columnspan=2, sticky="ew")
        r.bind("<Return>", lambda _: self._safe(self.run)())
        for key in ("<Left>", "<Right>", "<Shift-Left>", "<Shift-Right>"):
            r.bind(key, self._safe(self.on_key))
        self._tool_changed(run=False)

    def _card(self, parent, title: str) -> ttk.Frame:
        outer = ttk.Frame(parent, style="Card.TFrame", padding=(12, 10, 12, 12))
        outer.pack(fill=tk.X, pady=(0, 8), padx=(0, 6))
        ttk.Label(outer, text=title, style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        inner = ttk.Frame(outer, style="Inner.TFrame")
        inner.pack(fill=tk.X)
        for c in (1, 3):
            inner.columnconfigure(c, weight=1)
        return inner

    def _fields(self, parent, specs, row: int = 0, labels=None) -> int:
        """Two label/entry pairs per row."""
        for i, (key, label, default) in enumerate(specs):
            rr, c = row + i // 2, 2 * (i % 2)
            lbl = ttk.Label(parent, text=label, style="Card.TLabel")
            lbl.grid(row=rr, column=c, sticky="w", padx=(0 if c == 0 else 10, 6), pady=3)
            if labels is not None:
                labels.append(lbl)
            self.v[key] = tk.StringVar(value=default)
            e = ttk.Entry(parent, textvariable=self.v[key], width=8)
            e.grid(row=rr, column=c + 1, sticky="ew", pady=3)
            if key in TIPS:
                Tooltip(lbl, TIPS[key]), Tooltip(e, TIPS[key])
            if key == "iterations":
                self._curved_only.append(e)
        return row + (len(specs) + 1) // 2

    def _combo(self, parent, key, label, values, row, width=14) -> ttk.Combobox:
        lbl = ttk.Label(parent, text=label, style="Card.TLabel")
        lbl.grid(row=row, column=0, sticky="w", padx=(0, 6), pady=3)
        self.v.setdefault(key, tk.StringVar(value=values[0]))
        cb = ttk.Combobox(parent, textvariable=self.v[key], values=values, width=width,
                          state="readonly")  # fmt: skip
        cb.grid(row=row, column=1, columnspan=3, sticky="ew", pady=3)
        if key in TIPS:
            Tooltip(lbl, TIPS[key]), Tooltip(cb, TIPS[key])
        return cb

    def _segmented(self, parent, key, options, command=None) -> ttk.Frame:
        f = ttk.Frame(parent, style="Inner.TFrame")
        for i, (text, value) in enumerate(options):
            f.columnconfigure(i, weight=1)
            ttk.Radiobutton(f, text=text, value=value, variable=self.v[key],
                            style="Seg.TRadiobutton", command=command).grid(
                row=0, column=i, sticky="ew")  # fmt: skip
        return f

    def _build_image_card(self, body) -> None:
        f = self._card(body, "Image")
        b = ttk.Button(f, text="Open image…", command=self._safe(self.open_file))
        b.grid(row=0, column=0, columnspan=4, sticky="ew")
        Tooltip(b, TIPS["open"])
        ttk.Label(
            f, text="or generate a test image with a known shape:", style="Muted.TLabel"
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(10, 4))
        self.v["g_shape"] = tk.StringVar(value="circle")
        self._gen_shape = "circle"
        self._gen_vals = {k: [d for _, d in p] for k, p in GEN_PARAMS.items()}
        self._segmented(f, "g_shape", TOOLS, command=self._gen_labels).grid(
            row=2, column=0, columnspan=4, sticky="ew", pady=(0, 4)
        )
        # five shape-parameter slots; unused ones are hidden
        self._gen_slots = []
        for i in range(5):
            rr, c = 3 + i // 2, 2 * (i % 2)
            lbl = ttk.Label(f, style="Card.TLabel")
            lbl.grid(row=rr, column=c, sticky="w", padx=(0 if c == 0 else 10, 6), pady=3)
            self.v[f"g_p{i}"] = tk.StringVar()
            e = ttk.Entry(f, textvariable=self.v[f"g_p{i}"], width=8)
            e.grid(row=rr, column=c + 1, sticky="ew", pady=3)
            Tooltip(lbl, TIPS["gen"]), Tooltip(e, TIPS["gen"])
            self._gen_slots.append((lbl, e))
        specs = [
            ("g_blur", "blur σ", "1.2"), ("g_noise", "noise", "3"),
            ("g_clutter", "clutter", "0"), ("g_seed", "seed", "0"),
            ("g_w", "img width", "200"), ("g_h", "img height", "200"),
        ]  # fmt: skip
        row = self._fields(f, specs, row=6)
        ttk.Button(f, text="Generate", command=self._safe(self.generate)).grid(
            row=row, column=0, columnspan=4, sticky="ew", pady=(6, 0)
        )
        self._gen_labels(save=False)

    def _build_tool_card(self, body) -> None:
        f = self._card(body, "Measure")
        self.v["tool"] = tk.StringVar(value="circle")
        self._segmented(f, "tool", TOOLS, command=self._tool_changed).grid(
            row=0, column=0, columnspan=4, sticky="ew", pady=(0, 6)
        )
        specs = {
            "circle": [("cx", "center x", "100"), ("cy", "center y", "100"),
                       ("r_min", "r min", "34"), ("r_max", "r max", "46"),
                       ("a0", "from°", "0"), ("a1", "to°", "360")],
            "ellipse": [("e_cx", "center x", "100"), ("e_cy", "center y", "100"),
                        ("e_a", "semi-axis a", "57"), ("e_b", "semi-axis b", "37"),
                        ("e_ang", "angle°", "15"), ("e_search", "search ±px", "8")],
            "line": [("x0", "start x", "30"), ("y0", "start y", "100"), ("x1", "end x", "170"),
                     ("y1", "end y", "100"), ("search", "search ±px", "8")],
            "rectangle": [("q_cx", "center x", "100"), ("q_cy", "center y", "100"),
                          ("q_w", "width", "106"), ("q_h", "height", "63"),
                          ("q_ang", "angle°", "13"), ("q_search", "search ±px", "8")],
        }  # fmt: skip
        self.roi = {}
        for tool, spec in specs.items():
            fr = ttk.Frame(f, style="Inner.TFrame")
            fr.grid(row=1, column=0, columnspan=4, sticky="ew")
            self._fields(fr, spec)
            for c in (1, 3):
                fr.columnconfigure(c, weight=1)
            self.roi[tool] = fr
        self.hint = ttk.Label(f, style="Muted.TLabel", wraplength=int(290 * self.s), justify="left")
        self.hint.grid(row=2, column=0, columnspan=4, sticky="w", pady=(6, 0))

    def _build_edge_card(self, body) -> None:
        f = self._card(body, "Edge detection")
        row = self._fields(f, [
            ("n", "calipers", ""), ("width", "width", "5"),
            ("smooth", "smooth σ", "1.0"), ("rel", "min strength", "0.25"),
        ])  # fmt: skip
        self._combo(f, "polarity", "polarity", POLARITIES, row)
        self._combo(f, "select", "select", SELECTS, row + 1)
        self._combo(f, "interp", "interpolation", INTERPS, row + 2)
        self._combo(f, "subpixel", "subpixel", SUBPIXELS, row + 3)

    def _build_fit_card(self, body) -> None:
        f = self._card(body, "Fit")
        row = self._fields(
            f, [("threshold", "threshold px", "1.0"), ("iterations", "iterations", "2")]
        )
        lbl = ttk.Label(f, text="curvature", style="Card.TLabel")
        lbl.grid(row=row, column=0, sticky="w", padx=(0, 6), pady=3)
        self.v["curv"] = tk.StringVar(value=CURV[0])
        cb = ttk.Combobox(f, textvariable=self.v["curv"], values=CURV, width=14, state="readonly")
        cb.grid(row=row, column=1, columnspan=2, sticky="ew", pady=3)
        self.v["sigma"] = tk.StringVar(value="1.2")
        e = ttk.Entry(f, textvariable=self.v["sigma"], width=6)
        e.grid(row=row, column=3, sticky="ew", padx=(6, 0), pady=3)
        cb.bind("<<ComboboxSelected>>", lambda _: self._sync_states())
        Tooltip(lbl, TIPS["curv"]), Tooltip(cb, TIPS["curv"]), Tooltip(e, TIPS["sigma"])
        self._curv_cb, self._sigma_entry = cb, e
        self._curved_only += [cb, e]

    def _build_view_card(self, body) -> None:
        f = self._card(body, "View")
        layers = [("l_roi", "search region"), ("l_cal", "calipers"), ("l_pts", "edge points"),
                  ("l_fit", "fit"), ("l_truth", "true shape")]  # fmt: skip
        for i, (k, txt) in enumerate(layers):
            self.v[k] = tk.BooleanVar(value=True)
            ttk.Checkbutton(f, text=txt, variable=self.v[k], command=self._safe(self.render)).grid(
                row=i // 2, column=2 * (i % 2), columnspan=2, sticky="w", pady=2
            )
        ttk.Label(f, text="mouse click on the image:", style="Muted.TLabel").grid(
            row=3, column=0, columnspan=4, sticky="w", pady=(8, 4)
        )
        self.v["click"] = tk.StringVar(value="roi")
        self._segmented(f, "click", (("Set search region", "roi"), ("Inspect profile", "profile")),
                        command=self._update_status).grid(row=4, column=0, columnspan=4,
                                                          sticky="ew")  # fmt: skip

    def _build_summary(self, main) -> None:
        card = ttk.Frame(main, style="Card.TFrame", padding=(16, 10))
        card.grid(row=0, column=0, sticky="ew")
        card.columnconfigure(10, weight=1)
        self._metrics = []
        for i in range(5):
            t, v = tk.StringVar(), tk.StringVar()
            box = ttk.Frame(card, style="Inner.TFrame")
            box.grid(row=0, column=i, sticky="w", padx=(0, 28))
            ttk.Label(box, textvariable=t, style="Metric.TLabel").pack(anchor="w")
            ttk.Label(box, textvariable=v, style="Value.TLabel").pack(anchor="w")
            self._metrics.append((t, v, box))
        self.badge = ttk.Label(card, text="", style="Ok.TLabel")
        self.badge.grid(row=0, column=11, sticky="e")
        self.subline = ttk.Label(card, text="", style="Muted.TLabel")
        self.subline.grid(row=1, column=0, columnspan=12, sticky="w", pady=(6, 0))

    def _build_figure(self, parent) -> ttk.Frame:
        card = ttk.Frame(parent, style="Card.TFrame", padding=4)
        self.fig = Figure(figsize=(10, 8), dpi=100, facecolor=CARD)
        gs = self.fig.add_gridspec(2, 2, height_ratios=[2.5, 1], hspace=0.32, wspace=0.22)
        self.ax = self.fig.add_subplot(gs[0, :])
        self.axp = self.fig.add_subplot(gs[1, 0])
        self.axs = self.axp.twinx()
        self.axr = self.fig.add_subplot(gs[1, 1])
        self.fig.subplots_adjust(left=0.05, right=0.96, top=0.98, bottom=0.08)
        self.canvas = FigureCanvasTkAgg(self.fig, master=card)
        self.toolbar = NavigationToolbar2Tk(self.canvas, card, pack_toolbar=False)
        self.toolbar.configure(background=CARD)
        for w in self.toolbar.winfo_children():
            try:
                w.configure(background=CARD)
            except tk.TclError:
                pass
        self.toolbar.pack(side=tk.TOP, fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self._safe(self.on_click))
        self.canvas.mpl_connect("motion_notify_event", self._safe(self.on_drag))
        self.canvas.mpl_connect("button_release_event", lambda _: setattr(self, "_dragging", False))
        self.canvas.mpl_connect(
            "resize_event", lambda _: self._update_display() if hasattr(self, "_im") else None
        )
        return card

    def _build_details(self, parent) -> ttk.Notebook:
        nb = ttk.Notebook(parent)
        texts = []
        for title in ("Details", "Python code"):
            fr = ttk.Frame(nb, style="Card.TFrame", padding=(10, 6))
            t = tk.Text(fr, height=7, font=("Consolas", 10), wrap="none", relief="flat", bg=CARD,
                        fg=TEXT, highlightthickness=0, padx=4, pady=2)  # fmt: skip
            sb = ttk.Scrollbar(fr, command=t.yview)
            t.configure(yscrollcommand=sb.set)
            if title == "Python code":
                b = ttk.Button(fr, text="Copy", command=self._copy_code)
                b.pack(side=tk.RIGHT, anchor="n", padx=(6, 0))
            sb.pack(side=tk.RIGHT, fill=tk.Y)
            t.pack(fill=tk.BOTH, expand=True)
            nb.add(fr, text=title)
            texts.append(t)
        self.info, self.code = texts
        return nb

    # ------------------------------------------------------------- helpers
    def _num(self, key: str, typ=float, optional: bool = False):
        s = str(self.v[key].get()).strip()
        if optional and s == "":
            return None
        try:
            return typ(s)
        except ValueError:
            raise ValueError(f"invalid value in '{key}': {s!r}") from None

    def _set(self, key: str, value: float) -> None:
        self.v[key].set(f"{value:.6g}")

    def _safe(self, fn):
        def wrapper(*a):
            try:
                return fn(*a)
            except Exception as e:  # noqa: BLE001 - show any error to the user
                self.set_status(f"{type(e).__name__}: {e}", error=True)
                self.root.bell()

        return wrapper

    def set_status(self, text: str, error: bool = False) -> None:
        self.status.configure(text=text, style="StatusErr.TLabel" if error else "Status.TLabel")

    def _hint(self) -> str:
        if self.v["click"].get() == "profile":
            return "Click a caliper on the image to inspect it."
        return HINTS[self.v["tool"].get()]

    def _update_status(self) -> None:
        msg = self._hint()
        if self.res is not None:
            msg = (
                f"Measured in {self._ms:.1f} ms  ·  {msg}  ·  Pick a caliper: click or drag in "
                "the residual plot, ← / →, or Ctrl + click on the image."
            )
        self.set_status(msg)

    def _copy_code(self) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(self.code.get("1.0", "end-1c"))
        self.set_status("Python code copied to the clipboard.")

    def _gen_labels(self, save: bool = True) -> None:
        """Show the parameter slots of the selected synthetic shape (values are kept)."""
        if save:
            n_old = len(GEN_PARAMS[self._gen_shape])
            self._gen_vals[self._gen_shape] = [self.v[f"g_p{i}"].get() for i in range(n_old)]
        shape = self.v["g_shape"].get()
        self._gen_shape = shape
        params = GEN_PARAMS[shape]
        for i, (lbl, e) in enumerate(self._gen_slots):
            if i < len(params):
                lbl.configure(text=params[i][0])
                self.v[f"g_p{i}"].set(self._gen_vals[shape][i])
                lbl.grid(), e.grid()
            else:
                lbl.grid_remove(), e.grid_remove()

    def _sync_states(self) -> None:
        curved = self.v["tool"].get() in CURVED
        for w in self._curved_only:
            w.state(["!disabled"] if curved else ["disabled"])
        if curved:
            self._curv_cb.state(["readonly"])
            known = self.v["curv"].get() == CURV[2]
            self._sigma_entry.state(["!disabled"] if known else ["disabled"])

    def _tool_changed(self, run: bool = True) -> None:
        tool = self.v["tool"].get()
        for name, fr in self.roi.items():
            if name == tool:
                fr.grid()
            else:
                fr.grid_remove()
        self.hint.configure(text=HINTS[tool])
        self._sync_states()
        self.res, self.dbg, self.sel = None, {}, None
        if run and self.img is not None:
            self.run()
        else:
            self._update_status()

    def log(self, text: str) -> None:
        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, text)

    # --------------------------------------------------------------- image
    def open_file(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.pgm *.npy"),
                ("All files", "*"),
            ]
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str) -> None:
        img = imread(path)
        if img.ndim == 3:
            img = img[..., :3].mean(axis=2)
        self.img, self.truth = img, None
        h, w = img.shape
        r = min(h, w) / 4
        for k, v in (("cx", w / 2), ("cy", h / 2), ("r_min", r - 6), ("r_max", r + 6),
                     ("e_cx", w / 2), ("e_cy", h / 2), ("e_a", r * 1.2), ("e_b", r * 0.8),
                     ("e_ang", 0), ("q_cx", w / 2), ("q_cy", h / 2), ("q_w", 2.4 * r),
                     ("q_h", 1.6 * r), ("q_ang", 0), ("x0", w * 0.2), ("y0", h / 2),
                     ("x1", w * 0.8), ("y1", h / 2)):  # fmt: skip
            self._set(k, v)
        self.root.title(f"visiometry explorer — {path}")
        self._new_image()

    def generate(self) -> None:
        shape = self.v["g_shape"].get()
        size = (self._num("g_h", int), self._num("g_w", int))
        p = [self._num(f"g_p{i}") for i in range(len(GEN_PARAMS[shape]))]
        kw = dict(
            blur=self._num("g_blur"), noise=self._num("g_noise"),
            clutter=self._num("g_clutter", int), seed=self._num("g_seed", int),
        )  # fmt: skip
        self.v["tool"].set(shape)
        # deliberately imperfect initial guesses, as a user would click them
        if shape == "circle":
            self.img = make_circle_image(size, (p[0], p[1]), p[2], **kw)
            self.truth = dict(kind="circle", cx=p[0], cy=p[1], r=p[2])
            for k, v in (("cx", p[0] + 1.3), ("cy", p[1] - 0.8), ("r_min", max(p[2] - 6, 0)),
                         ("r_max", p[2] + 6), ("a0", 0), ("a1", 360)):  # fmt: skip
                self._set(k, v)
        elif shape == "ellipse":
            self.img = make_ellipse_image(size, (p[0], p[1]), (p[2], p[3]), p[4], **kw)
            self.truth = dict(kind="ellipse", e=tuple(p))
            for k, v in (("e_cx", p[0] + 1.3), ("e_cy", p[1] - 0.8), ("e_a", p[2] - 3),
                         ("e_b", p[3] + 2), ("e_ang", p[4] - 4)):  # fmt: skip
                self._set(k, v)
        elif shape == "rectangle":
            self.img = make_rectangle_image(size, (p[0], p[1]), (p[2], p[3]), p[4], **kw)
            self.truth = dict(kind="rectangle", q=tuple(p))
            for k, v in (("q_cx", p[0] + 1.3), ("q_cy", p[1] - 0.8), ("q_w", p[2] - 4),
                         ("q_h", p[3] + 3), ("q_ang", p[4] - 2)):  # fmt: skip
                self._set(k, v)
        else:
            self.img = make_line_image(size, (p[0], p[1]), p[2], **kw)
            self.truth = dict(kind="line", x=p[0], y=p[1], angle=p[2])
            t = math.radians(p[2] + 1.0)
            u = np.array([math.cos(t), math.sin(t)])
            m = np.array([p[0], p[1]]) + 1.5 * np.array([-u[1], u[0]])
            half = 0.35 * min(size)
            self._set("x0", m[0] - half * u[0]), self._set("y0", m[1] - half * u[1])
            self._set("x1", m[0] + half * u[0]), self._set("y1", m[1] + half * u[1])
        self.root.title("visiometry explorer — synthetic " + shape)
        self._new_image()

    def _new_image(self) -> None:
        self._reset_view = True
        self.res, self.dbg, self.sel = None, {}, None
        self._tool_changed(run=False)
        self.run()

    # ----------------------------------------------------------------- run
    def _common_kw(self) -> dict:
        tool = self.v["tool"].get()
        kw = {}
        n = self._num("n", int, optional=True)
        if n is not None:
            key = {"circle": "n_rays", "rectangle": "calipers_per_side"}.get(tool, "n_calipers")
            kw[key] = n
        kw["ray_width" if tool == "circle" else "caliper_width"] = self._num("width", int)
        kw.update(
            smooth=self._num("smooth"), polarity=self.v["polarity"].get(),
            select=self.v["select"].get(), rel_threshold=self._num("rel"),
            threshold=self._num("threshold"),
        )  # fmt: skip
        for key, default in (("interp", INTERPS[0]), ("subpixel", SUBPIXELS[0])):
            if self.v[key].get() != default:
                kw[key] = self.v[key].get()
        if tool in CURVED:
            kw["iterations"] = self._num("iterations", int)
            curv = self.v["curv"].get()
            if curv == CURV[1]:
                kw["curvature_correction"] = False
            elif curv == CURV[2]:
                kw["curvature_correction"] = self._num("sigma")
        return kw

    def run(self) -> None:
        if self.img is None:
            return
        tool = self.v["tool"].get()
        kw = self._common_kw()
        dbg: dict = {}
        if tool == "circle":
            center = (self._num("cx"), self._num("cy"))
            r0, r1 = self._num("r_min"), self._num("r_max")
            a = (self._num("a0"), self._num("a1"))
            if a != (0.0, 360.0):
                kw["angle_range"] = a
            args = [center, r0, r1]
            names = ["img", f"center={_fmt(center)}", f"r_min={_fmt(r0)}", f"r_max={_fmt(r1)}"]
            fn = measure_circle
        elif tool == "ellipse":
            center = (self._num("e_cx"), self._num("e_cy"))
            axes = (self._num("e_a"), self._num("e_b"))
            ang = self._num("e_ang")
            kw["search"] = self._num("e_search")
            args = [center, axes, ang]
            names = ["img", f"center={_fmt(center)}", f"axes={_fmt(axes)}", f"angle={_fmt(ang)}"]
            fn = measure_ellipse
        elif tool == "rectangle":
            center = (self._num("q_cx"), self._num("q_cy"))
            size = (self._num("q_w"), self._num("q_h"))
            ang = self._num("q_ang")
            kw["search"] = self._num("q_search")
            args = [center, size, ang]
            names = ["img", f"center={_fmt(center)}", f"size={_fmt(size)}", f"angle={_fmt(ang)}"]
            fn = measure_rectangle
        else:
            p0 = (self._num("x0"), self._num("y0"))
            p1 = (self._num("x1"), self._num("y1"))
            kw["search"] = self._num("search")
            args = [p0, p1]
            names = ["img", f"start={_fmt(p0)}", f"end={_fmt(p1)}"]
            fn = measure_line
        t0 = time.perf_counter()
        res = fn(self.img, *args, debug=dbg, **kw)
        self._ms = 1000 * (time.perf_counter() - t0)
        self.res, self.dbg = res, dbg
        if self.sel is None or self.sel >= len(res.edge_points):
            ok = np.flatnonzero(res.edge_points.valid)
            self.sel = int(ok[0]) if len(ok) else 0
        self.log(self._result_text())
        self.code.delete("1.0", tk.END)
        self.code.insert(tk.END, "import visiometry as vm\n\n" + _code(fn.__name__, names, kw))
        self._update_summary()
        self._update_status()
        self.render()

    def _truth_errors(self) -> dict | None:
        r, t = self.res, self.truth
        if not (t and t["kind"] == self.v["tool"].get() and np.isfinite(r.rms)):
            return None

        def da(a, b):
            return ((a - b + 90) % 180) - 90

        if t["kind"] == "circle":
            return {"center": math.hypot(r.cx - t["cx"], r.cy - t["cy"]),
                    "radius": r.radius - t["r"]}  # fmt: skip
        if t["kind"] == "ellipse":
            cx, cy, a, b, ang = t["e"]
            if b > a:  # results always have a >= b
                a, b, ang = b, a, ang + 90
            return {"center": math.hypot(r.cx - cx, r.cy - cy), "a": r.a - a, "b": r.b - b,
                    "angle": da(r.angle, ang)}  # fmt: skip
        if t["kind"] == "rectangle":
            cx, cy, w, h, ang = t["q"]
            return {"center": math.hypot(r.cx - cx, r.cy - cy), "width": r.width - w,
                    "height": r.height - h, "angle": da(r.angle, ang)}  # fmt: skip
        return {"angle": da(r.angle, t["angle"]), "position": r.distance(t["x"], t["y"])}

    def _update_summary(self) -> None:
        r = self.res
        tool = self.v["tool"].get()
        good = np.isfinite(r.rms)
        inliers = f"{r.n_inliers} / {r.n_calipers}"

        def f(v, d=4, unit=""):
            return f"{v:.{d}f}{unit}" if good else "—"

        def xy(x, y):
            return f"{f(x)}, {f(y)}" if good else "—"

        if tool == "circle":
            items = [("Center (x, y)", xy(r.cx, r.cy)), ("Radius", f(r.radius)),
                     ("Diameter", f(r.diameter))]  # fmt: skip
        elif tool == "ellipse":
            items = [("Center (x, y)", xy(r.cx, r.cy)), ("Semi-axes a, b", xy(r.a, r.b)),
                     ("Angle", f(r.angle, unit="°"))]  # fmt: skip
        elif tool == "rectangle":
            size = f"{f(r.width)} × {f(r.height)}" if good else "—"
            items = [("Center (x, y)", xy(r.cx, r.cy)), ("Size (w × h)", size),
                     ("Angle", f(r.angle, unit="°"))]  # fmt: skip
        else:
            length = float(np.hypot(*(r.end - r.start))) if good else np.nan
            items = [("Point (x, y)", xy(r.point[0], r.point[1])), ("Angle", f(r.angle, unit="°")),
                     ("Length", f(length, 2))]  # fmt: skip
        items += [("RMS", f(r.rms, unit=" px")), ("Inliers", inliers)]
        for (t, v, _), (title, value) in zip(self._metrics, items, strict=True):
            t.set(title), v.set(value)
        self.badge.configure(
            text="OK" if r.ok else "CHECK", style="Ok.TLabel" if r.ok else "Bad.TLabel"
        )
        sub = []
        err = self._truth_errors()
        if err:
            parts = [f"{k} {v:+.4f}{'°' if k == 'angle' else ' px'}" for k, v in err.items()]
            sub.append("Error vs. true shape:  " + "   ".join(parts))
        if r.message:
            sub.append(r.message)
        self.subline.configure(text="   ·   ".join(sub))

    def _result_text(self) -> str:
        r = self.res
        tool = self.v["tool"].get()
        if tool == "circle":
            lines = [
                f"center           = ({r.cx:.4f}, {r.cy:.4f})",
                f"radius           = {r.radius:.4f}   diameter = {r.diameter:.4f}",
                f"curvature corr.  = {r.radius_correction:+.4f}  (σ_psf = {r.psf_sigma:.3f})",
            ]
        elif tool == "ellipse":
            lines = [
                f"center           = ({r.cx:.4f}, {r.cy:.4f})",
                f"semi-axes a, b   = {r.a:.4f}, {r.b:.4f}   (axes {2 * r.a:.4f} × {2 * r.b:.4f})",
                f"angle            = {r.angle:.4f}°",
                f"σ_psf            = {r.psf_sigma:.3f}",
            ]
        elif tool == "rectangle":
            lines = [
                f"center           = ({r.cx:.4f}, {r.cy:.4f})",
                f"size w × h       = {r.width:.4f} × {r.height:.4f}",
                f"angle            = {r.angle:.4f}°",
            ]
            if np.isfinite(r.width):
                names = ("top-left", "top-right", "bottom-right", "bottom-left")
                lines += [f"{n:<16} = ({c[0]:.3f}, {c[1]:.3f})"
                          for n, c in zip(names, r.corners, strict=True)]  # fmt: skip
        else:
            lines = [
                f"point            = ({r.point[0]:.4f}, {r.point[1]:.4f})",
                f"angle            = {r.angle:.4f}°",
                f"start            = ({r.start[0]:.3f}, {r.start[1]:.3f})",
                f"end              = ({r.end[0]:.3f}, {r.end[1]:.3f})",
            ]
        lines += [
            f"rms              = {r.rms:.4f} px",
            f"inliers          = {r.n_inliers}/{r.n_calipers}  (edge found on {r.n_valid})",
            f"ok               = {r.ok}" + (f"  — {r.message}" if r.message else ""),
        ]
        err = self._truth_errors()
        if err:
            lines.append("")
            lines += [f"{k + ' error':<16} = {v:+.4f}{'°' if k == 'angle' else ' px'}"
                      for k, v in err.items()]  # fmt: skip
        return "\n".join(lines)

    # ------------------------------------------------- caliper selection
    def select_caliper(self, i: int) -> None:
        """Select caliper ``i`` (clipped). Only the highlight and the profile are
        redrawn, so dragging through the calipers stays smooth."""
        if self.res is None:
            return
        i = int(np.clip(i, 0, len(self.res.edge_points) - 1))
        if i == self.sel:
            return
        self.sel = i
        line, vline = getattr(self, "_sel_line", None), getattr(self, "_sel_vline", None)
        if line is None or line.axes is None or vline is None or vline.axes is None:
            self.render()
            return
        X, Y = self.dbg["X"], self.dbg["Y"]
        line.set_data([X[i, 0], X[i, -1]], [Y[i, 0], Y[i, -1]])
        vline.set_xdata([i, i])
        self.draw_profile()
        self.canvas.draw_idle()

    def _nearest_caliper(self, x: float, y: float) -> int | None:
        if "X" not in self.dbg:
            return None
        d = np.hypot(self.dbg["X"] - x, self.dbg["Y"] - y)
        return int(np.nanargmin(np.nanmin(d, axis=1)))

    def on_drag(self, ev) -> None:
        """Dragging in the residual plot scrubs through the calipers."""
        if self._dragging and ev.inaxes is self.axr and ev.xdata is not None:
            self.select_caliper(round(ev.xdata))

    def on_key(self, ev) -> None:
        """← / → step the selected caliper (Shift: by 10), unless typing in a field."""
        widget = getattr(ev, "widget", None) or self.root.focus_get()
        if isinstance(widget, (ttk.Entry, tk.Entry, tk.Text)):  # ttk.Combobox is an Entry
            return
        step = (10 if ev.state & 0x1 else 1) * (1 if ev.keysym == "Right" else -1)
        if self.sel is not None:
            self.select_caliper(self.sel + step)

    def on_click(self, ev) -> None:
        if self.img is None or self.toolbar.mode or ev.xdata is None:
            return
        gui = getattr(ev, "guiEvent", None)
        state = getattr(gui, "state", 0) if gui is not None else 0
        shift = bool(ev.key and "shift" in ev.key) or bool(state & 0x1)
        ctrl = bool(ev.key and ("control" in ev.key or "ctrl" in ev.key)) or bool(state & 0x4)
        if ev.inaxes is self.axr and self.res is not None:
            self._dragging = ev.button == 1
            self.select_caliper(round(ev.xdata))
            return
        if ev.inaxes is not self.ax:
            return
        x, y = ev.xdata, ev.ydata
        if self.v["click"].get() == "profile" or ctrl:
            i = self._nearest_caliper(x, y)
            if i is not None:
                self.select_caliper(i)
            return
        tool = self.v["tool"].get()
        left, right = ev.button == 1, ev.button == 3
        if tool == "circle":
            if left:
                self._set("cx", x), self._set("cy", y)
            elif right:
                r = math.hypot(x - self._num("cx"), y - self._num("cy"))
                half = 0.5 * (self._num("r_max") - self._num("r_min"))
                self._set("r_min", max(r - half, 0)), self._set("r_max", r + half)
        elif tool in ("ellipse", "rectangle"):
            p = "e" if tool == "ellipse" else "q"
            if left:
                self._set(f"{p}_cx", x), self._set(f"{p}_cy", y)
            elif right:
                dx, dy = x - self._num(f"{p}_cx"), y - self._num(f"{p}_cy")
                if tool == "ellipse" and shift:
                    self._set("e_b", math.hypot(dx, dy))
                elif tool == "ellipse":
                    self._set("e_a", math.hypot(dx, dy))
                    self._set("e_ang", math.degrees(math.atan2(dy, dx)))
                elif shift:
                    self._set("q_ang", math.degrees(math.atan2(dy, dx)))
                else:
                    t = math.radians(self._num("q_ang"))
                    self._set("q_w", 2 * abs(dx * math.cos(t) + dy * math.sin(t)))
                    self._set("q_h", 2 * abs(-dx * math.sin(t) + dy * math.cos(t)))
        else:
            if left:
                self._set("x0", x), self._set("y0", y)
            elif right:
                self._set("x1", x), self._set("y1", y)
        self.run()

    def _new_axes_image(self) -> None:
        """Set up the image axes for a new image (the view is reset)."""
        ax, img = self.ax, self.img
        ax.clear()  # also resets the axes callbacks
        ax.set_axis_off()
        h, w = img.shape[:2]
        # fixed gray scale for the whole image, so zooming does not change contrast
        step = max(1, int(math.sqrt(img.size / 1e6)))
        lo, hi = np.percentile(img[::step, ::step], [0.1, 99.9])
        if hi <= lo:
            lo, hi = float(img.min()), float(img.max()) + 1e-9
        self._im = ax.imshow(np.zeros((1, 1)), cmap="gray", interpolation="nearest", vmin=lo,
                             vmax=hi)  # fmt: skip
        ax.set_xlim(-0.5, w - 0.5), ax.set_ylim(h - 0.5, -0.5)
        ax.set_autoscale_on(False)
        ax.callbacks.connect("xlim_changed", self._update_display)
        ax.callbacks.connect("ylim_changed", self._update_display)
        self._update_display()

    def _update_display(self, *_) -> None:
        """Show only the visible part of the image, decimated to screen resolution.

        matplotlib resamples the whole array on every redraw, which made clicks on a
        4096x4096 image take about a second. This keeps every redraw at screen size;
        zoomed in, the pixels are shown 1:1. Display only: measuring uses the full image.
        """
        img, ax = self.img, self.ax
        h, w = img.shape[:2]
        (xa, xb), (ya, yb) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        c0, c1 = max(int(math.floor(xa + 0.5)), 0), min(int(math.ceil(xb + 0.5)), w)
        r0, r1 = max(int(math.floor(ya + 0.5)), 0), min(int(math.ceil(yb + 0.5)), h)
        if c1 <= c0 or r1 <= r0:
            return
        box = ax.get_window_extent()
        k = max(1, int(max((c1 - c0) / max(box.width, 1), (r1 - r0) / max(box.height, 1))))
        sub = img[r0:r1:k, c0:c1:k]
        nr, nc = sub.shape[:2]
        self._im.set_data(sub)
        self._im.set_extent((c0 - 0.5, c0 + nc * k - 0.5, r0 + nr * k - 0.5, r0 - 0.5))

    def render(self) -> None:
        ax = self.ax
        if self._reset_view:
            self._new_axes_image()
            self._reset_view = False
        else:  # keep the image and the view, replace only the overlays
            for a in [*ax.lines, *ax.patches, *ax.collections, *ax.texts]:
                a.remove()
        tool = self.v["tool"].get()
        on = {k: self.v[k].get() for k in ("l_roi", "l_cal", "l_pts", "l_fit", "l_truth")}
        if on["l_roi"]:
            self._draw_roi(tool)
        d = self.dbg
        if on["l_cal"] and "X" in d:
            X, Y = d["X"], d["Y"]
            if tool in CURVED:
                segs = np.stack([np.c_[X[:, 0], Y[:, 0]], np.c_[X[:, -1], Y[:, -1]]], axis=1)
                ax.add_collection(LineCollection(segs, colors=C_CAL, lw=0.6, alpha=0.45))
            else:
                hw = d["half_width"] * d["u"]
                a, b = np.c_[X[:, 0], Y[:, 0]], np.c_[X[:, -1], Y[:, -1]]
                boxes = np.stack([a - hw, a + hw, b + hw, b - hw], axis=1)
                ax.add_collection(PolyCollection(boxes, facecolors="none", edgecolors=C_CAL,
                                                 linewidths=0.6, alpha=0.55))  # fmt: skip
            if self.sel is not None and self.sel < len(X):
                i = self.sel
                (self._sel_line,) = ax.plot([X[i, 0], X[i, -1]], [Y[i, 0], Y[i, -1]], color=C_SEL,
                                            lw=2.2)  # fmt: skip
        ep = self.res.edge_points if self.res is not None else None
        if on["l_pts"] and ep is not None:
            inl, out = ep.inlier, ep.valid & ~ep.inlier
            ax.plot(ep.x[inl], ep.y[inl], ".", color=C_IN, ms=4)
            ax.plot(ep.x[out], ep.y[out], "x", color=C_OUT, ms=5, mew=1.2)
        if on["l_fit"] and self.res is not None and np.isfinite(self.res.rms):
            self._draw_fit(tool)
        t = self.truth
        if on["l_truth"] and t:
            if t["kind"] == "circle":
                ax.add_patch(
                    Circle((t["cx"], t["cy"]), t["r"], fill=False, ec=C_TRUE, ls=":", lw=1)
                )
            elif t["kind"] == "ellipse":
                cx, cy, a, b, ang = t["e"]
                ax.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=ang, fill=False, ec=C_TRUE,
                                     ls=":", lw=1))  # fmt: skip
            elif t["kind"] == "rectangle":
                ax.add_patch(Polygon(rectangle_corners(t["q"]), closed=True, fill=False,
                                     ec=C_TRUE, ls=":", lw=1))  # fmt: skip
            else:
                a = math.radians(t["angle"])
                L = 2 * max(self.img.shape)
                dx, dy = L * math.cos(a), L * math.sin(a)
                ax.plot([t["x"] - dx, t["x"] + dx], [t["y"] - dy, t["y"] + dy], ":", color=C_TRUE,
                        lw=1)  # fmt: skip
        self.draw_profile()
        self.draw_residuals()
        self.canvas.draw_idle()

    def _draw_roi(self, tool: str) -> None:
        ax = self.ax
        if tool == "circle":
            cx, cy = self._num("cx"), self._num("cy")
            a0, a1 = self._num("a0"), self._num("a1")
            t = np.radians(
                np.linspace(a0, a1, 200) if abs(a1 - a0) < 360 else np.linspace(0, 360, 200)
            )
            for r in (self._num("r_min"), self._num("r_max")):
                ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), "--", color=C_ROI, lw=1)
            ax.plot([cx], [cy], "+", color=C_ROI, ms=10)
        elif tool == "ellipse":
            e = (self._num("e_cx"), self._num("e_cy"), self._num("e_a"), self._num("e_b"),
                 self._num("e_ang"))  # fmt: skip
            s = self._num("e_search")
            pts, nrm, _ = ellipse_frame(e, 240)
            for k in (-s, s):
                q = np.vstack([pts + k * nrm, pts[:1] + k * nrm[:1]])
                ax.plot(q[:, 0], q[:, 1], "--", color=C_ROI, lw=1)
            ax.plot([e[0]], [e[1]], "+", color=C_ROI, ms=10)
            t = math.radians(e[4])
            ax.plot([e[0], e[0] + e[2] * math.cos(t)], [e[1], e[1] + e[2] * math.sin(t)], ":",
                    color=C_ROI, lw=1)  # fmt: skip
        elif tool == "rectangle":
            q = (self._num("q_cx"), self._num("q_cy"), self._num("q_w"), self._num("q_h"),
                 self._num("q_ang"))  # fmt: skip
            s = self._num("q_search")
            for k in (-s, s):
                if q[2] + 2 * k > 0 and q[3] + 2 * k > 0:
                    c = rectangle_corners((q[0], q[1], q[2] + 2 * k, q[3] + 2 * k, q[4]))
                    ax.add_patch(Polygon(c, closed=True, fill=False, ec=C_ROI, ls="--", lw=1))
            ax.plot([q[0]], [q[1]], "+", color=C_ROI, ms=10)
        else:
            p0 = np.array([self._num("x0"), self._num("y0")])
            p1 = np.array([self._num("x1"), self._num("y1")])
            u = (p1 - p0) / max(np.hypot(*(p1 - p0)), 1e-9)
            n = np.array([-u[1], u[0]])
            s = self._num("search")
            band = [p0 - s * n, p1 - s * n, p1 + s * n, p0 + s * n]
            ax.add_patch(Polygon(band, closed=True, fill=False, ec=C_ROI, ls="--", lw=1))
            ax.plot(*zip(p0, p1, strict=True), color=C_ROI, lw=1)
            m = 0.5 * (p0 + p1)
            ax.annotate("", xy=m + 1.6 * s * n, xytext=m,
                        arrowprops=dict(arrowstyle="->", color=C_ROI, lw=1.5))  # fmt: skip
            ax.plot([p0[0]], [p0[1]], "o", color=C_ROI, ms=4)

    def _draw_fit(self, tool: str) -> None:
        r, ax = self.res, self.ax
        if tool == "circle":
            ax.add_patch(Circle((r.cx, r.cy), r.radius, fill=False, ec=C_FIT, lw=1.4))
            ax.plot([r.cx], [r.cy], "x", color=C_FIT, ms=8)
        elif tool == "ellipse":
            ax.add_patch(Ellipse((r.cx, r.cy), 2 * r.a, 2 * r.b, angle=r.angle, fill=False,
                                 ec=C_FIT, lw=1.4))  # fmt: skip
            ax.plot([r.cx], [r.cy], "x", color=C_FIT, ms=8)
        elif tool == "rectangle":
            ax.add_patch(Polygon(r.corners, closed=True, fill=False, ec=C_FIT, lw=1.4))
            ax.plot(*r.corners.T, "o", color=C_FIT, ms=3)
            ax.plot([r.cx], [r.cy], "x", color=C_FIT, ms=8)
        else:
            a = r.start - 0.1 * (r.end - r.start)
            b = r.end + 0.1 * (r.end - r.start)
            ax.plot([a[0], b[0]], [a[1], b[1]], color=C_FIT, lw=1.4)

    def draw_profile(self) -> None:
        axp, axs = self.axp, self.axs
        axp.clear(), axs.clear()
        d, i = self.dbg, self.sel
        if "profile" not in d or i is None or i >= len(d["profile"]):
            _style_axes(axp, "Profile — select a caliper")
            axs.set_axis_off()
            return
        axs.set_axis_on()
        circle = d["kind"] == "circle"
        s = d["s"]
        sig = d["signal"][i]
        thr = float(np.atleast_1d(d["threshold"])[i if np.ndim(d["threshold"]) else 0])
        if d["valid"][i]:
            pos = s[0] + d["pos"][i]
            title = f"Caliper {i}  ·  edge at {pos:.3f}  ·  strength {d['amplitude'][i]:.1f}"
        else:
            title = f"Caliper {i}  ·  no edge found"
        _style_axes(axp, title, "radius r [px]" if circle else "position along the normal [px]")
        axs.spines["top"].set_visible(False)
        axs.spines["left"].set_visible(False)
        axs.spines["right"].set_color("#fdba74")
        axs.tick_params(labelsize=8, colors="#ea580c", length=3)
        h = []
        h += axp.plot(s, d["profile"][i], color="#4b5563", lw=1.4, label="intensity")
        h += axs.plot(s, sig, color="#f97316", lw=1.4, label="derivative")
        if np.isfinite(thr):
            h.append(axs.axhline(thr, color="#f97316", ls=":", lw=1, label="threshold"))
        cand = np.zeros(len(sig), bool)
        cand[1:-1] = (sig[1:-1] >= sig[:-2]) & (sig[1:-1] > sig[2:]) & (sig[1:-1] >= thr)
        if cand.any():
            h += axs.plot(s[cand], sig[cand], "v", color="#f97316", ms=5, mfc="none",
                          label="candidates")  # fmt: skip
        if d["valid"][i]:
            j = d["index"][i]
            xs, ys = s[j - 1 : j + 2], sig[j - 1 : j + 2]
            cf = np.polyfit(xs - s[j], ys, 2)
            xx = np.linspace(xs[0], xs[-1], 40)
            axs.plot(xx, np.polyval(cf, xx - s[j]), color="#dc2626", lw=1)
            h += axs.plot(xs, ys, "o", color="#dc2626", ms=5, label="parabola fit")
            h.append(axp.axvline(s[0] + d["pos"][i], color=C_SEL, lw=1.4, label="subpixel edge"))
        axp.legend(
            handles=h,
            fontsize=7.5,
            loc="best",
            ncol=2,
            framealpha=0.85,
            facecolor=CARD,
            edgecolor="none",
        )

    def draw_residuals(self) -> None:
        ax = self.axr
        ax.clear()
        if self.res is None:
            _style_axes(ax, "Residuals")
            return
        ep = self.res.edge_points
        idx = np.arange(len(ep))
        res = ep.residual
        thr = self._num("threshold")
        rms = self.res.rms if np.isfinite(self.res.rms) else thr
        lim = max(1.5 * thr, 5 * rms)
        clip = np.clip(res, -lim, lim)
        far = np.abs(res) > lim
        inl, out = ep.inlier, ep.valid & ~ep.inlier
        _style_axes(ax, f"Residuals [px]  ·  rms {self.res.rms:.4f}",
                    "caliper #  (click or drag to select · ← / → to step)")  # fmt: skip
        ax.axhspan(-thr, thr, color="#eef2ff", zorder=0)
        ax.axhline(0, color="#9ca3af", lw=0.8)
        ax.plot(idx[inl], res[inl], ".", color=ACCENT, ms=3.5, label="inlier")
        ax.plot(idx[out & ~far], res[out & ~far], "x", color=C_OUT, ms=4, label="outlier")
        ax.plot(idx[out & far], clip[out & far], "^", color=C_OUT, ms=4, mfc="none")
        if self.sel is not None:
            self._sel_vline = ax.axvline(self.sel, color=C_SEL, lw=1.2)
        ax.set_ylim(-lim * 1.05, lim * 1.05)
        ax.set_xlim(-1, len(ep))
        ax.legend(
            fontsize=7.5,
            loc="upper right",
            ncol=2,
            framealpha=0.85,
            facecolor=CARD,
            edgecolor="none",
        )


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if sys.platform == "win32":  # crisp text on high-DPI screens
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    App(root, argv[0] if argv else None)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
