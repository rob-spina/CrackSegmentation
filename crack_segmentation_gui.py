"""crack_segmentation_gui.py: single-window Tk GUI for the crack/detachment segmentation tool (see smart_segmentation.py) -- reuses render_scene()/mouse_callback() unchanged via display/input hooks. Run with: python3 crack_segmentation_gui.py
"""
import sys
import os
import textwrap
import cv2
import time

import numpy as np
import tkinter as tk
from tkinter import simpledialog, messagebox, filedialog, ttk
from PIL import Image, ImageTk

from config import Config
from smart_segmentation import CrackSegmentation
from go_to_image import PagedChooser, NAME_KIND_LABELS, NAME_MARK
from crack_relabel import MARK_UNCERTAIN_CODE, MARK_NORMAL_CODE
from sam_autoseg import SAM_AUTOSEG_CODE, SAM_SETTINGS_CODE
from sam_accept import (SAM_ACCEPT_CODE, SAM_CANDIDATES_CODE, SAM_ACCEPT_ALL_CODE, SAM_OVERLAY_CODE,
                        SAM_YELLOW_CODE, SAM_ORANGE_CODE, SAM_DISCARD_LIGHT_CODE, SAM_DISCARD_DARK_CODE,
                        SAM_MODE_KEYS, SAM_EXCLUDE_CODE, SAM_ACCEPT_DARK_CODE, SAM_ACCEPT_LIGHT_CODE,
                        SAM_ACCEPT_EVERY_CODE, SAM_THRESHOLD_DIAL_CODE, SAM_THRESHOLD_DOWN_CODE,
                        SAM_THRESHOLD_UP_CODE, SAM_RECOMPUTE_MAP_CODE, SAM_CUT_CODE)
from delete_image import DELETE_IMAGE_CODE
from auto_ignore import AUTO_IGNORE_CODE
from ignore_regions import HIDE_IGNORE_GRID_CODE
from photo_files import PHOTO_FILES, PHOTO_FILE_KIND_BY_LABEL, PHOTO_FILE_LABEL_BY_KIND, PHOTO_FILE_MISSING
from active_learning import ACTIVE_LEARNING_CODE
from building_filter import (BUILDING_FILTER_CODE, BUILDING_FILTER_LABELLED, BUILDING_FILTER_TO_LABEL,
                             BUILDING_FILTER_ALL)
from issue_log import (ISSUE_LOG_CODE, ISSUE_LOG_VIEW_CODE, ISSUE_CATEGORIES, OTHER_CATEGORY, DISPLAY_FIELDS,
                       problem_text_it,
                       DESTINATION_KEYS, HEADINGS as ISSUE_HEADINGS, display_row as issue_display_row,
                       problem_text, read_issues, delete_issue_rows, is_done as issue_is_done,
                       is_in_progress as issue_is_in_progress, set_row_status as set_issue_row_status,
                       DONE as ISSUE_DONE, IN_PROGRESS as ISSUE_IN_PROGRESS, ISSUE_OPEN_CODE,
                       FILTER_FIELDS as ISSUE_FILTER_FIELDS, NO_GROUP as ISSUE_NO_GROUP, TODO as ISSUE_TODO,
                       NO_DESTINATION as ISSUE_NO_DESTINATION, filter_rows as issue_filter_rows,
                       filter_choices as issue_filter_choices)
from leonardo_link import LEONARDO_CODE, FIELDS as LEONARDO_FIELDS, save_settings as save_leonardo_settings
from building_groups import GROUP_PHOTOS_CODE, progress_text as group_progress_text
from review_flags import review_key, REVIEW_CODE, REVIEW_BY_DATE_CODE, REVIEW_FILTER_ONLY, REVIEW_FILTER_OTHERS, REVIEW_FILTER_ALL
from crack_branch_merge import MERGE_BRANCH_CODE, MERGE_BRANCH_EXIT_CODE


# Keyboard translation: Tk <KeyPress> event -> the same integer code
# cv2.waitKey() would have produced for the same physical keypress.

# Mapped explicitly by keysym (not event.char, unreliable for non-printable
# keys across platforms) for arrows, Enter, Backspace, Delete, and Escape.
_SPECIAL_KEYSYM_TO_CODE = {
    "Up": 0, "Down": 1, "Left": 2, "Right": 3,
    "Return": 13, "KP_Enter": 13,
    "BackSpace": 8,
    "Delete": 127,
    "Escape": 27,
}


# v1.3.0: Ctrl (Cmd on macOS) + key -> command code. C = make a blue crack uncertain, U = make a red crack normal.
_CTRL_KEYSYM_TO_CODE = {"c": MARK_UNCERTAIN_CODE, "u": MARK_NORMAL_CODE}


def ctrl_or_command_held(state):
    """Ctrl held, or Cmd (Mod1) on macOS, in a Tk event state."""
    mask = 0x0004 | (0x0008 if sys.platform == "darwin" else 0)
    return bool((state or 0) & mask)


def tk_key_event_to_code(event):
    """Translates one Tk <KeyPress> event into the integer code process_keypress() expects, matching what cv2.waitKey() would return. None if unmapped.
    """
    if event.keysym in _SPECIAL_KEYSYM_TO_CODE:
        return _SPECIAL_KEYSYM_TO_CODE[event.keysym]
    if ctrl_or_command_held(getattr(event, "state", 0)):
        code = _CTRL_KEYSYM_TO_CODE.get((event.keysym or "").lower())
        if code is not None:
            return code
        if event.char and ord(event.char[0]) < 32:
            # Any other Ctrl+letter gives a control character (Ctrl+N = 14 ...) that would fire an unrelated
            # sidebar command: ignored.
            return None
    if event.char:
        return ord(event.char[0]) & 0xFF
    return None


# Embedded canvas: the photo, living inside the main window.
CANVAS_W, CANVAS_H = 1200, 900  # matches transform_*_coords()'s baked-in assumption exactly


class EmbeddedCanvas:
    """Tk Canvas showing the fixed 1200x900 logical content (see CANVAS_W/CANVAS_H, matching transform_*_coords()) inside a vertically-scrollable, horizontally-fixed viewport -- see GuiCrackSegmentation.__init__ for window sizing.
    """

    def _build_canvas_and_scrollbar(self, master):
        """Builds the scrollable canvas + its vertical scrollbar inside
        a container frame."""
        self.container = ttk.Frame(master)
        self.container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(self.container, bg="black", highlightthickness=0, cursor="crosshair",
                                 scrollregion=(0, 0, CANVAS_W, CANVAS_H))

        v_scroll = ttk.Scrollbar(self.container, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=v_scroll.set)

        # v2.11.0: row 0 holds the bar of [Open] (a file on the canvas), empty the rest of the time.
        self.canvas.grid(row=1, column=0, sticky="nsew")
        v_scroll.grid(row=1, column=1, sticky="ns")
        self.container.grid_rowconfigure(1, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

    def _bind_canvas_events(self):
        """Wires mouse click/motion/wheel handlers onto the canvas."""
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_motion)
        # Wheel binding at the root level with bind_all() (only while hovering this
        # canvas) is more reliable than binding <MouseWheel> directly on the widget.
        self.canvas.bind("<Enter>", self._on_enter)
        self.canvas.bind("<Leave>", self._on_leave)
        if sys.platform == "darwin":
            # v1.3.0: some macOS Tk builds turn Ctrl+click into a secondary click; it still means Ctrl+click here.
            for sequence in ("<Control-Button-2>", "<Control-Button-3>"):
                self.canvas.bind(sequence, self._on_press)

    def __init__(self, master, app):
        self.app = app
        self._build_canvas_and_scrollbar(master)
        self._build_file_bar()

        self._image_id = None
        self._current_photo = None  # keeps a live reference -- Tk drops the image otherwise
        self._content_offset = (0, 0)

        self._bind_canvas_events()

    def show_file_bar(self, text):
        """v2.11.0: the bar above the canvas with the file on it and the way back; text=None removes it."""
        if text is None:
            self.file_bar.grid_remove()
            return
        self.file_bar_label.configure(text=text)
        self.file_bar.grid(row=0, column=0, columnspan=2, sticky="ew")

    def _build_file_bar(self):
        self.file_bar = tk.Frame(self.container, bg="#0f3460")
        tk.Button(self.file_bar, text="\u2715 Back to the photo", command=self.app.close_file_view, cursor="hand2",
                  takefocus=0).pack(side="right", padx=10, pady=4)
        self.file_bar_label = tk.Label(self.file_bar, text="", bg="#0f3460", fg="white", anchor="w",
                                       font=("TkDefaultFont", 11, "bold"))
        self.file_bar_label.pack(side="left", padx=12, pady=4)

    MIN_LAID_OUT_WIDTH = 200   # below this the canvas is not laid out yet: no scaling
    MAX_DISPLAY_SCALE = 2.0    # v1.2.0: upper bound when the photo grows into the space of hidden sidebars

    def _compute_display_scale(self):
        """v1.0.8: < 1 when the canvas is narrower than the 1200 px frame (e.g. between the two sidebars on a
        laptop screen): the frame is shrunk to the width so no part of the photo is cut off. Height scrolls.
        v1.2.0: > 1 when the canvas is wider and taller than the frame (sidebars hidden): it fills the space."""
        viewport_w = self.canvas.winfo_width()
        if viewport_w < self.MIN_LAID_OUT_WIDTH:
            return 1.0
        if viewport_w < CANVAS_W:
            return viewport_w / float(CANVAS_W)
        # v1.2.0: with a sidebar hidden the photo grows into the freed space, as long as it still fits the height.
        viewport_h = self.canvas.winfo_height()
        return max(1.0, min(viewport_w / float(CANVAS_W), viewport_h / float(CANVAS_H), self.MAX_DISPLAY_SCALE))

    def _compute_content_offset(self, scale=1.0):
        """Offset (x, y) to center the (scaled) 1200x900 photo within a larger viewport. Zero in either axis once the viewport isn't bigger."""
        viewport_w = max(1, self.canvas.winfo_width())
        viewport_h = max(1, self.canvas.winfo_height())
        x_offset = max(0, (viewport_w - int(CANVAS_W * scale)) // 2)
        y_offset = max(0, (viewport_h - int(CANVAS_H * scale)) // 2)
        return x_offset, y_offset

    def _fit_frame(self, bgr_frame):
        """The frame shrunk by the display scale (unchanged when it fits); keeps the scroll region in step."""
        scale = self._compute_display_scale()
        if scale != getattr(self, "_display_scale", 1.0):
            self.canvas.configure(scrollregion=(0, 0, int(CANVAS_W * scale), int(CANVAS_H * scale)))
        self._display_scale = scale
        if scale >= 1.0:
            return bgr_frame
        h, w = bgr_frame.shape[:2]
        return cv2.resize(bgr_frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    def update_frame(self, bgr_frame):
        bgr_frame = self._fit_frame(bgr_frame)
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(pil_image)
        self._content_offset = self._compute_content_offset(self._display_scale)
        x_offset, y_offset = self._content_offset
        if self._image_id is None:
            self._image_id = self.canvas.create_image(x_offset, y_offset, anchor="nw", image=photo)
        else:
            self.canvas.coords(self._image_id, x_offset, y_offset)
            self.canvas.itemconfig(self._image_id, image=photo)
        self._current_photo = photo

    def _canvas_xy(self, event):
        # Subtracts the same centering offset update_frame() positions the
        # photo with, so a click still maps onto the exact pixel under the cursor.
        # v1.0.8: and divides by the display scale, back to the 1200x900 frame the app works in.
        x_offset, y_offset = getattr(self, "_content_offset", (0, 0))
        scale = getattr(self, "_display_scale", 1.0) or 1.0
        cx = int(round((self.canvas.canvasx(event.x) - x_offset) / scale))
        cy = int(round((self.canvas.canvasy(event.y) - y_offset) / scale))
        return cx, cy

    @staticmethod
    def _mouse_flags(event):
        """Shift held -> cv2.EVENT_FLAG_SHIFTKEY (Shift+click tracing); Ctrl (or Cmd on macOS) held ->
        cv2.EVENT_FLAG_CTRLKEY (v1.3.0: click next to a crack marker without deleting that crack)."""
        state = getattr(event, "state", 0) or 0
        flags = cv2.EVENT_FLAG_SHIFTKEY if state & 0x0001 else 0
        if ctrl_or_command_held(state):   # Control, + Command (Mod1) on macOS
            flags |= cv2.EVENT_FLAG_CTRLKEY
        return flags

    def _on_press(self, event):
        self.canvas.focus_set()
        x, y = self._canvas_xy(event)
        self.app.mouse_callback(cv2.EVENT_LBUTTONDOWN, x, y, self._mouse_flags(event), None)

    def _on_release(self, event):
        x, y = self._canvas_xy(event)
        self.app.mouse_callback(cv2.EVENT_LBUTTONUP, x, y, self._mouse_flags(event), None)

    def _on_motion(self, event):
        x, y = self._canvas_xy(event)
        self.app.mouse_callback(cv2.EVENT_MOUSEMOVE, x, y, 0, None)

    _WHEEL_SEQUENCES = ("<MouseWheel>", "<Button-4>", "<Button-5>",
                        "<Shift-MouseWheel>", "<Shift-Button-4>", "<Shift-Button-5>")

    def _on_enter(self, event):
        self.canvas.focus_set()
        # bind_all (not a per-widget bind) makes wheel scrolling reliable across platforms.
        for sequence in self._WHEEL_SEQUENCES:
            self.canvas.bind_all(sequence, self._on_wheel)

    def _on_leave(self, event):
        # v1.3.0: the cursor left the photo, so the [Crack labels] window disappears.
        clear_hover = getattr(self.app, "_clear_crack_label_hover", None)
        if clear_hover is not None:
            clear_hover()
        # Releases the global bindings once the mouse leaves this canvas.
        for sequence in self._WHEEL_SEQUENCES:
            self.canvas.unbind_all(sequence)

    @staticmethod
    def _wheel_units(event):
        """Signed scroll amount, + = up/left. Windows sends multiples of 120 per notch,
        macOS small values per trackpad step, X11 Button-4/5 events."""
        num = getattr(event, "num", None)
        if num == 4:
            return 1.0
        if num == 5:
            return -1.0
        delta = getattr(event, "delta", 0) or 0
        units = delta / 120.0 if abs(delta) >= 120 else float(delta)
        return max(-5.0, min(5.0, units))

    def _pan_zoomed_view(self, event):
        """Pans the zoomed photo by 2% of the view per wheel unit. False when not zoomed in."""
        units = self._wheel_units(event)
        if not units:
            return False
        sideways = bool(getattr(event, "state", 0) & 0x0001)  # Shift held (also macOS horizontal swipes)
        fraction = -0.02 * units
        return self.app.pan_view_by_fraction(fraction if sideways else 0.0, 0.0 if sideways else fraction)

    def _on_wheel(self, event):
        # While the on-screen [?] help guide is open, the wheel scrolls its
        # command list instead, via the same synthetic Up/Down key codes.
        if getattr(self.app.cfg, "show_help_menu", False):
            scrolling_up = getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0
            self.app._pending_keys.append(0 if scrolling_up else 1)
            return "break"
        # Zoomed in: the wheel / two-finger trackpad pans the photo (Shift = sideways).
        if self._pan_zoomed_view(event):
            return "break"
        # Otherwise, scroll the photo view itself (a plain tk.Canvas has
        # no built-in wheel-to-scroll behavior -- this is what wires it up).
        if getattr(event, "num", None) == 4:
            self.canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self.canvas.yview_scroll(1, "units")
        else:
            delta = getattr(event, "delta", 0)
            self.canvas.yview_scroll(int(-delta / 120) or (-1 if delta > 0 else 1), "units")
        return "break"


# PDF user manual panel: shows the real PDF inside the main window ([?] key).

# v2.4.0: small English / Italian flags that switch the language of the manual and of the issue table.
DOC_LANGUAGES = ("en", "it")


def flag_image(lang, width=26, height=17):
    """A small flag (PIL image): the Union flag for 'en', the Italian tricolour for 'it'. Drawn 4x and scaled down."""
    from PIL import ImageDraw
    k = 4
    w, h = width * k, height * k
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    if lang == "it":
        d.rectangle([0, 0, w // 3, h], fill="#009246")
        d.rectangle([2 * w // 3, 0, w, h], fill="#ce2b37")
    else:
        d.rectangle([0, 0, w, h], fill="#012169")
        for line in (((0, 0), (w, h)), ((0, h), (w, 0))):
            d.line(line, fill="white", width=int(h * 0.30))
            d.line(line, fill="#c8102e", width=int(h * 0.10))
        d.rectangle([w / 2 - h * 0.17, 0, w / 2 + h * 0.17, h], fill="white")
        d.rectangle([0, h * 0.33, w, h * 0.67], fill="white")
        d.rectangle([w / 2 - h * 0.10, 0, w / 2 + h * 0.10, h], fill="#c8102e")
        d.rectangle([0, h * 0.40, w, h * 0.60], fill="#c8102e")
    d.rectangle([0, 0, w - 1, h - 1], outline="#9ca3af", width=k)
    return img.resize((width, height), Image.LANCZOS)


class FlagSwitch:
    """Two clickable flags (English, Italian); the one of the current language has a dark frame.
    on_pick(lang) is called on a click. Falls back to EN / IT text where images cannot be made."""

    def __init__(self, master, current, on_pick, bg="white"):
        self.frame = tk.Frame(master, bg=bg)
        self.on_pick = on_pick
        self.labels = {}
        self._images = {}
        for lang in DOC_LANGUAGES:
            try:
                self._images[lang] = ImageTk.PhotoImage(flag_image(lang))
                lab = tk.Label(self.frame, image=self._images[lang], bg=bg, cursor="hand2", borderwidth=2)
            except Exception:
                lab = tk.Label(self.frame, text=lang.upper(), bg=bg, cursor="hand2", borderwidth=2)
            lab.pack(side="left", padx=2)
            lab.bind("<Button-1>", lambda e, l=lang: self.pick(l))
            self.labels[lang] = lab
        self.show(current)

    def show(self, current):
        for lang, lab in self.labels.items():
            lab.config(relief="solid" if lang == current else "flat")

    def pick(self, lang):
        self.show(lang)
        self.on_pick(lang)


class PdfManualPanel:
    """Renders a PDF as a scrollable, lazily-rendered stack of page images inside a Tk Frame, with both a vertical and a horizontal scrollbar.
    """

    def __init__(self, master, pdf_path, pdf_paths=None, on_language=None, language="en"):
        self.frame = ttk.Frame(master)
        self._pdf_path = pdf_path
        # v2.4.0: {"en": path, "it": path}; the flags on top switch between them.
        self._pdf_paths = dict(pdf_paths or {"en": pdf_path})
        self._on_language = on_language
        self.language = language
        self._photo_refs = []  # keeps live references -- Tk drops images otherwise
        self._rendered = False
        self._visible = False
        self._build_language_bar()
        self._build_scrollable_canvas()

    def _build_language_bar(self):
        """v2.4.0: a thin bar above the pages with the English / Italian flags."""
        self.language_bar = tk.Frame(self.frame, bg="#e5e7eb")
        self.language_bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(self.language_bar, text="User manual", bg="#e5e7eb", fg="#111827",
                 font=("TkDefaultFont", 10, "bold")).pack(side="left", padx=10, pady=3)
        self.flags = FlagSwitch(self.language_bar, self.language, self._pick_language, bg="#e5e7eb")
        self.flags.frame.pack(side="right", padx=8, pady=2)

    def _pick_language(self, lang):
        if self._on_language is not None:
            self._on_language(lang)
        else:
            self.set_language(lang)

    def set_language(self, lang):
        """Shows the manual in lang ('en' / 'it'); rendered again at once if the panel is on screen."""
        path = self._pdf_paths.get(lang)
        if not path:
            self.flags.show(self.language)
            return False
        self.flags.show(lang)
        if lang == self.language and path == self._pdf_path:
            return False
        self.language, self._pdf_path = lang, path
        self.canvas.delete("all")
        self._photo_refs.clear()
        self._rendered = False
        if self._visible:
            self.show()
        return True

    def _build_scrollable_canvas(self):
        """Builds the canvas plus BOTH scrollbars."""
        self.canvas = tk.Canvas(self.frame, bg="#3c3c3c", highlightthickness=0)
        v_scroll = ttk.Scrollbar(self.frame, orient="vertical", command=self.canvas.yview)
        h_scroll = ttk.Scrollbar(self.frame, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        self.canvas.grid(row=1, column=0, sticky="nsew")   # row 0: the language bar (v2.4.0)
        v_scroll.grid(row=1, column=1, sticky="ns")
        h_scroll.grid(row=2, column=0, sticky="ew")
        self.frame.grid_rowconfigure(1, weight=1)
        self.frame.grid_columnconfigure(0, weight=1)

        self.canvas.bind("<Enter>", self._on_enter)
        self.canvas.bind("<Leave>", self._on_leave)

    def _on_enter(self, event):
        # Same bind_all-while-hovering pattern as EmbeddedCanvas, for
        # the same reliability reason -- see its own docstring.
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)

    def _on_leave(self, event):
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _on_wheel(self, event):
        if getattr(event, "num", None) == 4:
            self.canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self.canvas.yview_scroll(1, "units")
        else:
            delta = getattr(event, "delta", 0)
            self.canvas.yview_scroll(int(-delta / 120) or (-1 if delta > 0 else 1), "units")
        return "break"

    def _render_one_page(self, page, dpi, y, viewport_width):
        """Renders one PDF page at vertical offset y, horizontally centered within viewport_width. Returns (page_width, page_height)."""
        pix = page.get_pixmap(dpi=dpi)
        mode = "RGBA" if pix.alpha else "RGB"
        stride = getattr(pix, "stride", None)   # v1.4.0: rows may be padded in some PyMuPDF builds
        if stride:
            pil_image = Image.frombytes(mode, (pix.width, pix.height), bytes(pix.samples), "raw", mode, stride)
        else:
            pil_image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
        photo = ImageTk.PhotoImage(pil_image)
        self._photo_refs.append(photo)
        x = max(0, (viewport_width - pix.width) // 2)
        self.canvas.create_image(x, y, image=photo, anchor="nw")
        return pix.width, pix.height

    def _render_all_pages(self, doc, dpi=110):
        """Stacks every page vertically, centered horizontally, and sets the scrollregion to fit the whole stack."""
        viewport_width = max(1, self.canvas.winfo_width())
        y = 0
        max_w = 0
        page_gap = 16
        for page in doc:
            w, h = self._render_one_page(page, self._fit_dpi(page, dpi, viewport_width), y, viewport_width)
            y += h + page_gap
            max_w = max(max_w, w)
        # Never narrower than the viewport -- keeps a narrow page centered.
        scrollregion_w = max(viewport_width, max_w)
        self.canvas.configure(scrollregion=(0, 0, scrollregion_w, max(y, 1)))

    @staticmethod
    def _fit_dpi(page, dpi, viewport_width):
        """v2.4.0: the manual sits between the two sidebars -- a page wider than the space is drawn smaller
        (never below 60 dpi) instead of needing the horizontal scrollbar."""
        try:
            points = float(page.rect.width)
        except (AttributeError, TypeError, ValueError):
            return dpi
        if points <= 0 or viewport_width <= 1:
            return dpi
        return max(60, min(dpi, int((viewport_width - 24) * 72 / points)))

    def _show_fallback_message(self, message):
        """Shows an error message instead of crashing when the manual can't be displayed (PyMuPDF missing, file missing/corrupt)."""
        self.canvas.create_text(20, 20, anchor="nw", fill="white", width=760,
                                 font=("TkDefaultFont", 12), text=message)
        self.canvas.configure(scrollregion=(0, 0, 800, 100))

    def _import_pymupdf(self):
        """Prefers the modern `import pymupdf` name over the deprecated `fitz` alias. Returns None if neither is available.
        Any other import failure (v1.4.2: a PyMuPDF data file missing from the app) is re-raised and shown in the panel."""
        try:
            import pymupdf as fitz
            return fitz
        except ImportError:
            pass
        try:
            import fitz
            return fitz
        except ImportError:
            return None

    def _load_and_render(self):
        try:
            fitz = self._import_pymupdf()
        except Exception as e:
            self._show_fallback_message(f"The PDF viewer (PyMuPDF) could not start:\n{type(e).__name__}: {e}")
            return
        if fitz is None:
            self._show_fallback_message(
                "The PDF viewer needs the 'pymupdf' package.\n"
                "Install it with: pip install pymupdf"
            )
            return
        try:
            doc = fitz.open(self._pdf_path)
        except Exception as e:
            self._show_fallback_message(f"Could not open the user manual:\n{self._pdf_path}\n{e}")
            return
        try:
            self._render_all_pages(doc)
        except Exception as e:
            # v1.4.0 USER REPORT: a failure here left a blank grey panel and broke the [?] toggle.
            self.canvas.delete("all")
            self._photo_refs.clear()
            self._show_fallback_message(f"Could not display the user manual:\n{self._pdf_path}\n"
                                        f"{type(e).__name__}: {e}")
        finally:
            doc.close()

    def show(self):
        """Packs the panel, then renders the PDF on first call only. Packed before rendering so winfo_width() reflects the real on-screen width."""
        self.frame.pack(fill="both", expand=True)
        self._visible = True
        if not self._rendered:
            self._rendered = True   # set first: a failed render is not retried on every press
            self.canvas.update_idletasks()
            try:
                self._load_and_render()
            except Exception as e:
                self._show_fallback_message(f"Could not display the user manual:\n{type(e).__name__}: {e}")

    def hide(self):
        self._visible = False
        self.frame.pack_forget()


class DatasetBrowserPanel:
    """v1.0.9 [Dataset browser] (code 31): covers the window like the manual. Lists every photo of Training,
    Validation and Test set with its building group number on a white, scrollable list, and moves the selected
    photos to another set (see dataset_browser.py for the rules)."""

    NAVY, TEAL, INK, ZEBRA = "#0f3460", "#1f8a9e", "#1f2937", "#f3f7f9"
    SPLITS = ("training", "validation", "test")

    def __init__(self, master, app):
        self.app = app
        self.frame = tk.Frame(master, bg="white")
        header = tk.Frame(self.frame, bg=self.NAVY)
        header.pack(fill="x")
        tk.Label(header, text="Dataset browser", bg=self.NAVY, fg="white",
                 font=("TkDefaultFont", 15, "bold")).pack(side="left", padx=14, pady=8)
        self.summary = tk.Label(header, text="", bg=self.NAVY, fg="#cfe3ea", font=("TkDefaultFont", 10))
        self.summary.pack(side="left", padx=10)
        tk.Button(header, text="✕ Close", command=self.app._toggle_dataset_browser,
                  cursor="hand2").pack(side="right", padx=12, pady=6)

        actions = tk.Frame(self.frame, bg="#e8f1f4")
        actions.pack(fill="x")
        tk.Label(actions, text="Move the selected photos to:", bg="#e8f1f4", fg=self.INK,
                 font=("TkDefaultFont", 10, "bold")).pack(side="left", padx=(14, 6), pady=6)
        self.move_buttons = {}
        for split in self.SPLITS:
            btn = tk.Button(actions, text=self.app.cfg.DATASET_SPLIT_DIRS[split], cursor="hand2",
                            command=lambda t=split: self.move_selected(t))
            btn.pack(side="left", padx=3, pady=6)
            self.move_buttons[split] = btn
        self.whole_building = tk.BooleanVar(value=True)
        tk.Checkbutton(actions, text="Whole building", variable=self.whole_building, bg="#e8f1f4",
                       fg=self.INK).pack(side="left", padx=10)
        tk.Button(actions, text="↻ Refresh", command=self.refresh, cursor="hand2").pack(side="right", padx=12)

        body = tk.Frame(self.frame, bg="white")
        body.pack(fill="both", expand=True)
        style = ttk.Style()
        style.configure("Dataset.Treeview", background="white", fieldbackground="white", foreground=self.INK,
                        rowheight=24, font=("TkDefaultFont", 10))
        style.configure("Dataset.Treeview.Heading", background="#d1d5db", foreground="#111827",
                        font=("TkDefaultFont", 10, "bold"))
        style.map("Dataset.Treeview", background=[("selected", self.TEAL)], foreground=[("selected", "white")])
        self.tree = ttk.Treeview(body, columns=("building", "kind"), style="Dataset.Treeview",
                                 selectmode="extended")
        self.tree.heading("#0", text="Photo")
        self.tree.heading("building", text="Building group")
        self.tree.heading("kind", text="Notes")
        self.tree.column("#0", width=520, anchor="w")
        self.tree.column("building", width=140, anchor="center")
        self.tree.column("kind", width=160, anchor="w")
        self.tree.tag_configure("set", background="#dbe9ef", foreground=self.NAVY, font=("TkDefaultFont", 11, "bold"))
        self.tree.tag_configure("odd", background=self.ZEBRA)
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.status = tk.Label(self.frame, text="", bg="white", fg=self.INK, anchor="w")
        self.status.pack(fill="x", padx=14, pady=4)
        self._photo_of = {}    # tree item -> (split, photo)
        self._set_item = {}    # split -> section item

    def refresh(self):
        """Rebuilds the list from the folders."""
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        self._photo_of, self._set_item = {}, {}
        rows = self.app.dataset_inventory()
        names = self.app.cfg.DATASET_SPLIT_DIRS
        counts = []
        for split in self.SPLITS:
            mine = [r for r in rows if r["split"] == split]
            buildings = len({r["group"] for r in mine})
            section = self.tree.insert("", "end", text=f"{names[split]}  ({len(mine)} photo(s))",
                                       values=(f"{buildings} building(s)", ""), open=True, tags=("set",))
            self._set_item[split] = section
            for i, r in enumerate(mine):
                notes = ", ".join(n for n, on in (("drone", r["drone"]), ("no cracks", r["negative"])) if on)
                item = self.tree.insert(section, "end", text=r["photo"], values=(r["number"], notes),
                                        tags=("odd",) if i % 2 else ())
                self._photo_of[item] = (split, r["photo"])
            counts.append(f"{names[split]}: {len(mine)}")
        self.summary.configure(text="   ".join(counts))

    def selected_photos(self):
        """[(split, photo)] selected; a selected set row stands for all its photos."""
        picked = []
        for item in self.tree.selection():
            if item in self._photo_of:
                picked.append(self._photo_of[item])
            else:
                picked += [self._photo_of[c] for c in self.tree.get_children(item) if c in self._photo_of]
        return sorted(set(picked))

    def move_selected(self, target):
        picked = self.selected_photos()
        names = self.app.cfg.DATASET_SPLIT_DIRS
        if not picked:
            self.status.configure(text="Select one or more photos first (Ctrl/Shift + click for several).")
            return False
        whole = bool(self.whole_building.get())
        plan = self.app.plan_set_move(picked, target, whole)
        if not plan:
            self.status.configure(text=f"The selected photos are already in {names[target]}.")
            return False
        extra = len(plan) - len([p for p in picked if p[0] != target])
        lines = [f"Move {len(plan)} photo(s) to {names[target]}?"]
        if extra > 0:
            lines.append(f"{extra} of them are other photos of the same building(s), moved too so no building "
                         "is in two sets.")
        lines.append("Training set keeps photo, JSON and masks; Validation and Test set keep the photo only.")
        if target == "training" or any(s == "training" for s, _ in plan):
            lines.append("The Training set changes: press CV folds again afterwards.")
        if not messagebox.askyesno("Crack Detector - Dataset browser", "\n".join(lines), parent=self.frame):
            return False
        moved, problems = self.app.move_photos_between_sets(picked, target, whole)
        self.app._all_segmented_cache = None
        self.refresh()
        text = f"{moved} photo(s) moved to {names[target]}."
        if problems:
            text += f" {len(problems)} not moved: " + "; ".join(problems[:3])
        self.status.configure(text=text)
        print(f" [DATASET BROWSER] {text}")
        return moved > 0

    def show(self):
        self.frame.pack(fill="both", expand=True)
        self.refresh()

    def hide(self):
        self.frame.pack_forget()


class InfoPanel:
    """v2.4.0 [Info] (J): the data of the photo on screen -- its files (v2.9.0), tool, zoom, crack length, detachment area,
    building, elements and the reliability of every crack -- on a white panel in place of the photo, between the
    two sidebars (before 2.4.0 a dark glass drawn over the photo). The crack report keeps its glass on the photo."""

    NAVY, TEAL, INK, ZEBRA, MUTED = "#0f3460", "#1f8a9e", "#1f2937", "#f3f7f9", "#6b7280"
    CRACK_COLUMNS = ("crack", "reliability", "confidence", "views", "uncertain")

    def __init__(self, master, app):
        self.app = app
        self.frame = tk.Frame(master, bg="white")
        header = tk.Frame(self.frame, bg=self.NAVY)
        header.pack(fill="x")
        tk.Label(header, text="Photo info", bg=self.NAVY, fg="white",
                 font=("TkDefaultFont", 15, "bold")).pack(side="left", padx=14, pady=8)
        tk.Button(header, text="\u2715 Close", command=self.app._toggle_info_overlay,
                  cursor="hand2").pack(side="right", padx=12, pady=6)
        self.fields_box = tk.Frame(self.frame, bg="white")
        self.fields_box.pack(fill="x", padx=18, pady=(12, 6))
        self.fields_box.bind("<Configure>", lambda e: self._wrap_values(e.width))
        self.field_labels = {}
        self.copy_buttons = {}
        self.path_buttons = {}
        self.open_buttons = {}
        self.absolute_paths = set()   # v2.10.0: kinds of file shown with their absolute path
        self._wrap = 420
        tk.Label(self.frame, text="Crack reliability  (% reliability, c confidence, v views confirmed / checked)",
                 bg="white", fg=self.NAVY, font=("TkDefaultFont", 11, "bold")).pack(anchor="w", padx=18, pady=(8, 2))
        body = tk.Frame(self.frame, bg="white")
        body.pack(fill="both", expand=True, padx=18, pady=(0, 10))
        style = ttk.Style()
        style.configure("Info.Treeview", background="white", fieldbackground="white", foreground=self.INK,
                        rowheight=22, font=("TkDefaultFont", 10))
        style.configure("Info.Treeview.Heading", background="#d1d5db", foreground="#111827",
                        font=("TkDefaultFont", 10, "bold"))
        self.tree = ttk.Treeview(body, columns=self.CRACK_COLUMNS, show="headings", style="Info.Treeview",
                                 selectmode="none")
        titles = {"crack": "Crack", "reliability": "Reliability %", "confidence": "Confidence",
                  "views": "Views", "uncertain": "Uncertain"}
        for col in self.CRACK_COLUMNS:
            self.tree.heading(col, text=titles[col])
            self.tree.column(col, width=110, anchor="center")
        self.tree.tag_configure("odd", background=self.ZEBRA)
        self.tree.tag_configure("uncertain", foreground="#b91c1c")
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self._last = None

    @staticmethod
    def split_fields(*lines):
        """[(name, value)] from 'NAME: value | NAME: value' lines (the texts of the old glass)."""
        out = []
        for line in lines:
            for part in str(line or "").split(" | "):
                name, sep, value = part.partition(": ")
                if sep:
                    out.append((name.strip().capitalize(), value.strip()))
                elif part.strip():
                    out.append(("", part.strip()))
        return out

    def _set_fields(self, fields):
        for child in list(getattr(self.fields_box, "winfo_children", lambda: [])()):
            child.destroy()
        self.field_labels = {}
        self.copy_buttons = {}
        self.path_buttons = {}
        self.open_buttons = {}
        for row, (name, value) in enumerate(fields):
            kind = PHOTO_FILE_KIND_BY_LABEL.get(name) if value != PHOTO_FILE_MISSING else None
            if kind in self.absolute_paths:
                value = self.app.photo_file_path(kind) or value
            tk.Label(self.fields_box, text=name, bg="white", fg=self.MUTED, anchor="w",
                     font=("TkDefaultFont", 10, "bold")).grid(row=row, column=0, sticky="w", padx=(0, 18), pady=2)
            lab = tk.Label(self.fields_box, text=value, bg="white", fg=self.INK, anchor="w", justify="left",
                           wraplength=self._wrap, font=("TkDefaultFont", 11))
            lab.grid(row=row, column=1, sticky="w", pady=2)
            self.field_labels[name] = lab
            if name and value and value != PHOTO_FILE_MISSING:
                self._copy_button(row, name)
            if kind:
                self._path_button(row, name, kind)
                self._open_button(row, name, kind)

    BUTTONS_WIDTH = 400   # room kept for the names and the buttons: a longer path goes on two or more lines

    def _wrap_values(self, width):
        """v2.10.0: long paths wrap, so the buttons next to them never leave the window."""
        wrap = max(200, int(width) - self.BUTTONS_WIDTH)
        if wrap != self._wrap:
            self._wrap = wrap
            for lab in self.field_labels.values():
                lab.configure(wraplength=wrap)

    def _path_button(self, row, name, kind):
        """v2.10.0 [Path]: switches the line between the relative path (default) and the absolute one."""
        btn = tk.Button(self.fields_box, text="\u21C4 Path", cursor="hand2", takefocus=0, font=("TkDefaultFont", 9),
                        command=lambda: self.toggle_path(name, kind))
        btn.grid(row=row, column=3, sticky="w", padx=(6, 0), pady=2)
        self.path_buttons[name] = btn

    def _open_button(self, row, name, kind):
        """v2.11.0 [Open]: the file on the canvas, in place of the photo (file_view.py)."""
        btn = tk.Button(self.fields_box, text="\u25B6 Open", cursor="hand2", takefocus=0, font=("TkDefaultFont", 9),
                        command=lambda: self.app.open_photo_file(kind) or self.refresh(force=True))
        btn.grid(row=row, column=4, sticky="w", padx=(6, 0), pady=2)
        self.open_buttons[name] = btn

    def toggle_path(self, name, kind):
        """Absolute path of that file; again = relative path. The square copies the one on screen."""
        path = self.app.photo_file_path(kind)
        if path is None:   # deleted or renamed since the panel was drawn
            self.refresh(force=True)
            return
        self.absolute_paths ^= {kind}
        shown = self.app.photo_file_shown_path(path, absolute=kind in self.absolute_paths)
        self.field_labels[name].configure(text=shown)

    def _copy_button(self, row, name):
        """v2.7.0: a small square next to each field copies its value to the clipboard (a click turns it into a tick)."""
        btn = tk.Button(self.fields_box, text="\u2750", width=2, cursor="hand2", takefocus=0,
                        font=("TkDefaultFont", 9))
        label = self.field_labels[name]
        btn.configure(command=lambda: self.copy_value(label.cget("text"), btn))
        btn.grid(row=row, column=2, sticky="w", padx=(10, 0), pady=2)
        self.copy_buttons[name] = btn

    def copy_value(self, value, button=None):
        """Puts 'value' on the clipboard; True when it worked."""
        try:
            self.frame.clipboard_clear()
            self.frame.clipboard_append(value)
        except (AttributeError, tk.TclError):
            return False
        if button is not None:
            button.configure(text="\u2713")
            button.after(1200, lambda: button.winfo_exists() and button.configure(text="\u2750"))
        return True

    def refresh(self, force=False):
        data = self.app.info_panel_data()
        if not force and data == self._last:
            return False
        self._last = data
        fields, cracks = data
        self._set_fields(fields)
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        for i, row in enumerate(cracks):
            tags = (("odd",) if i % 2 else ()) + (("uncertain",) if row[4] else ())
            self.tree.insert("", "end", values=row, tags=tags)
        return True

    def show(self):
        self.frame.pack(fill="both", expand=True)
        self.refresh(force=True)

    def hide(self):
        self.frame.pack_forget()


class IssueLogPanel:
    """v2.4.0 [Show segmentation issues] (code 165): shows 'segmentation_issues.csv' (N, image, category, problem,
    mode, destination) in place of the photo; the selected rows can be deleted. The flags show it in English or
    Italian (only the display: the file stays in English)."""

    NAVY, TEAL, INK, ZEBRA = "#0f3460", "#1f8a9e", "#1f2937", "#f3f7f9"
    SMALL = ("TkDefaultFont", 10)
    TEXTS = {
        "en": {"title": "Segmentation issues", "close": "\u2715 Close", "delete": "\U0001F5D1 Delete rows",
               "open": "\u25B6 Open photo", "open_need": "Select the row of the photo to open first.",
               "detail_none": "Select a row to read its whole problem here.",
               "detail_more": "(+ {n} more row(s) selected)",
               "m_copy": "Copy row(s)", "m_copy_header": "Copy row(s) with column names",
               "m_copy_name": "Copy image name(s)", "copied": "{n} row(s) copied: paste them with Ctrl/Cmd+V.",
               "copied_names": "{n} image name(s) copied.",
               "m_copy_problem": "Copy problem", "copied_problems": "{n} problem(s) copied.",
               "done": "\u2713 Done", "todo": "\u21BA To do", "hide": "Hide done",
               "progress": "\u25D0 In progress",
               "need": "Select one or more rows first (Ctrl/Shift + click for several).",
               "marked": "{n} row(s) marked as done.", "unmarked": "{n} row(s) back to do.",
               "in_progress": "{n} row(s) marked as in progress.",
               "hint": "Double-click = done / to do, Shift + double-click = in progress, right-click = copy and more",
               "refresh": "\u21BB Refresh",
               "filter": "\u25BE Filter", "filter_n": "\u25BE Filter ({n})", "f_clear": "Clear filter",
               "f_category": "Category", "f_group": "Group", "f_problem": "Problem contains", "f_mode": "Mode",
               "f_destination": "Destination", "f_status": "Status", "f_all": "All",
               "f_nogroup": "(no group)", "f_nodest": "none",
               "f_to_do": "to do", "f_in_progress": "in progress", "f_done": "done",
               "filtered": "Filter on: {shown} of {total} row(s) shown.",
               "summary": "{rows} problem(s) on {photos} photo(s), {progress} in progress, {done} done   |   issue log {state}",
               "on": "on", "off": "off (Issue log button, left sidebar)", "empty": "No problem logged yet: {path}",
               "select": "Select one or more rows first (Ctrl/Shift + click for several).",
               "ask": "Delete {n} row(s) from the issue log?", "deleted": "{n} row(s) deleted."},
        "it": {"title": "Criticità della segmentazione", "close": "\u2715 Chiudi", "delete": "\U0001F5D1 Cancella righe",
               "open": "\u25B6 Apri foto", "open_need": "Seleziona prima la riga della foto da aprire.",
               "detail_none": "Seleziona una riga per leggere qui tutto il problema.",
               "detail_more": "(+ altre {n} righe selezionate)",
               "m_copy": "Copia riga/e", "m_copy_header": "Copia riga/e con i nomi delle colonne",
               "m_copy_name": "Copia nome/i immagine", "copied": "{n} righe copiate: incollale con Ctrl/Cmd+V.",
               "copied_names": "{n} nomi di immagine copiati.",
               "m_copy_problem": "Copia problema", "copied_problems": "{n} problemi copiati.",
               "done": "\u2713 Fatta", "todo": "\u21BA Da fare", "hide": "Nascondi fatte",
               "progress": "\u25D0 In corso",
               "need": "Seleziona prima una o più righe (Ctrl/Shift + clic per più righe).",
               "marked": "{n} righe segnate come fatte.", "unmarked": "{n} righe di nuovo da fare.",
               "in_progress": "{n} righe segnate in corso.",
               "hint": "Doppio clic = fatta / da fare, Maiuscolo + doppio clic = in corso, tasto destro = copia e altro",
               "refresh": "\u21BB Aggiorna",
               "filter": "\u25BE Filtro", "filter_n": "\u25BE Filtro ({n})", "f_clear": "Azzera filtro",
               "f_category": "Categoria", "f_group": "Gruppo", "f_problem": "Problema contiene", "f_mode": "Modalità",
               "f_destination": "Destinazione", "f_status": "Stato", "f_all": "Tutti",
               "f_nogroup": "(nessun gruppo)", "f_nodest": "nessuna",
               "f_to_do": "da fare", "f_in_progress": "in corso", "f_done": "fatto",
               "filtered": "Filtro attivo: {shown} righe su {total}.",
               "summary": "{rows} problemi su {photos} foto, {progress} in corso, {done} fatti   |   issue log {state}",
               "on": "attivo", "off": "spento (pulsante Issue log, barra sinistra)",
               "empty": "Nessun problema registrato: {path}",
               "select": "Seleziona prima una o più righe (Ctrl/Shift + clic per più righe).",
               "ask": "Cancellare {n} righe dall'elenco?", "deleted": "{n} righe cancellate."},
    }

    def __init__(self, master, app):
        self.app = app
        self.language = app.doc_language() if hasattr(app, "doc_language") else "en"
        self.frame = tk.Frame(master, bg="white")
        header = tk.Frame(self.frame, bg=self.NAVY)
        header.pack(fill="x")
        # v2.5.0: the space between the sidebars is narrow -- the header keeps only the title, the flags and Close;
        # the counts go on their own line and every action is a small button on the bar below.
        self.title = tk.Label(header, text="", bg=self.NAVY, fg="white", font=("TkDefaultFont", 13, "bold"))
        self.title.pack(side="left", padx=12, pady=6)
        self.close_button = tk.Button(header, text="", command=self.app._toggle_issue_log_view, cursor="hand2",
                                      font=self.SMALL)
        self.close_button.pack(side="right", padx=10, pady=5)
        self.flags = FlagSwitch(header, self.language, self._pick_language, bg=self.NAVY)
        self.flags.frame.pack(side="right", padx=4)
        self.summary = tk.Label(self.frame, text="", bg="#1e4a7a", fg="#e0edf5", anchor="w", font=self.SMALL)
        self.summary.pack(fill="x", ipady=2)
        actions = tk.Frame(self.frame, bg="#e8f1f4")
        actions.pack(fill="x")
        self._actions_bar = actions

        def small_button(key, command):
            button = tk.Button(actions, text="", command=command, cursor="hand2", font=self.SMALL, padx=4, pady=1)
            button.pack(side="left", padx=(0, 3), pady=4)
            return button

        tk.Frame(actions, width=8, bg="#e8f1f4").pack(side="left")
        # v2.5.0: the photo of the selected row on screen, the table closed.
        self.open_button = small_button("open", self.open_selected)
        tk.Frame(actions, width=10, bg="#e8f1f4").pack(side="left")
        # v2.5.0: rows already fixed are marked done (green, with a tick); double-click toggles one row.
        self.done_button = small_button("done", lambda: self.mark_selected(True))
        self.progress_button = small_button("progress", lambda: self.mark_status(ISSUE_IN_PROGRESS))
        self.todo_button = small_button("todo", lambda: self.mark_selected(False))
        self.hide_done = tk.BooleanVar(master=self.frame, value=False)
        self.hide_check = tk.Checkbutton(actions, text="", variable=self.hide_done, command=self.refresh,
                                         bg="#e8f1f4", font=self.SMALL)
        self.hide_check.pack(side="left", padx=6)
        # v2.6.0: the filter bar (category, group, problem, mode, destination, status) opens under this button.
        self.filter_button = small_button("filter", self.toggle_filter_bar)
        self.delete_button = small_button("delete", self.delete_selected)
        self.refresh_button = tk.Button(actions, text="", command=self.refresh, cursor="hand2", font=self.SMALL,
                                        padx=4, pady=1)
        self.refresh_button.pack(side="right", padx=8)
        body = tk.Frame(self.frame, bg="white")
        body.pack(fill="both", expand=True)
        style = ttk.Style()
        style.configure("Issues.Treeview", background="white", fieldbackground="white", foreground=self.INK,
                        rowheight=24, font=("TkDefaultFont", 10))
        style.configure("Issues.Treeview.Heading", background="#d1d5db", foreground="#111827",
                        font=("TkDefaultFont", 10, "bold"))
        style.map("Issues.Treeview", background=[("selected", self.TEAL)], foreground=[("selected", "white")])
        self.tree = ttk.Treeview(body, columns=DISPLAY_FIELDS, show="headings", style="Issues.Treeview",
                                 selectmode="extended")
        widths = {"N": 50, "image": 300, "category": 75, "problem": 480, "mode": 70, "destination": 130,
                  "status": 90}
        for col in DISPLAY_FIELDS:
            # v2.5.1: the problem column takes the free width; the full text is also in the box under the table.
            self.tree.column(col, width=widths[col], minwidth=40, stretch=(col == "problem"),
                             anchor="w" if col in ("image", "problem") else "center")
        self.tree.tag_configure("odd", background=self.ZEBRA)
        self.tree.tag_configure("done", background="#dcfce7", foreground="#166534")
        self.tree.tag_configure("progress", background="#fed7aa", foreground="#9a3412")
        self.tree.bind("<Double-1>", self._toggle_clicked_row)
        self.tree.bind("<Shift-Double-1>", self._toggle_clicked_row_in_progress)
        # v2.5.1: right-click menu (copy the rows, open, marks); Ctrl/Cmd+C copies the selected rows.
        for sequence in ("<Button-3>", "<Button-2>", "<Control-Button-1>"):
            self.tree.bind(sequence, self._show_row_menu)
        for sequence in ("<Control-c>", "<Command-c>"):
            self.tree.bind(sequence, lambda e: (self.copy_selected(), "break")[1])
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        hscroll = ttk.Scrollbar(body, orient="horizontal", command=self.tree.xview)   # v2.5.1
        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=hscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        hscroll.grid(row=1, column=0, sticky="ew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        # v2.5.1: a table cell cannot wrap, so the whole problem of the selected row is shown here, on several lines.
        self.detail = tk.Label(self.frame, text="", bg="#eef4f8", fg=self.INK, anchor="w", justify="left",
                               wraplength=900, font=("TkDefaultFont", 11), padx=12, pady=6)
        self.detail.pack(fill="x")
        self.frame.bind("<Configure>", self._fit_detail_width)
        self.tree.bind("<<TreeviewSelect>>", self._show_detail)
        self.tree.bind("<Configure>", lambda e: self.frame.after_idle(self._rewrap_on_resize)
                       if hasattr(self.frame, "after_idle") else self._rewrap_on_resize())
        self.status = tk.Label(self.frame, text="", bg="white", fg=self.INK, anchor="w")
        self.status.pack(fill="x", padx=14, pady=4)
        self._number_of = {}   # tree item -> n
        self._status_of = {}   # tree item -> status
        self._image_of = {}    # tree item -> photo name (v2.5.0 Open photo)
        self._shown_of = {}    # tree item -> the row as shown, problem not wrapped (v2.5.1)
        self._criteria = {}    # v2.6.0 filter: field -> wanted value ('' = any)
        self._filter_values = {}   # v2.6.0 filter: field -> {text in the box: value}
        self._filter_open = False
        self._build_filter_bar()
        self._apply_texts()

    def t(self, key, **kw):
        return self.TEXTS[self.language][key].format(**kw)

    def _apply_texts(self):
        self.title.configure(text=self.t("title"))
        self.close_button.configure(text=self.t("close"))
        self.delete_button.configure(text=self.t("delete"))
        self.open_button.configure(text=self.t("open"))
        self.done_button.configure(text=self.t("done"))
        self.todo_button.configure(text=self.t("todo"))
        self.progress_button.configure(text=self.t("progress"))
        self.hide_check.configure(text=self.t("hide"))
        self.refresh_button.configure(text=self.t("refresh"))
        self.filter_clear_button.configure(text=self.t("f_clear"))
        for field, label in self._filter_labels.items():
            label.configure(text=self.t("f_" + field))
        self._update_filter_button()
        for col in DISPLAY_FIELDS:
            self.tree.heading(col, text=ISSUE_HEADINGS[self.language][col])

    FILTER_BG = "#f1f5f9"

    def _build_filter_bar(self):
        """v2.6.0: a bar with a box for each filter (three per line); it is shown by the Filter button."""
        self.filter_bar = tk.Frame(self.frame, bg=self.FILTER_BG)
        self._filter_labels, self._filter_boxes = {}, {}
        for k, field in enumerate(ISSUE_FILTER_FIELDS):
            cell = tk.Frame(self.filter_bar, bg=self.FILTER_BG)
            cell.grid(row=k // 3, column=k % 3, sticky="ew", padx=6, pady=2)
            label = tk.Label(cell, text="", bg=self.FILTER_BG, fg=self.INK, anchor="w", font=self.SMALL)
            label.pack(anchor="w")
            if field == "problem":
                box = tk.Entry(cell, width=18, font=self.SMALL)
                box.bind("<KeyRelease>", lambda e: self._on_filter_changed())
                for key in ("<Return>", "<Escape>"):   # back to the keys of the program
                    box.bind(key, lambda e: self.frame.focus_set())
            else:
                box = ttk.Combobox(cell, values=[], state="readonly", width=18)
                box.bind("<<ComboboxSelected>>", lambda e: self._on_filter_changed())
            box.pack(fill="x")
            self._filter_labels[field], self._filter_boxes[field] = label, box
        for column in range(3):
            self.filter_bar.grid_columnconfigure(column, weight=1)
        self.filter_clear_button = tk.Button(self.filter_bar, text="", command=self.clear_filter, cursor="hand2",
                                             font=self.SMALL, padx=4, pady=1)
        self.filter_clear_button.grid(row=0, column=3, rowspan=2, padx=8)

    def toggle_filter_bar(self):
        """v2.6.0 [Filter]: shows or hides the filter bar (the filter stays on while the bar is hidden)."""
        self._filter_open = not self._filter_open
        if self._filter_open:
            self.filter_bar.pack(fill="x", after=self._actions_bar)
        else:
            self.filter_bar.pack_forget()
        return self._filter_open

    def active_filters(self):
        return {f: v for f, v in self._criteria.items() if v}

    def _update_filter_button(self):
        n = len(self.active_filters())
        self.filter_button.configure(text=self.t("filter_n", n=n) if n else self.t("filter"))

    def _filter_label(self, field, value):
        """How a value is written in the box of its filter (in the language of the table)."""
        if field == "group" and value == ISSUE_NO_GROUP:
            return self.t("f_nogroup")
        if field == "destination" and value == ISSUE_NO_DESTINATION:
            return self.t("f_nodest")
        if field == "status":
            return self.t("f_" + value.replace(" ", "_"))
        return value

    def _update_filter_choices(self, rows):
        """The boxes offer 'All' and the values found in the whole list; a value that is gone is dropped."""
        choices = issue_filter_choices(rows)
        all_text = self.t("f_all")
        for field, values in choices.items():
            if field == "status":   # always the three, in the order of the work
                values = [ISSUE_TODO, ISSUE_IN_PROGRESS, ISSUE_DONE]
            pairs = {all_text: ""}
            for value in values:
                pairs[self._filter_label(field, value)] = value
            self._filter_values[field] = pairs
            if self._criteria.get(field) not in pairs.values():
                self._criteria[field] = ""
            box = self._filter_boxes[field]
            box.configure(values=list(pairs))
            box.set(next(text for text, value in pairs.items() if value == self._criteria.get(field, "")))

    def _read_filter_boxes(self):
        for field, box in self._filter_boxes.items():
            if field == "problem":
                self._criteria[field] = box.get().strip()
            else:
                self._criteria[field] = self._filter_values.get(field, {}).get(box.get(), "")

    def _on_filter_changed(self):
        self._read_filter_boxes()
        self.refresh()

    def clear_filter(self):
        """v2.6.0: every filter back to 'All'."""
        self._criteria = {}
        for field, box in self._filter_boxes.items():
            if field == "problem":
                box.delete(0, "end")
            else:
                box.set(self.t("f_all"))
        self.refresh()

    def _pick_language(self, lang):
        if hasattr(self.app, "set_doc_language"):
            self.app.set_doc_language(lang)
        else:
            self.set_language(lang)

    def set_language(self, lang):
        if lang not in self.TEXTS:
            return
        self.language = lang
        self.flags.show(lang)
        self._apply_texts()
        self.refresh()

    def refresh(self):
        """Reads the CSV again."""
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        self._number_of = {}
        path = self.app.issue_log_file()
        rows = read_issues(path)
        self._done_of, self._status_of, self._image_of, self._shown_of = {}, {}, {}, {}
        hide = bool(self.hide_done.get())
        self._update_filter_choices(rows)
        filtered = issue_filter_rows(rows, self._criteria)   # v2.6.0
        shown_rows = [r for r in filtered if not (hide and issue_is_done(r))]
        # v2.5.1: a long problem goes on 2-3 lines inside its row (all rows get the height of the tallest one).
        chars = self._problem_chars()
        wrapped = {}
        for r in shown_rows:
            wrapped[r["N"]] = self.wrap_problem(issue_display_row(r, self.language)["problem"], chars)
        lines = max([w.count("\n") + 1 for w in wrapped.values()] + [1])
        self._set_row_lines(lines)
        for i, r in enumerate(shown_rows):
            shown = issue_display_row(r, self.language)
            full = dict(shown)
            shown["problem"] = wrapped[r["N"]]
            done = issue_is_done(r)
            if done:
                tags = ("done",)
            elif issue_is_in_progress(r):
                tags = ("progress",)
            else:
                tags = ("odd",) if i % 2 else ()
            item = self.tree.insert("", "end", values=tuple(shown[k] for k in DISPLAY_FIELDS), tags=tags)
            self._number_of[item] = r["N"]
            self._image_of[item] = r["image"]
            self._done_of[item] = done
            self._status_of[item] = (r.get("status") or "").strip()
            self._shown_of[item] = full
        photos = len({r["image"] for r in rows})
        state = self.t("on") if self.app.issue_log_on() else self.t("off")
        self.summary.configure(text=self.t("summary", rows=len(rows), photos=photos,
                                           progress=sum(issue_is_in_progress(r) for r in rows),
                                           done=sum(issue_is_done(r) for r in rows), state=state))
        self._update_filter_button()
        if not rows:
            self.status.configure(text=self.t("empty", path=path))
        elif self.active_filters():
            self.status.configure(text=self.t("filtered", shown=len(shown_rows), total=len(rows)))
        else:
            self.status.configure(text=self.t("hint"))
        self._show_detail()

    MAX_LINES = 3
    LINE_PX = 17
    CHAR_PX = 6.6   # average width of a character of the table font (10 pt)

    def _problem_chars(self):
        """How many characters fit on one line of the problem column, at its current width."""
        try:
            width = int(self.tree.column("problem", "width"))
        except (TypeError, ValueError, AttributeError, tk.TclError):
            width = 0
        width = width or 480
        return max(30, int((width - 12) / self.CHAR_PX))

    @classmethod
    def wrap_problem(cls, text, chars):
        """The problem on at most MAX_LINES lines of 'chars' characters; what does not fit ends with '...'
        (the whole text is in the box under the table)."""
        lines = textwrap.wrap(str(text or ""), max(10, chars)) or [""]
        if len(lines) > cls.MAX_LINES:
            last = " ".join(lines[cls.MAX_LINES - 1:])
            lines = lines[:cls.MAX_LINES - 1] + [last[:max(1, chars - 1)].rstrip() + "\u2026"]
        return "\n".join(lines)

    def _set_row_lines(self, lines):
        try:
            ttk.Style().configure("Issues.Treeview", rowheight=self.LINE_PX * max(1, lines) + 8)
        except Exception:
            pass

    def _rewrap_on_resize(self, event=None):
        """The problem column changed width (window resized, a sidebar hidden): the rows are wrapped again."""
        chars = self._problem_chars()
        if chars != getattr(self, "_wrapped_at", None) and self._number_of:
            self._wrapped_at = chars
            selection = [self._number_of.get(i) for i in self.tree.selection()]
            self.refresh()
            keep = [i for i, n in self._number_of.items() if n in selection]
            if keep:
                self.tree.selection_set(keep)

    _MESSAGE = {ISSUE_DONE: "marked", ISSUE_IN_PROGRESS: "in_progress", "": "unmarked"}

    def mark_status(self, status):
        """v2.5.0: the selected rows become done (green, tick), in progress (orange) or back to do ('')."""
        numbers = [self._number_of[i] for i in self.tree.selection() if i in self._number_of]
        if not numbers:
            self.status.configure(text=self.t("need"))
            return 0
        changed = set_issue_row_status(self.app.issue_log_file(), numbers, status)
        self.refresh()
        self.status.configure(text=self.t(self._MESSAGE[status], n=changed))
        return changed

    def mark_selected(self, done=True):
        return self.mark_status(ISSUE_DONE if done else "")

    def _clicked_items(self, event):
        item = None
        try:
            item = self.tree.identify_row(event.y) if event is not None else None
        except (AttributeError, tk.TclError):
            item = None
        items = [item] if item else list(self.tree.selection())
        return [i for i in items if i in self._number_of]

    def _toggle_to(self, items, status):
        """The rows switch to status, or back to do when they already have it."""
        if not items:
            return 0
        new = "" if self._status_of.get(items[0], "") == status else status
        changed = set_issue_row_status(self.app.issue_log_file(), [self._number_of[i] for i in items], new)
        self.refresh()
        self.status.configure(text=self.t(self._MESSAGE[new], n=changed))
        return changed

    def _toggle_clicked_row(self, event=None):
        """Double-click: the row under the mouse switches between done and to do."""
        return self._toggle_to(self._clicked_items(event), ISSUE_DONE)

    def _toggle_clicked_row_in_progress(self, event=None):
        """Shift + double-click: the row under the mouse switches between in progress (orange) and to do."""
        self._toggle_to(self._clicked_items(event), ISSUE_IN_PROGRESS)
        return "break"   # not also the plain double-click

    def _fit_detail_width(self, event=None):
        width = getattr(event, "width", 0) or 0
        if width > 100:
            self.detail.configure(wraplength=width - 40)

    def _show_detail(self, event=None):
        """The full problem of the selected row (the table cuts long texts)."""
        items = [i for i in self.tree.selection() if i in self._number_of]
        if not items:
            self.detail.configure(text=self.t("detail_none"))
            return ""
        values = self._shown_of.get(items[0]) or dict(zip(DISPLAY_FIELDS, self.tree.item(items[0]).get("values") or ()))
        text = (f"{values.get('N', '')}.  {values.get('image', '')}   [{values.get('category', '')}]\n"
                f"{values.get('problem', '')}")
        if len(items) > 1:
            text += "\n" + self.t("detail_more", n=len(items) - 1)
        self.detail.configure(text=text)
        return text

    def _row_values(self, items):
        """The selected rows as shown (current language), one per line, columns separated by tabs."""
        lines = []
        for item in items:
            full = self._shown_of.get(item)   # the whole problem, not the wrapped one
            values = [full[k] for k in DISPLAY_FIELDS] if full else (self.tree.item(item).get("values") or ())
            lines.append("\t".join(str(v) for v in values))
        return "\n".join(lines)

    def _to_clipboard(self, text):
        try:
            self.frame.clipboard_clear()
            self.frame.clipboard_append(text)
        except (AttributeError, tk.TclError):
            return False
        return True

    def copy_selected(self, header=False):
        """v2.5.1: copies the selected rows (tab-separated, ready to paste in a mail, a document or a spreadsheet)."""
        items = [i for i in self.tree.selection() if i in self._number_of]
        if not items:
            self.status.configure(text=self.t("need"))
            return ""
        text = self._row_values(items)
        if header:
            text = "\t".join(ISSUE_HEADINGS[self.language][c] for c in DISPLAY_FIELDS) + "\n" + text
        self._to_clipboard(text)
        self.status.configure(text=self.t("copied", n=len(items)))
        return text

    def copy_image_names(self):
        items = [i for i in self.tree.selection() if i in self._image_of]
        if not items:
            self.status.configure(text=self.t("need"))
            return ""
        text = "\n".join(dict.fromkeys(self._image_of[i] for i in items))
        self._to_clipboard(text)
        self.status.configure(text=self.t("copied_names", n=len(text.splitlines())))
        return text

    def copy_problems(self):
        """v2.6.0: copies the whole problem (not the wrapped one) of the selected rows, in the language shown,
        one per line."""
        items = [i for i in self.tree.selection() if i in self._number_of]
        if not items:
            self.status.configure(text=self.t("need"))
            return ""
        text = "\n".join(str((self._shown_of.get(i) or {}).get("problem", "")) for i in items)
        self._to_clipboard(text)
        self.status.configure(text=self.t("copied_problems", n=len(items)))
        return text

    def _row_menu(self):
        menu = tk.Menu(self.frame, tearoff=0)
        menu.add_command(label=self.t("m_copy"), command=self.copy_selected)
        menu.add_command(label=self.t("m_copy_header"), command=lambda: self.copy_selected(header=True))
        menu.add_command(label=self.t("m_copy_problem"), command=self.copy_problems)
        menu.add_command(label=self.t("m_copy_name"), command=self.copy_image_names)
        menu.add_separator()
        menu.add_command(label=self.t("open"), command=self.open_selected)
        menu.add_separator()
        menu.add_command(label=self.t("done"), command=lambda: self.mark_selected(True))
        menu.add_command(label=self.t("progress"), command=lambda: self.mark_status(ISSUE_IN_PROGRESS))
        menu.add_command(label=self.t("todo"), command=lambda: self.mark_selected(False))
        return menu

    def _show_row_menu(self, event):
        """Right-click: selects the row under the mouse (if not already selected) and shows the menu there."""
        try:
            item = self.tree.identify_row(event.y)
        except (AttributeError, tk.TclError):
            item = None
        if item and item not in self.tree.selection():
            self.tree.selection_set(item)
        menu = self._row_menu()
        try:
            menu.tk_popup(event.x_root, event.y_root)
        except (AttributeError, tk.TclError):
            pass
        finally:
            try:
                menu.grab_release()
            except (AttributeError, tk.TclError):
                pass
        return "break"

    def open_selected(self):
        """v2.5.0 [Open photo]: closes the table and puts the photo of the (first) selected row on screen."""
        items = [i for i in self.tree.selection() if i in self._image_of]
        if not items:
            self.status.configure(text=self.t("open_need"))
            return None
        image = self._image_of[items[0]]
        self.app.request_open_issue_photo(image)
        self.app._toggle_issue_log_view()   # back to the photo area
        self.app._send(ISSUE_OPEN_CODE)
        return image

    def delete_selected(self):
        numbers = [self._number_of[i] for i in self.tree.selection() if i in self._number_of]
        if not numbers:
            self.status.configure(text=self.t("select"))
            return 0
        if not messagebox.askyesno("Crack Detector - Segmentation issues", self.t("ask", n=len(numbers)),
                                   parent=self.frame):
            return 0
        deleted = delete_issue_rows(self.app.issue_log_file(), numbers)
        self.refresh()
        self.status.configure(text=self.t("deleted", n=deleted))
        return deleted

    def show(self):
        self.frame.pack(fill="both", expand=True)
        self.refresh()

    def hide(self):
        self.frame.pack_forget()


# Status strip: fixed panel at the bottom showing console output continuously
# (a double-clicked .app/.exe otherwise has no visible console).

# USER REQUEST: real, clickable shortcut buttons (not just a static list) for
# the commands that aren't already toolbar buttons -- icons match the ones
# already used for the same commands in _TOOL_COMMANDS/_VIEW_COMMANDS/etc.
SIDEBAR_WIDTH = 210
# v1.2.0: flat "sidebar" icon at the top of each sidebar that hides it; the hidden one keeps only a thin strip.
SIDEBAR_COLLAPSED_WIDTH = 34
# v1.0.8: two sidebars, each split into sections of similar commands (heading, [(icon, label, key, code)]).
# Right ("More Features"): tracing, crack editing and crack inspection -- what is used while working on a photo.
_RIGHT_SIDEBAR_SECTIONS = [
    # v2.0.0: Ctrl/Cmd+click opens the model settings (code 137).
    ("AI", [
        ("\U0001F916", "SAM auto-segment", "", SAM_AUTOSEG_CODE),
        # v2.0.0: click the real cracks, the model segments them; press again to finish (sam_accept.py).
        ("\U0001F446", "SAM click to accept", "", SAM_ACCEPT_CODE),
        # v2.0.1: while SAM click to accept is on (locked otherwise); keys 1-4 / X in the mode.
        ("\U0001F7E0", "Accept all orange", "1", SAM_ACCEPT_ALL_CODE),
        ("\U0001F7E1", "Accept all dark yellow", "2", SAM_ACCEPT_DARK_CODE),
        ("\U0001F7E8", "Accept all light yellow", "3", SAM_ACCEPT_LIGHT_CODE),
        ("\u2705", "Accept all colours", "4", SAM_ACCEPT_EVERY_CODE),
        ("\u2702", "Exclude crack", "X", SAM_EXCLUDE_CODE),
        # v2.0.1: a line dragged across the crack map splits it (a crack joined to tree branches ...).
        ("\U0001FA93", "Cut map", "K", SAM_CUT_CODE),
        # v2.0.1: round dial for the crack-map threshold (fewer false negatives / positives, live).
        ("\U0001F39B", "Threshold dial", "[ ]", SAM_THRESHOLD_DIAL_CODE),
        # v2.0.1: the crack map of this photo computed again on this computer (e.g. a Leonardo map looks wrong).
        ("\U0001F504", "Recompute crack map here", "", SAM_RECOMPUTE_MAP_CODE),
    ]),
    ("Tools", [
        ("\u26A1", "Crack tool", "C", ord('c')),
        ("\u25A6", "Detachment tool", "D", ord('d')),
        ("\U0001F6AB", "Ignore region", "I", ord('i')),
        # v2.0.1: ignore regions drawn automatically around trees, fences, people, vehicles, rubble (code 162).
        ("\U0001F333", "Auto ignore", "", AUTO_IGNORE_CODE),
        # v1.1.0: on = the next cracks are traced as uncertain (red); again = normal (code 7, uncertain_trace.py).
        ("\U0001F534", "Uncertain crack", "", 7),
        # v1.3.0: after each trace, a weak crack is proposed as uncertain (code 12, warn_uncertain.py).
        ("\u26A0", "Warn uncertain", "", 12),
    ]),
    ("Edit cracks", [
        ("\u2702", "Cut crack part", "1", ord('1')),
        ("\U0001F517", "Join / re-route", "2", ord('2')),
        ("\u26D3", "Link two cracks", "3", ord('3')),
        # v1.5.0: first click = main crack, next clicks = its branches; Shift+click / Shift+C exit (crack_branch_merge.py).
        ("\U0001F33F", "Merge crack branches", "", MERGE_BRANCH_CODE),
        # v1.4.0: red end dots, drag one to lengthen / shorten the crack; again = save (code 132, crack_extremes.py).
        ("\u21A6", "Edit extremes", "4", 132),
        # v1.0.8 button-only clean-up tools (codes 21-22, see crack_cleanup.py).
        ("\u232B", "Eraser", "", 21),
        ("\U0001F5D1", "Remove uncertain [?]", "", 22),
        # v1.0.7: the arrow turns left once no other route is left; [$] applies the route on screen.
        ("\u25B6", "Alternative route", "", 18),
        ("\U0001F9F2", "Snap / translate", "T", ord('t')),
        ("\u2194", "Width-edit mode", "A", ord('a')),
        ("\U0001F504", "Retrace cracks", "V", ord('v')),
    ]),
    ("Inspect cracks", [
        ("\U0001F522", "Show cracks by number", "", 19),
        ("\U0001F4CB", "Crack report", "", 16),
        # v1.3.0: hover a crack number or line to read its data (code 11, crack_labels.py).
        ("\U0001F4AC", "Crack labels", "", 11),
        ("\U0001F7E9", "Highlight viewed (HWAV)", "", 14),
    ]),
]
# Left ("View & Dataset"): display, building group / scale, and the dataset (mode, validation, sets, folds).
_LEFT_SIDEBAR_SECTIONS = [
    ("View", [
        ("\U0001F535", "Toggle blue overlay", "N", ord('n')),
        # v1.4.0: hide the fill of one class only (codes 130 / 131, crack_class_view.py); [N] hides both.
        ("\U0001F7E5", "Hide uncertain overlay", "", 130),
        ("\U0001F7E6", "Hide normal overlay", "", 131),
        # v2.8.0: the photo under the ignore regions, their outline stays (code 167, ignore_regions.py).
        ("\u25A8", "Hide ignore grid", "", HIDE_IGNORE_GRID_CODE),
        # v1.5.0: damage regions of 'XML files/<photo>.xml' as a tracing guide (code 133, xml_reference.py).
        ("\U0001F7E8", "XML reference", "", 133),
        ("\U0001F4CD", "Toggle markers", "Space", ord(' ')),
        ("\u2B1A", "Zoom window", "", 15),
        ("\U0001F50E", "Reset zoom", "0", ord('0')),
        ("\u26F6", "Fullscreen", "F", ord('f')),
    ]),
    ("Building & scale", [
        ("\U0001F3F7", "Assign building", "B", ord('b')),
        # v2.0.1: tags all the photos of 'Images' that show the same building (code 141, building_groups.py).
        ("\U0001F3D8", "Group similar photos", "", GROUP_PHOTOS_CODE),
        ("\u2B1C", "Building portion (import)", "5", 20),
        ("\U0001F50D", "Compatibility check", "G", ord('g')),
        ("\U0001F4D0", "Set scale", "K", ord('k')),
    ]),
    ("Dataset", [
        ("\U0001F500", "Switch Mode", "", 6),  # no physical key -- button-only action
        # v2.3.0: only the photos of one building group: labelled, to label or all (code 163, building_filter.py).
        ("\U0001F3E2", "Filter by building", "", BUILDING_FILTER_CODE),
        # v2.4.0: while on, every save asks the problems of the segmentation -> segmentation_issues.csv (code 164).
        ("\U0001F4DD", "Issue log", "", ISSUE_LOG_CODE),
        # v2.0.1: mark the photo as doubtful; Mode 2 / Switch Mode can then load only these (code 140, review_flags.py).
        ("\U0001F6A9", "To be reviewed", "", REVIEW_CODE),
        # v2.0.1: every photo whose JSON was saved up to a date -> to be reviewed (code 160).
        ("\U0001F4C5", "To be reviewed by date", "", REVIEW_BY_DATE_CODE),
        # v2.0.1: newest round's weights -> rank the photos still to label -> the 50 most uncertain in Mode 1.
        ("\U0001F501", "Active learning (next round)", "", ACTIVE_LEARNING_CODE),
        # v2.0.1: log in, send the dataset, start the round on Leonardo, fetch the results (code 154).
        ("\U0001F5A5", "Leonardo (train the next round)", "", LEONARDO_CODE),
        # v2.0.1: an unsuitable photo leaves the dataset (moved to 'Deleted images', code 149, delete_image.py).
        ("\U0001F5D1", "Delete image", "", DELETE_IMAGE_CODE),
        ("\u2705", "Validation", "", 17),
        # v1.0.8 dataset split, Mode 2 only (codes 23-25, see dataset_split.py).
        ("\U0001F4DA", "Training set", "", 23),
        ("\U0001F9EA", "Test set", "", 24),
        ("\U0001F4CF", "Validation set", "", 25),
        ("\u21F6", "Auto split (all photos)", "", 28),
        ("\u21BA", "Reset pipeline training", "", 30),
        ("\U0001F4C2", "Dataset browser", "", 31),
        ("\U0001F5C2", "CV folds (Training set)", "", 26),
    ]),
]
RIGHT_SIDEBAR_TITLE = "More Features"
LEFT_SIDEBAR_TITLE = "View & Dataset"
# Every sidebar command, right panel first then left, in on-screen order.
# Commands of the features a release ships switched off (config FEATURE_* = False): no button, no menu entry.
_FEATURE_CODES = {"FEATURE_GROUP_SIMILAR_PHOTOS": GROUP_PHOTOS_CODE, "FEATURE_ACTIVE_LEARNING": ACTIVE_LEARNING_CODE,
                  "FEATURE_LEONARDO": LEONARDO_CODE, "FEATURE_AUTO_IGNORE": AUTO_IGNORE_CODE}


def hidden_feature_codes(cfg):
    """Codes of the commands whose feature is switched off in cfg."""
    return {code for flag, code in _FEATURE_CODES.items() if not getattr(cfg, flag, True)}


def _visible_sections(sections, hidden):
    """The sidebar sections without the hidden commands (a section left empty disappears)."""
    out = []
    for title, buttons in sections:
        kept = [b for b in buttons if b[3] not in hidden]
        if kept:
            out.append((title, kept))
    return out


_SIDEBAR_SHORTCUTS = [entry for sections in (_RIGHT_SIDEBAR_SECTIONS, _LEFT_SIDEBAR_SECTIONS)
                      for _, entries in sections for entry in entries]

# Sidebar toggles shown pressed while their tool is on: code -> reads the state from cfg.
_SIDEBAR_TOGGLE_STATES = {
    ord('i'): lambda cfg: cfg.current_tool == 'ignore',
    14: lambda cfg: cfg.show_viewed_windows,
    15: lambda cfg: cfg.zoom_window_state["active"],
    16: lambda cfg: cfg.crack_report_state["active"],
    18: lambda cfg: cfg.alt_route_state["active"],
    19: lambda cfg: cfg.crack_filter is not None,
    20: lambda cfg: cfg.portion_state["active"] or cfg.portion_state["rect"] is not None,
    21: lambda cfg: cfg.eraser_state["active"],
    7: lambda cfg: cfg.uncertain_trace_mode,
    11: lambda cfg: cfg.crack_labels_mode,
    12: lambda cfg: cfg.warn_uncertain_mode,
    130: lambda cfg: not cfg.show_uncertain_overlay,
    131: lambda cfg: not cfg.show_normal_overlay,
    HIDE_IGNORE_GRID_CODE: lambda cfg: not cfg.show_ignore_grid,
    132: lambda cfg: cfg.crack_extremes_state["active"],
    133: lambda cfg: cfg.show_xml_reference,
    MERGE_BRANCH_CODE: lambda cfg: cfg.crack_branch_merge_state["active"],
    SAM_ACCEPT_CODE: lambda cfg: cfg.sam_accept_state["active"],
    SAM_EXCLUDE_CODE: lambda cfg: bool(cfg.sam_accept_state.get("exclude")) and cfg.sam_accept_state["active"],
    SAM_CUT_CODE: lambda cfg: bool(cfg.sam_accept_state.get("cut")) and cfg.sam_accept_state["active"],
    # v2.0.1: the photo on screen is marked (index cache refreshed by the HUD every frame).
    ISSUE_LOG_CODE: lambda cfg: bool(getattr(cfg, "issue_log_on", False)),
    REVIEW_CODE: lambda cfg: (not cfg.queue_idle and bool(cfg.CURRENT_IMAGE_PATH)
                              and review_key(cfg.CURRENT_IMAGE_PATH) in cfg.review_state["index"]),
}

# Sidebar buttons whose icon follows the state: code -> reads the icon from cfg.
_SIDEBAR_DYNAMIC_ICONS = {
    18: lambda cfg: "\u25C0" if cfg.alt_route_state["active"] and cfg.alt_route_state["direction"] < 0 else "\u25B6",
}
VALIDATION_CODE = 17
# v1.3.0: Ctrl/Cmd+click on these sidebar buttons sends another code: [Crack tool] -> make a blue crack uncertain,
# [Uncertain crack] -> make a red crack normal (then click the crack or its number); v2.0.0: [SAM auto-segment] ->
# SAM model settings.
_SIDEBAR_CTRL_CLICK_CODES = {ord('c'): MARK_UNCERTAIN_CODE, 7: MARK_NORMAL_CODE, SAM_AUTOSEG_CODE: SAM_SETTINGS_CODE,
                             SAM_ACCEPT_CODE: SAM_ACCEPT_ALL_CODE}   # v2.0.1: accept every magenta proposal
# v1.5.0: Shift+click on these sidebar buttons sends another code: [Merge crack branches] -> exit the mode;
# v2.0.0: [SAM click to accept] -> hide / show the cracks the model sees.
_SIDEBAR_SHIFT_CLICK_CODES = {MERGE_BRANCH_CODE: MERGE_BRANCH_EXIT_CODE, SAM_ACCEPT_CODE: SAM_CANDIDATES_CODE}
# Sidebar buttons enabled only when this holds (greyed out otherwise): code -> reads it from cfg.
_SIDEBAR_ENABLED_STATES = {
    code: (lambda cfg: cfg.modalita_scelta == "2" and not cfg.queue_idle) for code in (23, 24, 25)
}
# v2.0.1: the accept-all / exclude buttons work while SAM click to accept is on; Delete image with a photo on screen.
_SIDEBAR_ENABLED_STATES.update({code: (lambda cfg: cfg.sam_accept_state["active"])
                                for code in (SAM_ACCEPT_ALL_CODE, SAM_ACCEPT_DARK_CODE, SAM_ACCEPT_LIGHT_CODE,
                                             SAM_ACCEPT_EVERY_CODE, SAM_EXCLUDE_CODE, SAM_THRESHOLD_DIAL_CODE,
                                             SAM_CUT_CODE)})
_SIDEBAR_ENABLED_STATES[DELETE_IMAGE_CODE] = lambda cfg: not cfg.queue_idle and bool(cfg.CURRENT_IMAGE_PATH)
_SIDEBAR_ENABLED_STATES[SAM_RECOMPUTE_MAP_CODE] = _SIDEBAR_ENABLED_STATES[DELETE_IMAGE_CODE]
_SIDEBAR_ENABLED_STATES[AUTO_IGNORE_CODE] = _SIDEBAR_ENABLED_STATES[DELETE_IMAGE_CODE]
# Dataset split buttons: hovering one shows how many photos each set holds (code -> DATASET_SPLIT_DIRS key).
_SPLIT_SET_BUTTONS = {23: "training", 24: "test", 25: "validation"}


class HoverTip:
    """Small borderless window next to a widget while the mouse is over it; its text is built
    when the mouse enters, so it always shows the current state."""

    def __init__(self, widget, text_fn, side="left"):
        self.widget, self.text_fn, self.tip, self.side = widget, text_fn, None, side
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)
        widget.bind("<ButtonPress>", self.hide)   # a click moves the photo: the counts change

    def show(self, event=None):
        self.hide()
        try:
            text = self.text_fn()
        except Exception as e:
            text = f"(not available: {e})"
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        tk.Label(self.tip, text=text, justify="left", anchor="w", background="#ffffe0", foreground="#000000",
                 relief="solid", borderwidth=1, font=("TkDefaultFont", 10), padx=8, pady=5).pack()
        self.tip.update_idletasks()
        # Towards the canvas, top-aligned with the button: left of a right-sidebar button, right of a left one.
        if self.side == "left":
            x = self.widget.winfo_rootx() - self.tip.winfo_reqwidth() - 6
        else:
            x = self.widget.winfo_rootx() + self.widget.winfo_width() + 6
        self.tip.wm_geometry(f"+{max(0, x)}+{self.widget.winfo_rooty()}")

    def hide(self, event=None):
        if self.tip is not None:
            try:
                self.tip.destroy()
            except tk.TclError:
                pass
            self.tip = None


def split_counts_text(counts, hovered):
    """Hover text of the set buttons: photos per set, the hovered set marked, and the total."""
    lines = ["Photos per set:"]
    for name, n in counts:
        mark = "\u25B6" if name == hovered else "  "
        lines.append(f"{mark} {name}: {n}")
    lines.append(f"   Total: {sum(n for _, n in counts)}")
    return "\n".join(lines)


class SidebarToggle:
    """v1.2.0 flat icon button that hides/shows a sidebar, drawn on a small Canvas (no 3D relief): a rounded
    window outline whose side panel, on the sidebar's side, is filled while the sidebar is shown and empty, with
    a small arrow pointing back in, while it is hidden. Grey at rest; darker on a light pill when hovered."""

    SIZE_W, SIZE_H = 28, 24
    INK, INK_HOVER, ACCENT = "#6b7280", "#1f2937", "#2563eb"
    HOVER_BG = "#e5e7eb"

    def __init__(self, master, side, command):
        self.side, self.command = side, command
        self.collapsed, self.hovered = False, False
        self.bg = self._parent_background(master)
        self.canvas = tk.Canvas(master, width=self.SIZE_W, height=self.SIZE_H, highlightthickness=0, bd=0,
                                bg=self.bg, cursor="hand2", takefocus=0)
        self.redraw()

    @staticmethod
    def _parent_background(master):
        try:
            return master.cget("background")
        except (tk.TclError, AttributeError, TypeError):
            return "#ececec"

    def bind_events(self):
        """add='+' keeps the HoverTip bindings made on the same canvas."""
        self.canvas.bind("<Enter>", self._on_enter, add="+")
        self.canvas.bind("<Leave>", self._on_leave, add="+")
        self.canvas.bind("<ButtonRelease-1>", self._on_click, add="+")

    def pack(self, **kw):
        self.canvas.pack(**kw)

    def _on_enter(self, event=None):
        self.hovered = True
        self.redraw()

    def _on_leave(self, event=None):
        self.hovered = False
        self.redraw()

    def _on_click(self, event=None):
        self.command()

    def set_collapsed(self, collapsed):
        self.collapsed = collapsed
        self.redraw()

    @staticmethod
    def _rounded_rect_points(x0, y0, x1, y1, r):
        """Corner points doubled so a smooth polygon draws a rectangle with rounded corners."""
        return [x0 + r, y0, x0 + r, y0, x1 - r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y0 + r, x1, y1 - r,
                x1, y1 - r, x1, y1, x1 - r, y1, x1 - r, y1, x0 + r, y1, x0 + r, y1, x0, y1, x0, y1 - r,
                x0, y1 - r, x0, y0 + r, x0, y0 + r, x0, y0]

    def redraw(self):
        c = self.canvas
        c.delete("all")
        w, h = self.SIZE_W, self.SIZE_H
        ink = self.INK_HOVER if self.hovered else self.INK
        if self.hovered:
            c.create_polygon(self._rounded_rect_points(1, 1, w - 1, h - 1, 6), smooth=True,
                             fill=self.HOVER_BG, outline="")
        x0, y0, x1, y1 = 6, 6, w - 6, h - 6
        c.create_polygon(self._rounded_rect_points(x0, y0, x1, y1, 3), smooth=True, fill="", outline=ink, width=1.6)
        divider = x0 + 5 if self.side == "left" else x1 - 5
        c.create_line(divider, y0, divider, y1, fill=ink, width=1.6)
        if not self.collapsed:
            fx0, fx1 = (x0 + 1, divider) if self.side == "left" else (divider, x1 - 1)
            c.create_rectangle(fx0, y0 + 2, fx1, y1 - 1, fill=(self.ACCENT if self.hovered else ink), outline="")
        else:
            self._draw_arrow(c, ink, x0, x1, y0, y1, divider)

    def _draw_arrow(self, c, ink, x0, x1, y0, y1, divider):
        """Small chevron in the empty window, pointing the way the sidebar opens (> for the left, < for the right)."""
        cy = (y0 + y1) / 2.0
        if self.side == "left":
            cx = (divider + x1) / 2.0
            pts = (cx - 1.5, cy - 3, cx + 1.5, cy, cx - 1.5, cy + 3)
        else:
            cx = (x0 + divider) / 2.0
            pts = (cx + 1.5, cy - 3, cx - 1.5, cy, cx + 1.5, cy + 3)
        c.create_line(*pts, fill=(self.ACCENT if self.hovered else ink), width=1.6, capstyle="round",
                      joinstyle="round")


class ShortcutsSidebar:
    """v1.0.8: both sidebars, one on each side of the canvas, seen as one: buttons, buttons_by_code and
    refresh_states() cover the two panels (right panel first). frame / _canvas are the right panel's."""

    def __init__(self, master, app):
        self.app = app
        hidden = hidden_feature_codes(getattr(app, "cfg", None))
        self.right = SidebarPanel(master, app, RIGHT_SIDEBAR_TITLE, _visible_sections(_RIGHT_SIDEBAR_SECTIONS, hidden),
                                  side="right")
        self.left = SidebarPanel(master, app, LEFT_SIDEBAR_TITLE, _visible_sections(_LEFT_SIDEBAR_SECTIONS, hidden),
                                 side="left")
        self.panels = (self.right, self.left)
        self.frame, self._canvas = self.right.frame, self.right._canvas
        self.buttons = self.right.buttons + self.left.buttons
        self.buttons_by_code = {**self.right.buttons_by_code, **self.left.buttons_by_code}
        self.hover_tips = {**self.right.hover_tips, **self.left.hover_tips}

    def refresh_states(self, cfg, validation_available):
        for panel in self.panels:
            panel.refresh_states(cfg, validation_available)

    @property
    def _locked(self):
        """v2.0.1: codes of the buttons locked now (padlock, click blocked), on either panel."""
        return self.right._locked | self.left._locked

    def hidden_sides(self):
        """v1.2.0: the sides whose sidebar is currently hidden ('left', 'right')."""
        return tuple(panel.side for panel in self.panels if panel.collapsed)


class SidebarPanel:
    """Panel of real, clickable shortcut buttons beside the canvas, for the
    commands not already on the toolbar, grouped under section headings.
    Vertically scrollable so a button is never simply unreachable on a
    shorter window (USER REPORT -- the last one used to be clipped)."""

    def __init__(self, master, app, title, sections, side="right"):
        self.app, self.side = app, side
        self.collapsed = False
        self.frame = ttk.Frame(master, width=SIDEBAR_WIDTH)
        self.frame.pack(side=side, fill="y", padx=(4, 2) if side == "right" else (2, 4), pady=2)
        self.frame.pack_propagate(False)  # keeps a fixed width regardless of content

        self._build_header(title)

        canvas = tk.Canvas(self.frame, highlightthickness=0)
        v_scroll = ttk.Scrollbar(self.frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=v_scroll.set)
        canvas.pack(side="left", fill="both", expand=True)
        v_scroll.pack(side="right", fill="y")
        self._canvas, self._v_scroll = canvas, v_scroll

        inner = ttk.Frame(canvas)
        canvas.create_window(0, 0, window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Enter>", lambda e: self._bind_wheel())
        canvas.bind("<Leave>", lambda e: self._unbind_wheel())

        self.buttons = []
        self.buttons_by_code = {}
        self.headings = []
        self._labels_by_code = {code: (label, key) for _, entries in sections for _, label, key, code in entries}
        self._icons = {code: icon for _, entries in sections for icon, _, _, code in entries}
        self._locked = set()    # v2.0.1: buttons not usable now -- label kept readable, padlock icon, click explained
        self._shown_texts = {}  # code -> text last set by _render_text()
        self._heading_fg = self._readable_heading_colour()
        for heading, entries in sections:
            self.headings.append(self._add_heading(inner, heading))
            for icon, label, key, code in entries:
                btn = self._add_row(inner, icon, label, key, code)
                self.buttons.append(btn)
                self.buttons_by_code[code] = btn
        self.hover_tips = {code: HoverTip(self.buttons_by_code[code], self._split_tip_text(split), side=side)
                           for code, split in _SPLIT_SET_BUTTONS.items() if code in self.buttons_by_code}
        if VALIDATION_CODE in self.buttons_by_code:   # v2.0.1: say why it is greyed out
            self.hover_tips[VALIDATION_CODE] = HoverTip(
                self.buttons_by_code[VALIDATION_CODE],
                lambda: "Picks the photos for 'Suitable for training' by quality.\n"
                        "Available once every photo of 'Images' is segmented.", side=side)

    def _build_header(self, title):
        """Title row with the small sidebar icon that hides/shows the panel (v1.2.0), on the canvas side."""
        header = tk.Frame(self.frame)
        header.pack(fill="x", pady=(4, 2))
        button_side = "left" if self.side == "right" else "right"
        self.collapse_button = SidebarToggle(header, self.side, self.toggle_collapsed)
        self.collapse_button.pack(side=button_side, padx=2, pady=2)
        self.title_label = tk.Label(header, text=title, font=("TkDefaultFont", 11, "bold"), anchor="w",
                                    fg="#FFFFFF" if self._dark_sidebar() else "#111827")
        self._pack_title()
        # The tip opens towards the canvas, like the button itself; made first, the toggle's hover adds to it.
        self.collapse_tip = HoverTip(self.collapse_button.canvas, self._collapse_tip_text, side=button_side)
        self.collapse_button.bind_events()

    def _pack_title(self):
        self.title_label.pack(side="left", fill="x", expand=True, padx=(8, 2), pady=(4, 2))

    def _collapse_tip_text(self):
        where = "right" if self.side == "right" else "left"
        if self.collapsed:
            return f"Show the {where} sidebar"
        return f"Hide the {where} sidebar: the photo extends to the {where}"

    def toggle_collapsed(self):
        """v1.2.0 sidebar icon: hides the panel (only a thin strip with the button is left, so it can be
        shown again) and gives its width to the photo; a second click brings the panel back."""
        self.set_collapsed(not self.collapsed)

    def set_collapsed(self, collapsed):
        if collapsed == self.collapsed:
            return
        self.collapsed = collapsed
        if collapsed:
            self._unbind_wheel()
            self.title_label.pack_forget()
            self._canvas.pack_forget()
            self._v_scroll.pack_forget()
            self.frame.configure(width=SIDEBAR_COLLAPSED_WIDTH)
        else:
            self.frame.configure(width=SIDEBAR_WIDTH)
            self._pack_title()
            self._canvas.pack(side="left", fill="both", expand=True)
            self._v_scroll.pack(side="right", fill="y")
        self.collapse_button.set_collapsed(collapsed)
        self.app._on_sidebar_layout_changed()

    def _dark_sidebar(self):
        return self._readable_heading_colour() == "#FFD54F"

    def _readable_heading_colour(self):
        """v2.0.1: section titles in yellow on a dark sidebar (macOS dark mode), near-black on a light one."""
        try:
            probe = tk.Label(self.frame)
            r, g, b = (v / 257.0 for v in probe.winfo_rgb(probe.cget("bg")))
            probe.destroy()
        except Exception:
            return "#FFD54F"
        return "#FFD54F" if 0.299 * r + 0.587 * g + 0.114 * b < 140 else "#1f2937"

    def _on_button(self, code):
        """A click: the command, or -- for a button not usable now -- why, in the status bar."""
        if code in self._locked:
            print(f" [LOCKED] {self._lock_reason(code)}")
            return
        self.app._send(code)

    @staticmethod
    def _lock_reason(code):
        if code == VALIDATION_CODE:
            return "Validation is available once every photo of 'Images' is segmented."
        if code in (SAM_ACCEPT_ALL_CODE, SAM_ACCEPT_DARK_CODE, SAM_ACCEPT_LIGHT_CODE, SAM_ACCEPT_EVERY_CODE,
                    SAM_EXCLUDE_CODE, SAM_THRESHOLD_DIAL_CODE, SAM_CUT_CODE):
            return "Turn SAM click to accept on first: these buttons work on its coloured cracks."
        if code in (DELETE_IMAGE_CODE, SAM_RECOMPUTE_MAP_CODE, AUTO_IGNORE_CODE):
            return "No photo on screen."
        return ("Training / Test / Validation set work in Mode 2 with a segmented photo on screen (they move that "
                "photo); Auto split moves all the segmented photos at once.")

    def _set_locked(self, code, locked):
        if code not in self.buttons_by_code or (code in self._locked) == locked:
            return
        (self._locked.add if locked else self._locked.discard)(code)
        self._render_text(code)

    def _render_text(self, code):
        btn = self.buttons_by_code.get(code)
        if btn is None:
            return
        label, key = self._labels_by_code[code]
        icon = "\U0001F512" if code in self._locked else self._icons.get(code, "")
        text = f"{icon} {label}" + (f" [{key}]" if key else "")
        if self._shown_texts.get(code) != text:
            btn.configure(text=text)
            self._shown_texts[code] = text

    def _add_heading(self, master, text):
        """Section title above a group of similar commands, in a colour readable on the sidebar (v2.0.1)."""
        label = tk.Label(master, text=text.upper(), font=("TkDefaultFont", 9, "bold"), fg=self._heading_fg,
                         anchor="w")
        label.pack(fill="x", padx=6, pady=(8, 1))
        return label

    def _split_tip_text(self, split):
        def text():
            counts = split_counts_text(self.app.dataset_split_counts(), self.app.cfg.DATASET_SPLIT_DIRS[split])
            cfg = self.app.cfg
            if cfg.modalita_scelta != "2" or cfg.queue_idle:   # v2.0.1: say why the button is greyed out
                return ("Available in Mode 2, with a segmented photo on screen: moves that photo to this set.\n"
                        "To split all the segmented photos at once use Auto split.\n\n" + counts)
            return counts
        return text

    def refresh_states(self, cfg, validation_available):
        """Toggle buttons look pressed while their tool is on; Validation is enabled once every photo is segmented."""
        for code, is_on in _SIDEBAR_TOGGLE_STATES.items():
            btn = self.buttons_by_code.get(code)
            if btn is not None:
                btn.configure(relief=("sunken" if is_on(cfg) else "raised"))
        # v2.0.1: never state="disabled" (its grey label vanishes on macOS): a padlock and a blocked click instead.
        self._set_locked(VALIDATION_CODE, not validation_available)
        for code, enabled in _SIDEBAR_ENABLED_STATES.items():
            self._set_locked(code, not enabled(cfg))
        for code, icon_of in _SIDEBAR_DYNAMIC_ICONS.items():
            self._set_icon(code, icon_of(cfg))

    def _set_icon(self, code, icon):
        """Re-labels a sidebar button with a new icon, only when it actually changed."""
        if code not in self.buttons_by_code:
            return
        self._icons[code] = icon
        self._render_text(code)

    def _bind_wheel(self):
        # Same bind_all-while-hovering pattern as EmbeddedCanvas/PdfManualPanel/toolbar.
        self._canvas.bind_all("<MouseWheel>", self._on_wheel)
        self._canvas.bind_all("<Button-4>", self._on_wheel)
        self._canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self):
        self._canvas.unbind_all("<MouseWheel>")
        self._canvas.unbind_all("<Button-4>")
        self._canvas.unbind_all("<Button-5>")

    def _on_wheel(self, event):
        if getattr(event, "num", None) == 4:
            self._canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self._canvas.yview_scroll(1, "units")
        else:
            self._canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _add_row(self, master, icon, label, key, code):
        """One real, clickable shortcut button, all on a single, compact
        line: icon, label, and the [KEY] badge together -- shorter than
        a two-line button, so more fit in the same height. A plain
        tk.Button (not ttk) -- its wraplength support is unambiguous
        across themes/platforms, unlike ttk.Button's, which risks a hard
        crash on some Tk builds if the option isn't in its supported set."""
        key_part = f" [{key}]" if key else ""  # some actions (Switch Mode) have no physical key
        btn = tk.Button(
            master, takefocus=0, relief="raised", bd=1, cursor="hand2",
            text=f"{icon} {label}{key_part}",
            wraplength=SIDEBAR_WIDTH - 20, justify="left", anchor="w",
            font=("TkDefaultFont", 9),
            command=lambda c=code: self._on_button(c),
        )
        btn.pack(fill="x", padx=4, pady=2, ipady=3)
        if code in _SIDEBAR_CTRL_CLICK_CODES:
            self._bind_ctrl_click(btn, _SIDEBAR_CTRL_CLICK_CODES[code])
        if code in _SIDEBAR_SHIFT_CLICK_CODES:
            self._bind_shift_click(btn, _SIDEBAR_SHIFT_CLICK_CODES[code])
        return btn

    def _bind_shift_click(self, btn, alt_code):
        """v1.5.0: Shift+click on the button sends alt_code instead of its own command."""
        def on_shift_click(event, c=alt_code):
            self.app._send(c)
            return "break"   # the button is not pressed, so its own command does not run
        btn.bind("<Shift-Button-1>", on_shift_click)

    def _bind_ctrl_click(self, btn, alt_code):
        """v1.3.0: Ctrl+click (Cmd+click on macOS) on the button sends alt_code instead of its own command."""
        def on_ctrl_click(event, c=alt_code):
            self.app._send(c)
            return "break"   # the button is not pressed, so its own command does not run
        sequences = ["<Control-Button-1>"]
        if sys.platform == "darwin":
            sequences += ["<Command-Button-1>", "<Control-Button-2>", "<Control-Button-3>"]
        for sequence in sequences:
            btn.bind(sequence, on_ctrl_click)


class StatusBar:
    """A fixed strip embedded at the bottom of the main window (not a separate window), sized explicitly to fit alongside the canvas and toolbar.
    """
    MAX_LINES = 1000  # bounded scroll-back history so a long session doesn't grow forever
    # Bigger, more readable text, traded for fewer visible lines at once.
    HEIGHT_LINES = 2
    FONT_SIZE = 12

    def __init__(self, master):
        frame = ttk.Frame(master)
        frame.pack(fill="x", side="bottom")

        # v1.3.0: active tools/modes (Warn uncertain, Crack labels, Eraser ...), shown here instead of on the photo.
        self.mode_label = tk.Label(frame, text="", justify="left", anchor="w", wraplength=460,
                                   font=("TkDefaultFont", self.FONT_SIZE, "bold"), padx=6)
        self.mode_label.pack(side="right", fill="y", padx=(0, 4), pady=4)
        self._modes = ()
        self._mode_default_bg = self.mode_label.cget("background")

        self.text = tk.Text(frame, height=self.HEIGHT_LINES, wrap="word", state="disabled",
                             font=("TkDefaultFont", self.FONT_SIZE))
        self.text.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.text.yview)
        scrollbar.pack(side="left", fill="y", pady=4)
        self.text.configure(yscrollcommand=scrollbar.set)

        arrow_buttons = ttk.Frame(frame)
        arrow_buttons.pack(side="left", fill="y", padx=(2, 4), pady=4)
        ttk.Button(arrow_buttons, text="\u25b2", width=2, takefocus=0,
                   command=lambda: self.scroll(-1)).pack()
        ttk.Button(arrow_buttons, text="\u25bc", width=2, takefocus=0,
                   command=lambda: self.scroll(1)).pack()

        self._lines = []

    def add_message(self, line):
        self._lines.append(line)
        if len(self._lines) > self.MAX_LINES:
            self._lines = self._lines[-self.MAX_LINES:]
        self.text.configure(state="normal")
        self.text.insert("end", line + "\n")
        self.text.see("end")  # keeps the strip scrolled to the latest message
        self.text.configure(state="disabled")

    def scroll(self, units):
        self.text.yview_scroll(units, "units")

    def set_modes(self, texts):
        """Shows the active-mode lines (duplicates dropped, order kept); the widget is touched only when they change."""
        modes = tuple(dict.fromkeys(t for t in texts if t))
        if modes == self._modes:
            return
        self._modes = modes
        self.mode_label.configure(text="\n".join(modes), background="#fff4c2" if modes else self._mode_default_bg,
                                  foreground="#5a3a00")


class _StatusBarStream:
    """A writable stream that mirrors everything written to it into both the real console (if attached) and the status bar widget. Installed as sys.stdout/sys.stderr.
    """

    def __init__(self, real_stream, status_bar):
        self._real_stream = real_stream
        self._status_bar = status_bar
        self._buffer = ""

    def write(self, text):
        if self._real_stream is not None:
            try:
                self._real_stream.write(text)
            except Exception:
                pass
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.rstrip("\r")
            if line.strip():
                # Guarded: a status-bar update failure must never propagate
                # out and get swallowed by unrelated exception handlers elsewhere.
                try:
                    self._status_bar.add_message(line)
                except Exception:
                    pass

    def flush(self):
        if self._real_stream is not None:
            try:
                self._real_stream.flush()
            except Exception:
                pass

    def isatty(self):
        return False


# Startup dialog: replaces the "1) new images / 2) reload segmented" prompt.

class _ModeChoiceDialog:
    """Startup dialog: choose "1" (new images) or "2" (reload already
    segmented ones). Shows the ECHO&#8209;TWIN logo and a short description
    of the app's purpose above the two options.
    """

    def __init__(self, master, logo_path=None):
        self.result = None
        self.top = tk.Toplevel(master)
        self.top.title("Crack & Detachment Segmentation")
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self._on_close)
        self.top.configure(bg="#ffffff")

        self._build_header(logo_path)
        self._build_body()
        self._build_footer()

        self._center_on_screen()
        self.top.grab_set()
        self.top.focus_force()

    def _load_logo(self, logo_path):
        """Loads and downsizes the logo image. None if unavailable -- a
        missing/broken logo must never block the app from starting."""
        if not logo_path or not os.path.exists(logo_path):
            return None
        try:
            img = Image.open(logo_path)
            img.thumbnail((120, 120), Image.LANCZOS)
            return ImageTk.PhotoImage(img)
        except Exception:
            return None

    def _build_header(self, logo_path):
        """Dark banner with the ECHO-TWIN logo (on its own white card, so
        its transparent background never risks blending oddly against the
        dark banner) and the app title."""
        header = tk.Frame(self.top, bg="#3a0ca3")
        header.pack(fill="x")
        self._logo_photo = self._load_logo(logo_path)
        if self._logo_photo is not None:
            card = tk.Frame(header, bg="#ffffff")
            card.pack(pady=(20, 6))
            tk.Label(card, image=self._logo_photo, bg="#ffffff").pack(padx=14, pady=10)
        tk.Label(header, text="ECHO\u2011TWIN", bg="#3a0ca3", fg="#ffffff",
                 font=("TkDefaultFont", 10, "bold")).pack(pady=(0, 2))
        tk.Label(header, text="Crack & Detachment Segmentation", bg="#3a0ca3", fg="#ffffff",
                 font=("TkDefaultFont", 15, "bold")).pack(pady=(0, 20))

    def _build_description(self, body):
        """Short paragraph on the app's purpose and ECHO-TWIN/INAF context."""
        tk.Label(
            body, bg="#ffffff", fg="#374151", justify="left", wraplength=460,
            font=("TkDefaultFont", 10),
            text=("Assisted, pixel-accurate annotation of cracks and material "
                  "detachments on building facade photographs \u2014 developed within "
                  "the ECHO\u2011TWIN project at INAF to produce training data for "
                  "automated structural-defect detection."),
        ).pack(anchor="w", pady=(0, 20))

    def _make_option_button(self, parent, title, subtitle, value):
        """One data-source option, styled as a two-line button."""
        btn = tk.Button(
            parent, bg="#f3f4f6", activebackground="#e5e7eb", relief="flat",
            bd=1, anchor="w", justify="left", cursor="hand2",
            text=f"{title}\n{subtitle}", font=("TkDefaultFont", 10),
            command=lambda: self._choose(value),
        )
        btn.pack(fill="x", pady=6, ipady=10, ipadx=12)

    def _build_body(self):
        """The purpose description and the two data-source buttons."""
        body = tk.Frame(self.top, bg="#ffffff")
        body.pack(fill="both", expand=True, padx=32, pady=24)

        self._build_description(body)

        tk.Label(body, text="Choose the data source:", bg="#ffffff", fg="#111827",
                 font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(0, 10))

        self._make_option_button(
            body, "1)  Load NEW images to process",
            "     photos in 'Images' without a JSON yet", "1",
        )
        self._make_option_button(
            body, "2)  Reload ALREADY SEGMENTED images",
            "     photos with a JSON in 'JSON files', to edit or correct", "2",
        )

    def _build_footer(self):
        tk.Label(self.top, text="ECHO\u2011TWIN Project \u2014 INAF", bg="#ffffff", fg="#9ca3af",
                 font=("TkDefaultFont", 8)).pack(pady=(0, 16))

    def _center_on_screen(self):
        self.top.update_idletasks()
        w, h = self.top.winfo_width(), self.top.winfo_height()
        x = (self.top.winfo_screenwidth() - w) // 2
        y = (self.top.winfo_screenheight() - h) // 2
        self.top.geometry(f"+{x}+{y}")

    def _choose(self, value):
        self.result = value
        self.top.destroy()

    def _on_close(self):
        # Same fallback as the original bare `except Exception: scelta = "1"`.
        self.result = "1"
        self.top.destroy()


class _ProgressWindow:
    """v2.0.1: window with a progress bar for long jobs (the SAM model download, Group similar photos).
    Updated from the main thread; [Cancel] / [Esc] / closing the window sets .cancelled."""

    def __init__(self, master, title, heading, note):
        self.cancelled = False
        self.top = tk.Toplevel(master)
        self.top.title(title)
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self.cancel)
        body = tk.Frame(self.top, padx=20, pady=16)
        body.pack(fill="both", expand=True)
        tk.Label(body, text=heading, font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(0, 8))
        self.file_label = tk.Label(body, text="...", anchor="w")
        self.file_label.pack(fill="x")
        self.bar = ttk.Progressbar(body, orient="horizontal", length=420, mode="determinate", maximum=100)
        self.bar.pack(fill="x", pady=8)
        self.status_label = tk.Label(body, text="Starting...", anchor="w")
        self.status_label.pack(fill="x")
        tk.Label(body, text=note, fg="#666666", anchor="w", justify="left").pack(fill="x", pady=(8, 8))
        tk.Button(body, text="Cancel", command=self.cancel).pack(anchor="e")
        self.top.bind("<Escape>", lambda e: self.cancel())
        self._indeterminate = False

    def cancel(self):
        self.cancelled = True
        self.status_label.config(text="Stopping...")

    def update(self, head, text, percent):
        self.file_label.config(text=head)
        if not self.cancelled:
            self.status_label.config(text=text)
        if percent is None:
            if not self._indeterminate:
                self.bar.config(mode="indeterminate")
                self.bar.start(15)
                self._indeterminate = True
        else:
            if self._indeterminate:
                self.bar.stop()
                self.bar.config(mode="determinate")
                self._indeterminate = False
            self.bar.config(value=percent)

    def close(self):
        try:
            self.top.destroy()
        except tk.TclError:
            pass


class _SamDownloadWindow(_ProgressWindow):
    """The SAM model (SAM ViT-H base weights + crack weights) downloading."""

    def __init__(self, master):
        super().__init__(master, "Downloading the SAM model", "Downloading the SAM crack model (only the first time).",
                         "Cancel stops it: the download resumes from here next time.")


class _SamThresholdDial:
    """v2.0.1: round dial for the threshold of the SAM crack map (like a colour wheel). Turning it re-cuts the map
    at once: anticlockwise = lower threshold = more and longer cracks (fewer false negatives), clockwise = fewer
    (fewer false positives). The accepted cracks never change. Also the mouse wheel and the - / + buttons."""

    SIZE = 190
    ARC_START, ARC_SPAN = 225.0, 270.0          # degrees: the value runs clockwise from 225 deg to -45 deg

    def __init__(self, master, app):
        self.app = app
        self.top = tk.Toplevel(master)
        self.top.title("SAM threshold")
        self.top.resizable(False, False)
        try:
            self.top.attributes("-topmost", True)    # stays above the photo while turning it
        except (tk.TclError, AttributeError):
            pass
        body = tk.Frame(self.top, padx=12, pady=10)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Crack-map threshold", font=("TkDefaultFont", 10, "bold")).pack()
        self.canvas = tk.Canvas(body, width=self.SIZE, height=self.SIZE, highlightthickness=0)
        self.canvas.pack(pady=4)
        row = tk.Frame(body)
        row.pack()
        tk.Button(row, text="\u2212", width=3, command=lambda: self.step(-1)).pack(side="left", padx=4)
        self.value_label = tk.Label(row, text="", font=("TkDefaultFont", 14, "bold"), width=6)
        self.value_label.pack(side="left")
        tk.Button(row, text="+", width=3, command=lambda: self.step(1)).pack(side="left", padx=4)
        width_row = tk.Frame(body)
        width_row.pack(pady=(8, 0))
        tk.Label(width_row, text="Max crack width").pack(side="left")
        tk.Button(width_row, text="\u2212", width=2, command=lambda: self.width_step(-1)).pack(side="left", padx=3)
        self.width_label = tk.Label(width_row, text="", width=7, font=("TkDefaultFont", 11, "bold"))
        self.width_label.pack(side="left")
        tk.Button(width_row, text="+", width=2, command=lambda: self.width_step(1)).pack(side="left", padx=3)
        self.limit_button = tk.Button(width_row, text="", width=9, command=self.toggle_limit)
        self.limit_button.pack(side="left", padx=(6, 0))
        self.centre_button = tk.Button(body, text="", command=self.toggle_centre)
        self.centre_button.pack(pady=(4, 0))
        tk.Label(body, text="wider parts: an open lesion, missing plaster, gaps between stones\n"
                            "[0] in the mode turns the limit on / off", fg="#888888", justify="center").pack()
        self.class_labels = {}
        for which, title in (("orange", "Orange from"), ("dark", "Dark yellow from")):
            row_c = tk.Frame(body)
            row_c.pack(pady=(4, 0))
            tk.Label(row_c, text=title, width=15, anchor="e").pack(side="left")
            tk.Button(row_c, text="\u2212", width=2, command=lambda w=which: self.class_step(w, -1)).pack(
                side="left", padx=3)
            self.class_labels[which] = tk.Label(row_c, text="", width=5, font=("TkDefaultFont", 11, "bold"))
            self.class_labels[which].pack(side="left")
            tk.Button(row_c, text="+", width=2, command=lambda w=which: self.class_step(w, 1)).pack(
                side="left", padx=3)
        self.counts_label = tk.Label(body, text="", justify="center")
        self.counts_label.pack(pady=(6, 0))
        tk.Label(body, text="lower = fewer false negatives (more cracks)\nhigher = fewer false positives\n"
                            "accepted cracks never change", fg="#888888", justify="center").pack(pady=(4, 0))
        self.canvas.bind("<Button-1>", self.on_drag)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind(seq, self.on_wheel)
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        self._pending, self._last_apply, self._shown = None, 0.0, None
        self.refresh(force=True)

    # value <-> angle
    def _limits(self):
        cfg = self.app.cfg
        return cfg.SAM_THRESHOLD_MIN, cfg.SAM_THRESHOLD_MAX

    def value_to_angle(self, value):
        lo, hi = self._limits()
        t = (min(hi, max(lo, value)) - lo) / max(1e-9, hi - lo)
        return self.ARC_START - t * self.ARC_SPAN

    def angle_to_value(self, angle):
        lo, hi = self._limits()
        a = (self.ARC_START - angle) % 360.0
        if a > self.ARC_SPAN:                       # in the gap at the bottom: the nearer end
            a = self.ARC_SPAN if a - self.ARC_SPAN < (360.0 - a) else 0.0
        step = self.app.cfg.SAM_THRESHOLD_STEP / 2.0
        return round(round((lo + a / self.ARC_SPAN * (hi - lo)) / step) * step, 3)

    def _point(self, angle, radius):
        c = self.SIZE / 2.0
        r = np.radians(angle)
        return c + radius * np.cos(r), c - radius * np.sin(r)

    def draw(self, value):
        cv = self.canvas
        cv.delete("all")
        c, ring = self.SIZE / 2.0, self.SIZE / 2.0 - 14
        n = 54                                      # the ring: from light yellow (low) to orange (high)
        for i in range(n):
            a0 = self.ARC_START - self.ARC_SPAN * i / n
            a1 = self.ARC_START - self.ARC_SPAN * (i + 1) / n
            t = i / (n - 1)
            colour = "#%02x%02x%02x" % (255, int(255 - 145 * t), int(150 - 150 * t))
            cv.create_line(*self._point(a0, ring), *self._point(a1, ring), fill=colour, width=14)
        x, y = self._point(self.value_to_angle(value), ring)
        cv.create_line(c, c, x, y, fill="#00b7ff", width=3)
        cv.create_oval(x - 9, y - 9, x + 9, y + 9, fill="#00b7ff", outline="white", width=2)
        cv.create_oval(c - 5, c - 5, c + 5, c + 5, fill="#00b7ff", outline="")

    # events
    def on_drag(self, event):
        c = self.SIZE / 2.0
        angle = np.degrees(np.arctan2(c - event.y, event.x - c))
        self.preview(self.angle_to_value(angle))

    def on_release(self, event=None):
        if self._pending is not None:
            self.apply(self._pending)

    def on_wheel(self, event):
        up = getattr(event, "delta", 0) > 0 or getattr(event, "num", 0) == 4
        self.step(1 if up else -1)

    def step(self, direction):
        cfg = self.app.cfg
        self.apply(cfg.SAM_ACCEPT_LOW_THRESHOLD + direction * cfg.SAM_THRESHOLD_STEP)

    def toggle_limit(self):
        self.app._toggle_sam_width_limit()
        self.refresh(force=True)

    def toggle_centre(self):
        self.app._toggle_sam_centre_lines()
        self.refresh(force=True)

    def class_step(self, which, direction):
        cfg = self.app.cfg
        current = cfg.SAM_ACCEPT_AUTO_MIN_MEAN if which == "orange" else cfg.SAM_ACCEPT_DARK_MIN_MEAN
        self.app._set_sam_class_threshold(which, current + 0.05 * direction)
        self.refresh(force=True)

    def width_step(self, direction):
        cfg = self.app.cfg
        self.app._set_sam_max_width(cfg.SAM_ACCEPT_MAX_WIDTH_PX + direction * cfg.SAM_MAX_WIDTH_STEP_PX)
        self.refresh(force=True)

    def preview(self, value):
        """While dragging: the dial follows at once, the map is re-cut at most ~6 times a second."""
        self._pending = value
        self.draw(value)
        self.value_label.config(text=f"{value:.2f}")
        if time.time() - self._last_apply > 0.15:
            self.apply(value)

    def apply(self, value):
        self._pending = None
        self._last_apply = time.time()
        self.app._set_sam_threshold(value)
        self.refresh(force=True)

    def refresh(self, force=False):
        """Called every frame by the app: follows [ / ] and the photo changes."""
        value, counts, share = self.app.sam_threshold_feedback()
        cfg = self.app.cfg
        max_w = cfg.SAM_ACCEPT_MAX_WIDTH_PX
        key = (value, max_w, cfg.SAM_WIDTH_LIMIT_ON, cfg.SAM_WIDE_AS_CENTERLINE, cfg.SAM_ACCEPT_AUTO_MIN_MEAN,
               cfg.SAM_ACCEPT_DARK_MIN_MEAN, None if counts is None else tuple(sorted(counts.items())),
               round(share, 4))
        if not force and key == self._shown:
            return
        self._shown = key
        if self._pending is None:
            self.draw(value)
            self.value_label.config(text=f"{value:.2f}")
        self.width_label.config(text=f"{max_w} px" if max_w else "no limit")
        self.limit_button.config(text="limit ON" if cfg.SAM_WIDTH_LIMIT_ON else "limit OFF")
        self.centre_button.config(text=(f"Wider parts: {cfg.SAM_WIDE_CENTERLINE_PX} px orange centre line"
                                        if cfg.SAM_WIDE_AS_CENTERLINE else "Wider parts: hidden"))
        self.class_labels["orange"].config(text=f"{cfg.SAM_ACCEPT_AUTO_MIN_MEAN:.2f}")
        self.class_labels["dark"].config(text=f"{cfg.SAM_ACCEPT_DARK_MIN_MEAN:.2f}")
        if counts is None:
            self.counts_label.config(text="Turn SAM click to accept on to see the cracks.")
        else:
            self.counts_label.config(text=f"orange {counts[3]}  \u00b7  dark yellow {counts[2]}  \u00b7  light yellow "
                                          f"{counts[1]}\ncoloured: {share * 100:.2f}% of the photo")

    def close(self):
        self.app._sam_dial = None
        self.top.destroy()


class _LeonardoDialog:
    """v2.0.1 [Leonardo]: the connection fields and the four actions; the fields can be kept on this computer."""

    def __init__(self, master, app, settings):
        self.app, self.settings = app, settings
        self.top = tk.Toplevel(master)
        self.top.title("Leonardo (CINECA) -- active-learning round")
        self.top.resizable(False, False)
        body = tk.Frame(self.top, padx=16, pady=12)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Training rounds on Leonardo", font=("TkDefaultFont", 11, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.entries = {}
        for row, (key, label, _) in enumerate(LEONARDO_FIELDS, start=1):
            tk.Label(body, text=label, anchor="w").grid(row=row, column=0, sticky="w", padx=(0, 10), pady=2)
            entry = tk.Entry(body, width=58)
            entry.insert(0, settings.get(key, ""))
            entry.grid(row=row, column=1, sticky="we", pady=2)
            self.entries[key] = entry
        row = len(LEONARDO_FIELDS) + 1
        self.remember = tk.BooleanVar(master=self.top, value=True)
        tk.Checkbutton(body, text="Remember these fields on this computer (~/.crack_segmentation/leonardo.json; "
                                  "no password is stored)", variable=self.remember).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(8, 4))
        buttons = tk.Frame(body)
        buttons.grid(row=row + 1, column=0, columnspan=2, sticky="we", pady=(6, 4))
        for text, action in (("Connect", app.leonardo_connect), ("Send data + start round", app.leonardo_send_and_start),
                             ("Job status", app.leonardo_status), ("Fetch results", app.leonardo_fetch)):
            tk.Button(buttons, text=text, command=lambda a=action: self.run(a)).pack(side="left", padx=(0, 6))
        tk.Button(buttons, text="Close", command=self.close).pack(side="right")
        self.message = tk.Label(body, text="Job: " + (settings.get("job_id") or "none yet"), anchor="w",
                                justify="left", wraplength=620)
        self.message.grid(row=row + 2, column=0, columnspan=2, sticky="we", pady=(6, 0))
        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def read_fields(self):
        for key, entry in self.entries.items():
            self.settings[key] = entry.get().strip()
        return self.settings

    def keep(self):
        if self.remember.get():
            try:
                save_leonardo_settings(self.settings)
            except OSError as e:
                print(f" [LEONARDO] Could not save the fields: {e}")

    def run(self, action):
        self.read_fields()
        self.message.config(text="Working... (the details are in the status bar; Esc stops)")
        ok, text = action(self.settings)
        self.message.config(text=("\u2705 " if ok else "\u26A0 ") + text)
        self.keep()

    def close(self):
        self.read_fields()
        self.keep()
        self.top.destroy()


class _ReviewFilterDialog:
    """v2.0.1 Mode 2 / Switch Mode: which segmented photos to load when some are marked [To be reviewed]."""

    def __init__(self, master, n_review, n_others):
        self.result = REVIEW_FILTER_ALL
        self.top = tk.Toplevel(master)
        self.top.title("Photos to be reviewed")
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self.top.destroy)
        body = tk.Frame(self.top, padx=20, pady=16)
        body.pack(fill="both", expand=True)
        tk.Label(body, text=f"{n_review} labelled photo(s) are marked TO BE REVIEWED, {n_others} are not.",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(0, 10))
        tk.Label(body, text="Which photos do you want to load?").pack(anchor="w", pady=(0, 6))
        for text, value in ((f"\U0001F6A9  Only the photos to be reviewed ({n_review})", REVIEW_FILTER_ONLY),
                            (f"\u2705  Only the other labelled photos ({n_others})", REVIEW_FILTER_OTHERS),
                            (f"\U0001F4DA  All of them ({n_review + n_others})", REVIEW_FILTER_ALL)):
            tk.Button(body, text=text, anchor="w", command=lambda v=value: self._choose(v)).pack(fill="x", pady=3)
        self.top.bind("<Escape>", lambda e: self.top.destroy())
        self.top.grab_set()
        self.top.focus_force()

    def _choose(self, value):
        self.result = value
        self.top.destroy()


class _ReviewByDateDialog:
    """v2.0.1 [To be reviewed by date]: date (default today), note, and Mark / Remove."""

    def __init__(self, master):
        import datetime
        self.result = None
        self.top = tk.Toplevel(master)
        self.top.title("To be reviewed by date")
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self.top.destroy)
        body = tk.Frame(self.top, padx=20, pady=16)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Mark TO BE REVIEWED every segmented photo whose JSON was saved up to this date",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(0, 8))
        tk.Label(body, text="Date (YYYY-MM-DD or DD/MM/YYYY; today = everything labelled so far):").pack(anchor="w")
        self.date_var = tk.StringVar(master=self.top, value=datetime.date.today().isoformat())
        self.date_entry = tk.Entry(body, textvariable=self.date_var, width=16)
        self.date_entry.pack(anchor="w", pady=(2, 8))
        tk.Label(body, text="Note:").pack(anchor="w")
        self.note_var = tk.StringVar(master=self.top, value="re-segment with the new SAM model (x2 upscale)")
        tk.Entry(body, textvariable=self.note_var, width=52).pack(anchor="w", pady=(2, 8))
        self.remove_var = tk.BooleanVar(master=self.top, value=False)
        tk.Checkbutton(body, text="Remove instead the marks given by date to these photos",
                       variable=self.remove_var).pack(anchor="w", pady=(0, 6))
        self.error = tk.Label(body, text="", fg="#d04040")
        self.error.pack(anchor="w")
        buttons = tk.Frame(body)
        buttons.pack(fill="x", pady=(8, 0))
        tk.Button(buttons, text="OK", width=10, command=self._ok).pack(side="right", padx=(6, 0))
        tk.Button(buttons, text="Cancel", width=10, command=self.top.destroy).pack(side="right")
        self.top.bind("<Return>", lambda e: self._ok())
        self.top.bind("<Escape>", lambda e: self.top.destroy())
        self.top.grab_set()
        self.top.focus_force()

    def _ok(self):
        from review_flags import ReviewFlagsMixin
        date = ReviewFlagsMixin.parse_review_date(self.date_var.get())
        if date is None:
            self.error.config(text=f"'{self.date_var.get()}' is not a date (e.g. 2026-11-08 or 08/11/2026).")
            return
        self.result = {"date": date, "note": self.note_var.get().strip(), "remove": bool(self.remove_var.get())}
        self.top.destroy()


class _IgnoreOptionsDialog:
    """[I] options: shape (rectangle / square / free polygon) and which photo edges a rectangle is extended to.
    No edge ticked = the region can sit anywhere in the photo. OK/Enter applies, Cancel/Esc/close keeps the tool unchanged."""

    SHAPES = (("rectangle", "Rectangle"), ("square", "Square"), ("polygon", "Free polygon (click corners, Y to close)"))
    EDGES = (("left", "Extend to the LEFT edge of the photo"), ("right", "Extend to the RIGHT edge of the photo"),
             ("top", "Extend to the TOP edge of the photo"), ("bottom", "Extend to the BOTTOM edge of the photo"))

    def __init__(self, master, current):
        self.result = None
        self.top = tk.Toplevel(master)
        self.top.title("Ignore region")
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self._cancel)
        self.shape_var = tk.StringVar(master=self.top, value=current.get("shape", "rectangle"))
        edges = current.get("edges") or {}
        self.edge_vars = {key: tk.BooleanVar(master=self.top, value=bool(edges.get(key))) for key, _ in self.EDGES}
        self._build()
        self.top.bind("<Return>", lambda e: self._ok())
        self.top.bind("<Escape>", lambda e: self._cancel())
        self.top.grab_set()
        self.top.focus_force()

    def _build(self):
        body = tk.Frame(self.top, padx=16, pady=12)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Shape", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        for value, label in self.SHAPES:
            tk.Radiobutton(body, text=label, value=value, variable=self.shape_var).pack(anchor="w")
        tk.Label(body, text="Rectangle / square: sides pushed onto the photo edge",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(10, 0))
        tk.Label(body, text="(none ticked = free region anywhere in the photo)", fg="#6b7280").pack(anchor="w")
        for key, label in self.EDGES:
            tk.Checkbutton(body, text=label, variable=self.edge_vars[key]).pack(anchor="w")
        buttons = tk.Frame(body)
        buttons.pack(fill="x", pady=(12, 0))
        tk.Button(buttons, text="Cancel", command=self._cancel).pack(side="right")
        tk.Button(buttons, text="OK", command=self._ok).pack(side="right", padx=(0, 6))

    def _ok(self):
        self.result = {"shape": self.shape_var.get(), "edges": {k: bool(v.get()) for k, v in self.edge_vars.items()}}
        self.top.destroy()

    def _cancel(self):
        self.result = None
        self.top.destroy()


class _BuildingFilterDialog:
    """v2.3.0 [Filter by building]: the building group (drop-down list) and which of its photos to load."""

    def __init__(self, master, groups):
        self.result = None
        self.tags = list(groups)
        self.groups = groups
        self.top = tk.Toplevel(master)
        self.top.title("Filter by building")
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self.top.destroy)
        body = tk.Frame(self.top, padx=20, pady=16)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Load only the photos of one building group", font=("TkDefaultFont", 10, "bold")).pack(
            anchor="w", pady=(0, 8))
        tk.Label(body, text="Building group:").pack(anchor="w")
        self.combo = ttk.Combobox(body, values=[self._entry(t) for t in self.tags], state="readonly", width=44)
        self.combo.pack(anchor="w", pady=(2, 10))
        self.combo.current(0)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self._refresh_counts())
        tk.Label(body, text="Photos to load:").pack(anchor="w")
        self.which = tk.StringVar(master=self.top, value=BUILDING_FILTER_ALL)
        self.radios = {}
        for value in (BUILDING_FILTER_LABELLED, BUILDING_FILTER_TO_LABEL, BUILDING_FILTER_ALL):
            rb = tk.Radiobutton(body, variable=self.which, value=value, anchor="w")
            rb.pack(fill="x")
            self.radios[value] = rb
        self._refresh_counts()
        buttons = tk.Frame(body)
        buttons.pack(fill="x", pady=(12, 0))
        tk.Button(buttons, text="Load", width=10, command=self._ok).pack(side="right")
        tk.Button(buttons, text="Cancel", width=10, command=self.top.destroy).pack(side="right", padx=6)
        self.top.bind("<Return>", lambda e: self._ok())
        self.top.bind("<Escape>", lambda e: self.top.destroy())
        self.top.grab_set()
        self.top.focus_force()

    def _entry(self, tag):
        g = self.groups[tag]
        return f"{tag}  ({len(g['labelled'])} labelled, {len(g['to_label'])} to label)"

    def selected_tag(self):
        i = self.combo.current()
        return self.tags[i] if 0 <= i < len(self.tags) else self.tags[0]

    def _refresh_counts(self):
        g = self.groups[self.selected_tag()]
        n_l, n_t = len(g["labelled"]), len(g["to_label"])
        texts = {BUILDING_FILTER_LABELLED: f"1. Photos already labelled ({n_l})",
                 BUILDING_FILTER_TO_LABEL: f"2. Photos to label ({n_t})",
                 BUILDING_FILTER_ALL: f"3. All ({n_l + n_t})"}
        for value, rb in self.radios.items():
            rb.config(text=texts[value])

    def _ok(self):
        self.result = (self.selected_tag(), self.which.get() or BUILDING_FILTER_ALL)
        self.top.destroy()


class _IssueDialog:
    """v2.4.0 [Issue log]: the problems of the segmentation of the photo just saved (categories + note)."""

    _NO_SET = "none"   # radio value of "not decided yet"

    def __init__(self, master, photo, current_rows, split_dirs=None, suggested=None, hint=""):
        self.result = None
        self.split_dirs = split_dirs or {"training": "Training set", "validation": "Validation set", "test": "Test set"}
        self.top = tk.Toplevel(master)
        self.top.title("Issue log")
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self._skip)
        body = tk.Frame(self.top, padx=20, pady=16)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Problems of the segmentation", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        tk.Label(body, text=photo, fg="#555555").pack(anchor="w", pady=(0, 8))
        ticked = {r["category"] for r in current_rows}
        old_other = next((r["problem"] for r in current_rows if r["category"] == OTHER_CATEGORY), "")
        self.vars = {}
        for letter, text in ISSUE_CATEGORIES:
            var = tk.BooleanVar(master=self.top, value=letter in ticked)
            tk.Checkbutton(body, text=f"{letter}.  {text}", variable=var, anchor="w").pack(fill="x")
            self.vars[letter] = var
        other_row = tk.Frame(body)
        other_row.pack(fill="x", pady=(2, 0))
        self.vars[OTHER_CATEGORY] = tk.BooleanVar(master=self.top, value=OTHER_CATEGORY in ticked)
        tk.Checkbutton(other_row, text=f"{OTHER_CATEGORY}.  other:", variable=self.vars[OTHER_CATEGORY]).pack(side="left")
        self.other = tk.Entry(other_row, width=46)
        self.other.pack(side="left", padx=(4, 0))
        if old_other:
            self.other.insert(0, old_other)
        tk.Label(body, text="Note (zone, what was done) -- added to each problem:").pack(anchor="w", pady=(10, 0))
        self.note = tk.Entry(body, width=64)
        self.note.pack(anchor="w", pady=(2, 0))
        # v2.5.1: the same note in Italian, shown with the Italian flag (empty = the note above in both languages).
        tk.Label(body, text="Nota in italiano (optional, shown with the Italian flag):", fg="#555555").pack(
            anchor="w", pady=(6, 0))
        self.note_it = tk.Entry(body, width=64)
        self.note_it.pack(anchor="w", pady=(2, 0))
        tk.Label(body, text="Nothing ticked = no problem: the photo leaves the list.", fg="#555555").pack(
            anchor="w", pady=(8, 0))
        tk.Label(body, text="Destination set (written in the list, the photo is not moved):",
                 font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(12, 0))
        self.destination = tk.StringVar(master=self.top, value=suggested or self._NO_SET)
        radios = tk.Frame(body)
        radios.pack(anchor="w")
        for key in DESTINATION_KEYS:
            text = self.split_dirs.get(key, key) if key else "Not decided yet"
            tk.Radiobutton(radios, text=text, variable=self.destination, value=key or self._NO_SET).pack(
                side="left", padx=(0, 10))
        if hint:
            tk.Label(body, text=hint, fg="#b45309").pack(anchor="w", pady=(2, 0))
        buttons = tk.Frame(body)
        buttons.pack(fill="x", pady=(12, 0))
        tk.Button(buttons, text="Save to log", width=12, command=self._ok).pack(side="right")
        tk.Button(buttons, text="Skip", width=10, command=self._skip).pack(side="right", padx=6)
        self.top.bind("<Escape>", lambda e: self._skip())
        self.top.grab_set()
        self.top.focus_force()

    def picks(self):
        """[(category, problem, problem in Italian or '')]."""
        note, other, note_it = self.note.get(), self.other.get(), self.note_it.get().strip()
        out = []
        for letter in [c for c, _ in ISSUE_CATEGORIES] + [OTHER_CATEGORY]:
            if self.vars[letter].get():
                text = problem_text(letter, note, other)
                if text:
                    out.append((letter, text, problem_text_it(letter, note_it, other) if note_it else ""))
        return out

    def destination_key(self):
        value = self.destination.get()
        return None if value in ("", self._NO_SET) else value

    def _ok(self):
        self.result = (self.picks(), self.destination_key())
        self.top.destroy()

    def _skip(self):
        self.result = None
        self.top.destroy()


class _GoToImageDialog:
    """v1.0.9 [Go to image]: First / Last, or an image picked from a list of 10 names at a time
    (paging as in go_to_image.PagedChooser). Go/Enter shows the picked image, Cancel/Esc does nothing."""

    def __init__(self, master, names, current, check=None, segmented_default=False):
        # v2.7.0: 'check' (text, segmented) -> (name, why-not) vets a name typed in the box before the window closes;
        # segmented_default picks the entry of the menu next to the box (the current mode is Mode 2).
        self.result = None
        self.check = check
        self.segmented_default = segmented_default
        self.chooser = PagedChooser(names, current)
        self.selected = current
        self.top = tk.Toplevel(master)
        self.top.title("Go to image")
        self.top.resizable(False, False)
        self.top.protocol("WM_DELETE_WINDOW", self._cancel)
        self._build(len(names), current)
        self.top.bind("<Return>", lambda e: self._go())
        self.top.bind("<Escape>", lambda e: self._cancel())
        self.top.grab_set()
        self.top.focus_force()

    def _build(self, total, current):
        body = tk.Frame(self.top, padx=16, pady=12)
        body.pack(fill="both", expand=True)
        tk.Label(body, text=f"Image {current + 1} of {total} on screen", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        ends = tk.Frame(body)
        ends.pack(fill="x", pady=(8, 10))
        tk.Button(ends, text="\u23EE First image", command=lambda: self._finish(0)).pack(side="left")
        tk.Button(ends, text="Last image \u23ED", command=lambda: self._finish(total - 1)).pack(side="right")
        tk.Label(body, text="Or choose an image (10 at a time):").pack(anchor="w")
        row = tk.Frame(body)
        row.pack(fill="x", pady=(2, 0))
        tk.Button(row, text="\u25C0 10", command=self._previous_page).pack(side="left")
        self.combo = ttk.Combobox(row, state="readonly", width=46, values=self.chooser.labels())
        self.combo.pack(side="left", padx=6)
        self.combo.bind("<<ComboboxSelected>>", self._on_pick)
        tk.Button(row, text="10 \u25B6", command=self._next_page).pack(side="left")
        self.page_label = tk.Label(body, fg="#6b7280")
        self.page_label.pack(anchor="w", pady=(2, 0))
        self._build_name_row(body)
        self.combo.set(f"{current + 1}. {self.chooser.names[current]}")
        self._refresh_page_label()
        buttons = tk.Frame(body)
        buttons.pack(fill="x", pady=(12, 0))
        tk.Button(buttons, text="Cancel", command=self._cancel).pack(side="right")
        tk.Button(buttons, text="Go", command=self._go).pack(side="right", padx=(0, 6))

    def _build_name_row(self, body):
        """v2.7.0: the name of a photo typed or pasted, and whether it is already segmented."""
        tk.Label(body, text="Or type / paste an image name:").pack(anchor="w", pady=(10, 0))
        row = tk.Frame(body)
        row.pack(fill="x", pady=(2, 0))
        self.name_entry = tk.Entry(row, width=34)
        self.name_entry.pack(side="left")
        self.kind_combo = ttk.Combobox(row, state="readonly", width=17, values=list(NAME_KIND_LABELS))
        self.kind_combo.pack(side="left", padx=(6, 0))
        self.kind_combo.set(NAME_KIND_LABELS[1 if self.segmented_default else 0])
        self.name_error = tk.Label(body, text="", fg="#b91c1c", justify="left", wraplength=440)
        self.name_error.pack(anchor="w", pady=(2, 0))

    def _refresh_page_label(self):
        first, last = self.chooser.page_range()
        self.page_label.configure(text=f"Images {first + 1}-{last + 1} of {len(self.chooser.names)}")
        self.combo.configure(values=self.chooser.labels())

    def _on_pick(self, event=None):
        self.selected = self.chooser.choose(self.combo.current())
        self.combo.set(f"{self.selected + 1}. {self.chooser.names[self.selected]}")
        self._refresh_page_label()

    def _next_page(self):
        self.chooser.next_page()
        self._refresh_page_label()

    def _previous_page(self):
        self.chooser.previous_page()
        self._refresh_page_label()

    def _go(self):
        typed = self.name_entry.get().strip()
        if not typed:
            self._finish(self.selected)
            return
        # v2.7.0: a photo typed or pasted in the box wins over the list; a wrong one is explained and the window stays.
        segmented = self.kind_combo.get() == NAME_KIND_LABELS[1]
        name, why = self.check(typed, segmented) if self.check else (typed, None)
        if why:
            self.name_error.configure(text=why)
            return
        self._finish((NAME_MARK, name, segmented))

    def _finish(self, index):
        self.result = index
        self.top.destroy()

    def _cancel(self):
        self.result = None
        self.top.destroy()


# Menu bar command tables -- (label, key_code) matching process_keypress()'s
# real key codes. Labels use a Unicode symbol prefix (plain text, no bitmap icons).

_FILE_COMMANDS = [
    ("\U0001F4BE Save and go to next\tEnter", 13),
    ("\U0001F4BE Save (stay on this image)\tS", ord('s')),
    ("\U0001F4E5 Import from previous session (projection)\tW", ord('w')),
    ("\U0001F517 Import - automatic alignment\tL", ord('l')),
    # USER REQUEST: browse the queue without exporting/archiving anything --
    # unlike Save/Enter/S above, neither of these ever saves.
    ("\u25C0 Previous Image (no save)", 5),
    ("\u25B6 Next Image (no save)", 4),
    ("\u2316 Go to image: first / last / choose (no save)", 29),
    # USER REQUEST: switch between "new images" and "reload segmented" data
    # sources without restarting the app (code 6, see process_keypress()).
    ("\U0001F504 Switch Mode (1 \u2194 2)", 6),
    ("\u2705 Validation: move training-ready photos (all photos segmented)", 17),
    ("\U0001F4DA Move to Training set (photo, JSON, masks - Mode 2)", 23),
    ("\U0001F9EA Move to Test set (photo only - Mode 2)", 24),
    ("\U0001F4CF Move to Validation set (photo only - Mode 2)", 25),
    ("\U0001F3D8 Group similar photos: tag the photos of the same building (before Auto split)", GROUP_PHOTOS_CODE),
    ("\U0001F5D1 Delete image: move the photo on screen to 'Deleted images'", DELETE_IMAGE_CODE),
    ("\u21F6 Auto split: every segmented photo into the sets, by building", 28),
    ("\u21BA Reset pipeline training: every set back to Images / JSON / Binary files", 30),
    ("\U0001F4C2 Dataset browser: every photo of the sets, with its building", 31),
    ("\U0001F5C2 Cross-validation folds of the Training set (folds.csv)", 26),
    ("\u23FB Quit\tEsc", 27),
]

_EDIT_COMMANDS = [
    ("\u21B6 Undo\tU", ord('u')),
    ("\u21B7 Redo\tR", ord('r')),
    ("\U0001F5D1 Clear all\tX", ord('x')),
    ("\U0001F513 Emergency unlock\tBackspace", 8),
]

_TOOL_COMMANDS = [
    # v2.0.0: the fine-tuned SAM model segments the photo; JSON and binary masks are written (sam_autoseg.py).
    ("\U0001F916 SAM auto-segment: cracks found by the AI model, JSON and masks saved", SAM_AUTOSEG_CODE),
    ("\U0001F446 SAM click to accept: click the real cracks, the model segments them", SAM_ACCEPT_CODE),
    # v2.0.1 SAM click to accept, while it is on: H / G / A / L / D replace those letters' usual commands.
    ("\U0001F3A8 SAM colours: hide / show all (H in SAM click to accept)", SAM_OVERLAY_CODE),
    ("\U0001F7E1 SAM colours: hide / show the yellow cracks (G)", SAM_YELLOW_CODE),
    ("\U0001F7E0 SAM colours: hide / show the orange cracks (A)", SAM_ORANGE_CODE),
    ("\u2716 SAM: discard every light-yellow crack (L)", SAM_DISCARD_LIGHT_CODE),
    ("\u2716 SAM: discard every dark-yellow crack (D)", SAM_DISCARD_DARK_CODE),
    ("\u2714 SAM: accept every orange crack (1, or Ctrl+click on SAM click to accept)", SAM_ACCEPT_ALL_CODE),
    ("\u2714 SAM: accept every dark-yellow crack (2)", SAM_ACCEPT_DARK_CODE),
    ("\u2714 SAM: accept every light-yellow crack (3)", SAM_ACCEPT_LIGHT_CODE),
    ("\u2714 SAM: accept every coloured crack (4)", SAM_ACCEPT_EVERY_CODE),
    ("\u2702 SAM: Exclude crack on / off -- a click removes a crack, also from JSON and PNG (X)", SAM_EXCLUDE_CODE),
    ("\U0001FA93 SAM: Cut map on / off -- a dragged line splits the map, e.g. a crack from tree branches (K)",
     SAM_CUT_CODE),
    ("\U0001F39B SAM: threshold dial -- fewer false negatives / positives, live", SAM_THRESHOLD_DIAL_CODE),
    ("\u2796 SAM: lower the threshold (more cracks) ([)", SAM_THRESHOLD_DOWN_CODE),
    ("\u2795 SAM: raise the threshold (fewer cracks) (])", SAM_THRESHOLD_UP_CODE),
    ("\U0001F504 SAM: compute the crack map of this photo again, here", SAM_RECOMPUTE_MAP_CODE),
    ("\U0001F501 Active learning: newest round's model, the most uncertain photos to label next", ACTIVE_LEARNING_CODE),
    ("\U0001F5A5 Leonardo: connect, send the dataset, start the round, fetch the results", LEONARDO_CODE),
    ("\u2699 SAM model settings (checkpoint, model factory, Python with PyTorch)", SAM_SETTINGS_CODE),
    ("\u26A1 Tool: Crack\tC", ord('c')),
    ("\u25A6 Tool: Detachment\tD", ord('d')),
    ("\U0001F6AB Tool: Ignore region (occluded area)\tI", ord('i')),
    ("\U0001F333 Auto ignore: regions around trees, fences, people, vehicles, rubble", AUTO_IGNORE_CODE),
    ("\U0001F534 Uncertain crack: next cracks traced as uncertain (red) / back to normal", 7),
    ("\u26A0 Warn uncertain: propose weak new cracks as uncertain (confirm) / off", 12),
    ("\U0001F534 Make a crack uncertain: click a blue crack or its number\tCtrl/Cmd+C", MARK_UNCERTAIN_CODE),
    ("\U0001F535 Make a crack normal: click a red crack or its number\tCtrl/Cmd+U", MARK_NORMAL_CODE),
    ("\u2705 Close detachment / ignore polygon\tY", ord('y')),
    ("\u270E Toggle edit mode\tE", ord('e')),
    ("\U0001F9F2 Automatic snap / translate\tT", ord('t')),
    ("\U0001F504 Retrace imported cracks onto real edge\tV", ord('v')),
    ("\u2702 Cut a crack part (2 clicks)\t1", ord('1')),
    ("\U0001F517 Join / re-route cracks (2 clicks)\t2", ord('2')),
    ("\u26D3 Link two cracks end-to-start (2 clicks)\t3", ord('3')),
    ("\U0001F33F Merge crack branches: click the main crack, then its branches", MERGE_BRANCH_CODE),
    ("\U0001F33F Exit merge crack branches\tShift+C", MERGE_BRANCH_EXIT_CODE),
    ("\u21A6 Edit extremes: drag a crack's red end dot to lengthen it / save\t4", 132),
    ("\u232B Eraser: drag over a crack to erase that part", 21),
    ("\U0001F5D1 Remove uncertain cracks [?]", 22),
    ("\U0001F50D Building-group compatibility check\tG", ord('g')),
    ("\U0001F3F7 Manually assign building group\tB", ord('b')),
    ("\U0001F4CB Crack report (click a crack)", 16),
    ("\U0001F4AC Crack labels: hover a crack to read its data / off", 11),
    ("\U0001F6A9 To be reviewed: mark / unmark this photo (Mode 2 can load only these)", REVIEW_CODE),
    ("\U0001F3E2 Filter by building: only the photos of one building group (labelled / to label / all)",
     BUILDING_FILTER_CODE),
    ("\U0001F4C5 To be reviewed by date: every photo saved up to a date (e.g. today)", REVIEW_BY_DATE_CODE),
]

_WIDTH_COMMANDS = [
    ("\u2194 Toggle width-edit mode\tA", ord('a')),
    ("\u2795 Widen (both sides)\t+", ord('+')),
    ("\u2796 Narrow (both sides)\t-", ord('-')),
    ("\u25C0\u2795 Widen left side\t[", ord('[')),
    ("\u25C0\u2796 Narrow left side\t{", ord('{')),
    ("\u25B6\u2795 Widen right side\t]", ord(']')),
    ("\u25B6\u2796 Narrow right side\t}", ord('}')),
]

_VIEW_COMMANDS = [
    ("\u26F6 Toggle fullscreen\tF", ord('f')),
    ("\U0001F50D Reset zoom\t0", ord('0')),
    ("\u2B1A Zoom window (drag a rectangle)", 15),
    ("\U0001F7E9 Highlight windows already viewed (HWAV)", 14),
    ("\U0001F520 Toggle HUD size\tH", ord('h')),
    ("\U0001F4CD Toggle markers\tSpace", ord(' ')),
    ("\U0001F535 Toggle blue crack overlay\tN", ord('n')),
    ("\U0001F7E5 Hide / show uncertain (red) crack overlay", 130),
    ("\U0001F7E6 Hide / show normal (blue) crack overlay", 131),
    ("\u25A8 Hide / show the grid of the ignore regions (the outline stays)", HIDE_IGNORE_GRID_CODE),
    ("\U0001F7E8 Show / hide XML reference regions", 133),
    ("\u2139 Toggle Info (file/length/building status)\tJ", ord('j')),
    ("\U0001F515 Hide on-screen messages\t.", ord('.')),
    ("\U0001F5BC Toggle overlay in export\tM", ord('m')),
    ("\u23EF Pause/resume timer\tP", ord('p')),
    ("\u2753 Toggle user manual\t?", ord('?')),
]

_NAV_COMMANDS = [
    ("\u2B06 Up", 0),
    ("\u2B07 Down", 1),
    ("\u2B05 Left", 2),
    ("\u27A1 Right", 3),
]

_CALIBRATION_COMMANDS = [
    ("\U0001F4D0 Set scale manually\tK", ord('k')),
]

# v2.4.0: the issue log (issue_log.py): the table over the image, like the manual, and the on / off switch.
_ISSUE_COMMANDS = [
    ("\U0001F4CB Show segmentation issues (table over the image)", ISSUE_LOG_VIEW_CODE),
    ("\U0001F4DD Issue log: ask the problems at every save (on / off)", ISSUE_LOG_CODE),
]

_ALL_MENU_GROUPS = [
    ("\U0001F4C1 File", _FILE_COMMANDS),
    ("\u270F\uFE0F Edit", _EDIT_COMMANDS),
    ("\U0001F6E0 Tools", _TOOL_COMMANDS),
    ("\u2194 Crack Width", _WIDTH_COMMANDS),
    ("\U0001F441 View", _VIEW_COMMANDS),
    ("\U0001F9ED Navigate", _NAV_COMMANDS),
    ("\U0001F4CF Calibration", _CALIBRATION_COMMANDS),
    ("\U0001F4CB Issues", _ISSUE_COMMANDS),
]


class GuiCrackSegmentation(CrackSegmentation):
    """Subclasses CrackSegmentation, overriding only its GUI integration hooks (display, prompts, event pumping). All other logic is inherited unchanged.
    """

    def _resolve_app_resource_dir(self):
        """Folder the app's own bundled, read-only resources (the PDF manual) live in -- distinct from cfg.SCRIPT_DIR, which is a per-user data folder.
        """
        if getattr(sys, 'frozen', False):
            return getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
        return os.path.dirname(os.path.abspath(__file__))

    def _resolve_manual_pdf_paths(self):
        """v2.4.0: {"en": English manual, "it": Italian manual (when bundled)}."""
        paths = {"en": self._resolve_manual_pdf_path()}
        it = os.path.join(self._resolve_app_resource_dir(), "Crack_Segmentation_User_Manual_IT.pdf")
        if os.path.exists(it):
            paths["it"] = it
        return paths

    def doc_language(self):
        return getattr(self.cfg, "doc_language", "en")

    def set_doc_language(self, lang, quiet=False):
        """v2.4.0 flags: the manual and the issue table follow the language picked in either of them."""
        if lang not in DOC_LANGUAGES:
            return
        self.cfg.doc_language = lang
        self._pdf_panel.set_language(lang)
        self._issue_panel.set_language(lang)
        if not quiet:
            print(f" [LANGUAGE] Manual and issue table in {'English' if lang == 'en' else 'Italian'}.")

    def _back_to_english(self):
        """English is the default: leaving the manual or the issue table in Italian opens them in English next time."""
        if self.doc_language() != "en":
            self.set_doc_language("en", quiet=True)

    def _resolve_manual_pdf_path(self):
        """Path of the bundled PDF user manual."""
        return os.path.join(self._resolve_app_resource_dir(), "Crack_Segmentation_User_Manual.pdf")

    def _resolve_echo_twin_logo_path(self):
        """Path of the bundled ECHO-TWIN logo, shown on the startup dialog."""
        return os.path.join(self._resolve_app_resource_dir(), "echo_twin_logo.png")

    def _build_window_chrome(self):
        """Builds the menu bar, toolbar, a middle row (canvas + shortcuts
        sidebar), PDF panel, and status bar, plus a placeholder frame
        before the first real render."""
        self._build_menu_bar()
        self._build_toolbar()
        self._middle_row = ttk.Frame(self._tk_root)
        self._middle_row.pack(fill="both", expand=True)
        self._sidebar = ShortcutsSidebar(self._middle_row, self)
        self._canvas = EmbeddedCanvas(self._middle_row, self)
        self._canvas.canvas.focus_set()
        # v2.4.0: in the middle row, so the manual takes the place of the photo between the two sidebars.
        self._pdf_panel = PdfManualPanel(self._middle_row, self._resolve_manual_pdf_path(),
                                         self._resolve_manual_pdf_paths(), self.set_doc_language, self.doc_language())
        self._pdf_panel_visible = False
        self._dataset_panel = DatasetBrowserPanel(self._tk_root, self)
        self._dataset_panel_visible = False
        # v2.4.0: in the middle row, so it takes the place of the photo between the two sidebars.
        self._issue_panel = IssueLogPanel(self._middle_row, self)
        self._info_panel = InfoPanel(self._middle_row, self)
        self._info_panel_visible = False
        self._issue_panel_visible = False
        self._status_bar = StatusBar(self._tk_root)
        placeholder = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        self._canvas.update_frame(placeholder)

    def _on_sidebar_layout_changed(self):
        """A sidebar was hidden or shown (v1.2.0): lays out the new canvas width now, so the next frame is drawn
        at the new size (see EmbeddedCanvas._compute_display_scale)."""
        try:
            self._tk_root.update_idletasks()
        except tk.TclError:
            return
        hidden = self._sidebar.hidden_sides() if hasattr(self, "_sidebar") else ()
        names = {(): "both sidebars shown", ("right",): "right sidebar hidden",
                 ("left",): "left sidebar hidden"}
        print(f" [VIEW] {names.get(hidden, 'both sidebars hidden: the photo takes the whole width')}.")

    def _wire_stdout_stderr_to_status_bar(self):
        """Mirrors every print()'d line into the status bar too, in addition to the real console if one is attached."""
        sys.stdout = _StatusBarStream(sys.stdout, self._status_bar)
        sys.stderr = _StatusBarStream(sys.stderr, self._status_bar)

    def _get_screen_dimensions(self):
        """Returns (screen_w, screen_h), falling back to a sane default if Tk can't report them."""
        try:
            return self._tk_root.winfo_screenwidth(), self._tk_root.winfo_screenheight()
        except tk.TclError:
            return 1280, 800

    def _compute_initial_window_geometry(self, screen_w, screen_h):
        """Computes (target_w, target_h, x) for the initial window: fits the canvas+sidebar when the screen allows, but never wider than the screen."""
        # Generous chrome allowance (OS menu bar/dock/title bar/toolbar/status bar).
        chrome_allowance = 260
        default_canvas_viewport_h = 650  # comfortable default; resize the window to see more/less
        screen_capped_w = max(900, screen_w - 40)
        canvas_and_sidebar_w = CANVAS_W + 24 + 2 * SIDEBAR_WIDTH   # v1.0.8: a sidebar on each side
        # USER REPORT: forcing the window wider than the screen (so the
        # toolbar never had to scroll) instead pushed the Shortcuts
        # sidebar's own right edge off-screen -- unlike the toolbar, the
        # sidebar has no scrollbar to reach the cut-off part. Now that the
        # toolbar itself scrolls horizontally (see _build_toolbar), it no
        # longer needs this window-width floor at all: the window is
        # capped to the screen, and the canvas (which already has its own
        # scrollbars) is what gives up space first, not the sidebar --
        # pack() always honors the sidebar's own fixed width first.
        target_w = min(max(canvas_and_sidebar_w, 900), screen_capped_w)
        target_h = min(default_canvas_viewport_h + chrome_allowance, max(400, screen_h - 100))
        x = max(0, (screen_w - target_w) // 2)
        return target_w, target_h, x

    def _apply_initial_window_geometry(self):
        """Sizes the resizable main window to a modest, likely-to-fit default height; scrollbars reveal whatever doesn't fit on a smaller screen."""
        try:
            self._tk_root.update_idletasks()
            screen_w, screen_h = self._get_screen_dimensions()
            target_w, target_h, x = self._compute_initial_window_geometry(screen_w, screen_h)

            self._tk_root.geometry(f"{target_w}x{target_h}+{x}+0")
            self._tk_root.minsize(900, 400)
            self._tk_root.resizable(True, True)
        except tk.TclError:
            # Last-resort fallback: skip explicit sizing rather than risk crashing.
            pass

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self._tk_root = tk.Tk()
        self._tk_root.title("Crack & Detachment Segmentation")
        self._tk_root.protocol("WM_DELETE_WINDOW", self._on_window_close)

        self._build_window_chrome()
        self._wire_stdout_stderr_to_status_bar()

        self._tk_root.bind("<KeyPress>", self._on_keypress)
        self._apply_initial_window_geometry()

    # Window chrome

    def _on_window_close(self):
        # Closing the window is equivalent to pressing ESC, not a silent kill.
        self.close_file_view()   # v2.11.0: there Esc only goes back to the photo
        self._pending_keys.append(27)

    def _send(self, key_code):
        # The bridge between every menu/toolbar command and the segmentation
        # logic: queues the code, drained through process_keypress() like a real keystroke.
        self._pending_keys.append(key_code)
        # Returns focus to the canvas after every button click -- a focused
        # button can otherwise swallow the very next real keypress (e.g. Enter).
        try:
            self._canvas.canvas.focus_set()
        except tk.TclError:
            pass

    # v2.0.1: H/G/A/L/D of SAM click to accept come from the keyboard only (see _on_keypress), not from the sidebar
    # buttons that send the same letters.
    _SAM_LETTERS_IN_PROCESS = False

    def _on_keypress(self, event):
        if isinstance(getattr(event, "widget", None), tk.Entry):
            return   # v2.10.0: text typed in a box (filter of Issues) is not a command (S saved, X cleared ...)
        code = tk_key_event_to_code(event)
        if code is not None:
            if self.cfg.sam_accept_state["active"] and code in SAM_MODE_KEYS:
                code = SAM_MODE_KEYS[code]
            self._pending_keys.append(code)

    def _build_menu_bar(self):
        menubar = tk.Menu(self._tk_root)
        hidden = hidden_feature_codes(self.cfg)
        for group_name, commands in _ALL_MENU_GROUPS:
            menu = tk.Menu(menubar, tearoff=0)
            for label, code in commands:
                if code in hidden:
                    continue
                menu.add_command(label=label, command=lambda c=code: self._send(c))
                if commands is _FILE_COMMANDS and code == ord('s'):
                    self._add_save_as_menu(menu)
            menubar.add_cascade(label=group_name, menu=menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        # Deliberate alias of _VIEW_COMMANDS's own "?" entry.
        help_menu.add_command(label="\u2753 Show user manual\t?", command=lambda: self._send(ord('?')))
        menubar.add_cascade(label="\u2753 Help", menu=help_menu)

        self._tk_root.config(menu=menubar)

    def _add_save_as_menu(self, file_menu):
        """v2.12.0 File > Save as: a copy of one file of the photo in another folder (photo_files.py)."""
        save_as = tk.Menu(file_menu, tearoff=0)
        for kind, label, _ in PHOTO_FILES:
            save_as.add_command(label=f"\U0001F4C4 {label}...", command=lambda k=kind: self.save_photo_file_as(k))
        file_menu.add_cascade(label="\U0001F4BE Save as (copy in another folder)", menu=save_as)

    def _ask_save_as_path(self, label, path):
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1]
        target = filedialog.asksaveasfilename(
            title=f"Save a copy of the {label.lower()}", parent=self._tk_root, initialfile=name, defaultextension=ext,
            initialdir=getattr(self, "_save_as_dir", None) or os.path.expanduser("~"),
            filetypes=[(f"{ext[1:].upper()} image", f"*{ext}"), ("All files", "*")])
        if not target:
            return None
        self._save_as_dir = os.path.dirname(target)   # the next copy starts from the same folder
        return target

    def _confirm_copy_of_last_save(self, label):
        return bool(messagebox.askyesno(
            "Crack Detector - Save as", "This photo has changes not saved yet.\n\n"
            f"The copy of the {label.lower()} will be the one of the last save. Continue?", parent=self._tk_root))

    def _notify_save_as(self, message):
        messagebox.showinfo("Crack Detector - Save as", message, parent=self._tk_root)

    def _toolbar_shortcuts(self):
        """The handful of most-used actions shown as toolbar buttons; every command is always reachable from the menu bar too."""
        # v1.1.0: short labels so the row fits the window up to Manual; full names and keys are in the menus.
        return [
            ("\u25C0 Prev", 5),
            ("\u25B6 Next", 4),
            ("\u2316 Go to", 29),
            ("\U0001F4BE Save", ord('s')),
            ("\U0001F4BE Save+next", 13),
            ("\U0001F4E5 W", ord('w')),
            ("\U0001F517 L", ord('l')),
            ("\u21B6 Undo", ord('u')),
            ("\u21B7 Redo", ord('r')),
            ("\U0001F5D1 Clear", ord('x')),
            ("\u2139 Info", ord('j')),
            ("\u2753 Manual", ord('?')),
            # v2.4.0: the issue table between the two sidebars (code 165, issue_log.py).
            ("\U0001F4CB Issues", ISSUE_LOG_VIEW_CODE),
        ]

    def _create_one_toolbar_button(self, bar, label, code):
        """Creates one toolbar button, tracking it as the Previous/Next Image reference if it is one."""
        # takefocus=0: stops these buttons from grabbing keyboard focus on click.
        # width=-1: as narrow as its text allows (no fixed minimum width).
        btn = ttk.Button(bar, text=label, command=lambda c=code: self._send(c), takefocus=0, width=-1)
        btn.pack(side="left", padx=1)
        # Greyed out at the start/end of the queue -- see _update_navigation_button_states().
        if code == 5:
            self._prev_image_button = btn
        elif code == 4:
            self._next_image_button = btn

    def _build_toolbar(self):
        # A slim, horizontally-scrollable row for the handful of most-used
        # actions; every command is also reachable from the menu bar too.
        # USER REPORT: the last button (Manual) kept being unreachable on
        # a narrower window/screen no matter how the target width was
        # computed -- scrollable makes that impossible, since every
        # button is always reachable by scrolling regardless of width.
        outer = ttk.Frame(self._tk_root)
        outer.pack(fill="x")

        canvas = tk.Canvas(outer, height=40, highlightthickness=0)
        h_scroll = ttk.Scrollbar(outer, orient="horizontal", command=canvas.xview)
        canvas.configure(xscrollcommand=h_scroll.set)
        canvas.pack(side="top", fill="x")
        h_scroll.pack(side="top", fill="x")
        self._toolbar_canvas = canvas

        bar = ttk.Frame(canvas)
        canvas.create_window(0, 0, window=bar, anchor="nw")
        self._toolbar_frame = bar  # measured by __init__ to size the window wide enough for it
        bar.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Enter>", lambda e: self._bind_toolbar_wheel())
        canvas.bind("<Leave>", lambda e: self._unbind_toolbar_wheel())

        self._prev_image_button = None
        self._next_image_button = None
        for label, code in self._toolbar_shortcuts():
            self._create_one_toolbar_button(bar, label, code)

    def _bind_toolbar_wheel(self):
        # Same bind_all-while-hovering pattern as EmbeddedCanvas/PdfManualPanel.
        self._toolbar_canvas.bind_all("<MouseWheel>", self._on_toolbar_wheel)
        self._toolbar_canvas.bind_all("<Button-4>", self._on_toolbar_wheel)
        self._toolbar_canvas.bind_all("<Button-5>", self._on_toolbar_wheel)

    def _unbind_toolbar_wheel(self):
        self._toolbar_canvas.unbind_all("<MouseWheel>")
        self._toolbar_canvas.unbind_all("<Button-4>")
        self._toolbar_canvas.unbind_all("<Button-5>")

    def _on_toolbar_wheel(self, event):
        """Vertical wheel/trackpad motion scrolls the toolbar horizontally -- there's nothing to scroll vertically in a single-row strip."""
        if getattr(event, "num", None) == 4:
            self._toolbar_canvas.xview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self._toolbar_canvas.xview_scroll(1, "units")
        else:
            self._toolbar_canvas.xview_scroll(-1 if event.delta > 0 else 1, "units")

    def _update_navigation_button_states(self):
        """Enables/disables the Previous/Next Image toolbar buttons based on queue position -- Previous disabled on the first image, Next on the last.
        """
        if self._prev_image_button is None or self._next_image_button is None:
            return
        try:
            queue = self.cfg.image_queue
            pos = queue.index(self.cfg.CURRENT_IMAGE_PATH)
        except (ValueError, AttributeError):
            return  # no current image yet (very first frame) -- leave buttons as they are
        self._prev_image_button.configure(state=("disabled" if pos <= 0 else "normal"))
        self._next_image_button.configure(state=("disabled" if pos >= len(queue) - 1 else "normal"))

    # Prompt overrides: same return types as the base class, asked via a dialog.

    def _prompt_mode_choice(self):
        # Hides the main window while the choice is open, so this initial
        # dialog is the only thing on screen -- restored right after.
        self._tk_root.withdraw()
        dialog = _ModeChoiceDialog(self._tk_root, self._resolve_echo_twin_logo_path())
        self._tk_root.wait_window(dialog.top)
        self._tk_root.deiconify()
        return dialog.result or "1"

    def _prompt_pixel_scale(self, current_value):
        return simpledialog.askfloat(
            "Pixel-to-cm scale",
            f"New scale (current value: {current_value:.6f} cm/pixel):",
            parent=self._tk_root,
        )

    def _prompt_crack_numbers(self, current_text):
        return simpledialog.askstring(
            "Show cracks by number",
            "Crack numbers separated by ';' (e.g. 3;7;12).\nLeave empty to show every crack:",
            initialvalue=current_text, parent=self._tk_root,
        )

    def _prompt_review_note(self, current_note):
        # v2.0.1 [To be reviewed]: optional note; Cancel = do not mark.
        return simpledialog.askstring(
            "To be reviewed",
            "Mark this photo as TO BE REVIEWED.\nNote on the doubt (optional):",
            initialvalue=current_note or "", parent=self._tk_root,
        )

    def _prompt_review_by_date(self):
        dialog = _ReviewByDateDialog(self._tk_root)
        self._tk_root.wait_window(dialog.top)
        return dialog.result

    def _confirm_review_by_date(self, message):
        return bool(messagebox.askyesno("Crack Detector - To be reviewed by date", message, parent=self._tk_root))

    def _notify_review_by_date(self, message):
        messagebox.showinfo("Crack Detector - To be reviewed by date", message, parent=self._tk_root)

    def _prompt_review_filter(self, n_review, n_others):
        dialog = _ReviewFilterDialog(self._tk_root, n_review, n_others)
        self._tk_root.wait_window(dialog.top)
        return dialog.result

    def _prompt_ignore_options(self, current):
        # [I] / sidebar button: modal Tk dialog for shape and edges; None = cancelled.
        dialog = _IgnoreOptionsDialog(self._tk_root, current)
        self._tk_root.wait_window(dialog.top)
        return dialog.result

    def _prompt_calibration_distance(self):
        return simpledialog.askfloat(
            "Calibration",
            "Enter the real-world distance in centimeters (cm):",
            parent=self._tk_root,
        )

    def _report_fatal_error(self, message):
        # A double-clicked .app/.exe has no visible console -- shows a real
        # window instead so a fatal startup error is never silently invisible.
        messagebox.showerror("Crack Detector - Error", message, parent=self._tk_root)

    def _acknowledge_save_warning(self):
        # The default draws an invisible cv2 window and blocks on an unsafe
        # cv2.waitKey(0) -- a modal Tk dialog replaces it entirely.
        messagebox.showinfo(
            "Crack Detector",
            "[S] saves and stays on this image; [Enter] saves and moves "
            "to the next one.\n\nThe JSON goes to 'JSON files' and the masks to "
            "'Binary files'; the photo stays in 'Images'. To modify it again later, use Mode 2.",
            parent=self._tk_root,
        )

    def _keep_open_when_queue_empty(self):
        # The GUI stays open with no photo left, so Validation can still be run after a restart.
        return True

    def _prompt_queue_exhausted(self, finished_mode, target_mode, skipped_count):
        # Modal Yes/No instead of the terminal prompt: Yes switches mode, No exits.
        message = self._queue_end_message(finished_mode, target_mode, skipped_count)
        return bool(messagebox.askyesno("Crack Detector - Images finished", message, parent=self._tk_root))

    def _confirm_training_validation(self, message):
        return bool(messagebox.askyesno("Crack Detector - Validation", message, parent=self._tk_root))

    def _notify_training_validation_result(self, message):
        messagebox.showinfo("Crack Detector - Validation", message, parent=self._tk_root)

    def _notify_mode_switch_unavailable(self, target_mode):
        messagebox.showinfo(
            "Crack Detector",
            f"No images available for Mode {target_mode}.",
            parent=self._tk_root,
        )

    def _open_sam_threshold_dial(self):
        """v2.0.1: the round threshold dial (one window; pressing again brings it to the front)."""
        dial = getattr(self, "_sam_dial", None)
        if dial is not None:
            try:
                dial.top.lift()
                return
            except tk.TclError:
                self._sam_dial = None
        self._sam_dial = _SamThresholdDial(self._tk_root, self)

    def _leonardo_window(self, settings):
        dialog = _LeonardoDialog(self._tk_root, self, settings)
        self._tk_root.wait_window(dialog.top)

    def _confirm_active_learning(self, message):
        answer = messagebox.askyesnocancel(
            "Crack Detector - Active learning",
            message + "\n\nYes = compute the missing maps here\nNo = rank only the photos that have a map\n"
                      "Cancel = stop (e.g. to compute them on Leonardo)", parent=self._tk_root)
        return None if answer is None else ("local" if answer else "skip")

    def _notify_active_learning(self, message):
        messagebox.showinfo("Crack Detector - Active learning", message, parent=self._tk_root)

    def _confirm_delete_image(self, message):
        return bool(messagebox.askyesno("Crack Detector - Delete image", message, icon="warning",
                                        parent=self._tk_root))

    def _confirm_remove_automatic_sam_cracks(self, count):
        return bool(messagebox.askyesno(
            "Crack Detector - SAM click to accept",
            f"This photo has {count} crack(s) added automatically by SAM that you never clicked "
            "(they are in its JSON and binary mask).\n\nRemove them, and keep only the cracks you click?\n"
            "[U] brings them back.", parent=self._tk_root))

    def _confirm_move_photo_to_be_reviewed(self, message):
        return bool(messagebox.askyesno("Crack Detector - To be reviewed", message, parent=self._tk_root))

    def _confirm_same_group_split(self, message):
        return bool(messagebox.askyesno("Crack Detector - Same building group", message, parent=self._tk_root))

    def _ask_auto_split_percent(self, default):
        return simpledialog.askstring("Crack Detector - Auto split",
                                      "Training / Validation / Test percentages (e.g. 70/15/15;\n"
                                      "80/0/20 when cross-validation replaces the validation set):",
                                      initialvalue=default, parent=self._tk_root)

    def _confirm_reset_pipeline(self, message):
        return bool(messagebox.askyesno("Crack Detector - Reset pipeline training", message, parent=self._tk_root))

    def _notify_reset_pipeline(self, message):
        messagebox.showinfo("Crack Detector - Reset pipeline training", message, parent=self._tk_root)

    def _confirm_auto_split(self, message):
        return bool(messagebox.askyesno("Crack Detector - Auto split", message, parent=self._tk_root))

    def _notify_auto_split(self, message):
        messagebox.showinfo("Crack Detector - Auto split", message, parent=self._tk_root)

    def _prompt_building_filter(self, groups):
        dialog = _BuildingFilterDialog(self._tk_root, groups)
        self._tk_root.wait_window(dialog.top)
        return dialog.result

    def _notify_building_filter(self, message):
        messagebox.showinfo("Crack Detector - Filter by building", message, parent=self._tk_root)

    def toggle_issue_log(self):
        on = super().toggle_issue_log()
        if getattr(self, "_issue_panel_visible", False):
            self._issue_panel.refresh()
        return on

    def _ask_segmentation_issues(self, photo, current_rows):
        suggested, hint = self.suggested_destination(photo, current_rows)
        dialog = _IssueDialog(self._tk_root, photo, current_rows, self.cfg.DATASET_SPLIT_DIRS, suggested, hint)
        self._tk_root.wait_window(dialog.top)
        if dialog.result is not None and getattr(self, "_issue_panel_visible", False):
            self._issue_panel.refresh()
        return dialog.result

    def _choose_image_index(self, names, current):
        dialog = _GoToImageDialog(self._tk_root, names, current, check=self._resolve_named_image,
                                  segmented_default=getattr(self.cfg, "modalita_scelta", "") == "2")
        self._tk_root.wait_window(dialog.top)
        return dialog.result

    def _ask_cv_fold_count(self, default):
        return simpledialog.askinteger("Crack Detector - Cross-validation", "Number of folds (each building in one fold):",
                                       initialvalue=default, minvalue=2, maxvalue=20, parent=self._tk_root)

    def _confirm_cv_folds(self, message):
        return bool(messagebox.askyesno("Crack Detector - Cross-validation", message, parent=self._tk_root))

    def _notify_cv_folds(self, message):
        messagebox.showinfo("Crack Detector - Cross-validation", message, parent=self._tk_root)

    def _ask_save_before_split(self, set_name):
        message = (f"This photo has changes not saved yet.\n\nSave them before moving it to '{set_name}'?\n\n"
                   "Yes = save, then move\nNo = move it as last saved\nCancel = do nothing")
        return messagebox.askyesnocancel("Crack Detector - Unsaved changes", message, parent=self._tk_root)

    def _ask_save_before_opening_photo(self, _name=None):
        message = ("This photo has changes not saved yet.\n\nSave them before opening the photo of the issue list?\n\n"
                   "Yes = save, then open\nNo = don't save (the changes are lost)\nCancel = stay on this photo")
        return messagebox.askyesnocancel("Crack Detector - Open photo", message, parent=self._tk_root)

    def _notify_issue_open(self, message):
        messagebox.showinfo("Crack Detector - Open photo", message, parent=self._tk_root)

    def _ask_save_before_building_filter(self, _name=None):
        message = ("This photo has changes not saved yet.\n\nSave them before loading another building?\n\n"
                   "Yes = save, then load\nNo = don't save (the changes are lost)\nCancel = stay on this photo")
        return messagebox.askyesnocancel("Crack Detector - Filter by building", message, parent=self._tk_root)

    def _confirm_warn_uncertain(self, number, reasons):
        message = (f"Crack {number} is below the limit:\n  " + "\n  ".join(reasons) + "\n\n"
                   "Save it as uncertain?\n\nYes = uncertain (red, JSON and masks updated now)\n"
                   "No = keep it as a normal crack")
        return bool(messagebox.askyesno("Crack Detector - Warn uncertain", message, parent=self._tk_root))

    def _confirm_sam_replace(self, count):
        message = (f"This photo already has {count} crack(s) found by an earlier SAM run.\n\n"
                   "Replace them with a new run? Your own cracks stay.\n[U] undoes the whole run.")
        return bool(messagebox.askyesno("Crack Detector - SAM auto-segment", message, parent=self._tk_root))

    def _confirm_auto_ignore_replace(self, count):
        message = (f"This photo already has {count} ignore region(s) drawn by Auto ignore.\n\n"
                   "Replace them with a new run? The regions you drew yourself stay.\n[U] undoes the whole run.")
        return bool(messagebox.askyesno("Crack Detector - Auto ignore", message, parent=self._tk_root))

    def _notify_auto_ignore(self, message):
        messagebox.showinfo("Crack Detector - Auto ignore", message, parent=self._tk_root)

    _SAM_TITLE = "Crack Detector - SAM model settings"

    def _confirm_sam_download(self, text):
        return messagebox.askyesnocancel(
            "Crack Detector - SAM auto-segment",
            f"{text}\n\nYes = download it now ([Esc] stops it; it resumes next time)\n"
            "No = choose model files of your own\nCancel = do nothing", parent=self._tk_root)

    def _sam_download_window_open(self, progress):
        self._sam_download_window = _SamDownloadWindow(self._tk_root)
        self._sam_download_window_update(progress)

    def _sam_download_window_update(self, progress):
        window = getattr(self, "_sam_download_window", None)
        if window is not None:
            window.update(*self.sam_download_status(progress))

    def _sam_download_window_close(self):
        window = getattr(self, "_sam_download_window", None)
        self._sam_download_window = None
        if window is not None:
            window.close()

    def _sam_download_failed(self, message):
        messagebox.showerror("Crack Detector - SAM model download",
                             f"The download stopped:\n{message}\n\nPress the button again to resume it.",
                             parent=self._tk_root)

    def _sam_cancel_requested(self):
        for name in ("_sam_download_window", "_group_window"):
            window = getattr(self, name, None)
            if window is not None and window.cancelled:
                return True
        return super()._sam_cancel_requested()

    # v2.0.1 [Group similar photos]: the same kind of window.
    def _group_progress_open(self, state):
        self._group_window = _ProgressWindow(
            self._tk_root, "Group similar photos", "Looking for the photos of the same building...",
            "Cancel stops it: nothing is renamed.\nA preview of every group is written before anything is renamed.")
        self._group_progress_update(state)

    def _group_progress_update(self, state):
        window = getattr(self, "_group_window", None)
        if window is not None:
            window.update(*group_progress_text(state))

    def _group_progress_close(self):
        window = getattr(self, "_group_window", None)
        self._group_window = None
        if window is not None:
            window.close()

    def _confirm_building_groups(self, message):
        return bool(messagebox.askyesno("Crack Detector - Group similar photos", message, parent=self._tk_root))

    def _notify_building_groups(self, message):
        messagebox.showinfo("Crack Detector - Group similar photos", message, parent=self._tk_root)

    def _ask_sam_python(self, current):
        return simpledialog.askstring(
            self._SAM_TITLE, "Python interpreter with PyTorch and segment-anything (full path), e.g.\n"
                             "~/echo-twin/.venv-sam/bin/python", initialvalue=current, parent=self._tk_root)

    def _choose_sam_settings(self, current):
        """GUI: the SAM model files are picked with file dialogs. None = cancelled."""
        lora = messagebox.askyesnocancel(
            self._SAM_TITLE, "Is the model your SAM + LoRA (cracksam_lora project: best_lora.pth on top of the "
                             "base SAM weights)?\n\nYes = SAM + LoRA\n"
                             "No = one checkpoint with the cv_domain_adapt.py interface", parent=self._tk_root)
        if lora is None:
            return None
        chosen = self._choose_sam_lora_settings(current) if lora else self._choose_sam_module_settings(current)
        if not chosen:
            return None
        python = simpledialog.askstring(
            self._SAM_TITLE, "Python interpreter with PyTorch (and segment-anything for SAM + LoRA), full path, "
                             "e.g. the venv used for training:",
            initialvalue=current.get("python") or self._default_sam_python(), parent=self._tk_root)
        if not python:
            return None
        chosen["python"] = python.strip()
        return chosen

    def _choose_sam_lora_settings(self, current):
        """best_lora.pth, base SAM weights, model type, LoRA rank, code folder."""
        home = os.path.expanduser("~")
        lora_weights = filedialog.askopenfilename(
            title="SAM + LoRA: trained weights (best_lora.pth)", parent=self._tk_root,
            initialdir=os.path.dirname(os.path.expanduser(current.get("lora_weights") or "")) or home,
            filetypes=[("PyTorch weights", "*.pth *.pt"), ("All files", "*")])
        if not lora_weights:
            return None
        sam_checkpoint = filedialog.askopenfilename(
            title="SAM + LoRA: base SAM weights (sam_vit_h_4b8939.pth ...)", parent=self._tk_root,
            initialdir=os.path.dirname(os.path.expanduser(current.get("sam_checkpoint") or "")) or home,
            filetypes=[("PyTorch weights", "*.pth *.pt"), ("All files", "*")])
        if not sam_checkpoint:
            return None
        model_type = simpledialog.askstring(
            self._SAM_TITLE, "SAM model type of those base weights (vit_b, vit_l or vit_h):",
            initialvalue=self._guess_sam_model_type(sam_checkpoint, current.get("model_type") or "vit_h"),
            parent=self._tk_root)
        if not model_type:
            return None
        lora_r = simpledialog.askinteger(self._SAM_TITLE, "LoRA rank used in training (--lora-r):",
                                         initialvalue=int(current.get("lora_r", 4)), minvalue=1, maxvalue=256,
                                         parent=self._tk_root)
        if not lora_r:
            return None
        code_dir = filedialog.askdirectory(
            title="SAM + LoRA: code folder (model.py, sam_lora.py, tiling.py)", parent=self._tk_root,
            initialdir=os.path.expanduser(current.get("code_dir") or self._bundled_cracksam_dir()))
        if not code_dir:
            return None
        return {"backend": "sam_lora", "lora_weights": lora_weights, "sam_checkpoint": sam_checkpoint,
                "model_type": model_type.strip().lower(), "lora_r": int(lora_r), "code_dir": code_dir}

    def _choose_sam_module_settings(self, current):
        """One checkpoint, plus the model factory file when it is a state_dict."""
        start = os.path.dirname(os.path.expanduser(current.get("checkpoint") or "")) or os.path.expanduser("~")
        checkpoint = filedialog.askopenfilename(
            title="Model checkpoint (.pt / .pth)", initialdir=start, parent=self._tk_root,
            filetypes=[("PyTorch model", "*.pt *.pth *.ckpt *.bin"), ("All files", "*")])
        if not checkpoint:
            return None
        needs_factory = messagebox.askyesnocancel(
            self._SAM_TITLE, "Does this checkpoint hold only the weights (a state_dict)?\n\n"
                             "Yes = choose the Python file that builds the model (--model-factory)\n"
                             "No = it is a whole saved model (torch.save(model) or TorchScript)", parent=self._tk_root)
        if needs_factory is None:
            return None
        factory = ""
        if needs_factory:
            factory_file = filedialog.askopenfilename(
                title="Python file that builds the model", initialdir=start, parent=self._tk_root,
                filetypes=[("Python", "*.py"), ("All files", "*")])
            if not factory_file:
                return None
            old_func = (current.get("model_factory") or "").partition(":")[2] or "build_model"
            func = simpledialog.askstring(self._SAM_TITLE, "Function in that file that returns the model:",
                                          initialvalue=old_func, parent=self._tk_root)
            if func is None:
                return None
            factory = f"{factory_file}:{func.strip() or 'build_model'}"
        return {"backend": "module", "checkpoint": checkpoint, "model_factory": factory}

    def _confirm_remove_uncertain(self, count):
        message = (f"Remove the {count} uncertain crack(s) [?] shown on screen?\n\n"
                   "The JSON and the binary masks are updated right away; [U] undoes it on screen.")
        return bool(messagebox.askyesno("Crack Detector - Remove uncertain cracks", message, parent=self._tk_root))

    def _confirm_crack_filter_removal(self, bldg_tag, json_paths, incompatible):
        # Replaces the default's invisible cv2 popup with a real, modal Tk dialog.
        message = (
            f"Group {bldg_tag[2:]}: {len(json_paths)} photos compared.\n"
            f"{len(incompatible)} incompatible crack(s) found "
            f"(indices: {sorted(incompatible)}).\n\n"
            "This will remove them from the JSON, mask, and overlay of "
            "EVERY photo in this group. Full details are in the status log.\n\n"
            "Remove them now?"
        )
        return messagebox.askyesno("Crack Detector - Confirm crack filter", message, parent=self._tk_root)

    # Display + event-loop integration

    def _patch_get_window_image_rect_if_needed(self, window_name):
        """Monkey-patches cv2.getWindowImageRect (once) so callers get the fixed canvas size regardless of the real (hidden) window's state."""
        if getattr(cv2, "_crackseg_get_window_image_rect_patched", False):
            return
        real_get_window_image_rect = cv2.getWindowImageRect

        def _patched_get_window_image_rect(name):
            if name == window_name:
                return (0, 0, CANVAS_W, CANVAS_H)
            return real_get_window_image_rect(name)

        cv2.getWindowImageRect = _patched_get_window_image_rect
        cv2._crackseg_get_window_image_rect_patched = True

    def _create_display_window(self, window_name):
        # A real (hidden) OpenCV window still needs to exist for geometry
        # queries; getWindowImageRect() is patched to return a fixed size.
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        self._patch_get_window_image_rect_if_needed(window_name)
        cv2.resizeWindow(window_name, 1, 1)
        cv2.moveWindow(window_name, -10000, -10000)

    def _display_frame(self, window_name, frame):
        self._canvas.update_frame(frame)
        # v1.3.0: the mode lines collected while drawing this frame go to the status bar.
        modes, self._frame_mode_texts = getattr(self, "_frame_mode_texts", []), []
        if hasattr(self, "_status_bar"):
            self._status_bar.set_modes(modes)

    def _put_hud_text(self, win_out, text, org, color, scale=None, thick=None):
        """GUI: tool/mode indicators (UNCERTAIN MODE, WARN UNCERTAIN, ERASER ...) go to the status bar, not the photo."""
        if not hasattr(self, "_frame_mode_texts"):
            self._frame_mode_texts = []
        self._frame_mode_texts.append(text)

    def _visible_canvas_top(self):
        """First frame row visible in the scrollable canvas, so the [J] panel stays on screen."""
        try:
            top = int(self._canvas.canvas.canvasy(0)) - int(self._canvas._content_offset[1])
        except (tk.TclError, AttributeError, TypeError, ValueError):
            return 0
        return max(0, min(CANVAS_H - 200, top))

    def _draw_bottom_hint_bar(self, win_out, hm):
        # The GUI's menu bar, toolbar and status bar already show these commands.
        return None

    def _hide_pdf_panel(self):
        """The photo comes back between the two sidebars."""
        if getattr(self, "_pdf_panel_visible", False):
            self._pdf_panel.hide()
            self._canvas.container.pack(fill="both", expand=True)
            self._pdf_panel_visible = False
            self._back_to_english()

    def _toggle_help_menu(self):
        """GUI override: shows/hides the real PDF user manual instead of the text overlay render_scene() draws in
        headless mode. Since 2.4.0 it takes the place of the photo between the two sidebars, which stay usable."""
        if self._pdf_panel_visible:
            self._hide_pdf_panel()
        else:
            if getattr(self, "_dataset_panel_visible", False):
                self._dataset_panel.hide()
                self._dataset_panel_visible = False
            self._hide_issue_panel()
            self._hide_info_panel()
            self._middle_row.pack(fill="both", expand=True)
            self._canvas.container.pack_forget()
            # Set before show(): if the manual fails, the next [?] still brings the photo back (v1.4.0).
            self._pdf_panel_visible = True
            self._pdf_panel.show()

    def _toggle_dataset_browser(self):
        """GUI override (code 31): shows/hides the Dataset browser over the whole image, like the manual."""
        if self._dataset_panel_visible:
            self._dataset_panel.hide()
            self._middle_row.pack(fill="both", expand=True)
            self._dataset_panel_visible = False
            return
        self._hide_pdf_panel()
        self._hide_issue_panel()
        self._hide_info_panel()
        self._middle_row.pack_forget()
        self._dataset_panel.show()
        self._dataset_panel_visible = True

    def _hide_issue_panel(self):
        """The photo comes back between the two sidebars."""
        if getattr(self, "_issue_panel_visible", False):
            self._canvas.canvas.focus_set()   # not in a filter box that is no longer on screen: its keys are not commands
            self._issue_panel.hide()
            self._canvas.container.pack(fill="both", expand=True)
            self._issue_panel_visible = False
            self._back_to_english()

    def _toggle_issue_log_view(self):
        """GUI override (code 165, Issues button / menu): shows/hides the issue table in place of the photo, between
        the two sidebars (they stay usable, e.g. the Issue log button)."""
        if self._issue_panel_visible:
            self._hide_issue_panel()
            return
        self._hide_pdf_panel()
        self._hide_info_panel()
        if getattr(self, "_dataset_panel_visible", False):
            self._dataset_panel.hide()
            self._dataset_panel_visible = False
        self._middle_row.pack(fill="both", expand=True)
        self._canvas.container.pack_forget()
        self._issue_panel.show()
        self._issue_panel_visible = True

    def _hide_info_panel(self):
        """The photo comes back between the two sidebars."""
        if getattr(self, "_info_panel_visible", False):
            self._info_panel.hide()
            self._canvas.container.pack(fill="both", expand=True)
            self._info_panel_visible = False

    def _toggle_info_overlay(self):
        """GUI override ([J] / Info button): the photo data on a white panel in place of the photo, between the two
        sidebars, instead of the dark glass over the photo. cfg.show_info_overlay is left to the crack report."""
        if self._info_panel_visible:
            self._hide_info_panel()
            print(" [INFO] Photo info closed.")
            return
        self._hide_pdf_panel()
        self._hide_issue_panel()
        if getattr(self, "_dataset_panel_visible", False):
            self._dataset_panel.hide()
            self._dataset_panel_visible = False
        self._middle_row.pack(fill="both", expand=True)
        self._canvas.container.pack_forget()
        self._info_panel.show()
        self._info_panel_visible = True
        print(" [INFO] Photo info shown (Info again or Close brings the photo back).")

    def _file_view_changed(self):
        """v2.11.0: the Info panel gives its place to the canvas; the bar above it names the file."""
        view = self.cfg.file_view
        if view is None:
            self._canvas.show_file_bar(None)
            return
        self._hide_info_panel()
        self._canvas.show_file_bar(f"{PHOTO_FILE_LABEL_BY_KIND[view['kind']]} (view only): "
                                   f"{os.path.basename(view['path'])}")
        try:
            self._canvas.canvas.focus_set()
        except tk.TclError:
            pass

    def _info_file_fields(self):
        """v2.9.0: (label, relative path) of the original, binary, segmented, uncertain and ignore files of the photo."""
        return tuple((label, self.photo_file_shown_path(path) if path else PHOTO_FILE_MISSING)
                     for _, label, path in self.photo_files())

    def info_panel_data(self):
        """((name, value) fields, [(crack, reliability, confidence, views, uncertain)]) of the photo on screen."""
        status, metrics = getattr(self, "_info_texts", (None, None))
        if not self.cfg.CURRENT_IMAGE_PATH or getattr(self.cfg, "queue_idle", False) or status is None:
            return ((("", "No photo on screen."),), ())
        filename = os.path.basename(self.cfg.CURRENT_IMAGE_PATH)
        building, _ = self._resolve_building_hud_text(filename, self._compute_total_hud_elements())
        fields = self._info_file_fields() + tuple(
            # v2.9.0: the name is on the 'Original file' line, FILE keeps only the position in the queue.
            ("Photo", value.split(" (", 1)[0]) if name == "File" else (name, value)
            for name, value in InfoPanel.split_fields(status, metrics, building))
        cracks = []
        for i, f in enumerate(self.cfg.saved_cracks, start=1):
            if not f.get("active", True) or not self._crack_shown(f):
                continue
            pct, conf, uncertain = self._crack_quality(f.get("path"))
            uncertain = bool(uncertain or self._is_manual_uncertain(f))
            mv = self._crack_multiview(f.get("path"))
            views = f"{mv['views_confirmed']}/{mv['views_checked']}" if mv and mv.get("views_checked") else ""
            cracks.append((str(i), "" if pct is None else f"{pct:.0f}", "" if conf is None else f"{conf:.2f}",
                           views, "yes" if uncertain else ""))
        return fields, tuple(cracks)

    def _draw_info_overlay(self, win_out, status, metrics_str, hm):
        """GUI override: no glass for the photo data (they are on the Info panel); the crack report keeps its glass."""
        self._info_texts = (status, metrics_str)
        if getattr(self, "_info_panel_visible", False):
            now = time.time()
            if now - getattr(self, "_info_refreshed_at", 0.0) >= 0.5:   # the reliability scores are not free
                self._info_refreshed_at = now
                self._info_panel.refresh()
        if self._is_crack_report_shown():
            super()._draw_info_overlay(win_out, status, metrics_str, hm)

    def draw_building_hud_overlay(self, win_out_canvas, y_pos=None):
        """GUI override: the building line is on the Info panel, not drawn over the photo."""
        return None

    def _toggle_fullscreen(self):
        """GUI override: toggles the real Tk window between filling the
        screen and its previous size. The base class's version targets
        the real, hidden OpenCV window GUI mode never draws to (see
        _create_display_window) -- calling it here made that window pop
        up for real, fullscreen and blank (USER REPORT)."""
        self.cfg.is_fullscreen = not self.cfg.is_fullscreen
        if self.cfg.is_fullscreen:
            self._pre_fullscreen_geometry = self._tk_root.geometry()
            screen_w, screen_h = self._get_screen_dimensions()
            self._tk_root.geometry(f"{screen_w}x{screen_h}+0+0")
        else:
            geometry = getattr(self, "_pre_fullscreen_geometry", None)
            if geometry:
                self._tk_root.geometry(geometry)

    def _pump_extra_events(self):
        try:
            self._update_navigation_button_states()
            self._sidebar.refresh_states(self.cfg, self._validation_available())
            if getattr(self, "_sam_dial", None) is not None:
                self._sam_dial.refresh()
        except tk.TclError:
            pass
        try:
            self._tk_root.update()
        except tk.TclError:
            # Window was destroyed (app shutting down) -- nothing left to pump.
            pass
        return None

    def _wait_key(self, delay_ms):
        # Never calls the real cv2.waitKey() -- unsafe on macOS alongside a live Tk window.
        return -1


if __name__ == "__main__":
    GuiCrackSegmentation().run()
