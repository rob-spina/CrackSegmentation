"""fast_segmentation.py
Interactive OpenCV tool for manual segmentation of cracks and detachments on building facade photos, with A*-guided tracing. Run: python3 fast_segmentation.py
"""
import base64
import copy
import csv
import heapq
import json
import os
import re
import shutil
import sys
import time
import uuid

import cv2
import numpy as np
from skimage.filters import sato
from skimage.morphology import skeletonize

from config import (Config, resolve_script_dir, migrate_legacy_folders,
                    IMAGES_DIR_NAME, JSON_DIR_NAME, BINARY_DIR_NAME)
from ignore_regions import IgnoreRegionsMixin, HIDE_IGNORE_GRID_CODE
from auto_ignore import AutoIgnoreMixin, AUTO_IGNORE_CODE
from inspection_tools import InspectionToolsMixin
from route_options import AlternativeRoutesMixin, ALT_ROUTE_CODE
from crack_filter import CrackFilterMixin, CRACK_FILTER_CODE
from building_portion import BuildingPortionMixin, BUILDING_PORTION_CODE
from guided_trace import GuidedTraceMixin
from perspective_match import PerspectiveMatchMixin
from compatible_area import CompatibleAreaMixin
from training_validation import TrainingValidationMixin
from crack_cleanup import CrackCleanupMixin, ERASER_CODE, REMOVE_UNCERTAIN_CODE
from dataset_split import DatasetSplitMixin, SPLIT_BY_CODE
from cross_validation import CrossValidationMixin, CV_FOLDS_CODE
from auto_split import AutoSplitMixin, AUTO_SPLIT_CODE
from go_to_image import GoToImageMixin, GO_TO_IMAGE_CODE
from pipeline_reset import PipelineResetMixin, RESET_PIPELINE_CODE
from dataset_browser import DatasetBrowserMixin, DATASET_BROWSER_CODE
from uncertain_trace import UncertainTraceMixin, UNCERTAIN_TRACE_CODE
from interrupted_trace import InterruptedTraceMixin
from crack_labels import CrackLabelsMixin, CRACK_LABELS_CODE
from warn_uncertain import WarnUncertainMixin, WARN_UNCERTAIN_CODE
from crack_relabel import CrackRelabelMixin, RELABEL_TARGET_BY_CODE
from crack_extremes import CrackExtremesMixin, CRACK_EXTREMES_CODE, CRACK_EXTREMES_KEY
from crack_class_view import CrackClassViewMixin, HIDE_UNCERTAIN_OVERLAY_CODE, HIDE_NORMAL_OVERLAY_CODE
from xml_reference import XmlReferenceMixin, XML_REFERENCE_CODE
from photo_files import PhotoFilesMixin
from file_view import FileViewMixin
from crack_branch_merge import CrackBranchMergeMixin, MERGE_BRANCH_CODE
from sam_autoseg import SamAutoSegMixin, SAM_AUTOSEG_CODE, SAM_SETTINGS_CODE
from sam_accept import SamAcceptMixin, SAM_ACCEPT_CODE, SAM_RECOMPUTE_MAP_CODE
from review_flags import ReviewFlagsMixin, REVIEW_CODE, REVIEW_BY_DATE_CODE
from building_groups import BuildingGroupsMixin, GROUP_PHOTOS_CODE
from delete_image import DeleteImageMixin, DELETE_IMAGE_CODE
from active_learning import ActiveLearningMixin, ACTIVE_LEARNING_CODE
from building_filter import BuildingFilterMixin, BUILDING_FILTER_CODE
from leonardo_link import LeonardoLinkMixin, LEONARDO_CODE
from issue_log import IssueLogMixin, ISSUE_LOG_CODE, ISSUE_LOG_VIEW_CODE, ISSUE_OPEN_CODE


class CrackSegmentation(IgnoreRegionsMixin, AutoIgnoreMixin, InspectionToolsMixin, AlternativeRoutesMixin, CrackFilterMixin, BuildingPortionMixin,
                        GuidedTraceMixin, PerspectiveMatchMixin, CompatibleAreaMixin, TrainingValidationMixin,
                        CrackCleanupMixin, DatasetSplitMixin, CrossValidationMixin,
                        AutoSplitMixin, GoToImageMixin, PipelineResetMixin,
                        DatasetBrowserMixin, UncertainTraceMixin, InterruptedTraceMixin,
                        CrackLabelsMixin, WarnUncertainMixin, CrackRelabelMixin,
                        CrackExtremesMixin, CrackClassViewMixin, XmlReferenceMixin, PhotoFilesMixin, FileViewMixin,
                        CrackBranchMergeMixin, SamAutoSegMixin, SamAcceptMixin,
                        ReviewFlagsMixin, BuildingGroupsMixin, DeleteImageMixin, ActiveLearningMixin,
                        LeonardoLinkMixin, BuildingFilterMixin, IssueLogMixin):
    """Wraps the entire interactive segmentation pipeline. All state lives on self.cfg (see config.py), so it can be constructed fresh, shared, or tested independently.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else Config()

        # GUI shell integration points (see crack_segmentation_gui.py) --
        # no-ops in headless use, drained/queried by an optional subclass.
        self._pending_keys = []
        self._window_name = None

    def _prompt_mode_choice(self):
        """Asks the operator to pick "1" (new images) or "2" (reload). Default: terminal input(). A GUI wrapper overrides this with a graphical dialog.
        """
        try:
            return input("Type your choice (1 or 2) and press ENTER: ").strip()
        except Exception:
            return "1"

    def _prompt_pixel_scale(self, current_value):
        """Asks for a new PIXEL_TO_CM_SCALE value (KEY K). Returns a float, or None if invalid/empty. A GUI wrapper overrides this with a graphical dialog.
        """
        print("\n[PROMPT] Switch to the terminal to enter the scale...")
        try:
            return float(input(f"Scale (current: {current_value}): "))
        except ValueError:
            return None

    def _prompt_calibration_distance(self):
        """Asks for the real-world distance (cm) between the two calibration clicks. Returns a float, or None on invalid input. A GUI wrapper overrides this with a graphical dialog.
        """
        try:
            return float(input("Enter the real-world distance in centimeters (cm): "))
        except ValueError:
            return None

    def _pump_extra_events(self):
        """Hook called once per render loop iteration; does nothing by default. A GUI wrapper overrides this to pump its own event loop (e.g. Tk's update()).
        """
        return None

    def _wait_key(self, delay_ms):
        """Reads one key with a timeout -- default: exactly `cv2.waitKey(delay_ms)`. A GUI wrapper overrides this to return -1 immediately instead, since real keystrokes arrive through _pending_keys there.
        """
        return cv2.waitKey(delay_ms)

    def _build_save_warning_canvas(self):
        """Draws the warning text onto a fresh popup canvas. Returns
        (popup_name, popup_canvas)."""
        popup_name = "Save Warning"
        popup_canvas = np.zeros((400, 300, 3), dtype=np.uint8)
        lines = [
            "SAVING:",
            "[S] saves and stays on",
            "this image; [Enter]",
            "saves and moves on.",
            "",
            "JSON -> 'JSON files',",
            "masks -> 'Binary files';",
            "the photo stays in",
            "'Images'. Edit it",
            "later in Mode 2.",
            "",
            "Press any key to close",
            "and complete saving...",
        ]
        y_text = 40
        for line in lines:
            color = (0, 0, 255) if "WARNING" in line else (255, 255, 255)
            scale = 0.55 if "WARNING" in line else 0.45
            thick = 2 if "WARNING" in line else 1
            cv2.putText(popup_canvas, line, (15, y_text), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
            y_text += 25
        return popup_name, popup_canvas

    def _resolve_popup_center_position(self):
        """Centers the popup relative to the main window, offset up-
        left so it doesn't sit directly on top of it."""
        scr_w, scr_h = self._resolve_screen_size_for_popup()
        center_x = max(0, ((scr_w - 300) // 2) - 200)
        center_y = max(0, ((scr_h - 400) // 2) - 100)
        return center_x, center_y

    def _acknowledge_save_warning(self):
        """Shows the mandatory pre-save warning and blocks until acknowledged. A GUI wrapper replaces this with a native dialog instead of an invisible/unsafe cv2 popup.
        """
        popup_name, popup_canvas = self._build_save_warning_canvas()
        center_x, center_y = self._resolve_popup_center_position()

        cv2.namedWindow(popup_name, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(popup_name, popup_canvas)
        cv2.moveWindow(popup_name, center_x, center_y)
        cv2.setWindowProperty(popup_name, cv2.WND_PROP_TOPMOST, 1)
        cv2.waitKey(0)  # Waits for any key press
        cv2.destroyWindow(popup_name)

    def _build_crack_filter_confirm_canvas(self, bldg_tag, json_paths, incompatible):
        """Draws the confirmation text onto a fresh popup canvas.
        Returns (popup_name, popup_canvas)."""
        popup_name = "Confirm Crack Filter"
        popup_canvas = np.zeros((320, 480, 3), dtype=np.uint8)
        lines = [
            f"Group {bldg_tag[2:]}: {len(json_paths)} photos compared.",
            f"{len(incompatible)} incompatible crack(s) found",
            f"(indices: {sorted(incompatible)}).",
            "",
            "They will be removed from the JSON, mask,",
            "and overlay of EVERY photo in the group.",
            "Full details in the console.",
            "",
            "Press [Y] to confirm,",
            "any other key to cancel.",
        ]
        y_text = 40
        for line in lines:
            color = (0, 165, 255) if line.startswith("They will") else (255, 255, 255)
            cv2.putText(popup_canvas, line, (15, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            y_text += 28
        return popup_name, popup_canvas

    def _resolve_screen_size_for_popup(self):
        """Real window size, falling back to a generic screen size if it can't be read; shared by every centering popup."""
        try:
            _, _, _, _, scr_w, scr_h = cv2.getWindowImageRect("Crack Detector Workspace")
            if scr_w <= 100 or scr_h <= 100:
                return 1920, 1080
            return scr_w, scr_h
        except Exception:
            return 1920, 1080

    def _confirm_crack_filter_removal(self, bldg_tag, json_paths, incompatible):
        """Shows the "remove N incompatible crack(s)?" confirmation and returns True only if the operator confirmed. A GUI wrapper replaces this with a native dialog.
        """
        popup_name, popup_canvas = self._build_crack_filter_confirm_canvas(bldg_tag, json_paths, incompatible)
        scr_w, scr_h = self._resolve_screen_size_for_popup()

        cv2.namedWindow(popup_name, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(popup_name, popup_canvas)
        cv2.moveWindow(popup_name, max(0, (scr_w - 480) // 2), max(0, (scr_h - 320) // 2))
        cv2.setWindowProperty(popup_name, cv2.WND_PROP_TOPMOST, 1)
        confirm_key = cv2.waitKey(0) & 0xFF
        cv2.destroyWindow(popup_name)
        return confirm_key in (ord('y'), ord('Y'))

    def _report_fatal_error(self, message):
        """Called right before a fatal startup error exits the process. A GUI wrapper overrides this to also show a graphical error dialog.
        """
        return None

    def _print_pipeline_banner(self):
        print("\n=======================================================")
        print("      CRACK & DETACHMENT SEGMENTATION PIPELINE")
        print("=======================================================")
        print("Choose the data source:")
        print(f"1) Load NEW images to process (photos in '{IMAGES_DIR_NAME}' without a JSON yet)")
        print(f"2) Reload ALREADY SEGMENTED images for edits (photos with a JSON in '{JSON_DIR_NAME}')")

    def _images_folder(self):
        """'Images': every original photo, segmented or not."""
        return os.path.join(str(self.cfg.SCRIPT_DIR), IMAGES_DIR_NAME)

    def _json_folder(self):
        """'JSON files': every LabelMe JSON."""
        return os.path.join(str(self.cfg.SCRIPT_DIR), JSON_DIR_NAME)

    def _set_queue_folders(self):
        """Both modes read photos from 'Images' and write JSONs to 'JSON files'."""
        self.cfg.IMAGE_FOLDER = os.path.join(str(self.cfg.SCRIPT_DIR), IMAGES_DIR_NAME)
        self.cfg.OUTPUT_FOLDER = os.path.join(str(self.cfg.SCRIPT_DIR), JSON_DIR_NAME)
        os.makedirs(self.cfg.IMAGE_FOLDER, exist_ok=True)
        os.makedirs(self.cfg.OUTPUT_FOLDER, exist_ok=True)

    def _segmented_json_bases(self):
        """Lower-case base names of the photos that already have a JSON (a legacy '-seg' suffix is dropped)."""
        bases = set()
        for f in os.listdir(self.cfg.OUTPUT_FOLDER):
            base, ext = os.path.splitext(f)
            if ext.lower() != '.json':
                continue
            if base.endswith('-seg'):
                base = base[:-4]
            bases.add(base.lower())
        return bases

    def _load_mode2_queue(self, valid_extensions):
        """MODE 2: the photos in 'Images' that have a JSON in 'JSON files'.
        The JSON is overwritten in place. Falls back to Mode 1 if none found."""
        self._set_queue_folders()
        print(f"\n[INFO] Scanning segmented files in: {self.cfg.OUTPUT_FOLDER}")

        all_files = os.listdir(self.cfg.IMAGE_FOLDER)
        # Case-insensitive lookup by real on-disk name -- an uppercase
        # extension (.PNG, .JPG, common straight off a phone/camera) is
        # still found this way on a case-sensitive filesystem (Linux),
        # not just on macOS/Windows where the filesystem itself already
        # ignores case (which is why this only ever surfaced on Linux).
        files_by_lower_name = {f.lower(): f for f in all_files}

        json_files = [f for f in os.listdir(self.cfg.OUTPUT_FOLDER) if f.lower().endswith('.json')]
        for j_file in json_files:
            base_name, _ = os.path.splitext(j_file)
            if base_name.endswith('-seg'):
                base_name = base_name[:-4]

            for ext in valid_extensions:
                real_name = files_by_lower_name.get(f"{base_name}{ext}".lower())
                if real_name:
                    self.cfg.image_queue.append(os.path.join(self.cfg.IMAGE_FOLDER, real_name))
                    break

        if not self.cfg.image_queue:
            print(f"[WARNING] No JSON in '{JSON_DIR_NAME}' with its photo in '{IMAGES_DIR_NAME}'. Forcing mode 1.")
            self.cfg.modalita_scelta = "1"

    def _load_mode1_queue(self, valid_extensions):
        """MODE 1: every photo in 'Images' that has no JSON in 'JSON files' yet."""
        self._set_queue_folders()
        print(f"\n[INFO] Scanning the new images folder: {self.cfg.IMAGE_FOLDER}")
        done = self._segmented_json_bases()
        self.cfg.image_queue = [
            os.path.join(self.cfg.IMAGE_FOLDER, f) for f in os.listdir(self.cfg.IMAGE_FOLDER)
            if f.lower().endswith(valid_extensions) and not f.lower().endswith('-seg.jpg')
            and os.path.splitext(f)[0].lower() not in done
        ]

    def _finalize_queue_or_exit(self):
        """Sorts the queue chronologically/alphabetically; exits the
        whole program if it ends up empty (nothing to work on)."""
        self.cfg.image_queue.sort()
        if not self.cfg.image_queue and self._keep_open_when_queue_empty():
            # Nothing left to process: run() keeps the window open (Validation, Switch Mode, Quit).
            print(f"[INFO] No photo to process in: {self.cfg.IMAGE_FOLDER}")
            return
        if not self.cfg.image_queue:
            error_message = f"No valid file found in: {self.cfg.IMAGE_FOLDER}"
            print(f"[CRITICAL ERROR] {error_message}")
            self._report_fatal_error(error_message)
            sys.exit(1)
        print(f"[INFO] Configuration complete. Found {len(self.cfg.image_queue)} file(s) ready for analysis.")

    def _rebuild_queue_for_mode(self, new_mode, ask_review_filter=False):
        """Rebuilds image_queue for the given mode ("1"/"2") without
        re-prompting -- used by the runtime Switch Mode action (code 6).
        Unlike the startup _finalize_queue_or_exit, an empty result
        reverts to the previous mode/queue and returns False instead of
        exiting the whole app."""
        previous_mode = self.cfg.modalita_scelta
        previous_queue = list(self.cfg.image_queue)
        previous_image_folder = self.cfg.IMAGE_FOLDER
        previous_output_folder = self.cfg.OUTPUT_FOLDER
        previous_building_filter = dict(getattr(self.cfg, "building_filter", {}))

        self.cfg.modalita_scelta = new_mode
        self._clear_building_filter()   # v2.3.0: a rebuilt queue holds every photo again
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        self.cfg.image_queue = []
        if new_mode == "2":
            self._load_mode2_queue(valid_extensions)
        if self.cfg.modalita_scelta != "2":
            self._load_mode1_queue(valid_extensions)
        self.cfg.image_queue.sort()
        self._apply_review_filter(ask=ask_review_filter)   # v2.0.1: only / not / all the photos to be reviewed

        if not self.cfg.image_queue:
            print(f"[SWITCH MODE] No valid file found for mode {new_mode} -- staying in mode {previous_mode}.")
            self.cfg.modalita_scelta = previous_mode
            self.cfg.image_queue = previous_queue
            self.cfg.IMAGE_FOLDER = previous_image_folder
            self.cfg.OUTPUT_FOLDER = previous_output_folder
            self.cfg.building_filter = previous_building_filter
            return False

        self.cfg.queue_items_done = 0
        print(f"[SWITCH MODE] Now in mode {self.cfg.modalita_scelta} -- found {len(self.cfg.image_queue)} file(s).")
        return True

    def build_chronological_queue(self):
        """Scans folders and builds the image processing queue based on user choice."""
        migrate_legacy_folders(self.cfg.SCRIPT_DIR)
        self._print_pipeline_banner()
        scelta = self._prompt_mode_choice()

        self.cfg.modalita_scelta = scelta
        self.cfg.queue_items_done = 0
        VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        self.cfg.image_queue = []

        # MODE 2: Reload the photos that already have a JSON
        if scelta == "2":
            self._load_mode2_queue(VALID_EXTENSIONS)

        # MODE 1: Load the photos in 'Images' that have no JSON yet
        if self.cfg.modalita_scelta != "2":
            self._load_mode1_queue(VALID_EXTENSIONS)

        self._apply_review_filter(ask=True)   # v2.0.1: Mode 2 -- only / not / all the photos to be reviewed

        # Chronological/alphabetical file sort plus a safety exit check
        self._finalize_queue_or_exit()

    def _resolve_render_window_size(self):
        """Real window size (matching render_scene()'s own resolution
        logic), falling back to 1200x900 if it can't be read."""
        try:
            _, _, w_win, h_win = cv2.getWindowImageRect("Crack Detector Workspace")
            if w_win <= 100 or h_win <= 100:
                return 1200, 900
            return w_win, h_win
        except Exception:
            return 1200, 900

    def _compute_letterbox_offset(self, w_win, h_win):
        """The black-letterbox centering offset and displayed size for
        the 1200x900 ROI within the real window."""
        w_roi, h_roi = 1200, 900
        scala_proporzionale = min(w_win / float(w_roi), h_win / float(h_roi))
        w_nuovo = int(w_roi * scala_proporzionale)
        h_nuovo = int(h_roi * scala_proporzionale)
        x_offset = (w_win - w_nuovo) // 2
        y_offset = (h_win - h_nuovo) // 2
        return x_offset, y_offset, w_nuovo, h_nuovo

    def transform_window_to_real_coords(self, x, y):
        """Transforms click coordinates from dynamic window space into real image pixels
        compensating for automatic black-letterbox padding centering offsets.
        """
        w_win, h_win = self._resolve_render_window_size()

        try:
            z_xmin, z_ymin, z_xmax, z_ymax = self.cfg.zoom_box

            # Reproduces the exact scaling math used in the graphical rendering
            x_offset, y_offset, w_nuovo, h_nuovo = self._compute_letterbox_offset(w_win, h_win)

            # Subtracts the black offsets to compute the exact position inside the real image
            click_x_relativo = (x - x_offset) / float(w_nuovo) if w_nuovo > 0 else 0.0
            click_y_relativo = (y - y_offset) / float(h_nuovo) if h_nuovo > 0 else 0.0

            # Clamps values between 0 and 1 so clicks outside the black borders don't crash the masks
            click_x_relativo = max(0.0, min(1.0, click_x_relativo))
            click_y_relativo = max(0.0, min(1.0, click_y_relativo))

            real_x = z_xmin + click_x_relativo * (z_xmax - z_xmin)
            real_y = z_ymin + click_y_relativo * (z_ymax - z_ymin)
            return int(real_x), int(real_y)
        except Exception:
            return x, y

    def transform_real_to_window_coords(self, x_real, y_real):
        """Maps absolute image pixel positions to current 1200x900 viewport screen points."""
        try:
            w_b = self.cfg.zoom_box[2] - self.cfg.zoom_box[0]
            h_b = self.cfg.zoom_box[3] - self.cfg.zoom_box[1]
            if w_b == 0 or h_b == 0: 
                return 0, 0
            return int(((x_real - self.cfg.zoom_box[0]) / w_b) * 1200), int(((y_real - self.cfg.zoom_box[1]) / h_b) * 900)
        except Exception: 
            return 0, 0

    def _stamp_points_on_mask(self, mask, features):
        """Vectorized helper: collects all points from the active traces and performs
        a single numpy assignment instead of a per-point Python loop."""
        xs_parts, ys_parts = [], []
        for feat in features:
            if not feat.get('active', True):
                continue
            path = feat.get('path')
            if not path:
                continue
            pts = np.asarray(path, dtype=np.int64)
            if pts.ndim != 2 or pts.shape[1] < 2:
                continue
            xs_parts.append(pts[:, 0])
            ys_parts.append(pts[:, 1])

        if not xs_parts:
            return

        all_x = np.concatenate(xs_parts)
        all_y = np.concatenate(ys_parts)
        valid = (all_x >= 0) & (all_x < self.cfg.W_img) & (all_y >= 0) & (all_y < self.cfg.H_img)
        mask[all_y[valid], all_x[valid]] = 255


    def _mask_to_rle_rows(self, mask, y_offset=0, x_offset=0):
        """Encodes a binary mask's nonzero pixels as compact row-runs [[y, x_start, x_end], ...], for storing an auto-filled crack shape in width_segments/JSON."""
        rows = []
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return rows
        order = np.lexsort((xs, ys))
        ys, xs = ys[order], xs[order]
        run_start = 0
        n = len(ys)
        for k in range(1, n + 1):
            if k == n or ys[k] != ys[run_start] or xs[k] != xs[k - 1] + 1:
                rows.append([int(ys[run_start] + y_offset), int(xs[run_start] + x_offset), int(xs[k - 1] + x_offset)])
                run_start = k
        return rows


    def _rle_rows_to_mask(self, rle_rows, height, width):
        """Inverse of _mask_to_rle_rows: rebuilds a mask from stored row-runs, skipping any malformed row rather than raising."""
        mask = np.zeros((height, width), dtype=np.uint8)
        for row in (rle_rows or []):
            try:
                y, x0, x1 = int(row[0]), int(row[1]), int(row[2])
            except (TypeError, ValueError, IndexError):
                continue
            if y < 0 or y >= height:
                continue
            x0, x1 = max(0, x0), min(width - 1, x1)
            if x0 <= x1:
                mask[y, x0:x1 + 1] = 255
        return mask


    def _mark_centerline_pixel(self, canvas, px, py):
        """Marks one path point's own pixel on the canvas, if in
        bounds."""
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < self.cfg.W_img and 0 <= iy < self.cfg.H_img:
            canvas[iy, ix] = 255

    def _scan_one_side_for_fill(self, canvas, px, py, sign, perp, margin):
        """Scans outward along one perpendicular direction, marking foreground pixels until background or the margin cap. Returns True if anything marked."""
        perp_x, perp_y = perp
        hit = False
        for step in range(1, margin + 1):
            sx = int(round(px + sign * perp_x * step))
            sy = int(round(py + sign * perp_y * step))
            if sx < 0 or sx >= self.cfg.W_img or sy < 0 or sy >= self.cfg.H_img:
                break
            if self.cfg.binary_mask[sy, sx] == 0:
                break
            canvas[sy, sx] = 255
            hit = True
        return hit

    def _autofill_one_point(self, canvas, path, i, i0, i1, margin):
        """Marks one path point's centerline pixel and both perpendicular scans. Returns True if a fill pixel was found (centerline alone doesn't count)."""
        px, py = path[i]
        self._mark_centerline_pixel(canvas, px, py)
        perp = self._compute_local_perpendicular(path, i, i0, i1)
        if perp is None:
            return False
        any_hit = False
        for sign in (1, -1):
            if self._scan_one_side_for_fill(canvas, px, py, sign, perp, margin):
                any_hit = True
        return any_hit

    def _autofill_tract_mask(self, path, i0, i1):
        """Auto-fills a width-edit tract from the crack's real extent in binary_mask: scans perpendicular to the path at each point. Returns an RLE row-list, or [] if nothing was found (fall back to legacy scalar width).
        """
        try:
            n = len(path)
            if n == 0 or i0 < 0 or i1 >= n or i0 > i1:
                return []

            margin = int(self.cfg.WIDTH_EDIT_AUTOFILL_SEARCH_MARGIN_PX)
            canvas = np.zeros((self.cfg.H_img, self.cfg.W_img), dtype=np.uint8)
            any_hit = False

            for i in range(i0, i1 + 1):
                if self._autofill_one_point(canvas, path, i, i0, i1, margin):
                    any_hit = True

            if not any_hit:
                return []
            return self._mask_to_rle_rows(canvas)
        except Exception as e:
            print(f"[WIDTH] Automatic fill detection failed ({e}); tract left empty -- use [+] to widen it manually.", file=sys.stderr)
            return []

    def _compute_local_perpendicular(self, path, i, i0, i1):
        """Local tangent/perpendicular direction at one path point --
        same estimate _autofill_tract_mask uses. None if degenerate."""
        p_prev = path[i - 1] if i - 1 >= i0 else path[i]
        p_next = path[i + 1] if i + 1 <= i1 else path[i]
        dx, dy = (p_next[0] - p_prev[0]), (p_next[1] - p_prev[1])
        tangent_norm = (dx * dx + dy * dy) ** 0.5
        if tangent_norm < 1e-6:
            return None
        return -dy / tangent_norm, dx / tangent_norm

    def _measure_current_extent(self, mask, px, py, side_sign, perp, scan_cap, width, height):
        """How far this side is ALREADY filled -- the FARTHEST filled
        pixel on the ray, so a stray one-pixel gap doesn't collapse it."""
        perp_x, perp_y = perp
        cur_extent = 0
        for step in range(1, scan_cap + 1):
            sx = int(round(px + side_sign * perp_x * step))
            sy = int(round(py + side_sign * perp_y * step))
            if sx < 0 or sx >= width or sy < 0 or sy >= height:
                break
            if mask[sy, sx] != 0:
                cur_extent = step
        return cur_extent

    def _measure_contour_limit(self, px, py, side_sign, perp, scan_cap, width, height):
        """How far the crack REALLY extends here per binary_mask --
        growth must never step past this."""
        perp_x, perp_y = perp
        contour_limit = 0
        for step in range(1, scan_cap + 1):
            sx = int(round(px + side_sign * perp_x * step))
            sy = int(round(py + side_sign * perp_y * step))
            if sx < 0 or sx >= width or sy < 0 or sy >= height:
                break
            if self.cfg.binary_mask[sy, sx] == 0:
                break
            contour_limit = step
        return contour_limit

    def _grow_side_at_point(self, mask, px, py, side_sign, perp, cur_extent, delta, scan_cap, width, height):
        """Extends one side outward, capped at the crack's real
        contour -- never shrinks via a growth key."""
        perp_x, perp_y = perp
        contour_limit = self._measure_contour_limit(px, py, side_sign, perp, scan_cap, width, height)
        target = min(cur_extent + delta, max(cur_extent, contour_limit))
        for step in range(1, target + 1):
            sx = int(round(px + side_sign * perp_x * step))
            sy = int(round(py + side_sign * perp_y * step))
            if sx < 0 or sx >= width or sy < 0 or sy >= height:
                break
            mask[sy, sx] = 255

    def _shrink_side_at_point(self, mask, px, py, side_sign, perp, cur_extent, delta, width, height):
        """Retracts one side inward from its current outer edge."""
        perp_x, perp_y = perp
        new_extent = max(0, cur_extent + delta)
        for step in range(new_extent + 1, cur_extent + 1):
            sx = int(round(px + side_sign * perp_x * step))
            sy = int(round(py + side_sign * perp_y * step))
            if 0 <= sx < width and 0 <= sy < height:
                mask[sy, sx] = 0

    def _apply_directional_margin_at_point(self, mask, path, i, i0, i1, side_sign, delta, scan_cap, width, height):
        """Grows or shrinks one side of the crack at a single path
        point."""
        perp = self._compute_local_perpendicular(path, i, i0, i1)
        if perp is None:
            return
        px, py = path[i]
        cur_extent = self._measure_current_extent(mask, px, py, side_sign, perp, scan_cap, width, height)
        if delta > 0:
            self._grow_side_at_point(mask, px, py, side_sign, perp, cur_extent, delta, scan_cap, width, height)
        else:
            self._shrink_side_at_point(mask, px, py, side_sign, perp, cur_extent, delta, width, height)

    def _apply_directional_margin(self, mask, path, i0, i1, side_sign, delta, height, width):
        """Grows or shrinks ONE side of a width-edit tract, following the crack's local perpendicular direction per point -- capped at the real edge in binary_mask, filled solid with no gaps. Modifies and returns `mask` in place.
        """
        if delta == 0 or not path:
            return mask
        n = len(path)
        if i0 < 0 or i1 >= n or i0 > i1:
            return mask
        # Generous safety cap against a pathological/corrupted delta from a hand-edited JSON.
        scan_cap = int(self.cfg.WIDTH_EDIT_AUTOFILL_SEARCH_MARGIN_PX) + int(self.cfg.WIDTH_EDIT_MAX_PX)

        for i in range(i0, i1 + 1):
            self._apply_directional_margin_at_point(mask, path, i, i0, i1, side_sign, delta, scan_cap, width, height)
        return mask

    def _extract_segment_points_and_validity(self, path, i0, i1, height, width):
        """The segment's path points and which of them fall within
        image bounds."""
        seg_pts = np.asarray(path[i0:i1 + 1], dtype=np.int64) if path else np.empty((0, 2), dtype=np.int64)
        valid = np.zeros(0, dtype=bool)
        if seg_pts.ndim == 2 and seg_pts.shape[1] >= 2 and seg_pts.shape[0] > 0:
            valid = (seg_pts[:, 0] >= 0) & (seg_pts[:, 0] < width) & (seg_pts[:, 1] >= 0) & (seg_pts[:, 1] < height)
        return seg_pts, valid

    def _get_segment_margins(self, seg):
        """The segment's independent left/right directional margins,
        defaulting to 0 on any malformed value."""
        try:
            margin_left = int(seg.get('margin_left_px', 0) or 0)
        except (TypeError, ValueError):
            margin_left = 0
        try:
            margin_right = int(seg.get('margin_right_px', 0) or 0)
        except (TypeError, ValueError):
            margin_right = 0
        return margin_left, margin_right

    def _render_fill_segment_mask(self, seg, seg_pts, valid, height, width):
        """Renders an auto-detected-fill segment: the stored RLE shape,
        refined by a signed dilate/erode margin."""
        seg_mask = self._rle_rows_to_mask(seg['fill'], height, width)
        try:
            margin = int(seg.get('width_px', 0))
        except (TypeError, ValueError):
            margin = 0
        if margin > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
            seg_mask = cv2.dilate(seg_mask, k)
        elif margin < 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(margin) + 1, 2 * abs(margin) + 1))
            seg_mask = cv2.erode(seg_mask, k)
            if not np.any(seg_mask) and np.any(valid):
                # Safety: never let a heavy [-] refinement erase the tract
                # entirely -- fall back to its bare centerline.
                seg_mask[seg_pts[valid, 1], seg_pts[valid, 0]] = 255
        return seg_mask

    def _render_legacy_segment_mask(self, seg, seg_pts, valid, height, width):
        """Renders a legacy plain-scalar segment: dilates straight from
        the centerline points."""
        seg_mask = np.zeros((height, width), dtype=np.uint8)
        if np.any(valid):
            seg_mask[seg_pts[valid, 1], seg_pts[valid, 0]] = 255
            try:
                w = max(0, int(seg.get('width_px', 0)))
            except (TypeError, ValueError):
                w = 0
            if w > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1))
                seg_mask = cv2.dilate(seg_mask, k)
        return seg_mask

    def _apply_directional_margins_to_segment(self, seg_mask, path, i0, i1, margin_left, margin_right, seg_pts, valid, height, width):
        """Applies the independent per-side margins on top of the base
        mask, never letting a heavy shrink erase the tract outright."""
        if margin_left:
            seg_mask = self._apply_directional_margin(seg_mask, path, i0, i1, side_sign=+1,
                                                  delta=margin_left, height=height, width=width)
        if margin_right:
            seg_mask = self._apply_directional_margin(seg_mask, path, i0, i1, side_sign=-1,
                                                  delta=margin_right, height=height, width=width)
        if (margin_left or margin_right) and not np.any(seg_mask) and np.any(valid):
            # Same safety floor as the [-] case above, for the directional
            # keys: a heavy [{/}] shrink can never erase the tract outright.
            seg_mask[seg_pts[valid, 1], seg_pts[valid, 0]] = 255
        return seg_mask

    def _close_gaps_in_segment_mask(self, seg_mask):
        """Morphological closing to merge disconnected per-point ray fragments into one solid band."""
        if np.any(seg_mask):
            close_px = max(1, int(self.cfg.WIDTH_EDIT_FILL_CLOSE_PX))
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
            seg_mask = cv2.morphologyEx(seg_mask, cv2.MORPH_CLOSE, close_k)
        return seg_mask

    def _render_width_segment_mask(self, path, i0, i1, seg, height, width):
        """Builds the mask for ONE width_segments tract, shared by the live preview and the export builder: an auto-filled RLE shape or a legacy centerline dilation, refined by width_px and independent per-side margins.
        """
        seg_pts, valid = self._extract_segment_points_and_validity(path, i0, i1, height, width)
        margin_left, margin_right = self._get_segment_margins(seg)

        if seg.get('fill'):
            seg_mask = self._render_fill_segment_mask(seg, seg_pts, valid, height, width)
        else:
            seg_mask = self._render_legacy_segment_mask(seg, seg_pts, valid, height, width)
            if not (margin_left or margin_right):
                return seg_mask

        seg_mask = self._apply_directional_margins_to_segment(seg_mask, path, i0, i1, margin_left, margin_right, seg_pts, valid, height, width)

        # Closes gaps between adjacent per-point rays before returning.
        return self._close_gaps_in_segment_mask(seg_mask)

    def _compute_gsd_offset_px(self, gsd, target_mm, ceiling_px):
        """The actual per-side offset (px) computation from GSD/target
        width, clamped to the safety ceiling."""
        target_width_px = target_mm / gsd
        # Subtracts the 1px centerline, splits the remainder between the two sides.
        offset_px = max(0, round((target_width_px - 1) / 2.0))
        return min(offset_px, ceiling_px)

    def _apply_gsd_offset(self, offset_px, gsd, target_mm):
        """Applies the resolved offset to both config constants (kept equal on purpose) and reports it."""
        self.cfg.CRACK_AUTO_EDGE_MAX_OFFSET_PX = offset_px
        self.cfg.CRACK_MASK_DILATION_PX = offset_px
        print(f"[GSD CALIBRATION] IMAGE_GSD_MM_PER_PX={gsd:.4f} mm/px, "
              f"CRACK_TARGET_PHYSICAL_WIDTH_MM={target_mm:.2f}mm -> "
              f"automatic crack band set to {offset_px}px per side "
              f"(~{2 * offset_px + 1}px total).")

    def resolve_crack_edge_width_from_gsd(self):
        """Derives CRACK_AUTO_EDGE_MAX_OFFSET_PX/CRACK_MASK_DILATION_PX from IMAGE_GSD_MM_PER_PX so the exported crack band stays a consistent physical width; a no-op if GSD isn't set. Returns the resolved offset in px, or None.
        """
        gsd = self.cfg.IMAGE_GSD_MM_PER_PX or 0.0
        if gsd <= 0:
            return None

        target_mm = self.cfg.CRACK_TARGET_PHYSICAL_WIDTH_MM
        ceiling_px = self.cfg.CRACK_AUTO_EDGE_GSD_SAFETY_CEILING_PX
        offset_px = self._compute_gsd_offset_px(gsd, target_mm, ceiling_px)
        self._apply_gsd_offset(offset_px, gsd, target_mm)
        return offset_px


    def _scan_one_side_extent(self, px, py, sign, perp, max_offset, mask_ref, width, height):
        """Counts contiguous foreground pixels along one perpendicular
        direction, capped at max_offset steps."""
        perp_x, perp_y = perp
        extent = 0
        for step in range(1, max_offset + 1):
            sx = int(round(px + sign * perp_x * step))
            sy = int(round(py + sign * perp_y * step))
            if sx < 0 or sx >= width or sy < 0 or sy >= height:
                break
            if mask_ref[sy, sx] == 0:
                break
            extent = step
        return extent

    def _detect_edge_offsets_at_point(self, path, i, n, mask_ref, height, width, max_offset, left_offsets, right_offsets):
        """Fills in left_offsets[i]/right_offsets[i] for one path
        point -- left is unchanged, no detectable coverage."""
        perp = self._compute_local_perpendicular(path, i, 0, n - 1)
        if perp is None:
            return
        px, py = path[i]
        left_offsets[i] = self._scan_one_side_extent(px, py, 1, perp, max_offset, mask_ref, width, height)
        right_offsets[i] = self._scan_one_side_extent(px, py, -1, perp, max_offset, mask_ref, width, height)

    def _auto_detect_crack_edge_offsets(self, path, mask_ref, height, width, max_offset):
        """For every path point, scans outward on each side against mask_ref until background or max_offset, detecting the crack's own two real edges. Returns (left_offsets, right_offsets), one int per path point.
        """
        n = len(path) if path else 0
        left_offsets = [0] * n
        right_offsets = [0] * n
        if n == 0 or mask_ref is None:
            return left_offsets, right_offsets

        max_offset = max(0, int(max_offset))
        for i in range(n):
            self._detect_edge_offsets_at_point(path, i, n, mask_ref, height, width, max_offset, left_offsets, right_offsets)
        return left_offsets, right_offsets

    def _edge_point_at_offset(self, path, i, n, sign, offset):
        """One edge point: the path point itself if offset is 0,
        otherwise shifted along the local perpendicular by `offset`."""
        px, py = path[i]
        if offset == 0:
            return (px, py)
        perp = self._compute_local_perpendicular(path, i, 0, n - 1)
        if perp is None:
            return (px, py)
        perp_x, perp_y = perp
        return (px + sign * perp_x * offset, py + sign * perp_y * offset)

    def _fill_one_ribbon_segment(self, canvas, path, n, left_offsets, right_offsets, i):
        """Fills the small quad connecting path points i and i+1 along
        their two detected edges."""
        l0 = self._edge_point_at_offset(path, i, n, 1, left_offsets[i])
        l1 = self._edge_point_at_offset(path, i + 1, n, 1, left_offsets[i + 1])
        r0 = self._edge_point_at_offset(path, i, n, -1, right_offsets[i])
        r1 = self._edge_point_at_offset(path, i + 1, n, -1, right_offsets[i + 1])
        quad = np.array([l0, l1, r1, r0], dtype=np.int32)
        cv2.fillPoly(canvas, [quad], 255)

    def _build_single_point_ribbon(self, path, height, width):
        """Special case: a single-point "crack" just marks that one
        pixel."""
        canvas = np.zeros((height, width), dtype=np.uint8)
        px, py = path[0]
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < width and 0 <= iy < height:
            canvas[iy, ix] = 255
        return canvas

    def _build_ribbon_mask_from_edge_offsets(self, path, left_offsets, right_offsets, height, width):
        """Fills a mask circumscribing the crack between its two detected edges, one small quad per consecutive point pair so sharp curves can never self-intersect.
        """
        n = len(path) if path else 0
        if n == 0:
            return np.zeros((height, width), dtype=np.uint8)
        if n == 1:
            return self._build_single_point_ribbon(path, height, width)

        canvas = np.zeros((height, width), dtype=np.uint8)
        for i in range(n - 1):
            self._fill_one_ribbon_segment(canvas, path, n, left_offsets, right_offsets, i)
        return canvas

    def _apply_offset_floor(self, left_off, right_off, floor_px):
        """Applies a uniform minimum on both detected offsets, never a ceiling, so a stretch with no visible coverage still gets some dilation."""
        floor_px = max(0, int(floor_px))
        if floor_px:
            left_off = [max(v, floor_px) for v in left_off]
            right_off = [max(v, floor_px) for v in right_off]
        return left_off, right_off

    def _compute_auto_edge_crack_mask(self, path, height, width, floor_px=0, mask_ref=None, max_offset=None):
        """Detects both edges of one crack against mask_ref and renders the resulting ribbon, floored at floor_px and morphologically closed to avoid gaps.
        """
        if mask_ref is None:
            mask_ref = self.cfg.binary_mask
        if max_offset is None:
            max_offset = self.cfg.CRACK_AUTO_EDGE_MAX_OFFSET_PX
        left_off, right_off = self._auto_detect_crack_edge_offsets(path, mask_ref, height, width, max_offset)
        left_off, right_off = self._apply_offset_floor(left_off, right_off, floor_px)
        ribbon = self._build_ribbon_mask_from_edge_offsets(path, left_off, right_off, height, width)
        return self._close_gaps_in_segment_mask(ribbon)

    def _compute_widths_and_special_segments(self, f, n, default_dilation_px):
        """Builds the per-point width array and the list of "special"
        segments (auto-filled/margin-refined) needing their own renderer."""
        widths = [max(0, int(default_dilation_px))] * n
        special_segments = []
        for seg in (f.get('width_segments') or []):
            try:
                i0, i1 = int(seg.get('i0', 0)), int(seg.get('i1', 0))
            except (TypeError, ValueError):
                continue
            if i0 > i1:
                i0, i1 = i1, i0
            i0 = max(0, min(i0, n - 1))
            i1 = max(0, min(i1, n - 1))
            try:
                has_margin = bool(int(seg.get('margin_left_px', 0) or 0) or int(seg.get('margin_right_px', 0) or 0))
            except (TypeError, ValueError):
                has_margin = False
            if seg.get('fill') or has_margin:
                special_segments.append((i0, i1, seg))
                for i in range(i0, i1 + 1):
                    widths[i] = None
            else:
                try:
                    w = max(0, int(seg.get('width_px', 0)))
                except (TypeError, ValueError):
                    continue
                for i in range(i0, i1 + 1):
                    widths[i] = w
        return widths, special_segments

    def _compute_auto_edge_ribbon(self, path, height, width, default_dilation_px):
        """Tries the automatic two-edge crack outline; None if disabled
        or detection fails."""
        if not self.cfg.CRACK_MASK_AUTO_EDGE_ENABLED:
            return None
        try:
            return self._compute_auto_edge_crack_mask(path, height, width, floor_px=default_dilation_px)
        except Exception as e:
            print(f"[CRACK MASK] Automatic edge detection failed ({e}); using uniform dilation only.", file=sys.stderr)
            return None

    def _dilate_scalar_width_runs(self, out, path, widths, n, height, width):
        """Legacy flat-dilation fallback: groups the path into
        consecutive same-width runs and dilates/ORs each one in."""
        i = 0
        while i < n:
            w = widths[i]
            if w is None:
                i += 1
                continue
            j = i
            while j + 1 < n and widths[j + 1] == w:
                j += 1
            run_pts = np.asarray(path[i:j + 1], dtype=np.int64)
            if run_pts.ndim == 2 and run_pts.shape[1] >= 2:
                valid = (run_pts[:, 0] >= 0) & (run_pts[:, 0] < width) & (run_pts[:, 1] >= 0) & (run_pts[:, 1] < height)
                if np.any(valid):
                    run_mask = np.zeros((height, width), dtype=np.uint8)
                    run_mask[run_pts[valid, 1], run_pts[valid, 0]] = 255
                    if w > 0:
                        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1, 2 * w + 1))
                        run_mask = cv2.dilate(run_mask, k)
                    out = cv2.bitwise_or(out, run_mask)
            i = j + 1
        return out

    def _apply_special_segments(self, out, special_segments, path, height, width):
        """ORs in every special (auto-filled/margin-refined) segment's
        own rendered mask."""
        for seg_i0, seg_i1, seg in special_segments:
            out = cv2.bitwise_or(out, self._render_width_segment_mask(path, seg_i0, seg_i1, seg, height, width))
        return out

    def _paint_sam_fill_segments(self, out, special_segments, path, height, width):
        """v2.0.0: SAM fills untouched by [A] are painted straight from their row-runs (no full-image closing per
        crack, which took seconds on a 4K photo with hundreds of cracks); refined tracts use the usual renderer."""
        for seg_i0, seg_i1, seg in special_segments:
            plain = seg.get('fill') and not (seg.get('width_px') or seg.get('margin_left_px') or seg.get('margin_right_px'))
            if not plain:
                out = cv2.bitwise_or(out, self._render_width_segment_mask(path, seg_i0, seg_i1, seg, height, width))
                continue
            for row in seg['fill']:
                try:
                    y, x0, x1 = int(row[0]), max(0, int(row[1])), min(width - 1, int(row[2]))
                except (TypeError, ValueError, IndexError):
                    continue
                if 0 <= y < height and x0 <= x1:
                    out[y, x0:x1 + 1] = 255
        return out

    def _build_one_crack_mask_contribution(self, out, f, height, width, default_dilation_px):
        """Adds one crack's contribution (base dilation + special
        segments) to the running export mask."""
        path = f.get('path')
        if not path:
            return out
        n = len(path)
        widths, special_segments = self._compute_widths_and_special_segments(f, n, default_dilation_px)

        # v2.0.0: a SAM crack still covered by its own fill exports SAM's exact shape, without the edge ribbon.
        if str(f.get('source', '')).startswith('sam') and widths and all(w is None for w in widths):
            return self._paint_sam_fill_segments(out, special_segments, path, height, width)
        # Covers the whole path with the automatic two-edge outline when enabled.
        auto_ribbon = self._compute_auto_edge_ribbon(path, height, width, default_dilation_px)
        if auto_ribbon is not None:
            out = cv2.bitwise_or(out, auto_ribbon)
        else:
            out = self._dilate_scalar_width_runs(out, path, widths, n, height, width)

        return self._apply_special_segments(out, special_segments, path, height, width)

    def _build_variable_width_crack_mask(self, cracks, height, width, default_dilation_px):
        """Builds the export crack mask: each crack's path is dilated by default_dilation_px, or auto-edge-detected, or overridden per-tract via saved_cracks[i]['width_segments'] (see [A] key / _render_width_segment_mask).
        """
        out = np.zeros((height, width), dtype=np.uint8)
        for f in cracks:
            if not f.get('active', True):
                continue
            out = self._build_one_crack_mask_contribution(out, f, height, width, default_dilation_px)
        return out

    def recalculate_masks(self):
        """Safely refreshes overlay arrays via a vectorized numpy assignment (_stamp_points_on_mask), pixel-by-pixel identical to the old per-point loop.
        """
        try:
            self.cfg.blue_visual_mask[:, :] = 0
            self.cfg.green_visual_mask[:, :] = 0
            self._stamp_points_on_mask(self.cfg.blue_visual_mask, self.cfg.saved_cracks)
            self._stamp_points_on_mask(self.cfg.green_visual_mask, self.cfg.saved_detachments)
            self._refresh_filtered_crack_mask()
        except Exception as e:
            print(f"[RUNTIME EXCEPTION] Overlay mask refresh anomaly: {e}", file=sys.stderr)

    def refresh_zoom_viewport(self):
        """Safely computes zoom bounds preventing any possible division-by-zero."""
        old_box = list(self.cfg.zoom_box)
        try:
            if self.cfg.zoom_factor <= 1.0:
                self.cfg.zoom_box = [0, 0, self.cfg.W_img, self.cfg.H_img]
            else:
                w, h = int(self.cfg.W_img / self.cfg.zoom_factor), int(self.cfg.H_img / self.cfg.zoom_factor)
                x_min = max(0, min(self.cfg.zoom_center[0] - w // 2, self.cfg.W_img - w))
                y_min = max(0, min(self.cfg.zoom_center[1] - h // 2, self.cfg.H_img - h))
                self.cfg.zoom_box = [x_min, y_min, x_min + w, y_min + h]
                # Keeps the centre on the real view: past an edge it used to keep drifting, so panning
                # back the other way did nothing for several presses.
                self.cfg.zoom_center = [x_min + w // 2, y_min + h // 2]
        except Exception as e:
            self.cfg.zoom_box = [0, 0, self.cfg.W_img, self.cfg.H_img]
            print(f"[VIEWPORT EXCEPTION] Fallback zoom anomaly: {e}", file=sys.stderr)
        # HWAV: the view just left counts as already inspected.
        self._note_viewport_change(old_box)

    def calcola_area_poligono_cm2(self, percorso_pixel, scala):
        """Computes detachment polygon closed surface area in square 
        centimeters using Shoelace theorem."""
        if len(percorso_pixel) < 3:
            return 0.0
        try:
            # Correctly extracts the X and Y coordinates from each point (tuple)
            x = [float(p[0]) for p in percorso_pixel]
            y = [float(p[1]) for p in percorso_pixel]
            area_px = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            return area_px * (scala ** 2)
        except Exception as e:
            print(f"[AREA ERROR] {e}")
            return 0.0

    def resume_last_building_index(self):
        """Retrieves the last building index used, from the processed-files folder."""
        processed_folder = os.path.join(str(self.cfg.SCRIPT_DIR), JSON_DIR_NAME)
        max_idx = None
        if os.path.exists(processed_folder):
            for f in os.listdir(processed_folder):
                if "__BLDG" in f:
                    try:
                        # Extracts the digits right after the __BLDG tag
                        part = f.split("__BLDG")[-1]
                        idx_str = ''.join(filter(str.isdigit, part[:3]))
                        if idx_str:
                            idx = int(idx_str)
                            if max_idx is None or idx > max_idx:
                                max_idx = idx
                    except ValueError:
                        continue
        return max_idx

    def _compute_pathfinding_roi(self, p1, p2, tool_mode):
        """Crops a padded ROI around the two endpoints so A* only
        searches a small local window, not the whole image."""
        start_x, start_y = int(p1[0]), int(p1[1])
        end_x, end_y = int(p2[0]), int(p2[1])
        working_mask = self.cfg.skeleton_mask if tool_mode == 'crack' else self.cfg.binary_mask

        padding = 80
        roi_x_min = max(0, min(start_x, end_x) - padding)
        roi_x_max = min(self.cfg.W_img, max(start_x, end_x) + padding)
        roi_y_min = max(0, min(start_y, end_y) - padding)
        roi_y_max = min(self.cfg.H_img, max(start_y, end_y) + padding)

        local_start = (start_x - roi_x_min, start_y - roi_y_min)
        local_end = (end_x - roi_x_min, end_y - roi_y_min)
        local_mask = working_mask[roi_y_min:roi_y_max, roi_x_min:roi_x_max]
        return (roi_x_min, roi_y_min, roi_x_max, roi_y_max), local_start, local_end, local_mask

    def _compute_local_edge_mask(self, tool_mode, roi_bounds):
        """Detachment tool only: morphological-gradient edge mask, computed on a 1px-padded ROI crop instead of the whole image for speed."""
        if tool_mode != 'detachment':
            return None
        roi_x_min, roi_y_min, roi_x_max, roi_y_max = roi_bounds
        # A 3x3 kernel's gradient only depends on each pixel's 8 neighbors, so a
        # 1px-padded crop gives a pixel-identical result to the whole image.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edge_pad = 1  # = radius of the 3x3 kernel
        epx0, epy0 = max(0, roi_x_min - edge_pad), max(0, roi_y_min - edge_pad)
        epx1, epy1 = min(self.cfg.W_img, roi_x_max + edge_pad), min(self.cfg.H_img, roi_y_max + edge_pad)
        padded_local_mask = self.cfg.binary_mask[epy0:epy1, epx0:epx1]
        padded_edge_mask = cv2.morphologyEx(padded_local_mask, cv2.MORPH_GRADIENT, kernel)
        return padded_edge_mask[
            roi_y_min - epy0: roi_y_min - epy0 + (roi_y_max - roi_y_min),
            roi_x_min - epx0: roi_x_min - epx0 + (roi_x_max - roi_x_min)
        ]

    def _snap_point_to_nearest_white(self, point, local_mask, local_w, local_h):
        """Snaps a clicked point onto the nearest traceable (white)
        pixel within a 31x31 window, if it didn't land on one exactly."""
        lx, ly = point
        if not (0 <= lx < local_w and 0 <= ly < local_h and local_mask[ly, lx] != 255):
            return point
        r_min, r_max = max(0, ly-15), min(local_h, ly+16)
        c_min, c_max = max(0, lx-15), min(local_w, lx+16)
        white_pts = np.argwhere(local_mask[r_min:r_max, c_min:c_max] == 255)
        if len(white_pts) == 0:
            return point
        dist = np.sum((white_pts - [ly-r_min, lx-c_min])**2, axis=1)
        best = white_pts[np.argmin(dist)]
        return (c_min + best[1], r_min + best[0])

    def _validate_pathfinding_endpoints(self, local_start, local_end, local_mask, local_w, local_h):
        """True if both (possibly snapped) endpoints land on a
        traceable (white) pixel within the local ROI."""
        for (lx, ly) in (local_start, local_end):
            if lx < 0 or lx >= local_w or ly < 0 or ly >= local_h:
                return False
        return local_mask[local_start[1], local_start[0]] == 255 and local_mask[local_end[1], local_end[0]] == 255

    def a_star_pathfinding(self, p1, p2, tool_mode='crack'):
        """Ultra-high-speed A* pathfinding bounded within a dynamic ROI box, with an HUD timeout alert. The search loop stays inline for performance (a per-pixel hot loop)."""
        try:
            start_time = time.time()
            TIMEOUT_LIMIT = 3.0
            self.cfg.pathfinding_timeout_triggered = False
            self.cfg.banner_first_seen.pop('pathfinding_timeout_triggered', None)

            roi_bounds, local_start, local_end, local_mask = self._compute_pathfinding_roi(p1, p2, tool_mode)
            roi_x_min, roi_y_min, roi_x_max, roi_y_max = roi_bounds
            local_h, local_w = local_mask.shape
            if local_h == 0 or local_w == 0:
                return []

            local_edge_mask = self._compute_local_edge_mask(tool_mode, roi_bounds)

            local_start = self._snap_point_to_nearest_white(local_start, local_mask, local_w, local_h)
            local_end = self._snap_point_to_nearest_white(local_end, local_mask, local_w, local_h)
            if not self._validate_pathfinding_endpoints(local_start, local_end, local_mask, local_w, local_h):
                return []

            h_start = ((local_start[0] - local_end[0])**2 + (local_start[1] - local_end[1])**2) ** 0.5
            queue = [(h_start, 0, local_start)]
            seen = {local_start: 0}
            came_from = {}

            movimenti = [
                (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)
            ]

            step_counter = 0
            while queue:
                _, g_score, curr = heapq.heappop(queue)
                cx, cy = curr[0], curr[1]

                if curr == local_end:
                    global_path = []
                    while curr in came_from:
                        global_path.append((curr[0] + roi_x_min, curr[1] + roi_y_min))
                        curr = came_from[curr]
                    global_path.append((local_start[0] + roi_x_min, local_start[1] + roi_y_min))
                    return global_path[::-1]

                if g_score > seen.get(curr, float('inf')):
                    continue

                step_counter += 1
                if step_counter % 500 == 0:
                    if time.time() - start_time > TIMEOUT_LIMIT:
                        print(f"[TIMEOUT] Calculations exceeded {TIMEOUT_LIMIT}s limit.")
                        self.cfg.pathfinding_timeout_triggered = True
                        return []

                for r_m, c_m, dist_g in movimenti:
                    nx, ny = cx + c_m, cy + r_m
                    nxt = (nx, ny)

                    if 0 <= nx < local_w and 0 <= ny < local_h:
                        if tool_mode == 'crack':
                            base_weight = 1 if local_mask[ny, nx] == 255 else 150
                        else:
                            if local_edge_mask is not None and local_edge_mask[ny, nx] == 255:
                                base_weight = 1
                            elif local_mask[ny, nx] == 255:
                                base_weight = 8
                            else:
                                base_weight = 100

                        nxt_g = g_score + (base_weight * dist_g)

                        if nxt_g < seen.get(nxt, float('inf')):
                            seen[nxt] = nxt_g
                            came_from[nxt] = curr
                            h_score = ((nx - local_end[0])**2 + (ny - local_end[1])**2) ** 0.5
                            heapq.heappush(queue, (nxt_g + h_score, nxt_g, nxt))

        except Exception as e:
            print(f"[PATHFINDING RUNTIME ERROR] Bounded A* crash: {e}", file=sys.stderr)
            return []


    def _path_length(self, pts):
        """Sum of euclidean distances between consecutive points, used by [V] to sanity-check results against each crack's original length."""
        total = 0.0
        for i in range(1, len(pts)):
            total += ((pts[i][0] - pts[i - 1][0]) ** 2 + (pts[i][1] - pts[i - 1][1]) ** 2) ** 0.5
        return total



    def _prepare_export_folders(self, cartella_base):
        """Ensures 'JSON files' and OUTPUT_FOLDER exist before anything gets written into them."""
        processed_folder = self._json_folder()
        os.makedirs(processed_folder, exist_ok=True)
        os.makedirs(self.cfg.OUTPUT_FOLDER, exist_ok=True)
        return processed_folder

    def _get_current_image_base64(self):
        """Returns the current image's base64 data, reusing the bytes
        cached at load time instead of re-reading the file."""
        if self.cfg.CURRENT_IMAGE_RAW_BYTES is not None:
            return base64.b64encode(self.cfg.CURRENT_IMAGE_RAW_BYTES).decode('utf-8')
        with open(self.cfg.CURRENT_IMAGE_PATH, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def _build_labelme_data_dict(self, img_b64):
        """Builds the base LabelMe JSON structure; shapes are filled in
        separately."""
        return {
            "version": "5.0.1",
            "flags": self.review_flags_for_json(),   # v2.0.1: {"to_be_reviewed": true, ...} when marked
            "shapes": [],
            "imagePath": os.path.basename(self.cfg.CURRENT_IMAGE_PATH),
            "imageData": img_b64,
            "imageHeight": self.cfg.H_img,
            "imageWidth": self.cfg.W_img,
            "pixel_to_cm_scale": self.cfg.PIXEL_TO_CM_SCALE
        }

    def _build_crack_shapes(self):
        """Builds the LabelMe shape dicts for every active crack."""
        shapes = []
        for f in self.cfg.saved_cracks:
            if f.get('active', True):
                reliability, confidence, uncertain = self._crack_quality(f['path'])
                manual = self._is_manual_uncertain(f)   # v1.1.0: marked by the operator ([Uncertain crack])
                uncertain = uncertain or manual
                flags = {"uncertain": bool(uncertain)}
                if manual:
                    flags["uncertain_manual"] = True
                if f.get('crack_group') is not None:   # v1.5.0 [Merge crack branches]: main crack + branches
                    flags["branch_main" if f.get('branch_main') else "branch"] = True
                shape_dict = {
                    "label": self.cfg.CRACK_UNCERTAIN_LABEL if uncertain else "crack",
                    "points": [[float(pt[0]), float(pt[1])] for pt in f['path']],
                    "group_id": f.get('crack_group'), "shape_type": "linestrip", "flags": flags,
                    "reliability_pct": None if reliability is None else round(float(reliability), 1),
                    "confidence": None if confidence is None else round(float(confidence), 3),
                    "multiview": self._crack_multiview(f['path']),
                }
                if f.get('width_segments'):
                    shape_dict["width_segments"] = f['width_segments']
                if f.get('links'):
                    shape_dict["links"] = f['links']
                if f.get('source'):   # v2.0.0: "sam" = found by [SAM auto-segment]
                    shape_dict["source"] = f['source']
                    if f.get('sam_mean_prob') is not None:
                        shape_dict["sam_mean_prob"] = f['sam_mean_prob']
                shapes.append(shape_dict)
        return shapes

    def _build_detachment_shapes(self):
        """Builds the LabelMe shape dicts for every active
        detachment."""
        shapes = []
        for d in self.cfg.saved_detachments:
            if d.get('active', True):
                shapes.append({
                    "label": "detachment",
                    "points": [[float(pt[0]), float(pt[1])] for pt in d['path']],
                    "group_id": None, "shape_type": "polygon", "flags": {}
                })
        return shapes

    def _assign_shape_group_id_and_label(self, shape):
        """Assigns a unique group_id if missing, and tags the label
        with the source image name if not already tagged."""
        group_id = shape.get('group_id')
        if group_id is None:
            group_id = int(uuid.uuid4().int % 1000000)
        label = shape.get('label', 'crack')
        nome_foto_corrente = os.path.basename(self.cfg.CURRENT_IMAGE_PATH)
        # Tagged once with the photo name; base labels may contain "_" themselves (e.g. "crack_incerta").
        if not label.endswith(f"_{nome_foto_corrente}"):
            label = f"{label}_{nome_foto_corrente}"
        return group_id, label

    def _clean_labelme_shape(self, shape):
        """Rebuilds one shape with a protected group_id/label and
        guaranteed float points."""
        group_id, label = self._assign_shape_group_id_and_label(shape)
        shape_aggiornata = {
            "label": label,
            "points": [[float(pt[0]), float(pt[1])] for pt in shape.get('points', [])],
            "group_id": group_id,
            "shape_type": shape.get('shape_type', 'linestring'),
            "flags": shape.get('flags', {})
        }
        for extra_key in ("reliability_pct", "confidence", "multiview", "source", "sam_mean_prob"):
            if extra_key in shape:
                shape_aggiornata[extra_key] = shape[extra_key]
        if shape.get("width_segments"):
            shape_aggiornata["width_segments"] = shape["width_segments"]
        if shape.get("links"):
            shape_aggiornata["links"] = shape["links"]
        return shape_aggiornata

    def _finalize_labelme_shapes(self):
        """Builds every shape (cracks + detachments), then cleans each
        one with a protected group_id/label."""
        shapes = self._build_crack_shapes() + self._build_detachment_shapes() + self._build_ignore_shapes()
        return [self._clean_labelme_shape(s) for s in shapes]

    def _write_labelme_json(self, labelme_data):
        """Writes the LabelMe JSON to JSON_OUTPUT_PATH."""
        with open(self.cfg.JSON_OUTPUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(labelme_data, f, ensure_ascii=False, indent=2)
        print(f"[SUCCESS] JSON configuration generated at: {self.cfg.JSON_OUTPUT_PATH}")

    def _segmented_output_path(self, suffix, ext):
        """Path in 'Binary files' for an export of the current photo (overlay or masks), in BOTH modes.
        Named after the photo's CURRENT name, so a building-group rename made after loading is honoured."""
        folder = os.path.join(str(self.cfg.SCRIPT_DIR), self.cfg.folder_seg_img)
        os.makedirs(folder, exist_ok=True)
        img_name = os.path.splitext(os.path.basename(self.cfg.CURRENT_IMAGE_PATH))[0]
        return os.path.join(folder, f"{img_name}{suffix}{ext}")

    _PHOTO_OUTPUT_SUFFIXES = ("-seg", "-crack_mask", "-crack_uncertain_mask", "-detachment_mask", "-ignore_mask")

    @staticmethod
    def _untagged_photo_name(name):
        """Photo name without extension and without its __BLDGnnn tag."""
        return os.path.splitext(name)[0].split("__BLDG")[0]

    def _photo_outputs_in_folder(self, folder, photo_name):
        """{suffix: [file names]} of the overlay/mask files in folder that belong to photo_name,
        whatever building tag (or none) they carry."""
        clean = re.escape(self._untagged_photo_name(photo_name))
        suffixes = "|".join(re.escape(sfx) for sfx in self._PHOTO_OUTPUT_SUFFIXES)
        pattern = re.compile(rf"^{clean}(__BLDG\d+)?(?P<suffix>{suffixes})\.[A-Za-z]+$")
        found = {}
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                m = pattern.match(f)
                if m:
                    found.setdefault(m.group("suffix"), []).append(f)
        return found

    def _remove_stale_photo_outputs(self):
        """Deletes overlay/mask files of the current photo saved under a previous building tag:
        after a group change they were left next to the new ones, so 2-3 versions piled up."""
        folder = os.path.join(str(self.cfg.SCRIPT_DIR), self.cfg.folder_seg_img)
        current = os.path.splitext(os.path.basename(self.cfg.CURRENT_IMAGE_PATH))[0]
        for files in self._photo_outputs_in_folder(folder, current).values():
            for f in files:
                if not os.path.splitext(f)[0].startswith(current + "-"):
                    os.remove(os.path.join(folder, f))
                    print(f"[MASK EXPORT] Removed old copy saved under a previous group: {f}")

    def _rename_photo_outputs(self, old_photo_name, new_photo_name):
        """Building-group change: renames the photo's existing overlay/mask files to the new name,
        as already done for the image and its JSON."""
        folder = os.path.join(str(self.cfg.SCRIPT_DIR), self.cfg.folder_seg_img)
        old_base = os.path.splitext(old_photo_name)[0]
        new_base = os.path.splitext(new_photo_name)[0]
        for files in self._photo_outputs_in_folder(folder, old_photo_name).values():
            for f in files:
                if f.startswith(old_base + "-"):
                    os.replace(os.path.join(folder, f), os.path.join(folder, new_base + f[len(old_base):]))

    def _export_segmented_preview_image(self):
        """Writes the colored crack/detachment overlay PNG, if enabled
        ([M])."""
        if not self.cfg.SAVE_SEG_IMAGE:
            return
        self.cfg.EXPORT_IMAGE_PATH = self._segmented_output_path("-seg", os.path.splitext(self.cfg.CURRENT_IMAGE_PATH)[1])
        segmented_img = self.cfg.img_original.copy()
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mv, mb = cv2.dilate(self.cfg.green_visual_mask, k), cv2.dilate(self.cfg.blue_visual_mask, k)
        segmented_img[mv == 255] = (0, 200, 0)
        segmented_img[mb == 255] = (255, 0, 0)
        self._paint_red_uncertain_on_export(segmented_img, k)
        cv2.imwrite(self.cfg.EXPORT_IMAGE_PATH, segmented_img)
        print(f"[SUCCESS] Mask overlay map generated at: {self.cfg.EXPORT_IMAGE_PATH}")

    def _build_detachment_area_mask(self):
        """Fills a full-area binary mask for every active detachment
        polygon, not just its outline."""
        detachment_mask_out = np.zeros((self.cfg.H_img, self.cfg.W_img), dtype=np.uint8)
        for d in self.cfg.saved_detachments:
            if d.get('active', True) and len(d.get('path', [])) >= 3:
                poly_pts = np.array([[int(pt[0]), int(pt[1])] for pt in d['path']], dtype=np.int32)
                cv2.fillPoly(detachment_mask_out, [poly_pts], 255)
        return detachment_mask_out

    def _write_mask_if_nonempty(self, mask, path, success_label):
        """Writes a binary mask PNG only if it has at least one
        nonzero pixel. Returns whether it was written."""
        if np.any(mask):
            cv2.imwrite(path, mask)
            print(f"[SUCCESS] {success_label} saved: {path}")
            return True
        if os.path.exists(path):
            # Every shape of this kind was removed (e.g. while editing in Mode 2): drop the stale mask.
            os.remove(path)
            print(f"[MASK EXPORT] Removed outdated mask: {path}")
        return False

    def _write_empty_crack_mask(self, path):
        """v1.0.8: all-black crack mask of a photo saved with no crack (a negative example for training)."""
        cv2.imwrite(path, np.zeros((self.cfg.H_img, self.cfg.W_img), dtype=np.uint8))
        print(f"[SUCCESS] No crack in this photo: all-black crack mask saved (negative example): {path}")

    def _export_binary_masks(self):
        """Writes the crack/detachment binary training masks, skipping any that would be entirely empty --
        except the crack mask, written all black when CRACK_MASK_WRITE_EMPTY is on (v1.0.8)."""
        try:
            crack_mask_out = self._build_variable_width_crack_mask(self.cfg.saved_cracks, self.cfg.H_img, self.cfg.W_img, self.cfg.CRACK_MASK_DILATION_PX)
            detachment_mask_out = self._build_detachment_area_mask()

            # Always 'Binary files', in both modes.
            crack_mask_path = self._segmented_output_path("-crack_mask", ".png")
            detachment_mask_path = self._segmented_output_path("-detachment_mask", ".png")

            if not self._write_mask_if_nonempty(crack_mask_out, crack_mask_path, "Binary crack mask"):
                if self.cfg.CRACK_MASK_WRITE_EMPTY:
                    self._write_empty_crack_mask(crack_mask_path)
                else:
                    print("[MASK EXPORT] No active crack: crack mask not generated (nothing to save).")
            if not self._write_mask_if_nonempty(detachment_mask_out, detachment_mask_path, "Binary detachment mask (filled area)"):
                print("[MASK EXPORT] No active detachment: detachment mask not generated (nothing to save).")
            self._export_uncertain_crack_mask()
            self._export_ignore_mask()
        except Exception as mask_error:
            print(f"[MASK EXPORT WARNING] Could not save the binary masks: {mask_error}", file=sys.stderr)

    def _export_uncertain_crack_mask(self):
        """Writes <photo>-crack_uncertain_mask.png with only the uncertain cracks (same band as the crack mask),
        for use as an ignore region in training; removes a stale one when none is left."""
        if not self.cfg.CRACK_UNCERTAIN_EXPORT_MASK:
            return
        uncertain = [f for f in self.cfg.saved_cracks if f.get('active', True) and self._crack_entry_uncertain(f)]
        mask = self._build_variable_width_crack_mask(uncertain, self.cfg.H_img, self.cfg.W_img, self.cfg.CRACK_MASK_DILATION_PX)
        path = self._segmented_output_path("-crack_uncertain_mask", ".png")
        self._write_mask_if_nonempty(mask, path, f"Uncertain crack mask ({len(uncertain)} crack(s))")

    def _compute_export_summary_stats(self):
        """Returns (num_cracks, num_detachments, total_area_cm2,
        minutes_spent) for the CSV report row."""
        num_cracks = sum(1 for f in self.cfg.saved_cracks if f.get('active', True))
        num_detachments = sum(1 for d in self.cfg.saved_detachments if d.get('active', True))
        total_detachments_area_cm2 = sum(self.calcola_area_poligono_cm2(d['path'], self.cfg.PIXEL_TO_CM_SCALE) for d in self.cfg.saved_detachments if d.get('active', True))
        tempo_totale_secondi = self.cfg.total_elapsed_paused_time + (time.time() - self.cfg.image_load_time)
        tempo_minuti = round(tempo_totale_secondi / 60.0, 2)
        return num_cracks, num_detachments, total_detachments_area_cm2, tempo_minuti

    def _append_csv_report_row(self, cartella_base, num_cracks, num_detachments, total_area, minutes):
        """Appends one row to segmentation_summary_report.csv, writing
        the header first if the file is new."""
        csv_output_path = os.path.join(cartella_base, "segmentation_summary_report.csv")
        f_exists = os.path.exists(csv_output_path)
        entry_row = {
            'filename': os.path.basename(self.cfg.CURRENT_IMAGE_PATH),
            'cracks_count': num_cracks,
            'cracks_length_cm': round(self.cfg.total_cracks_length_cm, 2),
            'detachments_count': num_detachments,
            'detachments_area_cm2': round(total_area, 2),
            'scale_used': round(self.cfg.PIXEL_TO_CM_SCALE, 5),
            'time_spent_minutes': minutes
        }
        with open(csv_output_path, mode='a', newline='', encoding='utf-8') as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=['filename', 'cracks_count', 'cracks_length_cm', 'detachments_count', 'detachments_area_cm2', 'scale_used', 'time_spent_minutes']
            )
            if not f_exists:
                writer.writeheader()
            writer.writerow(entry_row)
        print(f"[CSV APPEND] Data instantly saved to the report: {csv_output_path}")

    def _play_save_beep(self):
        """Plays a short platform-specific audio cue confirming the
        save."""
        try:
            if sys.platform == "win32":
                import winsound
                winsound.Beep(1000, 300)
            elif sys.platform == "darwin":
                import subprocess
                # DEVNULL, not PIPE: nobody reads the output, and unread pipes leaked two file handles per save.
                subprocess.Popen(["say", "saved"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                sys.stdout.write('\a')
                sys.stdout.flush()
        except Exception:
            pass

    def _archive_saved_files(self, processed_folder):
        """Mode 1: makes sure the JSON is in 'JSON files' and drops the photo from the queue
        (the photo itself stays in 'Images'). Mode 2: leaves everything in place."""
        if self.cfg.modalita_scelta == "1":
            dest_json_path = os.path.join(processed_folder, os.path.basename(self.cfg.JSON_OUTPUT_PATH))
            if os.path.abspath(self.cfg.JSON_OUTPUT_PATH) != os.path.abspath(dest_json_path):
                shutil.copy2(self.cfg.JSON_OUTPUT_PATH, dest_json_path)
            if self.building_filter_mixed():   # v2.3.0: a building's queue keeps the photo just labelled
                return
            if self.cfg.CURRENT_IMAGE_PATH in self.cfg.image_queue:
                self.cfg.image_queue.remove(self.cfg.CURRENT_IMAGE_PATH)
                self.cfg.queue_item_consumed = True
        else:
            print(f"[MODE 2] JSON file overwritten at: {self.cfg.JSON_OUTPUT_PATH}")

    def export_labelme_format(self):
        """Saves standard Labelme JSON, segmented overview image and
        appends instant entry to CSV report with an acoustic beep alert."""
        # LOCAL EMERGENCY IMPORT FOR SAFETY
        import csv
        import sys
        import json
        import base64
        import shutil
        import os
        import numpy as np
        import cv2

        self._acknowledge_save_warning()
        cartella_base = str(resolve_script_dir())

        try:
            processed_folder = self._prepare_export_folders(cartella_base)
            img_b64 = self._get_current_image_base64()
            labelme_data = self._build_labelme_data_dict(img_b64)
            self._run_multiview_check_safely()
            labelme_data["shapes"] = self._finalize_labelme_shapes()

            self._write_labelme_json(labelme_data)
            self._remove_stale_photo_outputs()
            self._export_segmented_preview_image()
            self._export_binary_masks()

            num_cracks, num_detachments, total_area, minutes = self._compute_export_summary_stats()
            self._append_csv_report_row(cartella_base, num_cracks, num_detachments, total_area, minutes)

            self._play_save_beep()
            self._archive_saved_files(processed_folder)

            self.cfg.save_timestamp = time.time()
            self.mark_annotations_saved()
        except Exception as e:
            print(f"[IO ERROR] Physical file transfer or serialization failed: {e}", file=sys.stderr)
            return
        try:
            self.log_segmentation_issues()   # v2.4.0: asks the problems of the segmentation when the issue log is on
        except Exception as e:
            print(f"[ISSUE LOG] Skipped: {e}", file=sys.stderr)

    def _run_multiview_check_safely(self):
        """Multi-view crack check before the shapes are built; a failure there must never block the save."""
        try:
            self.compute_multiview_scores()
        except Exception as mv_error:
            self._multiview_cache()['result'] = {}
            print(f"[MULTI-VIEW WARNING] Check skipped: {mv_error}", file=sys.stderr)

    def _signal_import_warning(self, message):
        """Raises the on-screen banner warning the operator that a crack-projection attempt (W/L) did not import anything.
        """
        self.cfg.import_warning_triggered = True
        self.cfg.import_warning_message = message
        self.cfg.import_warning_timestamp = time.time()


    def _read_grayscale_and_color(self, base_img_path, new_img_path):
        """Reads the previous (grayscale) and current (color+grayscale)
        images for SIFT matching. Returns None if either is unreadable."""
        img1 = cv2.imread(base_img_path, cv2.IMREAD_GRAYSCALE)
        img2_original = cv2.imread(new_img_path)
        if img1 is None or img2_original is None:
            return None
        img2 = cv2.cvtColor(img2_original, cv2.COLOR_BGR2GRAY)
        return img1, img2_original, img2

    def _build_warp_source_mask(self, img_shape, shapes):
        """Mask of the source photo's region around its annotated shapes (convex hull plus a small margin).
        Roof tiles, vegetation and background lie on other planes: features there pull the homography off the facade.
        None if there are no points (the whole image is used)."""
        all_points = [pt for shape in shapes for pt in shape.get("points", [])]
        if len(all_points) < 3:
            return None
        h, w = img_shape[:2]
        hull = cv2.convexHull(np.array(all_points, dtype=np.float32)).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        margin = int(self.cfg.WARP_SOURCE_MASK_MARGIN * max(h, w))
        if margin > 0:
            # Grown on a 1/8-scale copy: same result, far cheaper than a huge kernel at full resolution.
            small = cv2.resize(mask, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_NEAREST)
            k = max(1, margin // 8)
            small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
            mask = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask

    def _find_good_sift_matches(self, img1, img2, src_mask=None, dst_mask=None, src_features=None):
        """SIFT-detects and FLANN-matches features (source features only inside src_mask, target features
        only inside dst_mask, if given), keeping only matches passing the Lowe ratio test. None if too little detail.
        src_features = (keypoints, descriptors) of img1 already detected, to skip detecting them again."""
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.015, edgeThreshold=12)
        kp1, des1 = src_features if src_features is not None else sift.detectAndCompute(img1, src_mask)
        kp2, des2 = sift.detectAndCompute(img2, dst_mask)
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return None
        return kp1, kp2, self._lowe_filtered_matches(des1, des2)

    @staticmethod
    def _lowe_filtered_matches(des1, des2):
        """FLANN matches between two descriptor sets passing the Lowe ratio test (0.75)."""
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=100)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        matches = matcher.knnMatch(des1, des2, k=2)

        good_matches = []
        for m_match in matches:
            if len(m_match) == 2:
                m, n = m_match[0], m_match[1]
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        return good_matches

    def _is_homography_degenerate(self, H_matrix):
        """True if the homography flips or scales the image implausibly (a sign of a wrong fit)."""
        det = float(np.linalg.det(H_matrix[:2, :2]))
        return not (self.cfg.HOMOGRAPHY_MIN_AREA_SCALE <= det <= self.cfg.HOMOGRAPHY_MAX_AREA_SCALE)

    def _compute_warp_homography(self, kp1, kp2, good_matches):
        """Robustly fits a homography (MAGSAC) from the good matches. None if the fit itself failed;
        low_confidence_match is True when the fit is too weak or implausible to trust."""
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        try:
            H_matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 4.0, maxIters=5000, confidence=0.999)
        except cv2.error:
            return None
        if H_matrix is None:
            return None
        num_inliers = int(np.sum(mask)) if mask is not None else 0
        inlier_ratio = num_inliers / max(1, len(good_matches))
        low_confidence_match = (num_inliers < self.cfg.HOMOGRAPHY_MIN_INLIERS) or (inlier_ratio < self.cfg.HOMOGRAPHY_MIN_INLIER_RATIO) \
            or self._is_homography_degenerate(H_matrix)
        if low_confidence_match:
            print(f"[WARP QUALITY] Unreliable alignment: {num_inliers}/{len(good_matches)} valid matches ({inlier_ratio:.0%}).")
        return H_matrix, num_inliers, inlier_ratio, low_confidence_match

    def _load_and_retarget_json_payload(self, original_json_path, new_img_path, h2, w2):
        """Loads the source JSON and retargets its image metadata onto
        the new photo."""
        with open(original_json_path, 'r', encoding='utf-8') as f:
            json_payload = json.load(f)
        json_payload["imagePath"] = os.path.basename(new_img_path)
        json_payload["imageHeight"] = int(h2)
        json_payload["imageWidth"] = int(w2)
        with open(new_img_path, "rb") as b64_file:
            json_payload["imageData"] = base64.b64encode(b64_file.read()).decode('utf-8')
        return json_payload

    def _is_crack_shape_for_warp(self, shape):
        """Same label/shape_type check used for the plausibility guard
        below -- a crack has a comparable single "span" to check."""
        return (shape.get("label") in ("crack", "crepa")) or (shape.get("shape_type") in ("linestrip", "linestring"))

    def _warp_shape_points(self, old_points, H_matrix, w2, h2):
        """Perspective-warps a shape's points and clamps them to the
        new image's bounds."""
        new_points = []
        if old_points:
            pts_array = np.array([old_points], dtype=np.float32)
            warped_pts = cv2.perspectiveTransform(pts_array, H_matrix)
            squeezed_pts = np.squeeze(warped_pts, axis=0)
            if squeezed_pts.ndim == 1:
                squeezed_pts = np.array([squeezed_pts])
            for pt in squeezed_pts:
                clamped_x = max(0.0, min(float(pt[0]), float(w2 - 1)))
                clamped_y = max(0.0, min(float(pt[1]), float(h2 - 1)))
                new_points.append([clamped_x, clamped_y])
        return new_points

    def _is_crack_span_implausible(self, old_points, new_points, is_crack_shape, min_ratio, max_ratio, scale=1.0):
        """Flags a crack whose warped length no longer plausibly matches its original -- a sign of a locally bad
        homography. scale = how much the alignment itself enlarges lengths there (v1.0.7: photos at other distances)."""
        if not (is_crack_shape and len(old_points) >= 2 and len(new_points) >= 2):
            return False
        old_span = ((old_points[-1][0] - old_points[0][0]) ** 2 + (old_points[-1][1] - old_points[0][1]) ** 2) ** 0.5
        new_span = ((new_points[-1][0] - new_points[0][0]) ** 2 + (new_points[-1][1] - new_points[0][1]) ** 2) ** 0.5
        if old_span <= 1e-6:
            return False
        if new_span <= 1e-6:
            return True
        span_ratio = new_span / (old_span * max(scale, 1e-6))
        return not (min_ratio <= span_ratio <= max_ratio)

    def _project_one_shape(self, shape, H_matrix, w2, h2, min_ratio, max_ratio):
        """Warps one shape, checks crack-span plausibility, and (if
        plausible) finalizes it. Returns (shape_or_None, was_rejected)."""
        old_points = shape.get("points", [])
        if old_points and self._fraction_inside(old_points, H_matrix, w2, h2) < self.cfg.IMPORT_MIN_INSIDE_PHOTO:
            return None, False  # v1.0.7: (mostly) outside the target photo's view -- not clamped onto its border
        is_crack_shape = self._is_crack_shape_for_warp(shape)
        if is_crack_shape and len(old_points) >= 2:
            run = self._longest_inside_run(old_points, H_matrix, w2, h2)  # v1.0.7: cut where the crack leaves the view
            old_points = old_points[run[0]:run[1] + 1] if run else []
        new_points = self._warp_shape_points(old_points, H_matrix, w2, h2)
        scale = self._local_linear_scale(H_matrix, np.mean(np.float32(old_points), axis=0)) if len(old_points) >= 2 else 1.0
        implausible = self._is_crack_span_implausible(old_points, new_points, is_crack_shape, min_ratio, max_ratio, scale)
        if len(new_points) >= 2 and not implausible:
            shape["points"] = new_points
            if is_crack_shape and len(old_points) >= 2:
                shape["orig_points"] = [[float(pt[0]), float(pt[1])] for pt in old_points]
            shape.pop("width_segments", None)
            return shape, False
        return None, implausible

    def _project_all_shapes(self, shapes, H_matrix, w2, h2):
        """Projects every shape in the source JSON onto the new photo.
        Returns (projected_shapes, n_rejected_implausible)."""
        PLAUSIBLE_MIN_RATIO, PLAUSIBLE_MAX_RATIO = 0.30, 3.0
        projected_shapes = []
        n_rejected_implausible = 0
        for shape in shapes:
            if self._is_ignore_shape(shape):
                continue  # occluders differ from photo to photo: never projected
            result, implausible = self._project_one_shape(shape, H_matrix, w2, h2, PLAUSIBLE_MIN_RATIO, PLAUSIBLE_MAX_RATIO)
            if implausible:
                n_rejected_implausible += 1
            if result is not None:
                projected_shapes.append(result)
        return projected_shapes, n_rejected_implausible

    def _collect_current_session_shapes(self):
        """Builds shape dicts for cracks/detachments drawn in THIS
        session (not imported), to append alongside the projected ones."""
        current_workspace_shapes = []
        for f in self.cfg.saved_cracks:
            if f.get('active', True) and f.get('session_id') == 'current' and 'path' in f:
                cw_entry = {"label": "crack", "points": [[float(pt[0]), float(pt[1])] for pt in f['path']], "group_id": None, "shape_type": "linestrip", "flags": {}}
                if self._is_manual_uncertain(f):
                    cw_entry["flags"] = {"uncertain": True, "uncertain_manual": True}
                if f.get('width_segments'):
                    cw_entry["width_segments"] = f['width_segments']
                current_workspace_shapes.append(cw_entry)
        for d in self.cfg.saved_detachments:
            if d.get('active', True) and d.get('session_id') == 'current' and 'path' in d:
                current_workspace_shapes.append({"label": "detachment", "points": [[float(pt[0]), float(pt[1])] for pt in d['path']], "group_id": None, "shape_type": "polygon", "flags": {}})
        # Ignore regions all belong to this photo, so the import keeps every one of them.
        return current_workspace_shapes + self._build_ignore_shapes()

    def _report_warp_outcome(self, output_json_path, n_rejected_implausible, num_inliers, n_good_matches):
        """Shows the WARP SYNC banner with the match quality; any implausible-crack rejections get their own warning."""
        print(f"[SUCCESS] Sequential alignment completed for: {os.path.basename(output_json_path)} "
              f"({num_inliers}/{n_good_matches} matches)")
        portion = ", building portion" if self.cfg.portion_state["rect"] is not None else ""
        self.cfg.warp_banner_message = f"WARP SYNC: aligned ({num_inliers}/{n_good_matches} matches{portion})"
        self.cfg.warp_jitter_triggered = True
        if n_rejected_implausible > 0:
            crack_word = "cracks" if n_rejected_implausible > 1 else "crack"
            self._signal_import_warning(
                f"IMPORT: {n_rejected_implausible} {crack_word} discarded (implausible projection) -- "
                f"retrace them by hand, or try again with a different source photo."
            )
            print(f"[WARP PLAUSIBILITY] {n_rejected_implausible} crack(s) discarded: the projection altered "
                  f"their length beyond plausible limits (likely an imprecise local homography in that area).")
        else:
            self.cfg.import_warning_triggered = False

    def _align_source_to_target(self, img1, img2, source_shapes):
        """SIFT + homography from the source photo (around its shapes) to the target photo.
        Returns (H_matrix, num_inliers, n_good_matches), or None after signaling why it failed."""
        src_mask = self._build_warp_source_mask(img1.shape, source_shapes)
        src_features = self._detect_warp_sift(img1, src_mask)
        # v1.0.7 Building portion: target features only inside the window, when one is set.
        sift_result = self._find_good_sift_matches(img1, img2, src_mask, self._portion_target_mask(img2.shape),
                                                   src_features=src_features)
        if sift_result is None:
            self._signal_import_warning("IMPORT FAILED: no recognizable detail in the images for alignment.")
            return None
        kp1, kp2, good_matches = sift_result
        if len(good_matches) < 8:
            self._signal_import_warning("IMPORT FAILED: view too different from the previous photo, not enough matches.")
            return None
        homography_result = self._compute_warp_homography(kp1, kp2, good_matches)
        if homography_result is None:
            self._signal_import_warning("IMPORT FAILED: view too different from the previous photo, alignment impossible.")
            return None
        H_matrix, num_inliers, inlier_ratio, low_confidence_match = homography_result
        # v1.0.7: unless the first alignment is already clearly good, the target is re-seen from the source
        # viewpoint (in memory only) and matched again.
        if low_confidence_match or inlier_ratio < self.cfg.WARP_PREWARP_SKIP_ABOVE_RATIO:
            refined = self._refine_alignment_by_prewarp(img1, img2, src_mask, H_matrix, src_features)
            if refined is not None:
                return refined
        if low_confidence_match:
            self._signal_import_warning(
                f"IMPORT NOT PERFORMED: unreliable alignment ({num_inliers}/{len(good_matches)} matches) -- "
                f"trace by hand or use a closer source photo.")
            return None
        return H_matrix, num_inliers, len(good_matches)

    def warp_and_adapt_json_to_new_image(self, base_img_path, new_img_path, original_json_path, output_json_path):
        """Uses robust SIFT matching and precise perspective
        transformation to project shapes."""
        try:
            self.cfg.warp_jitter_triggered = False
            self.cfg.banner_first_seen.pop('warp_jitter_triggered', None)
            images = self._read_grayscale_and_color(base_img_path, new_img_path)
            if images is None:
                self._signal_import_warning("IMPORT FAILED: previous or current image is unreadable.")
                return False
            img1, img2_original, img2 = images
            h2, w2 = img2_original.shape[:2]

            json_payload = self._load_and_retarget_json_payload(original_json_path, new_img_path, h2, w2)
            alignment = self._align_source_to_target(img1, img2, json_payload.get("shapes", []))
            if alignment is None:
                return False
            H_matrix, num_inliers, n_good_matches = alignment

            projected_shapes, n_rejected_implausible = self._project_all_shapes(json_payload.get("shapes", []), H_matrix, w2, h2)
            projected_shapes, n_outside = self._keep_shapes_in_portion(projected_shapes, w2, h2)
            if self.cfg.portion_state["rect"] is not None:
                print(f"[BUILDING PORTION] Import limited to the window: {len(projected_shapes)} shape(s) kept, "
                      f"{n_outside} outside it left out.")
            json_payload["shapes"] = projected_shapes + self._collect_current_session_shapes()
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(json_payload, f, ensure_ascii=False, indent=2)

            self._report_warp_outcome(output_json_path, n_rejected_implausible, num_inliers, n_good_matches)
            return True
        except Exception as error_msg:
            print(f"[WARP RUNTIME ERROR] Projection interrupted: {error_msg}")
            self._signal_import_warning(f"IMPORT FAILED: error during projection ({error_msg}).")
            return False

    def _move_current_json_to_archive(self, processed_folder):
        """Safe move of the current JSON into 'JSON files', if it was written anywhere else."""
        if self.cfg.JSON_OUTPUT_PATH and os.path.exists(self.cfg.JSON_OUTPUT_PATH):
            json_dest = os.path.join(processed_folder, os.path.basename(self.cfg.JSON_OUTPUT_PATH))
            if os.path.abspath(json_dest) == os.path.abspath(self.cfg.JSON_OUTPUT_PATH):
                return
            try:
                shutil.move(self.cfg.JSON_OUTPUT_PATH, json_dest)
                print(f"[ARCHIVE SUCCESS] Session JSON archived: {os.path.basename(json_dest)}")
                self.cfg.JSON_OUTPUT_PATH = json_dest
            except Exception as e:
                print(f"[ARCHIVE WARNING] Error while moving the JSON: {e}")

    def archive_current_session_to_processed(self):
        """Since v1.0.5 the photo stays in 'Images': only makes sure its JSON ends up in 'JSON files'."""
        if self.cfg.CURRENT_IMAGE_PATH is None:
            return
        processed_folder = self._json_folder()
        os.makedirs(processed_folder, exist_ok=True)
        self._move_current_json_to_archive(processed_folder)

    def _parse_one_width_segment(self, seg):
        """Parses one width_segments entry defensively. None if the required i0/i1 fields are missing/invalid."""
        try:
            seg_entry = {
                'i0': int(seg['i0']), 'i1': int(seg['i1']), 'width_px': int(seg.get('width_px', 0))
            }
        except (KeyError, TypeError, ValueError):
            return None
        # margin_left_px/margin_right_px: absent on older files, defaulting to 0.
        try:
            seg_entry['margin_left_px'] = int(seg.get('margin_left_px', 0) or 0)
        except (TypeError, ValueError):
            seg_entry['margin_left_px'] = 0
        try:
            seg_entry['margin_right_px'] = int(seg.get('margin_right_px', 0) or 0)
        except (TypeError, ValueError):
            seg_entry['margin_right_px'] = 0
        fill_raw = seg.get('fill')
        if fill_raw:
            fill_clean = []
            for row in fill_raw:
                try:
                    fill_clean.append([int(row[0]), int(row[1]), int(row[2])])
                except (TypeError, ValueError, IndexError):
                    continue
            if fill_clean:
                seg_entry['fill'] = fill_clean
        return seg_entry

    def _load_width_segments(self, shape):
        """Restores every valid per-tract width override recorded by
        [A] (see width_edit_state/CRACK_MASK_DILATION_PX in config.py)."""
        width_segments = []
        for seg in (shape.get("width_segments") or []):
            seg_entry = self._parse_one_width_segment(seg)
            if seg_entry is not None:
                width_segments.append(seg_entry)
        return width_segments

    def _build_loaded_crack(self, shape, points):
        """Rebuilds one crack dict from its saved JSON shape."""
        # 'orig_points' (see warp_and_adapt_json_to_new_image) carries the
        # crack's original, unwarped shape, kept only so [V] can re-fit it.
        orig_pts_raw = shape.get("orig_points")
        orig_path = [(int(pt[0]), int(pt[1])) for pt in orig_pts_raw] if orig_pts_raw and len(orig_pts_raw) >= 2 else None
        width_segments = self._load_width_segments(shape)
        crack = {'start': points[0], 'end': points[-1], 'path': points, 'active': True,
                 'session_id': 'imported', 'orig_path': orig_path, 'width_segments': width_segments}
        links = self._load_links(shape)
        if links:
            crack['links'] = links
        if (shape.get("flags") or {}).get("uncertain_manual"):
            crack['uncertain_manual'] = True   # v1.1.0: marked uncertain by the operator
        self._load_branch_group(shape, crack)   # v1.5.0 [Merge crack branches]
        if shape.get("source"):   # v2.0.0: "sam" = found by [SAM auto-segment]
            crack['source'] = str(shape["source"])
            if shape.get("sam_mean_prob") is not None:
                crack['sam_mean_prob'] = shape["sam_mean_prob"]
        return crack

    @staticmethod
    def _load_branch_group(shape, crack):
        """v1.5.0: a crack saved as main crack or branch keeps its group (the shape's group_id)."""
        flags = shape.get("flags") or {}
        gid = shape.get("group_id")
        if gid is None or not (flags.get("branch_main") or flags.get("branch")):
            return
        try:
            crack['crack_group'] = int(gid)
        except (TypeError, ValueError):
            return
        crack['branch_main' if flags.get("branch_main") else 'branch'] = True

    @staticmethod
    def _load_links(shape):
        """Restores the LINK records ([3]) saved on a crack shape, skipping malformed ones."""
        links = []
        for lk in shape.get("links") or []:
            try:
                links.append({"from": [int(lk["from"][0]), int(lk["from"][1])],
                              "to": [int(lk["to"][0]), int(lk["to"][1])],
                              "method": str(lk.get("method", "straight"))})
            except (KeyError, TypeError, ValueError, IndexError):
                continue
        return links

    def _build_loaded_detachment(self, points):
        """Rebuilds one detachment dict from its saved JSON shape."""
        return {'start': points[0], 'nodes': points, 'path': points, 'active': True, 'session_id': 'imported'}

    def _load_one_shape(self, shape, loaded_cracks, loaded_detachments, loaded_ignores=None):
        """Parses one JSON shape and appends it to the right list,
        based on its label/shape_type."""
        label = shape.get("label", "")
        shape_type = shape.get("shape_type", "")
        points = [(int(pt[0]), int(pt[1])) for pt in shape.get("points", [])]
        if not points or len(points) < 2:
            return
        if self._is_ignore_shape(shape):
            if loaded_ignores is not None and len(points) >= 3:
                loaded_ignores.append(self._build_loaded_ignore(points, shape.get("flags")))
        elif label in ["crack", "crepa"] or shape_type in ["linestrip", "linestring"]:
            loaded_cracks.append(self._build_loaded_crack(shape, points))
        elif label in ["detachment", "distacco"] or shape_type == "polygon":
            loaded_detachments.append(self._build_loaded_detachment(points))

    def load_labelme_format(self):
        """Initializes dataset elements from JSON structures rapidly using saved nodes."""
        if not os.path.exists(self.cfg.JSON_OUTPUT_PATH):
            return
        try:
            with open(self.cfg.JSON_OUTPUT_PATH, 'r', encoding='utf-8') as f:
                labelme_data = json.load(f)

            self.cfg.PIXEL_TO_CM_SCALE = labelme_data.get("pixel_to_cm_scale", 0.05)
            loaded_cracks, loaded_detachments, loaded_ignores = [], [], []
            self.cfg.action_history.clear()
            self.cfg.redo_history.clear()

            for shape in labelme_data.get("shapes", []):
                self._load_one_shape(shape, loaded_cracks, loaded_detachments, loaded_ignores)

            self.cfg.saved_cracks = loaded_cracks
            self.cfg.saved_detachments = loaded_detachments
            self.cfg.saved_ignores = loaded_ignores
            self.recalculate_masks()
            self.mark_annotations_saved()
            print(f"[SUCCESS] Fast load restored: {len(self.cfg.saved_cracks)} cracks aligned.")
        except Exception as e:
            print(f"[IO ERROR] Rapid pre-load extraction aborted: {e}", file=sys.stderr)

    def _extract_building_code_from_filename(self, curr_filename):
        """Isolates the building tag (e.g. "BLDG001") from a filename's __TAG suffix. None if there's no tag or it can't be parsed."""
        if "__" not in curr_filename:
            print("[AUTO-ALIGN] The current image has no building code assigned. Waiting for the operator.")
            self._signal_import_warning("IMPORT NOT PERFORMED: no building code assigned (assign one with [B]).")
            return None
        try:
            bldg_part = curr_filename.split("__")[-1]
            curr_bldg_code = os.path.splitext(bldg_part)[0]
            if curr_bldg_code.endswith("-seg"):
                curr_bldg_code = curr_bldg_code[:-4]
            return curr_bldg_code
        except Exception:
            return None

    def _locate_associated_image(self, processed_folder, j_file, orig_img_name):
        """Finds a saved JSON's photo in 'Images' -- by its recorded imagePath first, then by guessing common extensions."""
        images_folder = self._images_folder()
        if orig_img_name:
            img_path_check = os.path.join(images_folder, orig_img_name)
            if os.path.exists(img_path_check):
                return img_path_check
        candidate_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        for ext in candidate_extensions:
            img_name_fallback = j_file.replace('.json', ext)
            img_path_check = os.path.join(images_folder, img_name_fallback)
            if os.path.exists(img_path_check):
                return img_path_check
        return None

    def _score_one_candidate_session(self, processed_folder, j_file, curr_bldg_code):
        """Scores one archived JSON as a candidate previous session, or None if it doesn't belong to this group or can't be matched to a photo."""
        if f"__{curr_bldg_code}" not in j_file:
            return None
        j_path = os.path.join(processed_folder, j_file)
        try:
            with open(j_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            score = len(meta.get("shapes", []))
            img_ref_path = self._locate_associated_image(processed_folder, j_file, meta.get("imagePath", ""))
            if img_ref_path is None:
                return None
            return score, j_path, img_ref_path
        except Exception:
            return None

    def _find_best_matching_session(self, processed_folder, curr_bldg_code):
        """Scans every archived JSON for the same building group,
        keeping the one with the most shapes."""
        best_json_path, best_score, best_image_name = None, -1, None
        json_files = [f for f in os.listdir(processed_folder) if f.lower().endswith('.json')]
        for j_file in json_files:
            result = self._score_one_candidate_session(processed_folder, j_file, curr_bldg_code)
            if result is not None:
                score, j_path, img_ref_path = result
                if score > best_score:
                    best_score, best_json_path, best_image_name = score, j_path, img_ref_path
        return best_json_path, best_score, best_image_name

    def _apply_best_previous_session(self, curr_bldg_code, best_score, best_image_name, best_json_path):
        """Projects the best-matching previous session's fractures
        onto the current photo. Returns True on success."""
        print(f"\n[AUTO-ALIGN] Found a previous session for BUILDING [{curr_bldg_code}] ({best_score} fractures).")
        success = self.warp_and_adapt_json_to_new_image(
            best_image_name, self.cfg.CURRENT_IMAGE_PATH, best_json_path, self.cfg.JSON_OUTPUT_PATH
        )
        if success:
            self.load_labelme_format()
            self.cfg.warp_jitter_triggered = True
            print("[AUTO-ALIGN SUCCESS] Fractures successfully projected onto the new image.")
            return True
        return False

    def auto_import_best_previous_session(self):
        """ Searches 'JSON files' for sessions sharing the same
        building code (__CODE) as the current image, and imports the best one.
        """
        processed_folder = self._json_folder()
        if not os.path.exists(processed_folder):
            return False

        curr_filename = os.path.basename(self.cfg.CURRENT_IMAGE_PATH)
        curr_bldg_code = self._extract_building_code_from_filename(curr_filename)
        if curr_bldg_code is None:
            return False

        best_json_path, best_score, best_image_name = self._find_best_matching_session(processed_folder, curr_bldg_code)

        # Runs the projection only if there's a valid match for the same
        # building with saved geometries.
        if best_json_path and best_score > 0:
            return self._apply_best_previous_session(curr_bldg_code, best_score, best_image_name, best_json_path)
        else:
            print(f"[AUTO-ALIGN] No previous data found for building [{curr_bldg_code}]. Blank canvas.")
            self._signal_import_warning(f"IMPORT NOT PERFORMED: no previous session found for group [{curr_bldg_code}].")
            return False

# SIFT feature cache: avoids re-analyzing the same representative photo
# (or re-extracting the target photo's own features) once per candidate group.

    def _resolve_sift_cache_key(self, img_path, max_dim):
        """Builds the (absolute path, mtime, max_dim) cache key. None
        if the file can't be stat'd."""
        try:
            abs_path = os.path.abspath(img_path)
            mtime = os.path.getmtime(abs_path)
        except OSError:
            return None
        return abs_path, mtime, max_dim

    def _downscale_for_sift(self, img, max_dim):
        """Downscales an image so its longer side is at most max_dim
        pixels, if it isn't already."""
        h, w = img.shape[:2]
        longer_side = max(h, w)
        if longer_side > max_dim:
            scale = max_dim / float(longer_side)
            return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                               interpolation=cv2.INTER_AREA)
        return img

    def _compute_sift_features(self, abs_path, max_dim):
        """Reads, downscales, and runs SIFT on one image. Returns (keypoints, descriptors), or None if the image is unreadable."""
        img = cv2.imread(abs_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        img = self._downscale_for_sift(img, max_dim)
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.015, edgeThreshold=12)
        return sift.detectAndCompute(img, None)

    def _get_cached_sift_features(self, img_path, max_dim=None):
        """Returns (keypoints, descriptors) for img_path, downscaled to at most max_dim pixels and cached by (path, mtime, max_dim). Returns (None, None) if the image can't be read.
        """
        if max_dim is None:
            max_dim = self.cfg.AUTO_GROUP_SIFT_MAX_DIM
        cache_key = self._resolve_sift_cache_key(img_path, max_dim)
        if cache_key is None:
            return None, None
        cached = self.cfg._SIFT_FEATURE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        result = self._compute_sift_features(cache_key[0], max_dim)
        if result is None:
            return None, None
        kp, des = result

        # Bounded by the number of DISTINCT (path, mtime) photos actually
        # touched during this run -- not unbounded growth within one execution.
        self.cfg._SIFT_FEATURE_CACHE[cache_key] = (kp, des)
        return kp, des

    def _resolve_progress_banner_window_size(self):
        """Same window-size resolution render_scene() uses, so this banner always fills the real window like every other frame."""
        window_rect = cv2.getWindowImageRect("Crack Detector Workspace")
        if window_rect is not None and len(window_rect) >= 4:
            _, _, w_win, h_win = window_rect
            if w_win <= 100 or h_win <= 100:
                return 1200, 900
            return w_win, h_win
        return 1200, 900

    def _draw_progress_banner_text(self, canvas, current_idx, total, group_label, w_win, h_win):
        """Draws the three status lines, scaled to the canvas size."""
        font_scale = max(0.45, min(1.4, h_win / 900.0))
        margin_x = max(20, int(w_win * 0.025))
        line_y = [int(h_win * 0.40), int(h_win * 0.47), int(h_win * 0.54)]

        cv2.putText(canvas, "Automatic building-group analysis in progress...",
                    (margin_x, line_y[0]), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
        detail = f"Comparing {current_idx} of {total} already-known groups"
        if group_label:
            detail += f" ({group_label})"
        cv2.putText(canvas, detail, (margin_x, line_y[1]), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Please wait, the window is not frozen.", (margin_x, line_y[2]),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.78, (150, 220, 150), 1, cv2.LINE_AA)

    def _show_auto_group_progress_banner(self, current_idx, total, group_label=None):
        """Paints a 'please wait' frame, sized to the real window, while auto_assign_building_group_by_similarity() works through its comparison loop, and pumps the display so the OS doesn't mark it unresponsive.
        """
        try:
            w_win, h_win = self._resolve_progress_banner_window_size()
            canvas = np.zeros((h_win, w_win, 3), dtype=np.uint8)
            canvas[:] = (40, 40, 40)
            self._draw_progress_banner_text(canvas, current_idx, total, group_label, w_win, h_win)
            self._display_frame("Crack Detector Workspace", canvas)
            self._wait_key(1)
        except Exception:
            pass

    def _find_good_sift_matches_for_similarity(self, des_a, des_b):
        """FLANN-matches two descriptor sets, keeping matches passing the Lowe ratio test. None if the FLANN match fails."""
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=100)
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
        try:
            matches = matcher.knnMatch(des_a, des_b, k=2)
        except cv2.error:
            return None

        good_matches = []
        for m_match in matches:
            if len(m_match) == 2:
                m, n = m_match[0], m_match[1]
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        return good_matches

    def _compute_similarity_homography_inliers(self, kp_a, kp_b, good_matches):
        """RANSAC-fits a homography from the good matches. Returns
        (num_inliers, inlier_ratio), both 0 if the fit itself failed."""
        src_pts = np.float32([kp_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        H_matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 2.5, maxIters=2000, confidence=0.99)
        if H_matrix is None:
            return 0, 0.0
        num_inliers = int(np.sum(mask)) if mask is not None else 0
        inlier_ratio = num_inliers / max(1, len(good_matches))
        return num_inliers, inlier_ratio

    def _compute_image_similarity_score(self, img_path_a, img_path_b):
        """Compares two photos with SIFT+FLANN+RANSAC, returning {'good_matches', 'inliers', 'inlier_ratio'} describing how confidently they show the same structure. None if either image is unreadable.
        """
        kp_a, des_a = self._get_cached_sift_features(img_path_a)
        kp_b, des_b = self._get_cached_sift_features(img_path_b)
        if des_a is None or des_b is None:
            return None

        good_matches = self._find_good_sift_matches_for_similarity(des_a, des_b)
        if good_matches is None:
            return None

        if len(good_matches) < 4:
            # Not even enough points to attempt a homography (cv2.findHomography
            # needs at least 4 correspondences) -- clearly not the same photo.
            return {'good_matches': len(good_matches), 'inliers': 0, 'inlier_ratio': 0.0}

        num_inliers, inlier_ratio = self._compute_similarity_homography_inliers(kp_a, kp_b, good_matches)
        return {'good_matches': len(good_matches), 'inliers': num_inliers, 'inlier_ratio': inlier_ratio}

    def _parse_building_index_from_filename(self, fname, candidate_extensions):
        """Extracts the __BLDG index from a qualifying plain photo filename (not JSON, not a -seg overlay). None if it doesn't qualify."""
        if "__BLDG" not in fname:
            return None
        if not fname.lower().endswith(candidate_extensions):
            return None  # skip JSON/other non-image files carrying the same tag
        base_name_only, _ = os.path.splitext(fname)
        if base_name_only.endswith("-seg"):
            return None  # skip the saved colour overlay copy, keep the plain photo
        try:
            return int(base_name_only.split("__BLDG")[-1])
        except ValueError:
            return None

    def _scan_folder_for_building_groups(self, folder, groups, candidate_extensions):
        """Adds every new group found in one folder to `groups`, keeping the first representative image path found for each."""
        if not folder or not os.path.exists(folder):
            return
        for fname in os.listdir(folder):
            idx = self._parse_building_index_from_filename(fname, candidate_extensions)
            if idx is not None and idx not in groups:
                groups[idx] = os.path.join(folder, fname)

    def _list_existing_building_groups(self):
        """Scans IMAGE_FOLDER and 'Images' for photos tagged __BLDG, returning {group_index: representative_image_path}, one photo per distinct group.
        """
        candidate_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        groups = {}
        for folder in (self.cfg.IMAGE_FOLDER, self._images_folder()):
            self._scan_folder_for_building_groups(folder, groups, candidate_extensions)
        return groups

    def _find_best_matching_building_group(self, target_path, candidates):
        """Scores target_path against every existing group's photo, keeping the best confident match. None if nothing clears the threshold."""
        total_candidates = len(candidates)
        best_idx, best_inliers, best_matches_info = None, -1, None
        for i, (idx, rep_path) in enumerate(candidates.items(), start=1):
            if os.path.abspath(rep_path) == os.path.abspath(target_path):
                continue
            # See _show_auto_group_progress_banner() (05/09/2026, trentunesima
            # consegna): keeps the window visibly alive during this loop.
            self._show_auto_group_progress_banner(i, total_candidates, f"BLDG{idx:03d}")
            score = self._compute_image_similarity_score(rep_path, target_path)
            if score is None:
                continue
            if score['good_matches'] < self.cfg.BUILDING_GROUP_MATCH_MIN_GOOD_MATCHES:
                continue
            if score['inliers'] < self.cfg.BUILDING_GROUP_MATCH_MIN_INLIERS or score['inlier_ratio'] < self.cfg.BUILDING_GROUP_MATCH_MIN_INLIER_RATIO:
                continue
            if score['inliers'] > best_inliers:
                best_idx, best_inliers, best_matches_info = idx, score['inliers'], score
        return best_idx, best_inliers, best_matches_info

    def _assign_to_existing_group(self, best_idx, best_matches_info):
        """Tags the current photo with an already-known building
        group's code."""
        if self._apply_building_tag_to_current_file(best_idx):
            self.cfg.CURRENT_BUILDING_INDEX = max(best_idx, self.cfg.CURRENT_BUILDING_INDEX or 0)
            print(f"[AUTO-GROUP] Similar photo found (same structure, different perspective): "
                  f"assigned to the existing group BLDG{best_idx:03d} "
                  f"({best_matches_info['inliers']}/{best_matches_info['good_matches']} valid matches).")
        else:
            print(f"[AUTO-GROUP ERROR] Match found with BLDG{best_idx:03d} but renaming the file failed.")

    def _create_new_building_group(self, candidates):
        """No existing group matched confidently enough -- creates a new one, numbered one past the highest existing index."""
        existing_max = max(candidates.keys()) if candidates else 0
        next_index = max(existing_max, self.cfg.CURRENT_BUILDING_INDEX or 0) + 1
        if self._apply_building_tag_to_current_file(next_index):
            self.cfg.CURRENT_BUILDING_INDEX = next_index
            print(f"[AUTO-GROUP] No similar photo found among the {len(candidates)} already-known groups: "
                  f"created new group BLDG{next_index:03d}.")
        else:
            print(f"[AUTO-GROUP ERROR] Could not create/apply the new group BLDG{next_index:03d}.")

    def auto_assign_building_group_by_similarity(self, target_path):
        """Called automatically for every freshly opened (untagged) photo: compares it via SIFT+homography against one representative photo per known building group, tagging it with the best match or creating a new group.
        """
        if self.cfg.CURRENT_IMAGE_PATH is None or not os.path.exists(self.cfg.CURRENT_IMAGE_PATH):
            return
        if "__BLDG" in os.path.basename(self.cfg.CURRENT_IMAGE_PATH):
            return  # already tagged (e.g. re-opened mid-session) -- nothing to do

        candidates = self._list_existing_building_groups()
        best_idx, best_inliers, best_matches_info = self._find_best_matching_building_group(target_path, candidates)

        if best_idx is not None:
            self._assign_to_existing_group(best_idx, best_matches_info)
            return

        self._create_new_building_group(candidates)


    def _load_current_image_bytes_and_decode(self, target_path):
        """Sets the session's path bookkeeping, reads and decodes the image; raises if OpenCV can't read the file."""
        self.cfg.CURRENT_IMAGE_PATH = target_path
        if target_path not in self.cfg.historical_processed_queue:
            self.cfg.historical_processed_queue.append(target_path)

        base_name = os.path.basename(self.cfg.CURRENT_IMAGE_PATH)
        img_name, img_ext = os.path.splitext(base_name)
        self.cfg.JSON_OUTPUT_PATH = os.path.join(self.cfg.OUTPUT_FOLDER, f"{img_name}.json")
        self.cfg.EXPORT_IMAGE_PATH = self._segmented_output_path("-seg", img_ext)

        with open(self.cfg.CURRENT_IMAGE_PATH, "rb") as _raw_file:
            self.cfg.CURRENT_IMAGE_RAW_BYTES = _raw_file.read()
        self.cfg.img_original = cv2.imdecode(np.frombuffer(self.cfg.CURRENT_IMAGE_RAW_BYTES, dtype=np.uint8), cv2.IMREAD_COLOR)
        if self.cfg.img_original is None:
            raise ValueError(f"OpenCV failed loading file target: {self.cfg.CURRENT_IMAGE_PATH}")
        self.cfg.H_img, self.cfg.W_img, _ = self.cfg.img_original.shape

    def _reset_zoom_state(self):
        self.cfg.zoom_factor = 1.0
        self.cfg.zoom_center = [int(self.cfg.W_img // 2), int(self.cfg.H_img // 2)]
        self.cfg.zoom_box = [0, 0, self.cfg.W_img, self.cfg.H_img]

    def _reset_session_editing_state(self):
        """Clears every in-progress interaction/editing state for a fresh image."""
        self.cfg.saved_cracks, self.cfg.saved_detachments = [], []
        self.cfg.saved_ignores = []
        self.cfg.action_history, self.cfg.redo_history = [], []
        self.cfg.temp_start, self.cfg.temp_path, self.cfg.temp_nodes = None, [], []
        self.cfg.translate_state["active"], self.cfg.translate_state["start"], self.cfg.translate_state["idx"] = False, None, None
        self.cfg.width_edit_state["active"] = False
        self.cfg.width_edit_state["pending_crack_idx"] = None
        self.cfg.width_edit_state["pending_i0"] = None
        self.cfg.width_edit_state["focused_crack_idx"] = None
        self.cfg.width_edit_state["focused_seg_idx"] = None
        self.cfg.manual_group_entry_state["active"] = False
        self.cfg.manual_group_entry_state["buffer"] = ""
        self._reset_cut_join_state()
        self.cfg.cut_exclusions = []
        self.cfg.PIXEL_TO_CM_SCALE = 0.05
        self.cfg.calib_start, self.cfg.calibration_mode = None, False

    def _compute_binary_and_skeleton_masks(self):
        """Rebuilds the adaptive-threshold binary mask and its skeleton
        for the new image, plus fresh (empty) visual overlay masks."""
        gray = cv2.cvtColor(self.cfg.img_original, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        self.cfg.binary_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
        self.cfg.skeleton_mask = (skeletonize(self.cfg.binary_mask > 0) * 255).astype(np.uint8)
        self.cfg.blue_visual_mask = np.zeros((self.cfg.H_img, self.cfg.W_img), dtype=np.uint8)
        self.cfg.green_visual_mask = np.zeros((self.cfg.H_img, self.cfg.W_img), dtype=np.uint8)

    def _build_display_background(self):
        """Builds the background image render_scene() paints onto -- contrast-enhanced (CLAHE) if enabled, otherwise the plain original."""
        if self.cfg.CONTRAST_ENHANCEMENT:
            lab = cv2.cvtColor(self.cfg.img_original, cv2.COLOR_BGR2LAB)
            l, a, b_ch = cv2.split(lab)
            cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
            self.cfg.img_background = cv2.cvtColor(cv2.merge((cl, a, b_ch)), cv2.COLOR_LAB2BGR)
        else:
            self.cfg.img_background = self.cfg.img_original.copy()

    def _load_or_initialize_shapes_for_mode(self):
        """Mode 2: loads the existing JSON. Mode 1: starts blank and
        auto-assigns a building group by photo similarity."""
        if self.cfg.modalita_scelta == "2":
            self.load_labelme_format()
        else:
            print("[INFO] Blank canvas initialized. Press 'W' (or 'L') to project/align previous fractures.")
            self.auto_assign_building_group_by_similarity(self.cfg.CURRENT_IMAGE_PATH)

    def initialize_image_session(self, target_path, mode="1"):
        """Resets core memory allocations and binds new image matrix arrays to canvas workspace.
        Importing previous fractures is now EXCLUSIVELY manual."""
        self.cfg.SESSION_MODE = str(mode)
        self._load_current_image_bytes_and_decode(target_path)
        self._reset_zoom_state()
        self._reset_session_editing_state()
        self._reset_inspection_tools_for_new_image()
        self._reset_crack_labels_for_new_image()
        self._reset_crack_extremes_for_new_image()
        self._reset_alt_routes_for_new_image()
        self._reset_crack_filter()
        self._reset_building_portion()
        self._compute_binary_and_skeleton_masks()
        self._build_display_background()
        self._load_or_initialize_shapes_for_mode()
        self._resume_sam_accept_for_new_photo()   # v2.0.0: [SAM click to accept] stays on from photo to photo
        # NO AUTOMATIC LOADING HERE.
        # The operator decides when (and whether) to press W.

    def manual_trigger_auto_align(self):
        """Lets the operator manually load the fractures from the previous image
        of the same building by pressing the L key.
        """
        print("\n[MANUAL ALIGN] Starting alignment at the user's request...")
    
        # Calls the script's native SIFT function to look for previous sessions of the same BLDG
        try:
            # Note: make sure this is the exact name of your original SIFT function in the code
            self.auto_import_best_previous_session() 
            print("[MANUAL ALIGN SUCCESS] Alignment completed successfully.")
        except NameError:
            # If the function has a slightly different name in your original script, e.g. without '_import'
            try:
                self.auto_import_best_previous_session()
                print("[MANUAL ALIGN SUCCESS] Alignment completed successfully.")
            except Exception as e:
                print(f"[MANUAL ALIGN ERROR] Could not align: {e}")
        except Exception as e:
            print(f"[MANUAL ALIGN ERROR] Generic error during alignment: {e}")

    def _scroll_help_menu_if_open(self, key, key_clean):
        """[Up]/[Down] scroll the help guide's command list while it's open. Returns True if handled (caller should stop processing)."""
        if not self.cfg.show_help_menu:
            return False
        is_up = (key_clean == 82 or key == 82 or key == 0 or key == 63232)
        is_down = (key_clean == 84 or key == 84 or key == 1 or key == 63233)
        if not (is_up or is_down):
            return False
        self.cfg.help_scroll_offset = max(0, self.cfg.help_scroll_offset + (-1 if is_up else 1))
        self.refresh_zoom_viewport()
        return True

    def _toggle_help_menu(self):
        """[?]: shows/hides the on-screen command guide, always reopening
        scrolled to the top."""
        self.cfg.show_help_menu = not self.cfg.show_help_menu
        self.cfg.help_scroll_offset = 0
        self.refresh_zoom_viewport()

    def _reset_width_edit_focused_tract(self):
        """[Backspace]/[Delete]: while a width-edit tract is focused, removes just that one override. Returns True if a tract was focused (and thus handled here)."""
        if not (self.cfg.width_edit_state["active"] and self.cfg.width_edit_state["focused_crack_idx"] is not None):
            return False
        fc = self.cfg.width_edit_state["focused_crack_idx"]
        fs = self.cfg.width_edit_state["focused_seg_idx"]
        if 0 <= fc < len(self.cfg.saved_cracks):
            segs = self.cfg.saved_cracks[fc].get('width_segments', [])
            if fs is not None and 0 <= fs < len(segs):
                segs.pop(fs)
                print(" [WIDTH] Tract removed.")
        self.cfg.width_edit_state["focused_crack_idx"] = None
        self.cfg.width_edit_state["focused_seg_idx"] = None
        self.refresh_zoom_viewport()
        return True

    def _emergency_unlock(self):
        """[Backspace]/[Delete]: clears every in-progress interaction mode back to a clean slate -- the panic button for a "stuck" tool."""
        print("\n [EMERGENCY UNLOCK] Unlocking system and resetting temporary variables...")
        self._reset_translate_state()
        self._reset_width_edit_state()
        self._reset_cut_join_state()
        self.cfg.temp_start = None
        self.cfg.temp_path.clear()
        self.cfg.temp_nodes.clear()
        self.cfg.user_clicked_nodes.clear()
        self.cfg.calib_start = None
        self.cfg.calibration_mode = False
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _reset_translate_state(self):
        """Clears the [T] automatic-snap tool's in-progress state."""
        self.cfg.translate_state["active"], self.cfg.translate_state["start"], self.cfg.translate_state["idx"] = False, None, None

    def _reset_width_edit_state(self):
        """Clears the [A] crack-width tool's in-progress state."""
        self.cfg.width_edit_state["active"] = False
        self.cfg.width_edit_state["pending_crack_idx"] = None
        self.cfg.width_edit_state["pending_i0"] = None
        self.cfg.width_edit_state["focused_crack_idx"] = None
        self.cfg.width_edit_state["focused_seg_idx"] = None

    def _toggle_fullscreen(self):
        """[F]: toggles the real OpenCV window between fullscreen and its
        normal 1200x900 size."""
        self.cfg.is_fullscreen = not self.cfg.is_fullscreen
        if self.cfg.is_fullscreen:
            cv2.setWindowProperty("Crack Detector Workspace", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty("Crack Detector Workspace", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Crack Detector Workspace", 1200, 900)
        self.refresh_zoom_viewport()

    def _clear_all(self):
        """[X]: full reset of the canvas AND the exported JSON. Itself undoable: [U] restores everything cleared, [R] re-clears it."""
        self._reset_translate_state()
        self._reset_width_edit_state()
        backup = {'cracks': list(self.cfg.saved_cracks), 'detachments': list(self.cfg.saved_detachments),
                  'ignores': list(self.cfg.saved_ignores)}
        self.cfg.redo_history.clear()
        self.cfg.action_history.append(('clear_all', backup))
        self.cfg.saved_cracks.clear()
        self.cfg.saved_detachments.clear()
        self.cfg.saved_ignores.clear()
        self.cfg.temp_start, self.cfg.temp_path, self.cfg.temp_nodes = None, [], []
        self.cfg.user_clicked_nodes.clear()
        self.recalculate_masks()
        self.refresh_zoom_viewport()
        self._reset_json_shapes_on_disk()

    def _reset_json_shapes_on_disk(self):
        """[X]: empties the "shapes" list in the already-exported JSON too, so Clear All resets the file on disk, not just the canvas."""
        if not os.path.exists(self.cfg.JSON_OUTPUT_PATH):
            print(" [CLEAR ALL] Canvas cleared.")
            return
        try:
            with open(self.cfg.JSON_OUTPUT_PATH, 'r', encoding='utf-8') as f:
                labelme_data = json.load(f)
            labelme_data["shapes"] = []
            with open(self.cfg.JSON_OUTPUT_PATH, 'w', encoding='utf-8') as f:
                json.dump(labelme_data, f, ensure_ascii=False, indent=2)
            print(f" [CLEAR ALL] Canvas cleared and JSON reset.")
        except Exception as e:
            print(f" [CLEAR ERROR] Error: {e}")

    def _get_focused_width_segment(self):
        """Returns (segment_dict, crack_index) for the currently width-
        edit-focused tract, or (None, None) if nothing valid is focused."""
        fc = self.cfg.width_edit_state["focused_crack_idx"]
        fs = self.cfg.width_edit_state["focused_seg_idx"]
        if not (0 <= fc < len(self.cfg.saved_cracks)):
            return None, None
        segs = self.cfg.saved_cracks[fc].get('width_segments', [])
        if fs is None or not (0 <= fs < len(segs)):
            return None, None
        return segs[fs], fc

    def _adjust_fill_width(self, seg, fc, delta):
        """Refines an auto-filled tract's detected width by one pixel, signed since it's relative to the detected fill, not an absolute size."""
        if delta > 0:
            seg['width_px'] = min(self.cfg.WIDTH_EDIT_MAX_PX, seg['width_px'] + 1)
        else:
            seg['width_px'] = max(-self.cfg.WIDTH_EDIT_MAX_PX, seg['width_px'] - 1)
        print(f" [WIDTH] Crack tract #{fc}: refinement {seg['width_px']:+d}px "
              f"relative to the automatically detected fill.")

    def _adjust_legacy_width(self, seg, fc, delta):
        """Widens/narrows a legacy (non-fill) tract's symmetric dilation by
        one pixel per side, floored at zero."""
        if delta > 0:
            seg['width_px'] = min(self.cfg.WIDTH_EDIT_MAX_PX, seg['width_px'] + 1)
        else:
            seg['width_px'] = max(0, seg['width_px'] - 1)
        print(f" [WIDTH] Crack tract #{fc}: {seg['width_px']}px per side "
              f"(~{2 * seg['width_px'] + 1}px total).")

    def _width_edit_adjust_symmetric(self, delta):
        """[+]/[-] while a width-edit tract is focused: adjusts that
        tract's width by one pixel (delta=+1 widens, -1 narrows)."""
        seg, fc = self._get_focused_width_segment()
        if seg is not None:
            if seg.get('fill'):
                self._adjust_fill_width(seg, fc, delta)
            else:
                self._adjust_legacy_width(seg, fc, delta)
        self.refresh_zoom_viewport()

    def _apply_directional_width_margin(self, seg, is_widen_left, is_widen_right, is_narrow_left, is_narrow_right):
        """[ / { / ] / } while a tract is focused: nudges one side's margin
        by one pixel, independently of the other side."""
        seg['margin_left_px'] = int(seg.get('margin_left_px', 0) or 0)
        seg['margin_right_px'] = int(seg.get('margin_right_px', 0) or 0)
        if is_widen_left:
            seg['margin_left_px'] = min(self.cfg.WIDTH_EDIT_MAX_PX, seg['margin_left_px'] + 1)
        elif is_narrow_left:
            seg['margin_left_px'] = max(-self.cfg.WIDTH_EDIT_MAX_PX, seg['margin_left_px'] - 1)
        elif is_widen_right:
            seg['margin_right_px'] = min(self.cfg.WIDTH_EDIT_MAX_PX, seg['margin_right_px'] + 1)
        elif is_narrow_right:
            seg['margin_right_px'] = max(-self.cfg.WIDTH_EDIT_MAX_PX, seg['margin_right_px'] - 1)

    def _print_directional_width_status(self, fc, seg):
        print(f" [WIDTH] Crack tract #{fc}: per-side refinement -- "
              f"left ([ / {{) {seg['margin_left_px']:+d}px, "
              f"right (] / }}) {seg['margin_right_px']:+d}px "
              f"(in addition to [+]/[-]: {seg.get('width_px', 0):+d}px on both sides).")

    def _width_edit_adjust_directional(self, is_widen_left, is_widen_right, is_narrow_left, is_narrow_right):
        """[ / { / ] / } while a width-edit tract is focused: independent
        per-side refinement, on top of the symmetric [+]/[-] above."""
        seg, fc = self._get_focused_width_segment()
        if seg is not None:
            self._apply_directional_width_margin(seg, is_widen_left, is_widen_right, is_narrow_left, is_narrow_right)
            self._print_directional_width_status(fc, seg)
        self.refresh_zoom_viewport()

    def pan_view_by_fraction(self, fx, fy):
        """Pans a zoomed view by a fraction of its own width/height (trackpad / mouse wheel). False if not zoomed."""
        if self.cfg.zoom_factor <= 1.0:
            return False
        view_w = self.cfg.W_img / self.cfg.zoom_factor
        view_h = self.cfg.H_img / self.cfg.zoom_factor
        self.cfg.zoom_center = [int(self.cfg.zoom_center[0] + fx * view_w), int(self.cfg.zoom_center[1] + fy * view_h)]
        self.refresh_zoom_viewport()
        return True

    def _zoom_in(self):
        self.cfg.zoom_factor = min(10.0, self.cfg.zoom_factor + 0.5)
        self.refresh_zoom_viewport()

    def _zoom_out(self):
        self.cfg.zoom_factor = max(1.0, self.cfg.zoom_factor - 0.5)
        self.refresh_zoom_viewport()

    def _zoom_reset(self):
        self.cfg.zoom_factor = 1.0
        self.cfg.zoom_center = [int(self.cfg.W_img // 2), int(self.cfg.H_img // 2)]
        self.refresh_zoom_viewport()

    def _toggle_hud_size(self):
        self.cfg.hud_large_size = not self.cfg.hud_large_size
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _toggle_markers(self):
        self.cfg.show_markers = not self.cfg.show_markers
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _toggle_crack_overlay(self):
        """[N]: hides/shows just the blue crack fill, independent of [Space]/show_markers (endpoint markers and detachment outlines)."""
        self.cfg.show_crack_overlay = not self.cfg.show_crack_overlay
        stato = "visible" if self.cfg.show_crack_overlay else "hidden"
        print(f" [CRACK OVERLAY] Blue crack fill is now {stato}.")
        self.refresh_zoom_viewport()

    def _toggle_info_overlay(self):
        """[J]: shows/hides the FILE/Cracks Length/BUILDING status text --
        see show_info_overlay in config.py."""
        self.cfg.show_info_overlay = not self.cfg.show_info_overlay
        stato = "visible" if self.cfg.show_info_overlay else "hidden"
        print(f" [INFO OVERLAY] Status text is now {stato}.")
        self.refresh_zoom_viewport()

    def _select_crack_tool(self):
        """[C]: switches to the crack tool, cleanly leaving any in-progress T/A mode."""
        self._reset_translate_state()
        self._reset_width_edit_state()
        self._reset_cut_join_state()
        self.cfg.current_tool, self.cfg.temp_nodes, self.cfg.temp_path = 'crack', [], []

    def _select_detachment_tool(self):
        """[D]: switches to the detachment tool, same cleanup as [C]."""
        self._discard_in_progress_ignore()
        self._reset_translate_state()
        self._reset_width_edit_state()
        self._reset_cut_join_state()
        self.cfg.current_tool, self.cfg.temp_start = 'detachment', None

    def _toggle_save_seg_image(self):
        self.cfg.SAVE_SEG_IMAGE = not self.cfg.SAVE_SEG_IMAGE

    def _toggle_timer_pause(self):
        self.cfg.timer_is_paused = not self.cfg.timer_is_paused

    def _prompt_and_set_pixel_scale(self):
        val = self._prompt_pixel_scale(self.cfg.PIXEL_TO_CM_SCALE)
        if val is not None and val > 0:
            self.cfg.PIXEL_TO_CM_SCALE = val

    def _toggle_calibration_mode(self):
        self.cfg.calibration_mode = not self.cfg.calibration_mode
        self.cfg.calib_start, self.cfg.calib_current_mouse = None, None

    def _toggle_edit_mode(self):
        self.cfg.edit_mode = not self.cfg.edit_mode
        self._reset_cut_join_state()
        self.cfg.selected_edit_poly = None
        self.cfg.selected_edit_idx = None
        self.recalculate_masks()
        self.refresh_zoom_viewport()
    def _toggle_translate_mode(self):
        """[T]: toggles the automatic-snap tool on/off. Mutually exclusive with width-edit mode (KEY A): only one click-priority mode may be active at a time."""
        self.cfg.translate_state["active"] = not self.cfg.translate_state["active"]
        self.cfg.translate_state["start"] = None
        self.cfg.translate_state["idx"] = None

        if self.cfg.translate_state["active"]:
            # --- DISABLE OTHER OPEN MODES ---
            # Replace these names with your actual segmentation global variables!
            if 'segmentation_mode' in globals(): segmentation_mode = False
            if 'drawing_mode' in globals(): drawing_mode = False
            if 'current_poly_points' in globals(): current_poly_points = []  # Clears any leftover orange squares
            self._reset_width_edit_state()
            self._reset_cut_join_state()
            print(" [MODE] Automatic Snap Mode ACTIVE. Other modes disabled. Correct multiple points in sequence, press [T] again to exit.")
        else:
            print(" [MODE] Automatic Snap Mode disabled.")

    # --- CUT [1] / JOIN [2] crack tools -------------------------------------------------

    CUT_JOIN_PICK_TOLERANCE_WIN_PX = 15   # click tolerance, in window pixels
    LINK_PICK_TOLERANCE_WIN_PX = 25       # LINK only snaps to crack ends, so it can be more forgiving
    LINK_MAX_DETOUR = 2.0                 # an edge route longer than this x the straight gap is replaced by a straight bridge
    CRACK_TOOL_KEYS = {'cut': '1', 'join': '2', 'link': '3'}
    CUT_JOIN_MIN_PIECE_POINTS = 3          # shorter leftovers of a cut are dropped
    JOIN_BLOCK_RADIUS_PX = 3               # half-width of the corridor JOIN may not reuse

    def _reset_cut_join_state(self):
        self.cfg.crack_cut_join_state["mode"] = None
        self.cfg.crack_cut_join_state["first"] = None
        # v1.0.8: every tool that closes CUT/JOIN also closes the Eraser (one click-priority tool at a time).
        self._reset_eraser_state()

    def _toggle_cut_join_mode(self, mode):
        """[1] CUT / [2] JOIN / [3] LINK: two clicks on cracks. Pressing the same key again leaves the tool."""
        state = self.cfg.crack_cut_join_state
        state["mode"] = None if state["mode"] == mode else mode
        state["first"] = None
        if state["mode"] is None:
            print(f" [MODE] {mode.upper()} tool disabled.")
        else:
            self._reset_translate_state()
            self._reset_width_edit_state()
            self._reset_eraser_state()
            self.cfg.edit_mode = False
            self.cfg.current_tool = 'crack'
            self.cfg.temp_start = None
            self.cfg.temp_path.clear()
            if mode == 'cut':
                print(" [MODE] CUT tool: click the START and then the END of the crack part to remove. [1] to exit.")
            elif mode == 'link':
                print(" [MODE] LINK tool: click one crack, then the other (at an end or anywhere on the blue line) "
                      "to merge them into a single crack. [3] to exit.")
            else:
                print(" [MODE] JOIN tool: click two points -- on the same crack to re-route the part between them, "
                      "or the ends of two crack pieces to reconnect them along a new path. [2] to exit.")
        self.refresh_zoom_viewport()

    def _cut_join_pick_tolerance(self):
        """Click tolerance converted from window pixels to image pixels at the current zoom."""
        view_w = max(1, self.cfg.zoom_box[2] - self.cfg.zoom_box[0])
        return max(3.0, self.CUT_JOIN_PICK_TOLERANCE_WIN_PX * view_w / 1200.0)

    def _pick_active_crack_point(self, real_x, real_y):
        """(crack_idx, point_idx) of the nearest point on an ACTIVE crack within tolerance, else (None, None)."""
        best = (None, None, self._cut_join_pick_tolerance())
        for idx, f in enumerate(self.cfg.saved_cracks):
            if not f.get('active', True) or not f.get('path') or not self._crack_shown(f):
                continue
            pts = np.asarray(f['path'], dtype=np.float64)
            d = np.hypot(pts[:, 0] - real_x, pts[:, 1] - real_y)
            p_idx = int(np.argmin(d))
            if d[p_idx] <= best[2]:
                best = (idx, p_idx, float(d[p_idx]))
        return best[0], best[1]

    def _pick_crack_endpoint(self, real_x, real_y):
        """(crack_idx, point_idx) of the nearest START/END of an ACTIVE crack within tolerance, else (None, None)."""
        view_w = max(1, self.cfg.zoom_box[2] - self.cfg.zoom_box[0])
        best = (None, None, max(3.0, self.LINK_PICK_TOLERANCE_WIN_PX * view_w / 1200.0))
        for idx, f in enumerate(self.cfg.saved_cracks):
            path = f.get('path')
            if not f.get('active', True) or not path or len(path) < 2 or not self._crack_shown(f):
                continue
            for p_idx in (0, len(path) - 1):
                d = float(np.hypot(path[p_idx][0] - real_x, path[p_idx][1] - real_y))
                if d <= best[2]:
                    best = (idx, p_idx, d)
        return best[0], best[1]

    def _pick_link_point(self, real_x, real_y):
        """[3] LINK pick: a crack END within the forgiving end tolerance, else any point ON a crack line."""
        crack_idx, point_idx = self._pick_crack_endpoint(real_x, real_y)
        if crack_idx is None:
            crack_idx, point_idx = self._pick_active_crack_point(real_x, real_y)
        return crack_idx, point_idx

    def _apply_crack_tool(self, mode, first, second):
        if mode == 'cut':
            return self._cut_crack_section(first, second)
        if mode == 'link':
            return self._link_cracks(first, second)
        return self._join_crack_points(first, second)

    def _handle_cut_join_mouse(self, event, x, y):
        """Two clicks: first point, then second point, then the CUT, JOIN or LINK is applied."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        state = self.cfg.crack_cut_join_state
        mode = state["mode"]
        tool, key = mode.upper(), self.CRACK_TOOL_KEYS[mode]
        crack_idx, point_idx = self._pick_link_point(real_x, real_y) if mode == 'link' \
            else self._pick_active_crack_point(real_x, real_y)
        if crack_idx is None:
            hint = "click near an END of a crack or ON its blue line." if mode == 'link' else "click ON a blue crack line."
            print(f" [{tool}] No crack near the click: {hint}")
            return
        if state["first"] is None:
            state["first"] = (crack_idx, point_idx)
            print(f" [{tool}] First point set on crack #{crack_idx + 1}. Now click the second point.")
            self.refresh_zoom_viewport()
            return
        first, state["first"] = state["first"], None
        applied = self._apply_crack_tool(mode, first, (crack_idx, point_idx))
        # A completed operation closes the tool; a failed one stays active for a retry.
        if applied:
            self._reset_cut_join_state()
            print(f" [MODE] {tool} done: tool closed. Press [{key}] to use it again.")
        else:
            print(f" [{tool}] Nothing changed: click the first point again, or press [{key}] to exit.")
        self.recalculate_masks()
        if applied and mode == 'link':
            self._save_annotations_now()
        self.refresh_zoom_viewport()

    def _snapshot_crack_edit_state(self):
        return copy.deepcopy(self.cfg.saved_cracks), copy.deepcopy(self.cfg.cut_exclusions)

    def _commit_crack_edit(self, before):
        """Records a CUT/JOIN for Undo [U] (and drops the now-stale redo chain)."""
        self.cfg.action_history.append(('crack_snapshot', before))
        self.cfg.redo_history.clear()

    def _swap_crack_snapshot(self, snapshot):
        """Restores a snapshot and returns the state it replaced (Undo/Redo of CUT/JOIN)."""
        current = self._snapshot_crack_edit_state()
        cracks, exclusions = snapshot
        self.cfg.saved_cracks[:] = cracks
        self.cfg.cut_exclusions[:] = exclusions
        return current

    @staticmethod
    def _remap_width_segments(segments, first, last, shift=0):
        """Width tracts lying entirely within original points [first, last], re-indexed by
        (shift - first). Returns (kept, number of tracts dropped because they straddle the range)."""
        kept, dropped = [], 0
        for seg in segments or []:
            try:
                i0, i1 = sorted((int(seg['i0']), int(seg['i1'])))
            except (KeyError, TypeError, ValueError):
                continue
            if first <= i0 and i1 <= last:
                new_seg = dict(seg)
                new_seg['i0'], new_seg['i1'] = i0 - first + shift, i1 - first + shift
                kept.append(new_seg)
            elif i1 >= first and i0 <= last:
                dropped += 1
        return kept, dropped

    @staticmethod
    def _crack_with_path(template, path, width_segments):
        """New crack dict from template with a new path: start/end follow the path; the
        import-time original shape no longer matches it, so it's dropped."""
        crack = {k: v for k, v in template.items() if k not in ('orig_path', 'orig_points', 'nodes', 'width_segments', 'links')}
        crack['path'] = [(int(p[0]), int(p[1])) for p in path]
        crack['start'], crack['end'] = crack['path'][0], crack['path'][-1]
        if width_segments:
            crack['width_segments'] = width_segments
        links = CrackSegmentation._links_on_path(template.get('links'), crack['path'])
        if links:
            crack['links'] = links
        return crack

    @staticmethod
    def _links_on_path(links, path):
        """The LINK records whose two ends both still lie on path (a CUT can remove a bridge)."""
        on_path = {(int(p[0]), int(p[1])) for p in path}
        return [lk for lk in links or []
                if tuple(lk.get('from', ())) in on_path and tuple(lk.get('to', ())) in on_path]

    @staticmethod
    def _reverse_width_segments(segments, n_points):
        """Width tracts of a path of n_points re-indexed for the same path walked backwards."""
        out = []
        for seg in segments or []:
            try:
                i0, i1 = sorted((int(seg['i0']), int(seg['i1'])))
            except (KeyError, TypeError, ValueError):
                continue
            new_seg = dict(seg)
            new_seg['i0'], new_seg['i1'] = n_points - 1 - i1, n_points - 1 - i0
            out.append(new_seg)
        return out

    def _link_bridge(self, p, q):
        """Route between two crack ends: along the real edge when A* finds a reasonable one,
        otherwise a straight bridge. Returns (inner points, 'edge' | 'straight')."""
        gap = float(np.hypot(q[0] - p[0], q[1] - p[1]))
        if gap < 2:
            return [], 'straight'
        route = self._route_avoiding(p, q, self.cfg.cut_exclusions)
        if route and len(route) <= self.LINK_MAX_DETOUR * gap + 5:
            return route, 'edge'
        return [], 'straight'

    def _link_side(self, crack, p_idx, ends_at_point):
        """One side of a LINK: the crack oriented to END (or START) at p_idx. Clicked at an end, the whole crack;
        clicked inside, its longer part, the shorter one returned as a separate spur crack (or None)."""
        path, segs = list(crack['path']), crack.get('width_segments')
        n, spur, dropped = len(path), None, 0
        if p_idx in (0, n - 1):
            reverse = (p_idx == 0) == ends_at_point
        else:
            keep_head = p_idx >= (n - 1) / 2.0
            (m0, m1), (s0, s1) = ((0, p_idx), (p_idx, n - 1)) if keep_head else ((p_idx, n - 1), (0, p_idx))
            segs, _ = self._remap_width_segments(segs, m0, m1)
            spur_segs, _ = self._remap_width_segments(crack.get('width_segments'), s0, s1)
            if s1 - s0 + 1 >= self.CUT_JOIN_MIN_PIECE_POINTS:
                spur = self._crack_with_path(crack, path[s0:s1 + 1], spur_segs)
            n_valid = len(self._remap_width_segments(crack.get('width_segments'), 0, n - 1)[0])
            dropped = n_valid - len(segs) - (len(spur_segs) if spur is not None else 0)
            path, reverse = path[m0:m1 + 1], keep_head != ends_at_point
        if reverse:
            path, segs = path[::-1], self._reverse_width_segments(segs, len(path))
        return path, segs, spur, dropped

    def _link_cracks(self, first, second):
        """[3] LINK: merges two DIFFERENT cracks into one, joining the two clicked points (crack ends or
        points on the lines). At an end a crack is kept whole; inside, the shorter leftover stays a separate crack."""
        (ia, pa), (ib, pb) = first, second
        if ia == ib:
            print(" [LINK] Both points belong to the SAME crack: click ANOTHER crack.")
            return False
        crack_a, crack_b = self.cfg.saved_cracks[ia], self.cfg.saved_cracks[ib]
        # Orient A to END at its clicked point and B to START at its clicked point.
        path_a, segs_a, spur_a, drop_a = self._link_side(crack_a, pa, ends_at_point=True)
        path_b, segs_b, spur_b, drop_b = self._link_side(crack_b, pb, ends_at_point=False)
        p, q = (int(path_a[-1][0]), int(path_a[-1][1])), (int(path_b[0][0]), int(path_b[0][1]))
        bridge, method = self._link_bridge(p, q)
        before = self._snapshot_crack_edit_state()
        merged = self._stitch(path_a, bridge, path_b)
        shift = len(self._stitch(path_a, bridge, path_b[:1])) - 1
        segs_b, _ = self._remap_width_segments(segs_b, 0, len(path_b) - 1, shift)
        new_crack = self._crack_with_path(crack_a, merged, list(segs_a or []) + segs_b)
        links = list(crack_a.get('links') or []) + list(crack_b.get('links') or [])
        links.append({"from": [p[0], p[1]], "to": [q[0], q[1]], "method": method})
        new_crack['links'] = self._links_on_path(links, merged)
        if self._is_manual_uncertain(crack_a) or self._is_manual_uncertain(crack_b):
            new_crack['uncertain_manual'] = True   # one uncertain part makes the merged crack uncertain
        spurs = [c for c in (spur_a, spur_b) if c is not None]
        self.cfg.saved_cracks[ia] = new_crack
        del self.cfg.saved_cracks[ib]
        at = ia - (1 if ib < ia else 0) + 1
        self.cfg.saved_cracks[at:at] = spurs
        self._commit_crack_edit(before)
        gap = float(np.hypot(q[0] - p[0], q[1] - p[1]))
        print(f" [LINK] Cracks #{ia + 1} and #{ib + 1} merged into one ({len(merged)} points, "
              f"{gap:.0f} px gap bridged {'along the edge' if method == 'edge' else 'with a straight segment'})"
              + (f"; {len(spurs)} leftover piece(s) beyond the junction kept as separate crack(s)" if spurs else "")
              + (f"; {drop_a + drop_b} width tract(s) crossing the junction removed" if drop_a + drop_b else "") + ".")
        return True

    def _save_annotations_now(self, tag="LINK", action="the link"):
        # action=None: no Undo hint (the photo is about to leave the screen, e.g. a dataset split).
        """Writes the current photo's JSON and binary masks right away (after a LINK, an Eraser stroke or
        Remove uncertain), without the CSV row, the beep or the queue bookkeeping of a full [S] save."""
        if not self.cfg.CURRENT_IMAGE_PATH or not self.cfg.JSON_OUTPUT_PATH:
            return False
        try:
            os.makedirs(os.path.dirname(self.cfg.JSON_OUTPUT_PATH), exist_ok=True)
            labelme_data = self._build_labelme_data_dict(self._get_current_image_base64())
            labelme_data["shapes"] = self._finalize_labelme_shapes()
            self._write_labelme_json(labelme_data)
            self._remove_stale_photo_outputs()
            self._export_segmented_preview_image()
            self._export_binary_masks()
            hint = f" [U] undoes {action} on screen; [S] saves again." if action else ""
            print(f" [{tag}] JSON and binary masks updated.{hint}")
            self.mark_annotations_saved()
            return True
        except Exception as e:
            print(f" [{tag}] Could not update the files: {e}", file=sys.stderr)
            return False

    def _cut_crack_section(self, first, second):
        """[1] CUT: removes the crack points strictly between the two clicked points.
        The crack is split in two (or just trimmed if a click was at an end)."""
        (ia, pa), (ib, pb) = first, second
        if ia != ib:
            print(" [CUT] Both points must be on the SAME crack.")
            return False
        crack = self.cfg.saved_cracks[ia]
        path = list(crack['path'])
        lo, hi = sorted((pa, pb))
        if hi - lo < 2:
            print(" [CUT] The two points are too close: nothing to remove.")
            return False
        before = self._snapshot_crack_edit_state()
        pieces, n_dropped = [], 0
        for first_i, last_i in ((0, lo), (hi, len(path) - 1)):
            segs, dropped = self._remap_width_segments(crack.get('width_segments'), first_i, last_i)
            n_dropped += dropped
            if last_i - first_i + 1 >= self.CUT_JOIN_MIN_PIECE_POINTS:
                pieces.append(self._crack_with_path(crack, path[first_i:last_i + 1], segs))
        self.cfg.cut_exclusions.append([(int(p[0]), int(p[1])) for p in path[lo + 1:hi]])
        self.cfg.saved_cracks[ia:ia + 1] = pieces
        self._commit_crack_edit(before)
        print(f" [CUT] Crack #{ia + 1}: {hi - lo - 1} points removed, {len(pieces)} piece(s) kept"
              + (f", {n_dropped} width tract(s) crossing the cut removed." if n_dropped else ".")
              + " [2] JOIN reconnects, [U] undoes, [S] saves JSON and masks.")
        return True

    def _route_avoiding(self, p_start, p_end, blocked_paths):
        """A* (crack mode) from p_start to p_end with the skeleton removed along blocked_paths,
        so the route has to follow a DIFFERENT edge. The skeleton is always restored."""
        original_skeleton = self.cfg.skeleton_mask
        blocked_paths = [b for b in blocked_paths if len(b) >= 1]
        if blocked_paths and original_skeleton is not None:
            r = self.JOIN_BLOCK_RADIUS_PX
            block = np.zeros_like(original_skeleton)
            for pts in blocked_paths:
                arr = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(block, [arr], False, 255, thickness=2 * r + 1)
            for p in (p_start, p_end):  # the endpoints themselves must stay reachable
                cv2.circle(block, (int(p[0]), int(p[1])), r + 2, 0, -1)
            modified = original_skeleton.copy()
            modified[block == 255] = 0
            self.cfg.skeleton_mask = modified
        try:
            return self.a_star_pathfinding(p_start, p_end, 'crack')
        finally:
            self.cfg.skeleton_mask = original_skeleton

    @staticmethod
    def _bridge_points(p, q):
        """Pixel steps strictly between p and q, so concatenated paths have no gaps."""
        n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1])))
        return [(int(round(p[0] + (q[0] - p[0]) * t / n)), int(round(p[1] + (q[1] - p[1]) * t / n))) for t in range(1, n)]

    def _stitch(self, *parts):
        """Concatenates point lists, bridging any gap and dropping duplicated joints."""
        out = []
        for part in parts:
            for pt in part:
                pt = (int(pt[0]), int(pt[1]))
                if out and pt == out[-1]:
                    continue
                if out:
                    out.extend(self._bridge_points(out[-1], pt))
                out.append(pt)
        return out

    def _join_crack_points(self, first, second):
        """[2] JOIN: same crack -> re-routes the part between the two points along a different
        edge; two cracks -> connects them (first point to second point) into one crack."""
        (ia, pa), (ib, pb) = first, second
        if ia == ib:
            return self._reroute_crack_section(ia, pa, pb)
        return self._connect_two_cracks(ia, pa, ib, pb)

    def _reroute_crack_section(self, idx, pa, pb):
        crack = self.cfg.saved_cracks[idx]
        path = list(crack['path'])
        lo, hi = sorted((pa, pb))
        if hi - lo < 2:
            print(" [JOIN] The two points are too close: click farther apart along the crack.")
            return False
        new_part = self._route_avoiding(path[lo], path[hi], [path[lo + 1:hi]] + self.cfg.cut_exclusions)
        if not new_part:
            print(" [JOIN] No alternative path found between the two points.")
            return False
        before = self._snapshot_crack_edit_state()
        merged = self._stitch(path[:lo + 1], new_part, path[hi:])
        head_segs, d1 = self._remap_width_segments(crack.get('width_segments'), 0, lo)
        tail_shift = len(self._stitch(path[:lo + 1], new_part)) - 1
        tail_segs, d2 = self._remap_width_segments(crack.get('width_segments'), hi, len(path) - 1, tail_shift)
        self.cfg.saved_cracks[idx] = self._crack_with_path(crack, merged, head_segs + tail_segs)
        self._commit_crack_edit(before)
        print(f" [JOIN] Crack #{idx + 1}: section re-routed ({hi - lo + 1} -> {len(new_part)} points)"
              + (f", {d1 + d2} width tract(s) on the old route removed." if d1 + d2 else ".") + " [U] undoes.")
        return True

    @staticmethod
    def _orient_towards(path, p_idx, ends_at_point):
        """The part of path on the longer side of p_idx, oriented to END at p_idx
        (ends_at_point=True) or to START at it. Returns (points, original_first, original_last, reversed)."""
        keep_head = p_idx >= (len(path) - 1) / 2.0
        first, last = (0, p_idx) if keep_head else (p_idx, len(path) - 1)
        part = path[first:last + 1]
        reverse = keep_head != ends_at_point
        return (part[::-1] if reverse else part), first, last, reverse

    def _connect_two_cracks(self, ia, pa, ib, pb):
        crack_a, crack_b = self.cfg.saved_cracks[ia], self.cfg.saved_cracks[ib]
        part_a, a_first, a_last, a_rev = self._orient_towards(list(crack_a['path']), pa, ends_at_point=True)
        part_b, b_first, b_last, b_rev = self._orient_towards(list(crack_b['path']), pb, ends_at_point=False)
        bridge = self._route_avoiding(part_a[-1], part_b[0], self.cfg.cut_exclusions)
        if not bridge:
            print(" [JOIN] No path found between the two cracks.")
            return False
        before = self._snapshot_crack_edit_state()
        merged = self._stitch(part_a, bridge, part_b)
        segs, n_dropped = [], 0
        if a_rev:
            n_dropped += len(crack_a.get('width_segments') or [])
        else:
            segs_a, d = self._remap_width_segments(crack_a.get('width_segments'), a_first, a_last)
            segs, n_dropped = segs + segs_a, n_dropped + d
        if b_rev:
            n_dropped += len(crack_b.get('width_segments') or [])
        else:
            shift = len(self._stitch(part_a, bridge)) - 1
            segs_b, d = self._remap_width_segments(crack_b.get('width_segments'), b_first, b_last, shift)
            segs, n_dropped = segs + segs_b, n_dropped + d
        self.cfg.saved_cracks[ia] = self._crack_with_path(crack_a, merged, segs)
        links = self._links_on_path(crack_b.get('links'), merged)
        if links:
            self.cfg.saved_cracks[ia]['links'] = self.cfg.saved_cracks[ia].get('links', []) + links
        if self._is_manual_uncertain(crack_b):
            self.cfg.saved_cracks[ia]['uncertain_manual'] = True   # one uncertain part makes the joined crack uncertain
        del self.cfg.saved_cracks[ib]
        self._commit_crack_edit(before)
        print(f" [JOIN] Cracks #{ia + 1} and #{ib + 1} joined into one ({len(merged)} points)"
              + (f"; {n_dropped} width tract(s) had to be removed." if n_dropped else ".") + " [U] undoes.")
        return True

    def _draw_cut_join_indicator(self, win_out):
        """Status text for the CUT/JOIN tool and a marker on the first clicked point."""
        state = self.cfg.crack_cut_join_state
        if state["mode"] is None:
            return
        large = self.cfg.hud_large_size
        scale, thick = (1.2, 3) if large else (0.65, 2)
        if state["mode"] == 'cut':
            msg = "CUT (1): click the START of the part to remove" if state["first"] is None \
                else "CUT (1): click the END of the part to remove"
        elif state["mode"] == 'link':
            msg = "LINK (3): click the first crack (end or line)" if state["first"] is None \
                else "LINK (3): click the second crack (end or line)"
        else:
            msg = "JOIN (2): click the first point" if state["first"] is None \
                else "JOIN (2): click the second point (same crack = new route)"
        y = 135 if large else 120
        cv2.putText(win_out, msg, (16, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
        cv2.putText(win_out, msg, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 0, 255), thick, cv2.LINE_AA)
        if state["first"] is not None:
            c_idx, p_idx = state["first"]
            if 0 <= c_idx < len(self.cfg.saved_cracks) and 0 <= p_idx < len(self.cfg.saved_cracks[c_idx]['path']):
                pt = self.cfg.saved_cracks[c_idx]['path'][p_idx]
                wx, wy = self.transform_real_to_window_coords(int(pt[0]), int(pt[1]))
                cv2.circle(win_out, (wx, wy), 9, (255, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(win_out, (wx, wy), 3, (255, 0, 255), -1, cv2.LINE_AA)

    def _toggle_width_edit_mode(self):
        """[A]: toggles crack-width-tract edit mode on/off. Mutually exclusive with translate mode (KEY T)."""
        self.cfg.width_edit_state["active"] = not self.cfg.width_edit_state["active"]
        self.cfg.width_edit_state["pending_crack_idx"] = None
        self.cfg.width_edit_state["pending_i0"] = None
        self.cfg.width_edit_state["focused_crack_idx"] = None
        self.cfg.width_edit_state["focused_seg_idx"] = None

        if self.cfg.width_edit_state["active"]:
            self._reset_translate_state()
            self._reset_cut_join_state()
            print(" [MODE] CRACK WIDTH Mode active. Click the STARTING point of the tract to widen, "
                  "then the ENDING point. Use [+]/[-] to adjust the width, [BACKSPACE] to remove the "
                  "active tract, [A] to exit.")
        else:
            print(" [MODE] CRACK WIDTH Mode disabled.")
        self.refresh_zoom_viewport()

    def _is_plausible_ratio(self, ratio, min_ratio, max_ratio):
        """Shared plausibility check used both before and after re-tracing
        a single crack in [V]'s bulk retrace (see _retrace_one_crack)."""
        return min_ratio <= ratio <= max_ratio

    def _retrace_one_crack(self, f, min_ratio, max_ratio):
        """Attempts to re-trace one imported crack onto the real edge via A*, guarded by plausibility checks. Returns a backup dict for Undo if retraced, or None if left untouched."""
        orig = f.get('orig_path')
        if not orig or len(orig) < 2 or 'start' not in f or 'end' not in f:
            return None

        old_start, old_end = orig[0], orig[-1]
        old_span = ((old_end[0] - old_start[0]) ** 2 + (old_end[1] - old_start[1]) ** 2) ** 0.5
        cur_start, cur_end = tuple(f['start']), tuple(f['end'])
        new_span = ((cur_end[0] - cur_start[0]) ** 2 + (cur_end[1] - cur_start[1]) ** 2) ** 0.5
        if old_span < 1e-6 or new_span < 1e-6:
            return None
        # This crack's current endpoint estimate is untrustworthy on its
        # own -- leave it untouched rather than trust a bad estimate.
        if not self._is_plausible_ratio(new_span / old_span, min_ratio, max_ratio):
            return None

        nuovo_path = self.a_star_pathfinding(cur_start, cur_end, 'crack')
        if not nuovo_path:
            return None

        original_length = self._path_length(orig)
        new_length = self._path_length(nuovo_path)
        # A* may have locked onto a different, nearby feature -- reject an implausible length.
        if original_length < 1e-6 or not self._is_plausible_ratio(new_length / original_length, min_ratio, max_ratio):
            return None

        backup = {'start': f['start'], 'end': f['end'], 'path': f['path']}
        f['path'] = nuovo_path
        f['start'] = list(nuovo_path[0])
        f['end'] = list(nuovo_path[-1])
        return backup

    def _print_retrace_summary(self, n_ok, n_skip):
        if n_ok == 0 and n_skip == 0:
            print(" [RETRACE ONTO REAL EDGE] No imported cracks to retrace.")
        else:
            print(f" [RETRACE ONTO REAL EDGE] {n_ok} crack(s) retraced onto the photo's real edge; "
                  f"{n_skip} left unchanged (no credible edge nearby, or implausible position/length) "
                  f"-- correct them individually with [T].")

    def _bulk_retrace_imported_cracks(self):
        """[V]: bulk re-traces every imported crack onto the real edge via A*, rejecting (leaving unchanged) any result that fails a plausibility check against its original shape."""
        PLAUSIBLE_MIN_RATIO, PLAUSIBLE_MAX_RATIO = 0.30, 3.0
        n_ok, n_skip = 0, 0
        # Backups collected here let one Undo revert the whole batch together.
        retrace_backups = []
        for idx, f in enumerate(self.cfg.saved_cracks):
            if not f.get('active', True):
                continue
            backup = self._retrace_one_crack(f, PLAUSIBLE_MIN_RATIO, PLAUSIBLE_MAX_RATIO)
            if backup is None:
                n_skip += 1
            else:
                backup['index'] = idx
                retrace_backups.append(backup)
                n_ok += 1

        if retrace_backups:
            self.cfg.action_history.append(('crack_bulk_retrace', retrace_backups))
        self.recalculate_masks()
        self.refresh_zoom_viewport()
        self._print_retrace_summary(n_ok, n_skip)

    def _close_polygon_final_segment(self):
        """[Y]: traces the final A* segment closing the polygon back to its first point, appending it to temp_nodes."""
        ultimo_punto = self.cfg.temp_nodes[-1]
        primo_punto = self.cfg.temp_nodes[0]
        chiusura_segmento = self.a_star_pathfinding(ultimo_punto, primo_punto, 'detachment')
        if chiusura_segmento:
            self.cfg.temp_nodes.extend(chiusura_segmento[1:])
        else:
            self.cfg.temp_nodes.append(primo_punto)

    def _save_completed_detachment(self):
        """Part of [Y]/close-detachment: commits the just-closed polygon
        (in temp_nodes) to saved_detachments."""
        new_detachment = {
            'path': list(self.cfg.temp_nodes),
            'click_nodes': list(self.cfg.user_clicked_nodes),
            'active': True,
            'session_id': str(time.time())
        }
        self.cfg.saved_detachments.append(new_detachment)
        self.cfg.action_history.append('detachment')

    def _close_detachment_polygon(self):
        """[Y]: closes the in-progress detachment polygon (needs >=3 clicks), saves it, and clears the in-progress state."""
        if not (self.cfg.current_tool == 'detachment' and len(self.cfg.temp_nodes) >= 3):
            return
        self._close_polygon_final_segment()
        self._save_completed_detachment()
        self.cfg.temp_nodes.clear()
        self.cfg.temp_path.clear()
        self.cfg.user_clicked_nodes.clear()
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _undo_in_progress_detachment_node(self):
        """[U]: while clicking a detachment's nodes, removes just the last click. Returns True if this applied."""
        if not (self.cfg.current_tool == 'detachment' and self.cfg.temp_nodes):
            return False
        self.cfg.temp_nodes.pop()
        self.cfg.temp_path = list(self.cfg.temp_nodes)
        if self.cfg.user_clicked_nodes:
            self.cfg.user_clicked_nodes.pop()
        return True

    def _undo_in_progress_crack_trace(self):
        """[U]: while a crack's start point is clicked but not completed, cancels that in-progress trace. Returns True if this applied."""
        if not (self.cfg.current_tool == 'crack' and self.cfg.temp_start is not None):
            return False
        if self.cfg.trace_waypoints:  # v1.0.7: drops the last Shift+clicked point first
            self._drop_last_trace_waypoint()
            return True
        self.cfg.temp_start, self.cfg.temp_path = None, []
        return True

    def _drop_last_trace_waypoint(self):
        """Removes the last intermediate point and re-traces the route through the remaining ones."""
        cfg = self.cfg
        cfg.trace_waypoints.pop()
        partial = self._guided_route([cfg.temp_start] + cfg.trace_waypoints) if cfg.trace_waypoints else []
        cfg.trace_partial_path = partial
        cfg.temp_path = list(partial) if partial else [cfg.temp_start]
        print(f" [TRACE] Intermediate point removed ({len(cfg.trace_waypoints)} left).")

    def _undo_crack_extension(self, backup):
        """Reverts a single crack's path/start/end to the given backup, shared by [T]/[V] undo (both modify an existing crack in place)."""
        idx = backup['index']
        if 0 <= idx < len(self.cfg.saved_cracks):
            self.cfg.saved_cracks[idx]['start'] = backup['start']
            self.cfg.saved_cracks[idx]['end'] = backup['end']
            self.cfg.saved_cracks[idx]['path'] = backup['path']

    def _undo_crack_bulk_retrace(self, backups):
        for backup in backups:
            self._undo_crack_extension(backup)

    def _undo_crack_delete(self, removed_crack):
        """Restores a crack deleted by clicking near its marker, queuing a matching redo entry so [R] re-deletes the same crack."""
        self.cfg.saved_cracks.append(removed_crack)
        self.cfg.redo_history.append(('crack_redelete', removed_crack))

    def _undo_detachment_delete(self, removed_detachment):
        """Mirrors _undo_crack_delete() for detachments -- clicking near a
        detachment's first node deletes it the same way."""
        self.cfg.saved_detachments.append(removed_detachment)
        self.cfg.redo_history.append(('detachment_redelete', removed_detachment))

    def _undo_new_crack(self):
        """Reverts a just-drawn crack ('crack' in action_history): pops it
        off saved_cracks and queues it for [R]/Redo to restore."""
        if self.cfg.saved_cracks and self.cfg.saved_cracks[-1].get('session_id') != 'imported':
            self.cfg.redo_history.append(('crack_new', self.cfg.saved_cracks.pop()))

    def _undo_new_detachment(self):
        if self.cfg.saved_detachments and self.cfg.saved_detachments[-1].get('session_id') != 'imported':
            self.cfg.redo_history.append(('detachment', self.cfg.saved_detachments.pop()))

    def _undo_clear_all(self, backup):
        """Restores everything a [X] Clear All removed, and queues a matching redo entry so [R] can re-clear."""
        self.cfg.saved_cracks[:] = backup['cracks']
        self.cfg.saved_detachments[:] = backup['detachments']
        self.cfg.saved_ignores[:] = backup.get('ignores', [])
        self.cfg.redo_history.append(('clear_all', backup))
        print("[UNDO] Canvas restored after Clear All.")

    def _undo_from_history(self, last_action):
        """Dispatches one popped action_history entry to the right undo
        handler based on its tag."""
        if self._undo_ignore_action(last_action):
            return
        if isinstance(last_action, tuple) and len(last_action) > 0 and last_action[0] == 'crack_extension':
            self._undo_crack_extension(last_action[1])
        elif isinstance(last_action, tuple) and len(last_action) > 0 and last_action[0] == 'crack_bulk_retrace':
            self._undo_crack_bulk_retrace(last_action[1])
        elif isinstance(last_action, tuple) and len(last_action) > 0 and last_action[0] == 'crack_delete':
            self._undo_crack_delete(last_action[1])
        elif isinstance(last_action, tuple) and len(last_action) > 0 and last_action[0] == 'detachment_delete':
            self._undo_detachment_delete(last_action[1])
        elif isinstance(last_action, tuple) and len(last_action) > 0 and last_action[0] == 'clear_all':
            self._undo_clear_all(last_action[1])
        elif isinstance(last_action, tuple) and len(last_action) > 0 and last_action[0] == 'crack_snapshot':
            self.cfg.redo_history.append(('crack_snapshot', self._swap_crack_snapshot(last_action[1])))
            print("[UNDO] Cut/Join reverted.")
        elif last_action == 'crack':
            self._undo_new_crack()
        elif last_action == 'detachment':
            self._undo_new_detachment()

    def _undo_last_action(self):
        """[U]: the single Undo entry point -- cancels an in-progress trace, or reverses the last completed action_history entry."""
        if self._undo_in_progress_detachment_node():
            pass
        elif self._undo_in_progress_ignore_node():
            pass
        elif self._undo_in_progress_crack_trace():
            pass
        elif self.cfg.action_history:
            self._undo_from_history(self.cfg.action_history.pop())
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _dead_redo_branch(self):
        """Unreachable in normal use: 'R' is already intercepted earlier by process_keypress(). Kept for safety in case that ever changes."""
        if self.cfg.redo_history:
            action_type, restored = self.cfg.redo_history.pop()
            if action_type == 'crack_new':
                self.cfg.saved_cracks.append(restored)
                self.cfg.action_history.append('crack')
            elif action_type == 'detachment':
                self.cfg.saved_detachments.append(restored)
                self.cfg.action_history.append('detachment')
            self.recalculate_masks()
            self.refresh_zoom_viewport()

    def _dispatch_window_and_reset_keys(self, key_clean):
        """[Backspace]/[Delete], [F], [X] -- system-level resets."""
        if key_clean in [8, 127]:
            if not self._reset_width_edit_focused_tract():
                self._emergency_unlock()
        elif key_clean in [ord('f'), ord('F')]:
            self._toggle_fullscreen()
        elif key_clean in [ord('x'), ord('X')]:
            self._clear_all()
        else:
            return False
        return True

    def _dispatch_width_edit_keys(self, key_clean, is_plus_key, is_minus_key,
                                   is_widen_left_key, is_widen_right_key,
                                   is_narrow_left_key, is_narrow_right_key):
        """[+]/[-]/[ /{ /] /} -- only while a width-edit tract is
        focused, ahead of their normal zoom meaning below."""
        focused = self.cfg.width_edit_state["active"] and self.cfg.width_edit_state["focused_crack_idx"] is not None
        if not focused:
            return False
        if is_plus_key:
            self._width_edit_adjust_symmetric(+1)
        elif is_minus_key:
            self._width_edit_adjust_symmetric(-1)
        elif is_widen_left_key or is_widen_right_key or is_narrow_left_key or is_narrow_right_key:
            self._width_edit_adjust_directional(is_widen_left_key, is_widen_right_key, is_narrow_left_key, is_narrow_right_key)
        else:
            return False
        return True

    def _dispatch_view_toggle_keys(self, key_clean, is_plus_key, is_minus_key):
        """Zoom, HUD size, markers, blue/info overlays -- plain view
        toggles."""
        if is_plus_key:
            self._zoom_in()
        elif is_minus_key:
            self._zoom_out()
        elif key_clean in [ord('0'), ord('z'), ord('Z'), 48]:
            self._zoom_reset()
        elif key_clean in [ord('h'), ord('H')]:
            self._toggle_hud_size()
        elif key_clean == ord(' '):
            self._toggle_markers()
        elif key_clean in [ord('n'), ord('N')]:
            self._toggle_crack_overlay()
        elif key_clean in [ord('j'), ord('J')]:
            self._toggle_info_overlay()
        elif key_clean == ord('.'):
            self._dismiss_all_banners()
        else:
            return False
        return True

    def _dispatch_tool_and_misc_keys(self, key_clean):
        """[C]/[D] tool selection plus the single-purpose M/P/K/L keys."""
        if key_clean in [ord('c'), ord('C')]:
            self._select_crack_tool()
        elif key_clean in [ord('d'), ord('D')]:
            self._select_detachment_tool()
        elif key_clean in [ord('i'), ord('I')]:
            self._select_ignore_tool()
        elif key_clean in [ord('m'), ord('M')]:
            self._toggle_save_seg_image()
        elif key_clean in [ord('p'), ord('P')]:
            self._toggle_timer_pause()
        elif key_clean in [ord('k'), ord('K')]:
            self._prompt_and_set_pixel_scale()
        elif key_clean in [ord('l'), ord('L')]:
            self._toggle_calibration_mode()
        elif key_clean == ord('1'):
            self._toggle_cut_join_mode('cut')
        elif key_clean == ord('2'):
            self._toggle_cut_join_mode('join')
        elif key_clean == ord('3'):
            self._toggle_cut_join_mode('link')
        elif key_clean == ord('5'):
            self._building_portion_button()   # v1.0.7, also the sidebar button (code 20)
        else:
            return False
        return True

    def _dispatch_action_mode_keys(self, key_clean):
        """[E]/[T]/[A]/[V]/[G]/[Y]/[U]/[R] -- edit modes and crack/
        detachment actions."""
        if key_clean in [ord('e'), ord('E')]:
            self._toggle_edit_mode()
        elif key_clean in [ord('t'), ord('T')]:
            self._toggle_translate_mode()
        elif key_clean in [ord('a'), ord('A')]:
            self._toggle_width_edit_mode()
        elif key_clean in [ord('v'), ord('V')]:
            self._bulk_retrace_imported_cracks()
        elif key_clean in [ord('g'), ord('G')]:
            self.filter_incompatible_cracks_for_current_group()
        elif key_clean in [ord('y'), ord('Y')]:
            self._close_polygon_for_current_tool()
        elif key_clean in [ord('u'), ord('U')]:
            self._undo_last_action()
        elif key_clean in [ord('r'), ord('R')]:
            self._dead_redo_branch()

    def _handle_keyboard_dispatch(self, key, key_clean, is_plus_key, is_minus_key,
                                   is_widen_left_key, is_widen_right_key,
                                   is_narrow_left_key, is_narrow_right_key):
        """Tries each dispatch group in the original if/elif chain's
        order, stopping at the first one that handles the key."""
        if key_clean == ord('?'):
            self._toggle_help_menu()
            return
        if self._dispatch_window_and_reset_keys(key_clean):
            return
        if self._dispatch_eraser_keys(key_clean):
            return
        if self._dispatch_width_edit_keys(key_clean, is_plus_key, is_minus_key,
                                           is_widen_left_key, is_widen_right_key,
                                           is_narrow_left_key, is_narrow_right_key):
            return
        if self._dispatch_view_toggle_keys(key_clean, is_plus_key, is_minus_key):
            return
        if self._dispatch_tool_and_misc_keys(key_clean):
            return
        self._dispatch_action_mode_keys(key_clean)

    def _pan_hover_crack(self, idx, dx, dy):
        """Arrow keys: nudges one specific crack's path/start/end by (dx, dy) while hovering its extension marker."""
        if not (0 <= idx < len(self.cfg.saved_cracks)):
            return
        f = self.cfg.saved_cracks[idx]
        if 'path' in f:
            f['path'] = [(int(pt[0] + dx), int(pt[1] + dy)) for pt in f['path']]
        if 'start' in f:
            f['start'] = (int(f['start'][0] + dx), int(f['start'][1] + dy))
        if 'end' in f:
            f['end'] = (int(f['end'][0] + dx), int(f['end'][1] + dy))

    def _pan_zoom_viewport(self, is_up, is_down, is_left, is_right, step):
        """Part of arrow-key handling: pans the zoomed viewport by `step`
        pixels in the given direction."""
        if is_up:
            self.cfg.zoom_center[1] = max(0, self.cfg.zoom_center[1] - step)
        elif is_down:
            self.cfg.zoom_center[1] = min(self.cfg.H_img, self.cfg.zoom_center[1] + step)
        elif is_left:
            self.cfg.zoom_center[0] = max(0, self.cfg.zoom_center[0] - step)
        elif is_right:
            self.cfg.zoom_center[0] = min(self.cfg.W_img, self.cfg.zoom_center[0] + step)

    def _handle_arrow_keys(self, key, key_clean, step):
        """Pans the viewport (or nudges a hovered crack's endpoint) on an arrow-key press, checked after the main dispatch table."""
        is_arrow_up = (key_clean == 82 or key == 82 or key == 0 or key == 63232)
        is_arrow_down = (key_clean == 84 or key == 84 or key == 1 or key == 63233)
        is_arrow_left = (key_clean == 81 or key == 81 or key == 2 or key == 63234)
        is_arrow_right = (key_clean == 83 or key == 83 or key == 3 or key == 63235)

        if not (is_arrow_up or is_arrow_down or is_arrow_left or is_arrow_right):
            return

        dx, dy = 0, 0
        if is_arrow_up: dy = -1
        elif is_arrow_down: dy = 1
        elif is_arrow_left: dx = -1
        elif is_arrow_right: dx = 1

        if self.cfg.current_tool == 'crack' and self.cfg.temp_start is None and self.cfg.hover_extension_index is not None:
            self._pan_hover_crack(self.cfg.hover_extension_index, dx, dy)
            self.recalculate_masks()
        else:
            self._pan_zoom_viewport(is_arrow_up, is_arrow_down, is_arrow_left, is_arrow_right, step)
        self.refresh_zoom_viewport()

    def handle_keyboard(self, key):
        """Processes typed characters matching them onto system variable adjustments,
        fully optimized for trackpads and protected against multi-tier index errors.
        """

        try:
            key_clean = key & 0xFF

            # While the [?] guide is open, Up/Down scroll its command list instead.
            if self._scroll_help_menu_if_open(key, key_clean):
                return

            # Arrow-key pan step: 8% of the visible area (was a fixed 100 px / zoom, tiny on 12-20 MP photos).
            step = max(10, int(0.08 * max(self.cfg.W_img, self.cfg.H_img) / self.cfg.zoom_factor)) if self.cfg.zoom_factor > 1.0 else 100
            # Shared by the zoom handlers and the width-edit [+]/[-] handlers (KEY A); [I] is the ignore tool since v1.0.7.
            is_plus_key = key_clean in [ord('+'), ord('='), 43, 61] or key == 65451
            is_minus_key = key_clean in [ord('-'), ord('o'), ord('O'), 45] or key == 65453
            # [ / { / ] / } refine one side at a time of a focused [A] tract.
            is_widen_left_key = key_clean == ord('[')
            is_widen_right_key = key_clean == ord(']')
            is_narrow_left_key = key_clean == ord('{')
            is_narrow_right_key = key_clean == ord('}')

            self._handle_keyboard_dispatch(key, key_clean, is_plus_key, is_minus_key,
                                            is_widen_left_key, is_widen_right_key,
                                            is_narrow_left_key, is_narrow_right_key)
            self._handle_arrow_keys(key, key_clean, step)

        except Exception as e: 
            print(f"[KEYBOARD EXCEPTION] Error: {e}", file=sys.stderr)


    def _strip_existing_building_tag(self, curr_filename):
        """If the file already carries a __BLDG tag, renames it back to its clean name first. Returns False only if the rename fails."""
        if "__BLDG" not in curr_filename:
            return True
        img_base_clean = curr_filename.split("__BLDG")[0]
        _, img_ext = os.path.splitext(curr_filename)
        img_dir = os.path.dirname(self.cfg.CURRENT_IMAGE_PATH)
        clean_img_path = os.path.join(img_dir, f"{img_base_clean}{img_ext}")

        if self.cfg.CURRENT_IMAGE_PATH != clean_img_path and os.path.exists(self.cfg.CURRENT_IMAGE_PATH):
            try:
                os.rename(self.cfg.CURRENT_IMAGE_PATH, clean_img_path)
            except Exception as e:
                print(f"[RENAME ERROR] Could not clean up the previous filename: {e}")
                return False

        self.cfg.CURRENT_IMAGE_PATH = clean_img_path
        # A "clean" path that never has a file on disk -- the real JSON is
        # tracked via old_json_path (captured before this call) and renamed later.
        self.cfg.JSON_OUTPUT_PATH = os.path.join(self.cfg.OUTPUT_FOLDER, f"{img_base_clean}.json")
        return True

    def _rename_image_with_building_tag(self, new_index):
        """Renames the (now untagged) image on disk with the requested group code. Returns (path, filename, base, suffix), or None on failure."""
        building_suffix = f"__BLDG{new_index:03d}"
        img_dir, img_filename = os.path.split(self.cfg.CURRENT_IMAGE_PATH)
        img_base, img_ext = os.path.splitext(img_filename)
        # Safety cleanup of leftover extensions in the base name
        if img_base.endswith(img_ext):
            img_base = img_base[:-len(img_ext)]
        new_img_filename = f"{img_base}{building_suffix}{img_ext}"
        new_img_path = os.path.join(img_dir, new_img_filename)

        try:
            os.rename(self.cfg.CURRENT_IMAGE_PATH, new_img_path)
            print(f"[RENAME SUCCESS] Image associated with the group: {new_img_filename}")
        except Exception as e:
            print(f"[RENAME ERROR] Could not rename the file: {e}")
            return None
        return new_img_path, new_img_filename, img_base, building_suffix

    def _sync_renamed_json(self, old_json_path, new_img_filename, img_base, building_suffix):
        """Renames the already-exported JSON (if any) to match, updating its imagePath. Always returns the new JSON path."""
        new_json_filename = f"{img_base}{building_suffix}.json"
        new_json_path = os.path.join(os.path.dirname(self.cfg.JSON_OUTPUT_PATH), new_json_filename)
        if os.path.exists(old_json_path):
            try:
                with open(old_json_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                meta["imagePath"] = new_img_filename
                with open(old_json_path, 'w', encoding='utf-8') as f:
                    json.dump(meta, f, indent=2)
                os.rename(old_json_path, new_json_path)
                print(f"[RENAME SUCCESS] Group JSON synced: {new_json_filename}")
            except Exception as e:
                print(f"[RENAME WARNING] Error updating JSON metadata: {e}")
        return new_json_path

    def _apply_building_tag_to_current_file(self, new_index):
        """Strips any existing __BLDG tag and renames the image + its JSON to carry new_index's tag instead. Returns True on success, False if the rename failed.
        """
        # The already-saved JSON under the previous tag (if any) is captured
        # here, before stripping, and synced to the new tag at the end.
        old_json_path = self.cfg.JSON_OUTPUT_PATH
        curr_filename = os.path.basename(self.cfg.CURRENT_IMAGE_PATH)

        if not self._strip_existing_building_tag(curr_filename):
            return False

        rename_result = self._rename_image_with_building_tag(new_index)
        if rename_result is None:
            return False
        new_img_path, new_img_filename, img_base, building_suffix = rename_result

        new_json_path = self._sync_renamed_json(old_json_path, new_img_filename, img_base, building_suffix)
        try:
            self._rename_photo_outputs(curr_filename, new_img_filename)
        except OSError as e:
            print(f"[RENAME WARNING] Could not rename the overlay/mask files: {e}")

        self.cfg.CURRENT_IMAGE_PATH = new_img_path
        self.cfg.JSON_OUTPUT_PATH = new_json_path
        return True

    def _collect_known_building_indices(self, processed_folder):
        """Every distinct building-group number already tagged on a photo or JSON -- a hint list for the [B] operator."""
        known_indices = set()
        for folder in (processed_folder, self.cfg.OUTPUT_FOLDER):
            if os.path.exists(folder):
                for f in os.listdir(folder):
                    if "__BLDG" in f:
                        try:
                            base_name_only, _ = os.path.splitext(f)
                            if base_name_only.endswith("-seg"):
                                base_name_only = base_name_only[:-4]
                            known_indices.add(int(base_name_only.split("__BLDG")[-1]))
                        except ValueError:
                            continue
        return known_indices

    def _print_known_building_groups_hint(self, known_indices):
        if known_indices:
            print(f"[MANUAL GROUP] Building groups already seen in this folder: "
                  f"{', '.join(f'BLDG{i:03d}' for i in sorted(known_indices))}")
        else:
            print("[MANUAL GROUP] No building group present on disk yet.")

    def start_manual_building_group_entry(self):
        """[B] key handler: opens on-screen digit entry to manually (re)assign the building group of the current image, overriding the automatic on-load assignment.
        """

        if self.cfg.CURRENT_IMAGE_PATH is None or not os.path.exists(self.cfg.CURRENT_IMAGE_PATH):
            print("[MANUAL GROUP ERROR] No active image.")
            return

        # Hint: list the building groups already seen on disk, so the operator
        # doesn't have to remember the exact number by heart.
        known_indices = self._collect_known_building_indices(self._images_folder())
        self._print_known_building_groups_hint(known_indices)

        print(" [MANUAL GROUP] Type the number (with the tool's window active/in the foreground), "
              "ENTER to confirm, BACKSPACE to delete a digit (or to cancel if it's already empty).")
        self.cfg.manual_group_entry_state["active"] = True
        self.cfg.manual_group_entry_state["buffer"] = ""

    def _confirm_manual_building_group_entry(self):
        """Validates and applies the digits typed via the on-screen [B] entry, then closes the entry mode. Empty/non-positive input cancels without changing anything."""

        digits = self.cfg.manual_group_entry_state["buffer"]
        self.cfg.manual_group_entry_state["active"] = False
        self.cfg.manual_group_entry_state["buffer"] = ""

        if not digits:
            print("[MANUAL GROUP] Invalid value, operation cancelled.")
            return
        new_index = int(digits)
        if new_index <= 0:
            print("[MANUAL GROUP] The group number must be positive, operation cancelled.")
            return

        if self._apply_building_tag_to_current_file(new_index):
            self.cfg.CURRENT_BUILDING_INDEX = new_index
            print(f"[MANUAL GROUP] Current image manually assigned to BLDG{new_index:03d}.")




    def _collect_candidate_json_files(self, processed_folder):
        """Every JSON in OUTPUT_FOLDER or 'JSON files', excluding the current image's own JSON. None if nothing is found."""
        search_folders = [self.cfg.OUTPUT_FOLDER]
        if os.path.abspath(processed_folder) != os.path.abspath(self.cfg.OUTPUT_FOLDER):
            search_folders.append(processed_folder)
        json_files = []
        for folder in search_folders:
            if os.path.exists(folder):
                json_files.extend(
                    os.path.join(folder, f)
                    for f in os.listdir(folder)
                    if f.lower().endswith('.json')
                )
        if not json_files:
            print(f"[ALIGNMENT] No JSON file found in '{JSON_DIR_NAME}'.")
            return None
        json_files = [p for p in json_files if os.path.abspath(p) != os.path.abspath(self.cfg.JSON_OUTPUT_PATH)]
        return json_files or None

    def _pick_best_matching_json(self, json_files):
        """Most-recent JSON belonging to the current image's building group if it has one, otherwise the plain most-recent JSON."""
        json_files.sort(key=os.path.getmtime, reverse=True)
        curr_filename = os.path.basename(self.cfg.CURRENT_IMAGE_PATH) if self.cfg.CURRENT_IMAGE_PATH else ""
        latest_json_path = json_files[0]
        if "__BLDG" in curr_filename:
            curr_bldg_tag = "__" + curr_filename.split("__")[-1].split(".")[0].split("-seg")[0]
            for candidate in json_files:
                if curr_bldg_tag in os.path.basename(candidate):
                    latest_json_path = candidate
                    break
        return latest_json_path

    def _find_image_by_recorded_path(self, original_filename, cartelle_ricerca):
        """Searches for the source image using the JSON's own recorded
        imagePath field."""
        if not original_filename:
            return None
        for cartella in cartelle_ricerca:
            candidate = os.path.join(cartella, original_filename)
            if os.path.exists(candidate):
                return candidate
        return None

    def _find_image_by_guessed_extension(self, latest_json_path, cartelle_ricerca):
        """Fallback when the recorded imagePath doesn't match: tries the JSON's own base name with common image extensions."""
        VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        base_name, _ = os.path.splitext(os.path.basename(latest_json_path))
        if base_name.endswith('-seg'):
            base_name = base_name[:-4]
        for cartella in cartelle_ricerca:
            for ext in VALID_EXTENSIONS:
                candidate = os.path.join(cartella, f"{base_name}{ext}")
                if os.path.exists(candidate):
                    return candidate
        return None

    def find_last_processed_session_asset(self):
        """Scans 'JSON files' to locate the latest JSON and its original photo in 'Images'.
        """
        try:
            CARTELLA_BASE = str(self.cfg.SCRIPT_DIR)
            processed_folder = os.path.join(CARTELLA_BASE, JSON_DIR_NAME)

            json_files = self._collect_candidate_json_files(processed_folder)
            if json_files is None:
                return None, None

            latest_json_path = self._pick_best_matching_json(json_files)

            with open(latest_json_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
                original_filename = meta.get("imagePath")

            # List of folders to search for the source image
            cartelle_ricerca = [
                self.cfg.IMAGE_FOLDER,                          # Current active folder
                os.path.join(CARTELLA_BASE, IMAGES_DIR_NAME),   # Standard photo folder
            ]

            found = self._find_image_by_recorded_path(original_filename, cartelle_ricerca)
            if found is None:
                found = self._find_image_by_guessed_extension(latest_json_path, cartelle_ricerca)

            if found is not None:
                return found, latest_json_path

            print(f"[ALIGNMENT WARNING] Found JSON {os.path.basename(latest_json_path)} but the original image cannot be found in the system paths.")
        except Exception as e:
            print(f"[RECOVERY ERROR] Error scanning the session database: {e}", file=sys.stderr)
        return None, None

    def _import_crack_comparator(self):
        """Imports the standalone comparator utility (reused, not
        duplicated) -- (None, None) if it can't be found."""
        try:
            from compare_and_filter_cracks import CrackComparator, LoadedJson
        except ImportError:
            print(" [GROUP ERROR] compare_and_filter_cracks.py not found in the same folder as this script.")
            return None, None
        return CrackComparator(self.cfg), LoadedJson

    def _collect_group_json_paths(self, bldg_tag, processed_folder):
        """Every already-exported JSON (OUTPUT_FOLDER + 'JSON files')
        tagged with this building group, deduplicated by path."""
        json_paths, seen = [], set()
        for folder in (self.cfg.OUTPUT_FOLDER, processed_folder):
            if os.path.exists(folder):
                for fname in os.listdir(folder):
                    if fname.lower().endswith('.json') and bldg_tag in fname:
                        candidate = os.path.join(folder, fname)
                        ap = os.path.abspath(candidate)
                        if ap not in seen:
                            seen.add(ap)
                            json_paths.append(candidate)
        return json_paths

    def _load_group_jsons(self, json_paths, LoadedJson):
        """Loads every group JSON; None (error already printed) if any
        of them can't be read."""
        try:
            return [LoadedJson(p) for p in json_paths]
        except Exception as e:
            print(f" [GROUP ERROR] Could not read the group's JSON files: {e}", file=sys.stderr)
            return None

    def _reload_current_image_if_affected(self, loaded_jsons):
        """Keeps the on-screen session in sync if the just-rewritten group files included the currently open image. Call AFTER the rewrite."""
        affected_current_image = any(
            os.path.abspath(lj.path) == os.path.abspath(self.cfg.JSON_OUTPUT_PATH) for lj in loaded_jsons
        )
        if affected_current_image:
            self.load_labelme_format()
            self.recalculate_masks()
            self.refresh_zoom_viewport()
            print(" [GROUP] Current image reloaded to reflect the discarded cracks.")

    def filter_incompatible_cracks_for_current_group(self):
        """[G] key handler: cross-checks every crack of the current building group across its exported photos by sinuosity, discarding any that disagree too much -- from every photo of the group, with confirmation first.
        """
        # The photo's own __BLDG tag: CURRENT_BUILDING_INDEX is the highest group number seen, not this photo's group.
        group = self._current_building_group()
        if group is None:
            print(" [GROUP] The current photo has no building group "
                  "(automatic assignment hasn't run on it yet -- you can assign one with [B]).")
            return

        comparator, LoadedJson = self._import_crack_comparator()
        if comparator is None:
            return

        processed_folder = self._json_folder()
        bldg_tag = f"__BLDG{group:03d}"

        json_paths = self._collect_group_json_paths(bldg_tag, processed_folder)
        if len(json_paths) < 2:
            print(f" [GROUP] Found only {len(json_paths)} saved photo(s) for group {bldg_tag[2:]} "
                  f"-- at least 2 photos of the same group are needed for a comparison.")
            return

        loaded_jsons = self._load_group_jsons(json_paths, LoadedJson)
        if loaded_jsons is None:
            return

        rows, incompatible, extra_note = comparator.compare(
            loaded_jsons, self.cfg.CRACK_COMPAT_SINUOSITY_THRESHOLD, self.cfg.CRACK_COMPAT_LENGTH_THRESHOLD
        )
        comparator.print_report(rows, self.cfg.CRACK_COMPAT_SINUOSITY_THRESHOLD, self.cfg.CRACK_COMPAT_LENGTH_THRESHOLD, extra_note)

        if not incompatible:
            print(f" [GROUP] Every crack in group {bldg_tag[2:]} is compatible across the {len(json_paths)} photos -- none discarded.")
            return

        # This action deletes shapes from disk, so confirm first.
        if not self._confirm_crack_filter_removal(bldg_tag, json_paths, incompatible):
            print(" [GROUP] Filter cancelled by the operator.")
            return

        comparator.remove_incompatible_and_save(loaded_jsons, incompatible, dry_run=False, make_backup=True, images_dir=None,
                                                 mask_dilation_px=self.cfg.CRACK_MASK_DILATION_PX)
        self._reload_current_image_if_affected(loaded_jsons)

        print(f" [GROUP] Done: {len(incompatible)} crack(s) discarded from {len(json_paths)} photo(s) of group {bldg_tag[2:]}.")

    def run_post_save_group_crack_check(self):
        """Automatic post-save trigger for filter_incompatible_cracks_for_current_group() -- runs after every save so the operator no longer has to press [G] by hand; still asks for confirmation before discarding anything.
        """
        print("\n[AUTO] Save completed -- automatically checking crack "
              "compatibility with the other photos in the building group (if available)...")
        self.filter_incompatible_cracks_for_current_group()


    def _set_help_scroll_from_y(self, y, ry0, track_h, max_off):
        """Maps a y coordinate onto a scroll offset within the track."""
        frac = (y - ry0) / track_h
        self.cfg.help_scroll_offset = max(0, min(max_off, round(frac * max_off)))
        self.refresh_zoom_viewport()

    def _drag_help_scrollbar(self, event, x, y):
        """Starts or continues dragging the help guide's scrollbar
        thumb."""
        rx0, ry0, rx1, ry1 = self.cfg.help_scrollbar_rect
        track_h = max(1, ry1 - ry0)
        max_off = self.cfg.help_scroll_max_offset
        if event == cv2.EVENT_LBUTTONDOWN and rx0 <= x <= rx1 and ry0 <= y <= ry1:
            self.cfg.help_scrollbar_dragging = True
            self._set_help_scroll_from_y(y, ry0, track_h, max_off)
        elif event == cv2.EVENT_MOUSEMOVE and self.cfg.help_scrollbar_dragging:
            self._set_help_scroll_from_y(y, ry0, track_h, max_off)

    def _handle_help_scrollbar_mouse(self, event, x, y):
        """Handles mouse input while the [?] guide is open: drags its
        scrollbar, ignores clicks anywhere else on the photo."""
        if self.cfg.help_scrollbar_rect is not None:
            self._drag_help_scrollbar(event, x, y)
        if event == cv2.EVENT_LBUTTONUP:
            self.cfg.help_scrollbar_dragging = False

    def _complete_calibration(self, real_x, real_y):
        """Second calibration click: computes and applies the new
        pixel-to-cm scale from the traced distance."""
        x1, y1 = self.cfg.calib_start
        dist_pixels = np.sqrt((real_x - x1)**2 + (real_y - y1)**2)
        if dist_pixels > 0:
            print(f"\n[CALIBRATION] Pixels traced: {dist_pixels:.2f} px")
            real_dist_cm = self._prompt_calibration_distance()
            if real_dist_cm is None:
                print("[CALIBRATION ERROR] Invalid input.")
            elif real_dist_cm > 0:
                self.cfg.PIXEL_TO_CM_SCALE = real_dist_cm / dist_pixels
                print(f"[CALIBRATION SUCCESS] New scale: {self.cfg.PIXEL_TO_CM_SCALE:.6f} cm/pixel")
        self.cfg.calib_start = None
        self.cfg.calibration_mode = False
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _handle_calibration_mouse(self, event, x, y):
        """Handles the two-click distance measurement for [L]/
        calibration mode."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        if self.cfg.calib_start is None:
            self.cfg.calib_start = (real_x, real_y)
        else:
            self._complete_calibration(real_x, real_y)

    def _find_nearest_crack_point(self, real_x, real_y, tolerance=None):
        """Nearest point across all saved cracks, optionally within a
        tolerance. Returns (None, None) if nothing qualifies."""
        best_dist = float('inf')
        best_crack_idx, best_pt_idx = None, None
        for idx, f in enumerate(self.cfg.saved_cracks):
            path = f.get('path')
            if not path or not self._crack_shown(f):
                continue
            for p_idx, pt in enumerate(path):
                dist = np.sqrt((real_x - pt[0]) ** 2 + (real_y - pt[1]) ** 2)
                if (tolerance is None or dist <= tolerance) and dist < best_dist:
                    best_dist = dist
                    best_crack_idx, best_pt_idx = idx, p_idx
        return best_crack_idx, best_pt_idx

    def _select_width_tract_start(self, real_x, real_y):
        """First [A] click: nearest point on ANY crack, within
        tolerance."""
        best_crack_idx, best_pt_idx = self._find_nearest_crack_point(real_x, real_y, tolerance=22)
        if best_crack_idx is not None:
            self.cfg.width_edit_state["pending_crack_idx"] = best_crack_idx
            self.cfg.width_edit_state["pending_i0"] = best_pt_idx
            self.cfg.width_edit_state["focused_crack_idx"] = None
            self.cfg.width_edit_state["focused_seg_idx"] = None
            print(f" [WIDTH] Starting point selected (crack #{best_crack_idx}). Click the ending point of the tract.")
        else:
            print(" [WIDTH] No crack found near the click.")

    def _find_nearest_point_on_crack(self, path, real_x, real_y):
        """Nearest point index on a SPECIFIC crack's path, no tolerance
        limit."""
        best_dist = float('inf')
        best_pt_idx = None
        for p_idx, pt in enumerate(path):
            dist = np.sqrt((real_x - pt[0]) ** 2 + (real_y - pt[1]) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_pt_idx = p_idx
        return best_pt_idx

    def _create_width_segment(self, fc, i0, i1):
        """Builds and focuses a new width_segments entry, auto-filled
        from the crack's real pixels."""
        auto_fill = self._autofill_tract_mask(self.cfg.saved_cracks[fc]['path'], i0, i1)
        new_seg = {'i0': i0, 'i1': i1, 'width_px': 0, 'fill': auto_fill,
                   'margin_left_px': 0, 'margin_right_px': 0}
        self.cfg.saved_cracks[fc].setdefault('width_segments', []).append(new_seg)
        self.cfg.width_edit_state["focused_crack_idx"] = fc
        self.cfg.width_edit_state["focused_seg_idx"] = len(self.cfg.saved_cracks[fc]['width_segments']) - 1
        return auto_fill

    def _print_width_tract_selected(self, fc, i0, i1, auto_fill):
        """Prints the tract-selected status message, worded differently
        for an auto-filled vs. a faint (unfilled) tract."""
        if auto_fill:
            print(f" [WIDTH] Tract selected: crack #{fc}, {i1 - i0 + 1} points. "
                  f"Automatic fill applied from the crack's pixels in the photo. "
                  f"Use [+]/[-] to refine it (widen/narrow, current: 0px). "
                  f"Click elsewhere for a new tract, [A] to exit.")
        else:
            print(f" [WIDTH] Tract selected: crack #{fc}, {i1 - i0 + 1} points. "
                  f"No fill automatically detected in this tract (crack too faint). "
                  f"Use [+]/[-] to widen it manually (current: 0px per side). "
                  f"Click elsewhere for a new tract, [A] to exit.")

    def _select_width_tract_end(self, real_x, real_y):
        """Second [A] click: nearest point on the SAME crack, then
        creates the width segment between the two indices."""
        fc = self.cfg.width_edit_state["pending_crack_idx"]
        path = self.cfg.saved_cracks[fc].get('path') if 0 <= fc < len(self.cfg.saved_cracks) else None
        if path:
            best_pt_idx = self._find_nearest_point_on_crack(path, real_x, real_y)
            i0, i1 = self.cfg.width_edit_state["pending_i0"], best_pt_idx
            if i0 is not None and i1 is not None:
                if i0 > i1:
                    i0, i1 = i1, i0
                auto_fill = self._create_width_segment(fc, i0, i1)
                self._print_width_tract_selected(fc, i0, i1, auto_fill)
        else:
            print(" [WIDTH] The selected crack is no longer available, try again.")
        self.cfg.width_edit_state["pending_crack_idx"] = None
        self.cfg.width_edit_state["pending_i0"] = None

    def _handle_width_edit_mouse(self, event, x, y):
        """Handles the two-click tract selection for [A]/width-edit
        mode."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        if self.cfg.width_edit_state["pending_crack_idx"] is None:
            self._select_width_tract_start(real_x, real_y)
        else:
            self._select_width_tract_end(real_x, real_y)
        self.refresh_zoom_viewport()

    def _anchor_translate_crack(self, real_x, real_y):
        """First [T] click: anchors the nearest point on any crack,
        within tolerance."""
        best_dist = float('inf')
        for idx, f in enumerate(self.cfg.saved_cracks):
            if 'path' in f and self._crack_shown(f):
                for pt in f['path']:
                    dist = np.sqrt((real_x - pt[0])**2 + (real_y - pt[1])**2)
                    if dist <= 22 and dist < best_dist:
                        best_dist = dist
                        self.cfg.translate_state["idx"] = idx
                        self.cfg.translate_state["start"] = (pt[0], pt[1])
        if self.cfg.translate_state["idx"] is not None:
            print(f" [TRANSLATE] Crack #{self.cfg.translate_state['idx']} anchored. Now click on the REAL crack in the image.")

    def _apply_translate_snap(self, f, shifted_start, shifted_end, nuovo_path):
        """Commits a successful [T] snap: backs up the old shape (for
        Undo), then overwrites it with the new A* path."""
        backup = {'index': self.cfg.translate_state["idx"], 'start': f['start'], 'end': f['end'], 'path': f['path']}
        f['path'] = nuovo_path
        f['start'] = list(shifted_start)
        f['end'] = list(shifted_end)
        print(f" [AUTOMATIC SNAP COMPLETE] Crack #{self.cfg.translate_state['idx']} realigned to the real fracture. Click another point for another correction, or press [T] to exit.")
        self.cfg.action_history.append(('crack_extension', backup))
        self.recalculate_masks()

    def _snap_translate_crack(self, real_x, real_y):
        """Second [T] click: re-traces the anchored crack via A* against
        the real edge near the clicked point."""
        f = self.cfg.saved_cracks[self.cfg.translate_state["idx"]]
        dx = real_x - self.cfg.translate_state["start"][0]
        dy = real_y - self.cfg.translate_state["start"][1]
        if 'start' not in f or 'end' not in f:
            print(f" [AUTOMATIC SNAP FAILED] Crack #{self.cfg.translate_state['idx']} has no valid start/end points.")
            return
        shifted_start = (f['start'][0] + dx, f['start'][1] + dy)
        shifted_end = (f['end'][0] + dx, f['end'][1] + dy)
        nuovo_path = self.a_star_pathfinding(shifted_start, shifted_end, 'crack')
        if nuovo_path:
            self._apply_translate_snap(f, shifted_start, shifted_end, nuovo_path)
        else:
            print(f" [AUTOMATIC SNAP FAILED] No credible edge found near the clicked point: crack #{self.cfg.translate_state['idx']} was not modified. Try again clicking closer to the real fracture.")

    def _handle_translate_mouse(self, event, x, y):
        """Handles the two-click re-snap for [T]/translate mode."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        if self.cfg.translate_state["start"] is None:
            self._anchor_translate_crack(real_x, real_y)
        else:
            self._snap_translate_crack(real_x, real_y)
            self.cfg.translate_state["start"] = None
            self.cfg.translate_state["idx"] = None
        self.refresh_zoom_viewport()

    def _edit_mode_select_node(self, x, y):
        """[E] click: selects the nearest detachment click-node within
        tolerance, if any."""
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        for p_idx, d in enumerate(self.cfg.saved_detachments):
            if 'click_nodes' in d:
                for n_idx, pt in enumerate(d['click_nodes']):
                    if abs(real_x - pt[0]) <= 22 and abs(real_y - pt[1]) <= 22:
                        self.cfg.selected_edit_poly = p_idx
                        self.cfg.selected_edit_idx = n_idx
                        print(f"[EDIT] Real node {n_idx} of detachment #{p_idx} anchored")
                        return

    def _rebuild_detachment_path_from_nodes(self, d):
        """Regenerates a detachment's whole A* path from its (possibly
        just-moved) click_nodes, including the closing segment."""
        nuovo_path = [d['click_nodes'][0]]
        for i in range(len(d['click_nodes']) - 1):
            segmento = self.a_star_pathfinding(d['click_nodes'][i], d['click_nodes'][i+1], 'detachment')
            if segmento:
                nuovo_path.extend(segmento[1:])
            else:
                nuovo_path.append(d['click_nodes'][i+1])
        segmento_chiusura = self.a_star_pathfinding(d['click_nodes'][-1], d['click_nodes'][0], 'detachment')
        if segmento_chiusura:
            nuovo_path.extend(segmento_chiusura[1:])
        d['path'] = nuovo_path

    def _edit_mode_drag_node(self, x, y):
        """[E] drag: moves the selected node and live-recomputes the
        whole polygon's A* outline."""
        if self.cfg.selected_edit_poly is None or self.cfg.selected_edit_idx is None:
            return
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        d = self.cfg.saved_detachments[self.cfg.selected_edit_poly]
        d['click_nodes'][self.cfg.selected_edit_idx] = (real_x, real_y)
        self._rebuild_detachment_path_from_nodes(d)
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _edit_mode_release_node(self):
        """[E] release: finalizes the drag."""
        if self.cfg.selected_edit_poly is not None:
            print("[EDIT] Outline recalculated and saved along the mask.")
            self.cfg.selected_edit_poly = None
            self.cfg.selected_edit_idx = None
            self.recalculate_masks()
            self.refresh_zoom_viewport()

    def _handle_edit_mode_mouse(self, event, x, y):
        """Handles node-dragging for [E]/edit mode."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._edit_mode_select_node(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            self._edit_mode_drag_node(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._edit_mode_release_node()

    def _delete_crack_near(self, real_x, real_y):
        """Deletes the first crack with a start/end marker within click
        tolerance. Returns True if one was deleted. Cracks whose markers are hidden (v1.4.0) are skipped."""
        tolleranza_click = 22
        for idx, f in enumerate(self.cfg.saved_cracks):
            if not self._crack_shown(f) or self._crack_number_hidden(f):
                continue
            for k_p in ['start', 'end']:
                if k_p in f:
                    kp_x, kp_y = f[k_p]
                    if abs(real_x - kp_x) <= tolleranza_click and abs(real_y - kp_y) <= tolleranza_click:
                        removed_crack = self.cfg.saved_cracks.pop(idx)
                        self.cfg.action_history.append(('crack_delete', removed_crack))
                        self.recalculate_masks()
                        self.refresh_zoom_viewport()
                        return True
        return False

    def _start_new_crack_trace(self, real_x, real_y):
        """First click of a new crack trace: anchors the start point."""
        self.cfg.redo_history.clear()
        self.cfg.temp_start = (real_x, real_y)
        self.cfg.temp_path = [self.cfg.temp_start]
        self.cfg.trace_waypoints, self.cfg.trace_partial_path = [], []
        if self.cfg.hover_extension_index is not None:
            self.cfg.action_history.append(('crack_extension_start', self.cfg.hover_extension_index, self.cfg.hover_extension_mode))
        else:
            self.cfg.action_history.append('crack_start')

    def _add_trace_waypoint(self, point):
        """Shift+click while tracing (v1.0.7): an intermediate point the crack must pass THROUGH, so the route
        cannot follow a shadow edge instead. As many as needed (TRACE_MAX_WAYPOINTS, None = no limit);
        the route so far is shown right away."""
        cfg = self.cfg
        if cfg.TRACE_MAX_WAYPOINTS is not None and len(cfg.trace_waypoints) >= cfg.TRACE_MAX_WAYPOINTS:
            print(f" [TRACE] At most {cfg.TRACE_MAX_WAYPOINTS} intermediate points: click (without Shift) on the END.")
            return
        partial = self._guided_route([cfg.temp_start] + cfg.trace_waypoints + [point])
        if not partial:
            print(" [TRACE] No route to that point: Shift+click closer to the crack.")
            return
        cfg.trace_waypoints.append(point)
        cfg.trace_partial_path = partial
        cfg.temp_path = list(partial)
        print(f" [TRACE] Intermediate point {len(cfg.trace_waypoints)} set. "
              "Shift+click another one, or click the END of the crack. [U] removes it.")
        self.refresh_zoom_viewport()

    def _trace_through_waypoints(self, end_point):
        """Route from the start to end_point ([] if it fails). With no intermediate point it is exactly the
        plain A* start-to-end trace; through Shift+clicked points it is the guided route (guided_trace.py)."""
        cfg = self.cfg
        if not cfg.trace_waypoints:
            return self.a_star_pathfinding(cfg.temp_start, end_point, 'crack')
        return self._guided_route([cfg.temp_start] + cfg.trace_waypoints + [end_point])

    def _complete_new_crack_trace(self, end_point):
        """Second click of a new crack trace: traces via A* (through any Shift+clicked
        intermediate points) and, if successful, saves the new crack."""
        computed_path = self._trace_through_waypoints(end_point)
        marked_uncertain = False
        if computed_path:
            n_before = len(self.cfg.saved_cracks)
            marked_uncertain = self._store_new_trace(computed_path, end_point)
            self.cfg.temp_start = None
            self.cfg.temp_path.clear()
            self.cfg.trace_waypoints, self.cfg.trace_partial_path = [], []
            # v1.3.0 [Warn uncertain]: weak new cracks are proposed as uncertain (operator confirms).
            marked_uncertain = self._warn_uncertain_new_cracks(self.cfg.saved_cracks[n_before:]) or marked_uncertain
        self.recalculate_masks()
        if marked_uncertain:
            self._save_after_uncertain_trace()
        self.refresh_zoom_viewport()

    def _store_new_trace(self, computed_path, end_point):
        """Adds the traced crack -- or, v1.2.0, one crack per continuous piece when the route crosses a gap
        with no crack (interrupted_trace.py). Returns whether it was marked uncertain (saved right away)."""
        pieces = self._interrupted_trace_pieces(computed_path)
        if len(pieces) > 1:
            new_crack = self._store_interrupted_trace(pieces)[-1]
            self.cfg.last_traced_crack = new_crack
            return self._is_manual_uncertain(new_crack)
        new_crack = {
            'start': self.cfg.temp_start,
            'end': end_point,
            'path': computed_path,
            'active': True,
            'session_id': str(time.time())
        }
        marked_uncertain = self._mark_new_crack_if_uncertain(new_crack)   # v1.1.0 [Uncertain crack]
        self.cfg.saved_cracks.append(new_crack)
        self.cfg.last_traced_crack = new_crack  # the crack [Alternative route] works on
        self.cfg.action_history.append('crack')
        return marked_uncertain

    def _crack_tool_click(self, x, y, flags=0):
        """Dispatches a crack-tool click: delete-by-proximity (only with no trace in progress, and never with
        Ctrl/Cmd held, v1.3.0), else start/complete a trace; Shift+click while tracing adds an intermediate point.
        v1.4.0: a plain click ON a crack line (no trace in progress) hides / shows its number; Shift+click or
        Ctrl/Cmd+click there starts a trace instead. Not in [Edit extremes], where every number is hidden anyway."""
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        keep_cracks = bool(flags & cv2.EVENT_FLAG_CTRLKEY)
        if self.cfg.temp_start is None and not keep_cracks and self._delete_crack_near(real_x, real_y):
            return
        if (self.cfg.temp_start is None and not keep_cracks and not flags & cv2.EVENT_FLAG_SHIFTKEY
                and not self.cfg.crack_extremes_state["active"] and self._toggle_crack_number_at(real_x, real_y)):
            return
        if self.cfg.temp_start is None:
            self._start_new_crack_trace(real_x, real_y)
        elif flags & cv2.EVENT_FLAG_SHIFTKEY:
            self._add_trace_waypoint((real_x, real_y))
        else:
            self._complete_new_crack_trace((real_x, real_y))

    def _crack_tool_preview(self, x, y):
        """Live-updates the in-progress trace's preview line (after the route traced so far, if any)."""
        if self.cfg.temp_start is not None:
            real_x, real_y = self.transform_window_to_real_coords(x, y)
            head = self.cfg.trace_partial_path if self.cfg.trace_waypoints else [self.cfg.temp_start]
            self.cfg.temp_path = list(head) + [(real_x, real_y)]
            self.refresh_zoom_viewport()

    def _handle_crack_tool_mouse(self, event, x, y, flags=0):
        """Handles the crack tool's clicks/drag preview."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._crack_tool_click(x, y, flags)
        elif event == cv2.EVENT_MOUSEMOVE:
            self._crack_tool_preview(x, y)

    def _delete_detachment_near(self, real_x, real_y):
        """Deletes the first detachment whose start marker is within
        click tolerance. Returns True if one was deleted."""
        tolleranza_click = 22
        for idx, d in enumerate(self.cfg.saved_detachments):
            if 'path' in d and len(d['path']) > 0:
                d_sx, d_sy = d['path'][0]
                if abs(real_x - d_sx) <= tolleranza_click and abs(real_y - d_sy) <= tolleranza_click:
                    removed_detachment = self.cfg.saved_detachments.pop(idx)
                    self.cfg.action_history.append(('detachment_delete', removed_detachment))
                    self.recalculate_masks()
                    self.refresh_zoom_viewport()
                    return True
        return False

    def _add_detachment_node(self, real_x, real_y):
        """Adds one click-node to the in-progress polygon, tracing an
        A* segment from the previous node."""
        if len(self.cfg.temp_nodes) == 0:
            self.cfg.redo_history.clear()
            self.cfg.user_clicked_nodes = [(real_x, real_y)]
            self.cfg.temp_nodes.append((real_x, real_y))
        else:
            ultimo_punto = self.cfg.temp_nodes[-1]
            nuovo_punto = (real_x, real_y)
            self.cfg.user_clicked_nodes.append(nuovo_punto)
            computed_segment = self.a_star_pathfinding(ultimo_punto, nuovo_punto, 'detachment')
            if computed_segment:
                self.cfg.temp_nodes.extend(computed_segment[1:])
            else:
                self.cfg.temp_nodes.append(nuovo_punto)
        self.cfg.action_history.append('detachment_node')
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _detachment_tool_click(self, x, y):
        """Dispatches a detachment-tool click: delete-by-proximity, or
        add a new polygon node."""
        real_x, real_y = self.transform_window_to_real_coords(x, y)
        if self._delete_detachment_near(real_x, real_y):
            return
        self._add_detachment_node(real_x, real_y)

    def _detachment_tool_preview(self, x, y):
        """Live-updates the in-progress polygon's preview segment."""
        if len(self.cfg.temp_nodes) > 0:
            real_x, real_y = self.transform_window_to_real_coords(x, y)
            ultimo_punto = self.cfg.temp_nodes[-1]
            nuovo_punto = (real_x, real_y)
            preview_segment = self.a_star_pathfinding(ultimo_punto, nuovo_punto, 'detachment')
            if preview_segment:
                self.cfg.temp_path = list(self.cfg.temp_nodes) + preview_segment[1:]
            else:
                self.cfg.temp_path = list(self.cfg.temp_nodes) + [nuovo_punto]
            self.refresh_zoom_viewport()

    def _handle_detachment_tool_mouse(self, event, x, y):
        """Handles the detachment tool's clicks/drag preview."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._detachment_tool_click(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            self._detachment_tool_preview(x, y)

    def mouse_callback(self, event, x, y, flags, param):
        """Handles mouse clicks, transforming window coordinates into real image pixels with A* edge/user-node edit support."""
        try:
            if self.cfg.queue_idle:
                return  # no photo on screen
            if self.cfg.file_view is not None:
                return  # v2.11.0: a file is on the canvas, view only
            if self.cfg.show_help_menu:
                self._handle_help_scrollbar_mouse(event, x, y)
                return

            if event == cv2.EVENT_MOUSEMOVE:
                self._update_crack_label_hover(x, y)   # v1.3.0 [Crack labels]; the move still reaches the tool

            if self.cfg.calibration_mode:
                self._handle_calibration_mouse(event, x, y)
                return

            if self.cfg.portion_state["active"]:
                self._handle_building_portion_mouse(event, x, y)
                return

            if self.cfg.eraser_state["active"]:
                # v1.0.8: ahead of Zoom window, so dragging erases even while that tool is on.
                self._handle_eraser_mouse(event, x, y)
                return

            if self.cfg.crack_relabel_mode is not None:
                # v1.3.0 Make uncertain / Make normal (Ctrl/Cmd+C, Ctrl/Cmd+U): a click picks the crack to change.
                self._handle_crack_relabel_mouse(event, x, y)
                return

            if self.cfg.sam_accept_state["active"]:
                # v2.0.0 [SAM click to accept]: a click near a crack accepts the model's crack there.
                self._handle_sam_accept_mouse(event, x, y)
                return

            if self.cfg.crack_branch_merge_state["active"]:
                # v1.5.0 [Merge crack branches]: first click = main crack, next clicks = its branches.
                self._handle_crack_branch_merge_mouse(event, x, y)
                return

            if self.cfg.crack_extremes_state["active"] and self._extremes_owns_event(event, x, y):
                # v1.4.0: a red end dot (picked or pressed) wins over Zoom window, so it can be dragged there too.
                self._handle_crack_extremes_mouse(event, x, y, flags)
                return

            if self.cfg.zoom_window_state["active"]:
                # Drags zoom; plain clicks and hover moves go on to the tool below (tracing while zoomed).
                event = self._handle_zoom_window_mouse(event, x, y)
                if event is None:
                    return

            if self.cfg.crack_extremes_state["active"]:
                # v1.4.0 [Edit extremes]: clicks pick a red end dot, then the point the crack should reach.
                self._handle_crack_extremes_mouse(event, x, y, flags)
                return

            if self.cfg.alt_route_state["active"]:
                self._handle_alt_route_mouse(event, x, y)
                return

            if self.cfg.crack_report_state["active"]:
                self._handle_crack_report_mouse(event, x, y)
                return

            if self.cfg.width_edit_state["active"]:
                self._handle_width_edit_mouse(event, x, y)
                return

            if self.cfg.translate_state["active"]:
                self._handle_translate_mouse(event, x, y)
                return

            if self.cfg.crack_cut_join_state["mode"] is not None:
                self._handle_cut_join_mouse(event, x, y)
                return

            if self.cfg.edit_mode:
                self._handle_edit_mode_mouse(event, x, y)
                return

            if self.cfg.current_tool == 'crack':
                self._handle_crack_tool_mouse(event, x, y, flags)
            elif self.cfg.current_tool == 'detachment':
                self._handle_detachment_tool_mouse(event, x, y)
            elif self.cfg.current_tool == 'ignore':
                self._handle_ignore_tool_mouse(event, x, y, flags)

        except Exception as e:
            print(f"[MOUSE EXCEPTION] Error: {e}", file=sys.stderr)

    def _compute_total_hud_elements(self):
        """Real-time count of every saved crack + detachment in this
        session."""
        return len(self.cfg.saved_cracks) + len(self.cfg.saved_detachments)

    def _resolve_building_hud_text(self, filename, total_elements):
        """Builds the BUILDING status line's text and color, based on
        whether the filename carries a group tag."""
        if "__BLDG" not in filename:
            return "BUILDING: NOT ASSIGNED (Press 'R')", (80, 175, 235)  # Softened orange -- needs attention
        try:
            bldg_text = filename.split("__")[-1]
            if bldg_text.lower().endswith('.jpg') or bldg_text.lower().endswith('.png') or bldg_text.lower().endswith('.jpeg'):
                bldg_text = os.path.splitext(bldg_text)[0]
            if bldg_text.endswith("-seg"):
                bldg_text = bldg_text[:-4]
            return f"BUILDING: {bldg_text} | ELEMENTS: {total_elements}", (110, 210, 110)  # Softened green -- assigned OK
        except Exception:
            return "BUILDING: NAME PARSING ERROR", (90, 90, 235)  # Softened red -- error

    def _draw_hud_text_with_shadow(self, win_out_canvas, hud_text, text_color, y_pos=None):
        """Draws the HUD line with a black contrast shadow behind it."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        f_scale = 1.1 if self.cfg.hud_large_size else 0.60
        f_thick = 3 if self.cfg.hud_large_size else 2
        if y_pos is None:
            # Fallback position matching the original fixed layout, for any
            # caller not passing the dynamic one _draw_hud_stack computes.
            y_pos = 180 if self.cfg.hud_large_size else 140
        position = (15, y_pos)
        cv2.putText(win_out_canvas, hud_text, (position[0] + 1, position[1] + 1), font, f_scale, (0, 0, 0), f_thick + 1, cv2.LINE_AA)
        cv2.putText(win_out_canvas, hud_text, position, font, f_scale, text_color, f_thick, cv2.LINE_AA)

    def draw_building_hud_overlay(self, win_out_canvas, y_pos=None):
        """Draws, overlaid on the window canvas, the current building code,
        the tracing status, and the total number of elements currently loaded.
        """
        if self.cfg.CURRENT_IMAGE_PATH is None:
            return
        # Shares the [J]/Info toggle with the status/metrics panel above.
        if not self.cfg.show_info_overlay or self._is_crack_report_shown():
            return

        filename = os.path.basename(self.cfg.CURRENT_IMAGE_PATH)
        total_elements = self._compute_total_hud_elements()
        hud_text, text_color = self._resolve_building_hud_text(filename, total_elements)
        self._draw_hud_text_with_shadow(win_out_canvas, hud_text, text_color, y_pos)

    def _paint_temp_crack_preview(self, scene, region=None):
        """Paints the in-progress crack trace onto the scene, before
        any zoom/crop. region=(y0, y1, x0, x1): scene is that crop of the image."""
        y0, y1, x0, x1 = region if region is not None else (0, self.cfg.H_img, 0, self.cfg.W_img)
        if len(self.cfg.temp_path) > 1 and self.cfg.current_tool == 'crack':
            for pt in self.cfg.temp_path:
                pt_x, pt_y = int(pt[0]), int(pt[1])
                if x0 <= pt_x < x1 and y0 <= pt_y < y1:
                    scene[pt_y - y0, pt_x - x0] = self._temp_trace_bgr()

    def _ensure_visual_mask_shape(self, mask, h_actual, w_active):
        """Creates or resizes a visual mask (blue/green fill) to match
        the scene's current size. Returns the (possibly new) mask."""
        if mask is None or mask.size == 0 or len(mask.shape) < 2:
            return np.zeros((h_actual, w_active), dtype=np.uint8)
        elif mask.shape[:2] != (h_actual, w_active):
            return cv2.resize(mask, (w_active, h_actual), interpolation=cv2.INTER_NEAREST)
        return mask

    def _paint_width_segment_fills(self, scene, h_actual, w_active, region=None):
        """Paints every width-edited tract's real fill shape, for every
        saved crack -- not just the one currently focused."""
        for _wf in self.cfg.saved_cracks:
            if not _wf.get('active', True) or not self._crack_shown(_wf) or not self._crack_class_shown(_wf):
                continue
            _wf_path = _wf.get('path')
            if not _wf_path:
                continue
            for _wseg in (_wf.get('width_segments') or []):
                try:
                    _wi0, _wi1 = int(_wseg.get('i0', 0)), int(_wseg.get('i1', 0))
                except (TypeError, ValueError):
                    continue
                if _wi0 > _wi1:
                    _wi0, _wi1 = _wi1, _wi0
                _wi0 = max(0, _wi0)
                _wi1 = min(len(_wf_path) - 1, _wi1)
                if _wi0 > _wi1:
                    continue
                # v2.0.1: painted only inside the tract's bounding box -- a full-photo mask per tract per frame
                # made the view sluggish on 4K photos with many (SAM) cracks.
                entry = self._width_segment_cached(_wf_path, _wi0, _wi1, _wseg, h_actual, w_active)
                if entry is None:
                    continue
                (by0, by1, bx0, bx1), sub = entry
                y0, y1, x0, x1 = region if region is not None else (0, h_actual, 0, w_active)
                iy0, iy1, ix0, ix1 = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
                if iy0 >= iy1 or ix0 >= ix1:
                    continue
                view = scene[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
                view[sub[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0] == 255] = self._crack_display_bgr(_wf)

    def _width_segment_display_mask(self, path, i0, i1, seg, height, width, region):
        """Display-only, cached version of _render_width_segment_mask() cropped to region:
        re-measuring every tract on every frame made zoomed panning sluggish.
        The key covers the path's points and every tract setting, so any edit re-renders it."""
        entry = self._width_segment_cached(path, i0, i1, seg, height, width)
        y0, y1, x0, x1 = region if region is not None else (0, height, 0, width)
        out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        if entry is not None:
            (by0, by1, bx0, bx1), sub = entry
            iy0, iy1, ix0, ix1 = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
            if iy0 < iy1 and ix0 < ix1:
                out[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = sub[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
        return out

    def _width_segment_cached(self, path, i0, i1, seg, height, width):
        """((by0, by1, bx0, bx1), sub-mask) of a tract's fill, or None when empty; cached by its content."""
        fill = seg.get('fill')
        key = (hash(tuple((int(p[0]), int(p[1])) for p in path)), i0, i1, height, width,
               repr(sorted((k, v) for k, v in seg.items() if k != 'fill')), id(fill), len(fill or ()))
        cache = self.__dict__.setdefault('_width_mask_cache', {})
        if key not in cache:
            full = self._render_width_segment_mask(path, i0, i1, seg, height, width)
            ys, xs = np.nonzero(full)
            if len(cache) > 4096:   # v2.0.1: was 256 -- more SAM tracts than that re-rendered every frame
                cache.clear()
            if ys.size == 0:
                cache[key] = None
            else:
                by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                cache[key] = ((by0, by1, bx0, bx1), full[by0:by1, bx0:bx1].copy())
        return cache[key]

    @staticmethod
    def _crop_to_region(mask, region):
        """mask[y0:y1, x0:x1] for region=(y0, y1, x0, x1); the mask itself when region is None."""
        if region is None:
            return mask
        y0, y1, x0, x1 = region
        return mask[y0:y1, x0:x1]

    def _paint_blue_crack_overlay(self, scene, k, h_actual, w_active, region=None):
        """Paints the blue crack fill, gated by [N]. Detachments (green)
        are intentionally not gated by this same flag."""
        if not self.cfg.show_crack_overlay:
            return
        mb = cv2.dilate(self._crop_to_region(self._display_blue_mask(), region), k)
        scene[mb == 255] = (255, 0, 0)
        self._paint_red_uncertain_overlay(scene, k, h_actual, w_active, region)
        self._paint_width_segment_fills(scene, h_actual, w_active, region)

    def _paint_green_detachment_overlay(self, scene, k, region=None):
        """Alpha-blends the green detachment fill onto the scene --
        always shown, never gated by [N]."""
        mv = cv2.dilate(self._crop_to_region(self.cfg.green_visual_mask, region), k)
        if np.any(mv == 255):
            overlay = scene.copy()
            overlay[mv == 255] = (0, 200, 0)
            alpha_blend = 0.35
            cv2.addWeighted(overlay, alpha_blend, scene, 1 - alpha_blend, 0, scene)

    def _paint_width_edit_live_preview(self, scene, h_actual, w_active, region=None):
        """Highlights the focused width-edit tract in yellow, at its
        current width, for live comparison against the real photo."""
        if not (self.cfg.width_edit_state["active"] and self.cfg.width_edit_state["focused_crack_idx"] is not None):
            return
        fc = self.cfg.width_edit_state["focused_crack_idx"]
        fs = self.cfg.width_edit_state["focused_seg_idx"]
        if not (0 <= fc < len(self.cfg.saved_cracks)):
            return
        segs = self.cfg.saved_cracks[fc].get('width_segments', [])
        if fs is None or not (0 <= fs < len(segs)):
            return
        seg = segs[fs]
        seg_path = self.cfg.saved_cracks[fc].get('path', [])
        i0, i1 = seg.get('i0', 0), seg.get('i1', -1)
        if not (0 <= i0 <= i1 < len(seg_path)):
            return
        seg_mask = self._width_segment_display_mask(seg_path, i0, i1, seg, h_actual, w_active, region)
        if np.any(seg_mask):
            preview_overlay = scene.copy()
            preview_overlay[seg_mask == 255] = (0, 255, 255)  # bright yellow highlight
            cv2.addWeighted(preview_overlay, 0.55, scene, 0.45, 0, scene)

    def _compute_zoom_roi(self, scene, h_actual, w_active, origin=(0, 0)):
        """Crops the scene to the current zoom box, resetting it to the
        full frame if it's ever invalid. origin: image position of scene[0, 0]."""
        z_xmin, z_ymin, z_xmax, z_ymax = self.cfg.zoom_box
        x0, y0, x1, y1 = int(z_xmin), int(z_ymin), int(z_xmax), int(z_ymax)

        if x1 <= x0 or y1 <= y0 or x0 < 0 or y0 < 0 or x1 > w_active or y1 > h_actual:
            x0, y0, x1, y1 = 0, 0, w_active, h_actual
            self.cfg.zoom_box = [0, 0, w_active, h_actual]

        ox, oy = origin
        roi = scene[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        if roi.size == 0 or len(roi.shape) < 2:
            roi = scene.copy()
        return roi

    def _resize_roi_to_window(self, roi):
        """Resizes the (zoomed) ROI to the real window's current size,
        falling back to 1200x900 if the window isn't available."""
        window_rect = cv2.getWindowImageRect("Crack Detector Workspace")
        if window_rect is not None and len(window_rect) >= 4:
            _, _, w_win, h_win = window_rect
            if w_win > 100 and h_win > 100:
                return cv2.resize(roi, (w_win, h_win), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(roi, (1200, 900), interpolation=cv2.INTER_LINEAR)

    def _draw_detachment_outline_and_marker(self, win_out, d, marker_dim):
        """Draws one detachment's red outline plus its start-node
        triangle marker (filled if active, hollow if soft-deleted)."""
        window_poly_pts = []
        for pt_real in d['path']:
            wx_p, wy_p = self.transform_real_to_window_coords(int(pt_real[0]), int(pt_real[1]))
            window_poly_pts.append([wx_p, wy_p])
        cv2.polylines(win_out, [np.array(window_poly_pts, dtype=np.int32)], True, (0, 0, 255), 2)

        d_sx, d_sy = d['path'][0][0], d['path'][0][1]
        wx, wy = self.transform_real_to_window_coords(int(d_sx), int(d_sy))
        if not (0 <= wx < 1200 and 0 <= wy < 900):
            return
        triangle_pts = np.array([[wx, wy-marker_dim], [wx-marker_dim, wy+marker_dim], [wx+marker_dim, wy+marker_dim]], dtype=np.int32)
        cv2.polylines(win_out, [triangle_pts], True, (0, 0, 255), 2)
        if d.get('active', True):
            inner_dim = int(marker_dim * 0.4)
            inner_triangle_pts = np.array([[wx, wy-inner_dim], [wx-inner_dim, wy+inner_dim], [wx+inner_dim, wy+inner_dim]], dtype=np.int32)
            cv2.fillPoly(win_out, [inner_triangle_pts], (0, 0, 255))

    def _draw_detachment_markers(self, win_out, marker_dim):
        """Draws every saved detachment's outline/marker."""
        for d in self.cfg.saved_detachments:
            if 'path' in d and len(d['path']) > 0:
                self._draw_detachment_outline_and_marker(win_out, d, marker_dim)

    def _draw_in_progress_detachment_trace(self, win_out, marker_dim):
        """Draws the polygon currently being clicked out for a new
        detachment, not yet closed with [Y]."""
        if not (self.cfg.current_tool == 'detachment' and (self.cfg.temp_nodes or self.cfg.temp_path)):
            return
        tracciato_corrente = self.cfg.temp_path if len(self.cfg.temp_path) > 0 else self.cfg.temp_nodes
        window_temp_pts = []
        for idx, n in enumerate(tracciato_corrente):
            wx, wy = self.transform_real_to_window_coords(int(n[0]), int(n[1]))
            window_temp_pts.append([wx, wy])

            if idx == 0 and len(self.cfg.temp_nodes) > 0:
                if 0 <= wx < 1200 and 0 <= wy < 900:
                    cv2.polylines(win_out, [np.array([[wx, wy-marker_dim], [wx-marker_dim, wy+marker_dim], [wx+marker_dim, wy+marker_dim]], dtype=np.int32)], True, (0, 0, 255), 2)
            elif idx > 0 and len(self.cfg.temp_nodes) > idx:
                if 0 <= wx < 1200 and 0 <= wy < 900 and n in self.cfg.temp_nodes:
                    cv2.circle(win_out, (wx, wy), 4, (0, 255, 255), -1)

        if len(window_temp_pts) > 1:
            cv2.polylines(win_out, [np.array(window_temp_pts, dtype=np.int32)], False, (0, 0, 255), 2)

    def _draw_edit_mode_indicator(self, win_out):
        """Draws the "EDIT MODE ACTIVE" text while [E] is on."""
        if not self.cfg.edit_mode:
            return
        e_scale = 1.2 if self.cfg.hud_large_size else 0.65
        e_thick = 3 if self.cfg.hud_large_size else 2
        cv2.putText(win_out, "EDIT MODE ACTIVE", (15, 135 if self.cfg.hud_large_size else 120), cv2.FONT_HERSHEY_SIMPLEX, e_scale, (0, 165, 255), e_thick, cv2.LINE_AA)

    def _draw_translate_click_nodes(self, win_out):
        """Draws every detachment click-node, plus a green ring around
        the one currently selected for editing."""
        for d in self.cfg.saved_detachments:
            if 'click_nodes' in d:
                for pt in d['click_nodes']:
                    wx, wy = self.transform_real_to_window_coords(int(pt[0]), int(pt[1]))
                    if 0 <= wx < 1200 and 0 <= wy < 900:
                        cv2.circle(win_out, (wx, wy), 5, (0, 165, 255), -1)

        if self.cfg.selected_edit_poly is not None and self.cfg.selected_edit_idx is not None:
            pt_active = self.cfg.saved_detachments[self.cfg.selected_edit_poly]['click_nodes'][self.cfg.selected_edit_idx]
            wx, wy = self.transform_real_to_window_coords(int(pt_active[0]), int(pt_active[1]))
            if 0 <= wx < 1200 and 0 <= wy < 900:
                cv2.circle(win_out, (wx, wy), 10, (0, 255, 0), 2)

    def _draw_translate_mode_indicator(self, win_out):
        """Draws the [T] automatic-snap tool's status text and anchor
        guide, reading the real translate_state (not a dead variable)."""
        if not self.cfg.translate_state["active"]:
            return
        t_scale = 1.2 if self.cfg.hud_large_size else 0.65
        t_thick = 3 if self.cfg.hud_large_size else 2
        msg = "AUTOMATIC SNAP MODE (T): Select crack" if self.cfg.translate_state["start"] is None else "AUTOMATIC SNAP MODE: Click on the real crack"
        cv2.putText(win_out, msg, (15, 135 if self.cfg.hud_large_size else 120), cv2.FONT_HERSHEY_SIMPLEX, t_scale, (255, 0, 255), t_thick, cv2.LINE_AA)

        if self.cfg.translate_state["start"] is not None:
            wx_start, wy_start = self.transform_real_to_window_coords(int(self.cfg.translate_state["start"][0]), int(self.cfg.translate_state["start"][1]))
            cv2.circle(win_out, (wx_start, wy_start), 6, (255, 0, 255), -1)
            self._draw_translate_click_nodes(win_out)

    def _compute_width_edit_hud_messages(self):
        """Builds the status line(s) for the focused/pending width-edit
        tract. Returns (msg_a, msg_a2), msg_a2 may be None."""
        msg_a2 = None
        if self.cfg.width_edit_state["focused_crack_idx"] is not None:
            fc = self.cfg.width_edit_state["focused_crack_idx"]
            fs = self.cfg.width_edit_state["focused_seg_idx"]
            msg_a = f"CRACK WIDTH (A): crack #{fc}"
            if 0 <= fc < len(self.cfg.saved_cracks):
                segs = self.cfg.saved_cracks[fc].get('width_segments', [])
                if fs is not None and 0 <= fs < len(segs):
                    msg_a, msg_a2 = self._describe_focused_width_segment(fc, segs[fs])
        elif self.cfg.width_edit_state["pending_crack_idx"] is not None:
            msg_a = f"CRACK WIDTH (A): crack #{self.cfg.width_edit_state['pending_crack_idx']} -- click the ending point of the tract"
        else:
            msg_a = "CRACK WIDTH (A): click the starting point of the tract to widen"
        return msg_a, msg_a2

    def _describe_focused_width_segment(self, fc, seg):
        """Describes a focused tract: measured-average wording for an
        auto-filled tract, fixed-width wording for a legacy one."""
        cur_w = seg.get('width_px', 0)
        if seg.get('fill'):
            seg_path = self.cfg.saved_cracks[fc].get('path', [])
            i0, i1 = seg.get('i0', 0), seg.get('i1', -1)
            measured_px = 0
            if 0 <= i0 <= i1 < len(seg_path):
                seg_mask = self._render_width_segment_mask(seg_path, i0, i1, seg, self.cfg.H_img, self.cfg.W_img)
                tract_len = max(1, i1 - i0 + 1)
                measured_px = int(round(np.count_nonzero(seg_mask) / tract_len))
            mgn_l = int(seg.get('margin_left_px', 0) or 0)
            mgn_r = int(seg.get('margin_right_px', 0) or 0)
            msg_a = (f"CRACK WIDTH (A): crack #{fc} -- automatic fill, "
                     f"~{measured_px}px average width, refinement {cur_w:+d}px.")
            msg_a2 = (f"[+]/[-] both sides | "
                      f"[/{{ left {mgn_l:+d}px, ]/}} right {mgn_r:+d}px | click = new tract")
        else:
            mgn_l = int(seg.get('margin_left_px', 0) or 0)
            mgn_r = int(seg.get('margin_right_px', 0) or 0)
            msg_a = (f"CRACK WIDTH (A): crack #{fc} -- {cur_w}px per side (~{2*cur_w+1}px total). "
                     f"[+]/[-] adjusts, click = new tract")
            msg_a2 = (f"[/{{ left {mgn_l:+d}px, ]/}} right {mgn_r:+d}px | click = new tract")
        return msg_a, msg_a2

    def _draw_width_edit_hud(self, win_out):
        """Draws the [A] crack-width tool's status text, on its own
        dedicated HUD row."""
        if not self.cfg.width_edit_state["active"]:
            return
        a_scale = 1.2 if self.cfg.hud_large_size else 0.65
        a_thick = 3 if self.cfg.hud_large_size else 2
        a_y = 180 if self.cfg.hud_large_size else 148
        msg_a, msg_a2 = self._compute_width_edit_hud_messages()
        cv2.putText(win_out, msg_a, (15, a_y), cv2.FONT_HERSHEY_SIMPLEX, a_scale, (0, 255, 255), a_thick, cv2.LINE_AA)
        if msg_a2 is not None:
            a_y2 = a_y + (32 if self.cfg.hud_large_size else 22)
            cv2.putText(win_out, msg_a2, (15, a_y2), cv2.FONT_HERSHEY_SIMPLEX, a_scale, (0, 255, 255), a_thick, cv2.LINE_AA)

    def _draw_manual_group_entry_banner(self, win_out):
        """Draws the [B] on-screen digit-entry banner -- replaces what
        used to be a blocking terminal prompt."""
        if not self.cfg.manual_group_entry_state["active"]:
            return
        cv2.rectangle(win_out, (15, 250), (1185, 310), (0, 140, 255), -1)
        typed = self.cfg.manual_group_entry_state["buffer"]
        if typed:
            msg_b = f"BUILDING GROUP (B): type the number -- {typed}  (BLDG{int(typed):03d})"
        else:
            msg_b = "BUILDING GROUP (B): type the number -- _"
        cv2.putText(win_out, msg_b, (30, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(win_out, "ENTER confirms -- BACKSPACE deletes digit/exits -- [B] cancels",
                    (30, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_crack_number_in_marker(self, win_out, wx, wy, marker_dim, number, active):
        """Writes the crack's number (same numbering as the Crack Reliability panel) inside its start marker:
        dark digits on a yellow fill if active, yellow digits on a dark fill if soft-deleted."""
        inner = marker_dim - 3
        fill, ink = ((0, 255, 255), (0, 0, 0)) if active else ((40, 40, 40), (0, 255, 255))
        cv2.rectangle(win_out, (wx - inner, wy - inner), (wx + inner, wy + inner), fill, -1)
        text = str(number)
        scale, thick = 0.7, 2
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        if tw > 2 * inner - 4:
            scale *= (2 * inner - 4) / tw
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(win_out, text, (wx - tw // 2, wy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thick, cv2.LINE_AA)

    CRACK_END_DOT_PX = 4  # side of the un-numbered end marker, in window pixels

    def _draw_crack_end_dot(self, win_out, wx, wy, active):
        """Tiny filled square on a crack's un-numbered end: yellow if active, grey if soft-deleted."""
        lo = self.CRACK_END_DOT_PX // 2
        hi = self.CRACK_END_DOT_PX - lo - 1
        color = (0, 255, 255) if active else (128, 128, 128)
        cv2.rectangle(win_out, (wx - lo, wy - lo), (wx + hi, wy + hi), color, -1)

    def _draw_one_crack_marker(self, win_out, f, marker_dim, number=None):
        """Draws one crack's two endpoint markers (filled if soft-
        deleted, crosshair if active); the start marker carries the crack's number."""
        symbol = "-" if f.get('active', True) else "+"
        for k_p in ['start', 'end']:
            if k_p not in f:
                continue
            kp_x, kp_y = f.get(k_p)[0], f.get(k_p)[1]
            wx, wy = self.transform_real_to_window_coords(int(kp_x), int(kp_y))
            if not (0 <= wx < 1200 and 0 <= wy < 900):
                continue
            if k_p == 'end' and number is not None:
                self._draw_crack_end_dot(win_out, wx, wy, symbol == "-")
                continue
            cv2.rectangle(win_out, (wx-marker_dim, wy-marker_dim), (wx+marker_dim, wy+marker_dim), (0, 255, 255), 2)
            if k_p == 'start' and number is not None:
                self._draw_crack_number_in_marker(win_out, wx, wy, marker_dim, number, symbol == "-")
            elif symbol == "-":
                inner_dim = int(marker_dim * 0.4)
                cv2.rectangle(win_out, (wx-inner_dim, wy-inner_dim), (wx+inner_dim, wy+inner_dim), (0, 255, 255), -1)
            elif symbol == "+":
                cv2.line(win_out, (wx-marker_dim+5, wy), (wx+marker_dim-5, wy), (0, 255, 255), 2)
                cv2.line(win_out, (wx, wy-marker_dim+5), (wx, wy+marker_dim-5), (0, 255, 255), 2)

    def _draw_crack_markers(self, win_out, marker_dim):
        """Draws every saved crack's start/end markers, numbered from 1 like the Crack Reliability panel.
        Hidden while [Edit extremes] is on: the red end dots replace them."""
        if self.cfg.crack_extremes_state["active"]:
            return
        for idx, f in enumerate(self.cfg.saved_cracks):
            if self._crack_shown(f) and not self._crack_number_hidden(f):   # v1.4.0: hidden by a click on it
                # v1.5.0: a branch reads N.k (k-th branch of main crack N)
                self._draw_one_crack_marker(win_out, f, marker_dim, self._crack_marker_label(idx))

    def _draw_temp_crack_start_marker(self, win_out, marker_dim):
        """Draws the marker at an in-progress crack's start point,
        before its second click."""
        if not (self.cfg.temp_start is not None and self.cfg.current_tool == 'crack'):
            return
        ts_x, ts_y = self.cfg.temp_start[0], self.cfg.temp_start[1]
        wx, wy = self.transform_real_to_window_coords(int(ts_x), int(ts_y))
        if 0 <= wx < 1200 and 0 <= wy < 900:
            cv2.rectangle(win_out, (wx-marker_dim, wy-marker_dim), (wx+marker_dim, wy+marker_dim), (0, 165, 255), 2)
        for n, wp in enumerate(self.cfg.trace_waypoints, start=1):  # v1.0.7 Shift+clicked points
            wx, wy = self.transform_real_to_window_coords(int(wp[0]), int(wp[1]))
            if 0 <= wx < 1200 and 0 <= wy < 900:
                cv2.circle(win_out, (wx, wy), max(4, marker_dim // 2), (0, 165, 255), 2, cv2.LINE_AA)
                cv2.putText(win_out, str(n), (wx + 8, wy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)

    def _draw_hover_snap_indicator(self, win_out):
        """Draws the pulsing crosshair over a crack's end while it's the
        target of arrow-key nudging."""
        if not (self.cfg.current_tool == 'crack' and self.cfg.temp_start is None and self.cfg.hover_extension_index is not None):
            return
        target_f = self.cfg.saved_cracks[self.cfg.hover_extension_index]
        pt_real = target_f['path'][0] if self.cfg.hover_extension_mode == 'start' else target_f['path'][-1]
        wx_snap, wy_snap = self.transform_real_to_window_coords(int(pt_real[0]), int(pt_real[1]))
        if not (0 <= wx_snap < 1200 and 0 <= wy_snap < 900):
            return
        pulsing_color = (0, 255, 0) if int(time.time() * 4) % 2 == 0 else (0, 165, 255)
        cv2.circle(win_out, (wx_snap, wy_snap), 12, pulsing_color, 2, cv2.LINE_AA)
        cv2.circle(win_out, (wx_snap, wy_snap), 3, pulsing_color, -1)
        cv2.line(win_out, (wx_snap - 20, wy_snap), (wx_snap - 6, wy_snap), pulsing_color, 1)
        cv2.line(win_out, (wx_snap + 6, wy_snap), (wx_snap + 20, wy_snap), pulsing_color, 1)
        cv2.line(win_out, (wx_snap, wy_snap - 20), (wx_snap, wy_snap - 6), pulsing_color, 1)
        cv2.line(win_out, (wx_snap, wy_snap + 6), (wx_snap, wy_snap + 20), pulsing_color, 1)

        s_scale = 0.9 if self.cfg.hud_large_size else 0.45
        s_thick = 2 if self.cfg.hud_large_size else 1
        cv2.putText(win_out, f"SNAPPED: Crack #{self.cfg.hover_extension_index + 1}", (wx_snap + 15, wy_snap - 10), cv2.FONT_HERSHEY_SIMPLEX, s_scale, pulsing_color, s_thick, cv2.LINE_AA)

    def _draw_tool_markers(self, win_out, marker_dim):
        """Draws every marker/indicator gated by [Space]/show_markers,
        in their original stacking order."""
        if not self.cfg.show_markers:
            return
        self._draw_detachment_markers(win_out, marker_dim)
        self._draw_in_progress_detachment_trace(win_out, marker_dim)
        self._draw_edit_mode_indicator(win_out)
        self._draw_translate_mode_indicator(win_out)
        self._draw_width_edit_hud(win_out)
        self._draw_manual_group_entry_banner(win_out)
        self._draw_crack_markers(win_out, marker_dim)
        self._draw_temp_crack_start_marker(win_out, marker_dim)
        self._draw_hover_snap_indicator(win_out)

    def _update_total_cracks_length(self):
        """Recomputes the total crack length (cm) fresh from the current saved_cracks -- NOT an accumulator, since this runs every frame.
        """
        total_crack_points = sum(len(f['path']) for f in self.cfg.saved_cracks if f.get('active', True) and 'path' in f)
        self.cfg.total_cracks_length_cm = total_crack_points * self.cfg.PIXEL_TO_CM_SCALE

    def _compute_hud_font_metrics(self):
        """Returns the font scale/thickness/y-position constants shared
        by most HUD text, doubled in large-HUD-size mode."""
        large = self.cfg.hud_large_size
        return {
            'f_scale': 1.2 if large else 0.65,
            'f_scale_btm': 0.9 if large else 0.55,
            'f_thick': 3 if large else 2,
            'f_thick_btm': 2 if large else 1,
            'y_pos1': 45 if large else 30,
            'y_pos2': 90 if large else 60,
            'y_pos3': 135 if large else 90,
            'line_h': 45 if large else 30,
        }

    def _compute_crack_reliability(self, path):
        """Fraction of this crack's path points where the automatic edge
        detector (see _auto_detect_crack_edge_offsets) found real
        crack-like texture in binary_mask, as a percentage -- how much
        of the traced line is corroborated by the underlying photo,
        rather than just drawn freehand by the operator. None if there's
        no path or no binary_mask to check against."""
        if not path or self.cfg.binary_mask is None:
            return None
        n = len(path)
        if n == 0:
            return None
        height, width = self.cfg.binary_mask.shape[:2]
        max_offset = self.cfg.CRACK_AUTO_EDGE_MAX_OFFSET_PX
        left_offsets, right_offsets = self._auto_detect_crack_edge_offsets(path, self.cfg.binary_mask, height, width, max_offset)
        corroborated = sum(1 for i in range(n) if left_offsets[i] > 0 or right_offsets[i] > 0)
        return 100.0 * corroborated / n

    @staticmethod
    def _densify_path(path):
        """Every integer pixel along the polyline (1 px steps), in order, without consecutive duplicates."""
        dense = []
        for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
            steps = max(1, int(np.ceil(max(abs(x1 - x0), abs(y1 - y0)))))
            for t in range(steps):
                pt = (int(round(x0 + (x1 - x0) * t / steps)), int(round(y0 + (y1 - y0) * t / steps)))
                if not dense or dense[-1] != pt:
                    dense.append(pt)
        last = (int(round(path[-1][0])), int(round(path[-1][1])))
        if not dense or dense[-1] != last:
            dense.append(last)
        return dense

    def _confidence_of_chunk(self, gray, chunk, search_radius):
        """Percentile rank (0-1) of the ridge response at each point of one crack stretch, against the
        background of a window around it. Returns a list (one value per point inside the image), or [] if the
        window has too little background to rank against."""
        height, width = gray.shape[:2]
        margin = int(self.cfg.CRACK_CONFIDENCE_WINDOW_MARGIN_PX)
        xs = [p[0] for p in chunk]
        ys = [p[1] for p in chunk]
        x0, x1 = max(0, min(xs) - margin), min(width, max(xs) + margin + 1)
        y0, y1 = max(0, min(ys) - margin), min(height, max(ys) + margin + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return []
        patch = gray[y0:y1, x0:x1].astype(np.float32) / 255.0
        ridge = sato(patch, sigmas=self.cfg.CRACK_CONFIDENCE_SIGMAS, black_ridges=True, mode='reflect')
        # Tolerates a line traced a few px off the real fracture, like the reliability score does.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * search_radius + 1, 2 * search_radius + 1))
        ridge_near = cv2.dilate(ridge.astype(np.float32), kernel)

        line_mask = np.zeros(patch.shape, dtype=np.uint8)
        local = np.array([[p[0] - x0, p[1] - y0] for p in chunk], dtype=np.int32)
        cv2.polylines(line_mask, [local], False, 255, 1)
        exclusion = int(search_radius + 2 * max(self.cfg.CRACK_CONFIDENCE_SIGMAS))
        excl_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exclusion + 1, 2 * exclusion + 1))
        # Ranked against the same local maximum off the line, so plain wall scores ~0.5 rather than high.
        background = np.sort(ridge_near[cv2.dilate(line_mask, excl_kernel) == 0])
        if background.size < 50:
            return []

        values = [ridge_near[p[1] - y0, p[0] - x0] for p in chunk if 0 <= p[0] < width and 0 <= p[1] < height]
        ranks = np.searchsorted(background, np.asarray(values, dtype=background.dtype), side='right')
        return list(ranks / float(background.size))

    def _compute_crack_confidence(self, path):
        """Mean percentile rank (0-1) of a dark-ridge (Sato) filter response along the traced crack, each stretch
        ranked against the wall around it. Like a model's mean confidence, but derived from the photo alone:
        0.5 = no more line-like than the surroundings, ~1.0 = the most line-like structure in the area.
        Not a calibrated probability. None if it cannot be computed. Cached per photo and path."""
        if not path or len(path) < 2 or self.cfg.img_original is None:
            return None
        img = self.cfg.img_original
        cache = getattr(self, '_crack_confidence_cache', None)
        if cache is None or cache.get('_img_id') != id(img) or len(cache) > 1000:
            cache = {'_img_id': id(img)}
            self._crack_confidence_cache = cache
        key = tuple((int(round(p[0])), int(round(p[1]))) for p in path)
        if key in cache:
            return cache[key]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        dense = self._densify_path(key)
        search_radius = max(1, int(self.cfg.CRACK_AUTO_EDGE_MAX_OFFSET_PX))
        chunk_len = max(16, int(self.cfg.CRACK_CONFIDENCE_CHUNK_PX))
        scores = []
        for start in range(0, len(dense), chunk_len):
            scores.extend(self._confidence_of_chunk(gray, dense[start:start + chunk_len], search_radius))
        result = float(np.mean(scores)) if scores else None
        cache[key] = result
        return result

    def _is_crack_uncertain(self, reliability_pct, confidence, multiview=None):
        """True when any enabled threshold in config.py (CRACK_UNCERTAIN_*) is not met."""
        rel_thr = self.cfg.CRACK_UNCERTAIN_RELIABILITY_PCT
        conf_thr = self.cfg.CRACK_UNCERTAIN_CONFIDENCE
        if rel_thr is not None and reliability_pct is not None and reliability_pct < rel_thr:
            return True
        if conf_thr is not None and confidence is not None and confidence < conf_thr:
            return True
        return self._is_multiview_unconfirmed(multiview)

    def _is_multiview_unconfirmed(self, multiview):
        """True when the crack was checked in other photos and too few of them confirm it (rule off when the threshold is None)."""
        ratio_thr = self.cfg.CRACK_UNCERTAIN_MULTIVIEW_RATIO
        if ratio_thr is None or not multiview or not multiview.get('views_checked'):
            return False
        return multiview['views_confirmed'] / float(multiview['views_checked']) < ratio_thr

    def _crack_quality(self, path):
        """(reliability_pct, confidence, uncertain) for one crack path; uses the multi-view result of the last save if any."""
        reliability = self._compute_crack_reliability(path)
        confidence = self._compute_crack_confidence(path)
        multiview = self._crack_multiview(path)
        # v1.3.0: the rule marks cracks only when CRACK_UNCERTAIN_AUTO is on (off by default: [Warn uncertain] proposes).
        auto = self.cfg.CRACK_UNCERTAIN_AUTO and self._is_crack_uncertain(reliability, confidence, multiview)
        return reliability, confidence, bool(auto)

    # Multi-view confirmation: a real crack stays put on the wall in every photo of the building group,
    # while shadows, reflections and dirt move or vanish with light and viewpoint.

    @staticmethod
    def _crack_path_key(path):
        """Hashable key of a crack path (integer pixels), shared by the score caches."""
        return tuple((int(round(p[0])), int(round(p[1]))) for p in path)

    def _multiview_cache(self):
        """Per-photo cache of homographies, per-view scores and per-crack results; reset when the photo changes."""
        img = self.cfg.img_original
        cache = getattr(self, '_crack_multiview_store', None)
        if cache is None or cache.get('_img_id') != id(img):
            cache = {'_img_id': id(img), 'H': {}, 'view': {}, 'result': {}}
            self._crack_multiview_store = cache
        return cache

    def _crack_multiview(self, path):
        """{'views_checked', 'views_confirmed', 'confidence'} from the last save, or None (not checked, or path changed since)."""
        if not path or len(path) < 2 or self.cfg.img_original is None:
            return None
        return self._multiview_cache()['result'].get(self._crack_path_key(path))

    def _current_building_group(self):
        """Building-group number from the current photo's __BLDG tag, or None if untagged."""
        if not self.cfg.CURRENT_IMAGE_PATH:
            return None
        base, _ = os.path.splitext(os.path.basename(self.cfg.CURRENT_IMAGE_PATH))
        if "__BLDG" not in base:
            return None
        try:
            return int(base.split("__BLDG")[-1])
        except ValueError:
            return None

    def _list_group_photo_paths(self, group_index):
        """The other photos of a building group (IMAGE_FOLDER and 'Images'), one per file name, sorted."""
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        current = os.path.basename(self.cfg.CURRENT_IMAGE_PATH or "")
        folders = (self.cfg.IMAGE_FOLDER, self._images_folder())
        found = {}
        for folder in folders:
            if folder and os.path.isdir(folder):
                for fname in sorted(os.listdir(folder)):
                    if fname != current and fname not in found and self._parse_building_index_from_filename(fname, exts) == group_index:
                        found[fname] = os.path.join(folder, fname)
        return [found[name] for name in sorted(found)]

    def _sift_detect(self, img, mask=None):
        """SIFT keypoints and descriptors with the same settings as the W/L import alignment."""
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.015, edgeThreshold=12)
        return sift.detectAndCompute(img, mask)

    def _current_view_sift_input(self, gray, paths):
        """(keypoints, descriptors, scale) of the downscaled current photo around its cracks, shared by every other photo."""
        small = self._downscale_for_sift(gray, int(self.cfg.CRACK_MULTIVIEW_SIFT_MAX_DIM))
        scale = small.shape[1] / float(gray.shape[1])
        shapes = [{"points": [[p[0] * scale, p[1] * scale] for p in path]} for path in paths]
        kp, des = self._sift_detect(small, self._build_warp_source_mask(small.shape, shapes))
        return kp, des, scale

    def _multiview_homography(self, cur_input, other_gray):
        """Homography from full-resolution current-photo pixels to the other photo, or None if the alignment is unreliable."""
        cur_kp, cur_des, cur_scale = cur_input
        other_small = self._downscale_for_sift(other_gray, int(self.cfg.CRACK_MULTIVIEW_SIFT_MAX_DIM))
        other_scale = other_small.shape[1] / float(other_gray.shape[1])
        other_kp, other_des = self._sift_detect(other_small)
        if cur_des is None or other_des is None or len(cur_des) < 2 or len(other_des) < 2:
            return None
        good = self._lowe_filtered_matches(cur_des, other_des)
        if len(good) < 8:
            return None
        fit = self._compute_warp_homography(cur_kp, other_kp, good)
        if fit is None or fit[3]:
            return None
        # The fit is on downscaled copies: rescale it to full-resolution pixels on both sides.
        return np.diag([1.0 / other_scale, 1.0 / other_scale, 1.0]) @ fit[0] @ np.diag([cur_scale, cur_scale, 1.0])

    def _warp_view_patch(self, other_gray, H, x0, y0, w, h):
        """The other photo resampled onto the current photo's pixel grid for the box (x0, y0, w, h); None if it leaves that photo."""
        T = H @ np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
        corners = cv2.perspectiveTransform(np.float32([[[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]]]), T)[0]
        oh, ow = other_gray.shape[:2]
        if (corners[:, 0] < 0).any() or (corners[:, 0] > ow - 1).any() or (corners[:, 1] < 0).any() or (corners[:, 1] > oh - 1).any():
            return None
        return cv2.warpPerspective(other_gray, T, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _refine_patch_alignment(self, cur_patch, view_patch):
        """Corrects the few-pixel residual shift of the homography by matching the wall texture (ECC); unchanged if that fails."""
        max_shift = float(self.cfg.CRACK_MULTIVIEW_MAX_SHIFT_PX)
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
        try:
            _, warp = cv2.findTransformECC(cur_patch.astype(np.float32), view_patch.astype(np.float32), warp, cv2.MOTION_TRANSLATION, criteria, None, 5)
        except cv2.error:
            return view_patch
        if abs(warp[0, 2]) > max_shift or abs(warp[1, 2]) > max_shift:
            return view_patch
        h, w = view_patch.shape[:2]
        return cv2.warpAffine(view_patch, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)

    def _view_confidence_of_chunk(self, cur_gray, other_gray, H, chunk):
        """Ridge confidence of one crack stretch as it appears in the other photo; [] if that stretch is outside it."""
        height, width = cur_gray.shape[:2]
        margin = int(self.cfg.CRACK_CONFIDENCE_WINDOW_MARGIN_PX)
        x0, x1 = max(0, min(p[0] for p in chunk) - margin), min(width, max(p[0] for p in chunk) + margin + 1)
        y0, y1 = max(0, min(p[1] for p in chunk) - margin), min(height, max(p[1] for p in chunk) + margin + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return []
        view_patch = self._warp_view_patch(other_gray, H, x0, y0, x1 - x0, y1 - y0)
        if view_patch is None:
            return []
        view_patch = self._refine_patch_alignment(cur_gray[y0:y1, x0:x1], view_patch)
        local = [(p[0] - x0, p[1] - y0) for p in chunk]
        return self._confidence_of_chunk(view_patch, local, max(1, int(self.cfg.CRACK_MULTIVIEW_SEARCH_RADIUS_PX)))

    def _view_confidence(self, cur_gray, other_gray, H, key):
        """Mean ridge confidence of one crack in the other photo, or None if less than half of it is visible there."""
        dense = self._densify_path(key)
        chunk_len = max(16, int(self.cfg.CRACK_CONFIDENCE_CHUNK_PX))
        scores = []
        for start in range(0, len(dense), chunk_len):
            scores.extend(self._view_confidence_of_chunk(cur_gray, other_gray, H, dense[start:start + chunk_len]))
        if len(scores) < 0.5 * len(dense):
            return None
        return float(np.mean(scores))

    def _resolve_view_homography(self, cache, view_id, cur_input_fn, other_gray):
        """Cached homography for one other photo (False = alignment failed, not retried for this photo)."""
        if view_id not in cache['H']:
            H = self._multiview_homography(cur_input_fn(), other_gray)
            cache['H'][view_id] = False if H is None else H
        return cache['H'][view_id]

    def _check_cracks_in_view(self, view_path, keys, cur_gray, cur_input_fn, cache):
        """Per-crack confidence in one other photo ({key: value or None}); reads that photo only when something is missing."""
        view_id = (os.path.abspath(view_path), os.path.getmtime(view_path))
        missing = [k for k in keys if (view_id, k) not in cache['view']]
        if missing:
            other_gray = cv2.imread(view_path, cv2.IMREAD_GRAYSCALE)
            H = False if other_gray is None else self._resolve_view_homography(cache, view_id, cur_input_fn, other_gray)
            for k in missing:
                cache['view'][(view_id, k)] = None if H is False else self._view_confidence(cur_gray, other_gray, H, k)
        return {k: cache['view'][(view_id, k)] for k in keys}

    def _summarize_multiview(self, values):
        """{'views_checked', 'views_confirmed', 'confidence'} from one crack's per-view scores (None = not visible there)."""
        seen = [v for v in values if v is not None]
        if not seen:
            return {'views_checked': 0, 'views_confirmed': 0, 'confidence': None}
        thr = float(self.cfg.CRACK_MULTIVIEW_CONFIRM_CONFIDENCE)
        return {'views_checked': len(seen), 'views_confirmed': sum(1 for v in seen if v >= thr),
                'confidence': round(float(np.mean(seen)), 3)}

    def _multiview_targets(self):
        """(active crack keys, other group photos) to check at save, or None when the check is off or not applicable."""
        if not self.cfg.CRACK_MULTIVIEW_ENABLED or self.cfg.img_original is None:
            return None
        group = self._current_building_group()
        if group is None:
            return None
        keys = [self._crack_path_key(f['path']) for f in self.cfg.saved_cracks if f.get('active', True) and len(f.get('path') or []) >= 2]
        views = self._list_group_photo_paths(group)[:max(0, int(self.cfg.CRACK_MULTIVIEW_MAX_VIEWS))]
        if not keys or not views:
            return None
        return keys, views

    def compute_multiview_scores(self):
        """At save: looks for each active crack in the other photos of its building group. Results feed the JSON, the [J] panel
        and the uncertain rule; unchanged cracks and photos are served from the cache."""
        cache = self._multiview_cache()
        cache['result'] = {}
        targets = self._multiview_targets()
        if targets is None:
            return
        keys, views = targets
        img = self.cfg.img_original
        cur_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        cur_input_fn = self._lazy_current_view_input(cur_gray, keys)
        per_view = [self._check_cracks_in_view(v, keys, cur_gray, cur_input_fn, cache) for v in views]
        for k in keys:
            cache['result'][k] = self._summarize_multiview([pv[k] for pv in per_view])
        n_aligned = sum(1 for v in views if cache['H'].get((os.path.abspath(v), os.path.getmtime(v))) is not False)
        print(f"[MULTI-VIEW] {len(keys)} crack(s) checked against {n_aligned}/{len(views)} aligned photo(s) of the building group.")

    def _lazy_current_view_input(self, cur_gray, keys):
        """Callable returning the current photo's SIFT input, built on first use only (skipped when every homography is cached)."""
        built = []

        def get():
            if not built:
                built.append(self._current_view_sift_input(cur_gray, keys))
            return built[0]
        return get

    def _build_crack_reliability_entries(self):
        """One "Crack N: XX% c0.YY vK/N" entry per active crack with a computable score (vK/N only after a multi-view save);
        uncertain cracks get " [?]"."""
        entries = []
        for i, f in enumerate(self.cfg.saved_cracks, start=1):
            if not f.get('active', True) or not self._crack_shown(f):
                continue
            pct, conf, uncertain = self._crack_quality(f.get('path'))
            uncertain = uncertain or self._is_manual_uncertain(f)
            if pct is None and conf is None:
                continue
            parts = [f"Crack {i}:"]
            if pct is not None:
                parts.append(f"{pct:.0f}%")
            if conf is not None:
                parts.append(f"c{conf:.2f}")
            multiview = self._crack_multiview(f.get('path'))
            if multiview and multiview['views_checked']:
                parts.append(f"v{multiview['views_confirmed']}/{multiview['views_checked']}")
            if uncertain:
                parts.append("[?]")
            entries.append(" ".join(parts))
        return entries

    @staticmethod
    def _hud_text_width(text, hm):
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale'], hm['f_thick'])[0][0]

    def _build_crack_reliability_lines(self, max_text_width, hm):
        """Packs the reliability entries into " | "-separated lines, each no
        wider than max_text_width pixels (one entry per line at minimum)."""
        lines, current = [], ""
        for entry in self._build_crack_reliability_entries():
            candidate = f"{current} | {entry}" if current else entry
            if current and self._hud_text_width(candidate, hm) > max_text_width:
                lines.append(current)
                candidate = entry
            current = candidate
        if current:
            lines.append(current)
        return lines

    def _info_panel_right_edge(self, win_out, text_lines, hm):
        """Panel grows horizontally to fit its widest line (never narrower than
        the original 760 px), capped at the window's right edge."""
        max_right = win_out.shape[1] - 8
        widest = max((self._hud_text_width(t, hm) for t in text_lines), default=0)
        return min(max_right, max(760, 15 + widest + 15))

    def _visible_canvas_top(self):
        """Y (frame pixels) of the first visible row of the frame. Always 0 in the plain
        OpenCV window; a GUI wrapper with a scrollable canvas overrides it."""
        return 0

    @staticmethod
    def _shift_hud_metrics(hm, dy):
        """Copy of the HUD metrics moved down by dy pixels ('y_off' records the shift)."""
        shifted = dict(hm)
        for key in ('y_pos1', 'y_pos2', 'y_pos3'):
            shifted[key] = hm[key] + dy
        shifted['y_off'] = dy
        return shifted

    def _draw_info_overlay(self, win_out, status, metrics_str, hm):
        """Draws the FILE/Cracks-Length status panel, toggled by [J], off
        by default -- reserving a line for the Building status (drawn
        separately, right after this, by draw_building_hud_overlay())
        before the "Crack Reliability:" label and per-crack score lines."""
        if not self.cfg.show_info_overlay:
            return
        # Crack report: the glass shows only the selected crack's report.
        if self._is_crack_report_shown() and self._draw_crack_report_panel(win_out, hm):
            return
        line_h = hm['line_h']
        building_line = 1 if self.cfg.CURRENT_IMAGE_PATH is not None else 0
        # Reliability lines wrap to the full window width (minus margins), not a fixed count per line.
        reliability_lines = self._build_crack_reliability_lines(win_out.shape[1] - 8 - 30, hm)
        extra_lines = building_line + len(reliability_lines) + (1 if reliability_lines else 0)  # +1 for the label line
        base_bottom = 205 if self.cfg.hud_large_size else 160
        y_off = hm.get('y_off', 0)
        panel_bottom = base_bottom + line_h * extra_lines + y_off
        panel_right = self._info_panel_right_edge(win_out, [status, metrics_str] + reliability_lines, hm)
        overlay_info = win_out.copy()
        cv2.rectangle(overlay_info, (8, 6 + y_off), (panel_right, panel_bottom), (35, 30, 25), -1)
        cv2.addWeighted(overlay_info, 0.55, win_out, 0.45, 0, win_out)
        cv2.putText(win_out, status, (15, hm['y_pos1']), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale'], (235, 235, 235), hm['f_thick'], cv2.LINE_AA)
        cv2.putText(win_out, metrics_str, (15, hm['y_pos2']), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale'], (170, 220, 255), hm['f_thick'], cv2.LINE_AA)
        if reliability_lines:
            label_y = hm['y_pos2'] + line_h * (building_line + 1)
            cv2.putText(win_out, "Crack Reliability % / Confidence c / Views v ([?] = uncertain):", (15, label_y), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale'], (170, 255, 200), hm['f_thick'], cv2.LINE_AA)
            for i, line in enumerate(reliability_lines):
                y = label_y + line_h * (i + 1)
                cv2.putText(win_out, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale'], (170, 255, 200), hm['f_thick'], cv2.LINE_AA)

    def _resolve_building_hud_y(self, hm):
        """Y-position of the Building status line: right after metrics_str,
        before the Crack Reliability section (see _draw_info_overlay)."""
        return hm['y_pos2'] + hm['line_h']

    def _draw_calibration_indicator(self, win_out, hm):
        """Draws the [L] calibration-mode status text and anchor dot."""
        if not self.cfg.calibration_mode:
            return
        cv2.putText(win_out, "L-MODE: CALIBRATION ACTIVE", (15, hm['y_pos3']), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale'], (0, 165, 255), hm['f_thick'], cv2.LINE_AA)
        if self.cfg.calib_start is not None:
            wx1, wy1 = self.transform_real_to_window_coords(int(self.cfg.calib_start[0]), int(self.cfg.calib_start[1]))
            cv2.circle(win_out, (wx1, wy1), 6, (0, 165, 255), -1)

    def _draw_session_timer(self, win_out, hm):
        """Draws the session timer, or a blinking paused banner.
        Returns the time string shown (None while paused)."""
        if not self.cfg.timer_is_paused:
            time_str = f"Session time: {int(self.cfg.total_elapsed_paused_time + (time.time() - self.cfg.image_load_time))}s"
            time_x = 950 if self.cfg.hud_large_size else 1000
            overlay_time = win_out.copy()
            cv2.rectangle(overlay_time, (time_x - 10, 8), (1190, 40), (30, 28, 25), -1)
            cv2.addWeighted(overlay_time, 0.55, win_out, 0.45, 0, win_out)
            cv2.putText(win_out, time_str, (time_x, 30), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale_btm'], (235, 235, 235), hm['f_thick_btm'], cv2.LINE_AA)
            return time_str
        else:
            if int(time.time() * 2) % 2 == 0:
                cv2.rectangle(win_out, (850 if self.cfg.hud_large_size else 930, 12), (1185, 42), (20, 20, 160), -1)
                cv2.putText(win_out, "STOPWATCH PAUSED", (870 if self.cfg.hud_large_size else 945, 32), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale_btm'], (255, 255, 255), hm['f_thick_btm'], cv2.LINE_AA)
            return None

    def _banner_still_visible(self, flag_name):
        """True while cfg.<flag_name> is set and younger than BANNER_AUTOHIDE_SECONDS; clears the flag once it expires."""
        if not getattr(self.cfg, flag_name):
            self.cfg.banner_first_seen.pop(flag_name, None)
            return False
        first_seen = self.cfg.banner_first_seen.setdefault(flag_name, time.time())
        if time.time() - first_seen > self.cfg.BANNER_AUTOHIDE_SECONDS:
            setattr(self.cfg, flag_name, False)
            self.cfg.banner_first_seen.pop(flag_name, None)
            return False
        return True

    def _dismiss_all_banners(self):
        """[.]: hides every on-screen status banner at once (TIMEOUT, WARP SYNC, import warning, interrupted crack,
        export complete)."""
        self.cfg.pathfinding_timeout_triggered = False
        self.cfg.warp_jitter_triggered = False
        self.cfg.import_warning_triggered = False
        self.cfg.interrupted_crack_triggered = False
        self.cfg.save_timestamp = 0.0
        self.cfg.banner_first_seen.clear()

    def _draw_timeout_and_warp_banners(self, win_out, hm):
        """Draws the A* timeout and homography-warp status banners."""
        if self._banner_still_visible('pathfinding_timeout_triggered'):
            cv2.rectangle(win_out, (720, 15), (1180, 75), (20, 20, 160), -1)
            cv2.putText(win_out, "TIMEOUT: Path Unreachable", (745, 52), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale'], (255, 255, 255), hm['f_thick'], cv2.LINE_AA)
        if self._banner_still_visible('warp_jitter_triggered'):
            cv2.rectangle(win_out, (720, 85), (1180, 145), (30, 105, 210), -1)
            cv2.putText(win_out, self.cfg.warp_banner_message, (735, 122), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale_btm'], (255, 255, 255), hm['f_thick_btm'], cv2.LINE_AA)

    def _draw_import_warning_banner(self, win_out, hm):
        """Draws a failed W/L import banner for 6 seconds, then
        auto-dismisses it."""
        corrente_time = time.time()
        if self.cfg.import_warning_triggered and (corrente_time - self.cfg.import_warning_timestamp < 6.0):
            cv2.rectangle(win_out, (15, 180), (1185, 240), (0, 60, 220), -1)
            cv2.putText(win_out, self.cfg.import_warning_message, (35, 218), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale_btm'], (255, 255, 255), hm['f_thick_btm'], cv2.LINE_AA)
        elif self.cfg.import_warning_triggered:
            self.cfg.import_warning_triggered = False

    def _draw_save_status_banner(self, win_out, show_error_banner, error_time, hm):
        """Draws the save-error or export-complete banner, whichever is
        currently within its display window."""
        corrente_time = time.time()
        if show_error_banner and (corrente_time - error_time < 4.0):
            cv2.rectangle(win_out, (15, 110), (1185, 170), (20, 20, 200), -1)
            error_msg = "Cannot save file: To modify segmented images, use Option 2 at application startup"
            cv2.putText(win_out, error_msg, (35, 148), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale_btm'], (255, 255, 255), hm['f_thick_btm'], cv2.LINE_AA)
        elif not show_error_banner and (corrente_time - self.cfg.save_timestamp < 3.0):
            cv2.rectangle(win_out, (30, 110), (480, 170), (30, 30, 30), -1)
            cv2.putText(win_out, "Export complete: JSON + IMG" if self.cfg.SAVE_SEG_IMAGE else "Export complete: JSON ONLY", (50, 148), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale_btm'], (0, 200, 0), hm['f_thick_btm'], cv2.LINE_AA)

    def _draw_bottom_hint_bar(self, win_out, hm):
        """Draws the always-visible bottom-of-screen key hint bar."""
        istruzioni = "[?] Help Menu | [ENTER/Q] Next | [S] Save | [F] Fullscreen | [X] Clear All"
        cv2.putText(win_out, istruzioni, (15, 875), cv2.FONT_HERSHEY_SIMPLEX, hm['f_scale_btm'], (255, 255, 0), hm['f_thick_btm'], cv2.LINE_AA)

    def _draw_help_menu_status_lines(self, win_out, status, metrics_str, time_str):
        """Draws the help guide's system-status section."""
        cv2.putText(win_out, f"--- SYSTEM STATUS ---", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (110, 210, 110), 2, cv2.LINE_AA)
        cv2.putText(win_out, status, (80, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(win_out, metrics_str, (80, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(win_out, time_str if not self.cfg.timer_is_paused else "STOPWATCH PAUSED", (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)

    def _help_menu_commands(self):
        """Returns the full help-guide command list text, in display
        order."""
        return [
            "[?] : Close / Open this guide",
            "[BACKSPACE / DELETE] : Emergency system unlock",
            "[Q] or [ENTER] : Save file and move to the next one",
            "[S] : Save current state without changing image",
            "[X] : Clear all (full reset of the canvas and the JSON)",
            "[C] : Crack tool | [D] : Detachment tool | [I] : Ignore region (occluded area)",
            "[Y] : Close the detachment / ignore polygon",
            "[E] : Toggle Edit Mode (user node editing)",
            "[U] : Undo last action | [R] : Redo action",
            "[AUTO] Building Group assigned automatically by comparing each new photo with those already grouped",
            "[B] : Manually correct the Building Group (wrong/missed automatic assignment)",
            "[W] : Project fractures from a previous file (same building)",
            "[T] : Automatically snap an imported crack to the real edge (A*, one at a time)",
            "[V] : Bulk-retrace ALL imported cracks onto the real edge (with a plausibility check)",
            "[1] : CUT tool -- click start and end of a crack part to remove it",
            "[2] : JOIN tool -- 2 clicks: re-route a crack part, or reconnect two pieces",
            "[AUTO] After every save (S/Q/ENTER), automatic crack comparison with the group's other photos (if >=2 photos)",
            "[G] : Manually repeat the building group's crack comparison/discard (e.g. after correcting the group with B)",
            "[A] : Automatically fill a crack tract (2 clicks) and refine with [+]/[-] (both sides) or [/{ ]/} (one side at a time) for the training mask",
            "[F] : Fullscreen (ON/OFF)",
            "[P] : Pause the timer",
            "[M] : Toggle PNG visual mask export",
            "[H] : Enlarge/Shrink text interface",
            "[Space] : Show/Hide on-screen markers",
            "[N] : Show/Hide blue fill of segmented cracks",
            "[J] : Show/Hide FILE/Cracks Length/BUILDING status text",
            "[.] : Hide all on-screen messages (they also hide after 15 s)",
            "[Zoom window] (sidebar) : drag a rectangle to zoom onto a crack; press again to reset the zoom",
            "[HWAV] (sidebar) : tint in green the windows already viewed while zoomed; press again to clear",
            "[Crack report] (sidebar) : click a crack to read its reliability report; press again to close it",
            "[Crack labels] (sidebar) : hover a crack number or line to read its data; press again to switch off",
            "[Warn uncertain] (sidebar) : after each trace, a weak crack is proposed as uncertain (confirm Yes/No)",
            "Ctrl/Cmd + click (Crack tool) : start a trace next to a crack marker without deleting that crack",
            "Ctrl/Cmd + C, then click : make a blue crack uncertain (red) -- line or number; again to stop",
            "Ctrl/Cmd + U, then click : make a red crack normal (blue) -- line or number; again to stop",
            "[Eraser] (sidebar) : drag the red window over a crack to erase that part ([ / ] window size)",
            "[Remove uncertain] (sidebar) : delete every crack on screen marked [?]",
            "[Training set] (sidebar, Mode 2) : move photo, JSON and masks to 'Training set'",
            "[Test set] / [Validation set] (sidebar, Mode 2) : move only the photo to 'Test set' / 'Validation set'",
            "[Validation] (sidebar, every photo segmented) : move training-ready photos to 'Suitable for training'"
        ]

    def _draw_help_menu_command_list(self, win_out, comandi):
        """Draws only the current scroll window of the command list.
        Returns (top, bottom, max_offset, offset) for the scrollbar."""
        content_top, content_bottom = 300, 830
        line_height = 32
        max_visible = max(1, (content_bottom - content_top) // line_height)
        self.cfg.help_scroll_visible_lines = max_visible
        max_offset = max(0, len(comandi) - max_visible)
        self.cfg.help_scroll_max_offset = max_offset
        self.cfg.help_scroll_offset = min(max(0, self.cfg.help_scroll_offset), max_offset)
        offset = self.cfg.help_scroll_offset
        visible_comandi = comandi[offset:offset + max_visible]

        y_cmd = 310
        for cmd in visible_comandi:
            colore = (210, 210, 210)
            if "BACKSPACE" in cmd or "Clear all" in cmd: colore = (90, 90, 235)
            elif "[?]" in cmd: colore = (110, 210, 110)
            cv2.putText(win_out, cmd, (80, y_cmd), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colore, 1, cv2.LINE_AA)
            y_cmd += line_height
        return content_top, content_bottom, max_offset, offset

    def _draw_help_menu_scrollbar(self, win_out, content_top, content_bottom, max_offset, offset, n_commands):
        """Draws the draggable scrollbar track+thumb; also stores its
        bounds so mouse_callback can recognize a click on it."""
        if max_offset <= 0:
            self.cfg.help_scrollbar_rect = None
            return
        track_x0, track_x1 = 1120, 1135
        self.cfg.help_scrollbar_rect = (track_x0, content_top, track_x1, content_bottom)
        cv2.rectangle(win_out, (track_x0, content_top), (track_x1, content_bottom), (60, 55, 50), -1)
        thumb_h = max(20, int((content_bottom - content_top) * (self.cfg.help_scroll_visible_lines / n_commands)))
        thumb_travel = (content_bottom - content_top) - thumb_h
        thumb_y0 = content_top + (int(thumb_travel * (offset / max_offset)) if max_offset else 0)
        cv2.rectangle(win_out, (track_x0, thumb_y0), (track_x1, thumb_y0 + thumb_h), (160, 175, 190), -1)
        hint = "[Up]/[Down] or mouse wheel to scroll"
        cv2.putText(win_out, hint, (80, 862), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)

    def _draw_help_menu_panel(self, win_out):
        """Draws the translucent "glass" background panel behind the
        help guide's text."""
        overlay_help = win_out.copy()
        cv2.rectangle(overlay_help, (50, 50), (1150, 850), (30, 28, 25), -1)
        cv2.addWeighted(overlay_help, 0.60, win_out, 0.40, 0, win_out)

    def _draw_help_menu(self, win_out, status, metrics_str, time_str):
        """Draws the whole [?] on-screen command guide."""
        if not self.cfg.show_help_menu:
            return
        self._draw_help_menu_panel(win_out)
        self._draw_help_menu_status_lines(win_out, status, metrics_str, time_str)
        cv2.putText(win_out, f"--- QUICK COMMANDS ---", (80, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 175, 235), 2, cv2.LINE_AA)
        comandi = self._help_menu_commands()
        content_top, content_bottom, max_offset, offset = self._draw_help_menu_command_list(win_out, comandi)
        self._draw_help_menu_scrollbar(win_out, content_top, content_bottom, max_offset, offset, len(comandi))

    def _composite_and_display(self, win_out):
        """Letterboxes win_out onto the real window's exact size and
        pushes it to the display."""
        try:
            _, _, w_win, h_win = cv2.getWindowImageRect("Crack Detector Workspace")
            if w_win > 100 and h_win > 100:
                canvas_adattivo = np.zeros((h_win, w_win, 3), dtype=np.uint8)
                h_roi, w_roi = win_out.shape[:2]
                scala_proporzionale = min(w_win / float(w_roi), h_win / float(h_roi))
                w_nuovo = int(w_roi * scala_proporzionale)
                h_nuovo = int(h_roi * scala_proporzionale)

                img_riscalata = cv2.resize(win_out, (w_nuovo, h_nuovo), interpolation=cv2.INTER_LINEAR)

                x_offset = (w_win - w_nuovo) // 2
                y_offset = (h_win - h_nuovo) // 2
                canvas_adattivo[y_offset:y_offset+h_nuovo, x_offset:x_offset+w_nuovo] = img_riscalata

                self._display_frame("Crack Detector Workspace", canvas_adattivo)
            else:
                self._display_frame("Crack Detector Workspace", win_out)
        except Exception:
            self._display_frame("Crack Detector Workspace", win_out)

    def _compute_scene_overlays(self, scene, h_actual, w_active, region=None):
        """Draws crack/detachment overlays onto the scene (the full image, or its
        region=(y0, y1, x0, x1) crop), so they stay aligned at any zoom level."""
        self.cfg.blue_visual_mask = self._ensure_visual_mask_shape(self.cfg.blue_visual_mask, h_actual, w_active)
        self.cfg.green_visual_mask = self._ensure_visual_mask_shape(self.cfg.green_visual_mask, h_actual, w_active)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
        self._paint_blue_crack_overlay(scene, k, h_actual, w_active, region)
        self._paint_green_detachment_overlay(scene, k, region)
        self._paint_width_edit_live_preview(scene, h_actual, w_active, region)

    def _padded_zoom_region(self, h_actual, w_active, pad=3):
        """(y0, y1, x0, x1) of the valid zoom box grown by `pad` px (clamped): enough
        context for the 4x4 overlay dilation to match a full-image render exactly."""
        z_xmin, z_ymin, z_xmax, z_ymax = (int(v) for v in self.cfg.zoom_box)
        if z_xmax <= z_xmin or z_ymax <= z_ymin or z_xmin < 0 or z_ymin < 0 or z_xmax > w_active or z_ymax > h_actual:
            z_xmin, z_ymin, z_xmax, z_ymax = 0, 0, w_active, h_actual
        return (max(0, z_ymin - pad), min(h_actual, z_ymax + pad), max(0, z_xmin - pad), min(w_active, z_xmax + pad))

    def _build_window_frame(self):
        """Builds the scene, paints overlays, crops to zoom, and resizes to the window.
        Only the (padded) zoomed area is copied and painted: when zoomed in this is a
        small fraction of a 12-20 MP photo, which keeps panning fluid."""
        h_actual, w_active = self.cfg.img_background.shape[:2]
        region = self._padded_zoom_region(h_actual, w_active)
        y0, y1, x0, x1 = region
        scene = self.cfg.img_background[y0:y1, x0:x1].copy()
        self._paint_temp_crack_preview(scene, region)
        self._paint_sam_candidates(scene, region)   # v2.0.0 [SAM click to accept]: under the cracks
        self._compute_scene_overlays(scene, h_actual, w_active, region)
        roi = self._compute_zoom_roi(scene, h_actual, w_active, origin=(x0, y0))
        win_out = self._resize_roi_to_window(roi)
        self._paint_viewed_windows(win_out)
        return win_out

    def _draw_hud_stack(self, win_out, current_idx, total_count, show_error_banner, error_time):
        """Draws every window-space HUD element, in their original
        stacking order. Returns (status, metrics_str, time_str)."""
        marker_dim = 22
        self._update_total_cracks_length()
        total_detachments_area_cm2 = sum(self.calcola_area_poligono_cm2(d['path'], self.cfg.PIXEL_TO_CM_SCALE) for d in self.cfg.saved_detachments if d.get('active', True))

        self._draw_xml_reference(win_out)
        self._draw_ignore_regions(win_out, marker_dim)
        self._draw_tool_markers(win_out, marker_dim)
        self._draw_cut_join_indicator(win_out)
        self._draw_eraser(win_out)
        self._draw_inspection_tools(win_out)
        self._draw_alt_route(win_out)
        self._draw_crack_filter_label(win_out)
        self._draw_uncertain_trace_label(win_out)
        self._draw_crack_labels_hud(win_out)
        self._draw_warn_uncertain_label(win_out)
        self._draw_crack_relabel_label(win_out)
        self._draw_crack_branch_merge_label(win_out)
        self._draw_sam_accept_label(win_out)
        self._draw_review_label(win_out)   # v2.0.1: TO BE REVIEWED
        self._draw_building_filter_label(win_out)   # v2.3.0: BUILDING BLDGnnn
        self._draw_crack_extremes(win_out)
        self._draw_building_portion(win_out)

        hm = self._compute_hud_font_metrics()
        status = f"FILE: {current_idx}/{total_count} ({os.path.basename(self.cfg.CURRENT_IMAGE_PATH)}) | Tool: {self.cfg.current_tool.upper()} | Zoom: {self.cfg.zoom_factor:.1f}x"
        metrics_str = f"Cracks Length: {self.cfg.total_cracks_length_cm:.2f} cm | Detachments Area: {total_detachments_area_cm2:.2f} cm2"

        # The [J] panel follows the top of the part of the frame actually on screen.
        hm_top = self._shift_hud_metrics(hm, self._visible_canvas_top())
        self._draw_info_overlay(win_out, status, metrics_str, hm_top)
        self._draw_calibration_indicator(win_out, hm)
        time_str = self._draw_session_timer(win_out, hm)
        self._draw_timeout_and_warp_banners(win_out, hm)
        self._draw_import_warning_banner(win_out, hm)
        self._draw_interrupted_crack_banner(win_out, hm)
        self._draw_save_status_banner(win_out, show_error_banner, error_time, hm)
        self._draw_bottom_hint_bar(win_out, hm)
        self.draw_building_hud_overlay(win_out, self._resolve_building_hud_y(hm_top))
        self._draw_crack_label(win_out)   # v1.3.0 [Crack labels]: hover window, above the rest of the HUD
        self._draw_help_menu(win_out, status, metrics_str, time_str)
        return status, metrics_str, time_str

    def render_scene(self, current_idx, total_count, show_error_banner=False, error_time=0.0):
        """Builds and downsamples current crop frame pushing overlay
        indicators onto the view matrix."""
        try:
            if self._render_file_view():   # v2.11.0 [Open] of the Info panel
                return
            win_out = self._build_window_frame()
            self._draw_hud_stack(win_out, current_idx, total_count, show_error_banner, error_time)
            self._composite_and_display(win_out)
        except Exception as e:
            print(f"[DISPLAY EXCEPTION] Error: {e}", file=sys.stderr)

    def _handle_manual_group_entry_keypress(self, key_clean):
        """[B] digit-entry mode: captures digits/ENTER/Backspace here,
        before their normal meaning below."""
        if key_clean in (13, 10):
            self._confirm_manual_building_group_entry()
        elif key_clean in (8, 127):
            if self.cfg.manual_group_entry_state["buffer"]:
                self.cfg.manual_group_entry_state["buffer"] = self.cfg.manual_group_entry_state["buffer"][:-1]
            else:
                self.cfg.manual_group_entry_state["active"] = False
                print("[MANUAL GROUP] Entry cancelled.")
        elif key_clean in (ord('b'), ord('B')):
            self.cfg.manual_group_entry_state["active"] = False
            self.cfg.manual_group_entry_state["buffer"] = ""
            print("[MANUAL GROUP] Entry cancelled.")
        elif 48 <= key_clean <= 57:
            if len(self.cfg.manual_group_entry_state["buffer"]) < 6:
                self.cfg.manual_group_entry_state["buffer"] += chr(key_clean)
        self.refresh_zoom_viewport()

    def _handle_escape_key(self):
        """[ESC]: exits the whole program cleanly."""
        print("[INFO] Cleanly terminated by user (ESC).")
        sys.exit(0)

    def _do_save_and_archive(self):
        """Shared by [Q]/[Enter] and [S]: exports the JSON/masks/CSV,
        archives the session, then runs the cross-photo crack check."""
        self.export_labelme_format()
        self.archive_current_session_to_processed()
        self.run_post_save_group_crack_check()

    def _handle_save_and_next_key(self):
        """[Q]/[Enter]: saves the current file and moves to the next
        image."""
        print("\n[Command Received] Closing and saving current file...")
        self.cfg.translate_state["active"] = False
        self.cfg.translate_state["idx"] = None
        self.cfg.translate_state["start"] = None
        self._do_save_and_archive()
        return True

    def _handle_save_key(self):
        """[S]: saves and STAYS on the current image ([Enter]/[Q] save and move on)."""
        self._do_save_and_archive()
        return False

    def _handle_manual_align_key(self):
        """[L]: manually triggers the same homography alignment that
        normally runs automatically on load."""
        print("\n[MANUAL ALIGN] Starting homography-based alignment on request...")
        try:
            self.auto_import_best_previous_session()
            print("[MANUAL ALIGN SUCCESS] Fractures loaded and projected successfully!")
        except Exception as e:
            print(f"[MANUAL ALIGN ERROR] Could not load the alignment: {e}")

    def _redo_restore_crack_or_detachment(self, action_type, restored):
        """Redo case: "add this back" -- a crack/detachment that was
        removed (by Undo or by click-to-delete) is restored."""
        if action_type in ['crack', 'crack_delete', 'crack_new']:
            self.cfg.saved_cracks.append(restored)
            self.cfg.action_history.append('crack')
            print("[REDO] Crack restored.")
        elif action_type in ['detachment', 'detachment_delete']:
            self.cfg.saved_detachments.append(restored)
            self.cfg.action_history.append('detachment')
            print("[REDO] Detachment restored.")

    def _redo_redelete_crack_or_detachment(self, action_type, restored):
        """Redo case: "remove this again" -- reverses an Undo that had
        just brought a deleted crack/detachment back."""
        if action_type == 'crack_redelete':
            for i, c in enumerate(self.cfg.saved_cracks):
                if c is restored:
                    self.cfg.saved_cracks.pop(i)
                    break
            self.cfg.action_history.append(('crack_delete', restored))
            print("[REDO] Crack deleted again.")
        elif action_type == 'detachment_redelete':
            for i, d in enumerate(self.cfg.saved_detachments):
                if d is restored:
                    self.cfg.saved_detachments.pop(i)
                    break
            self.cfg.action_history.append(('detachment_delete', restored))
            print("[REDO] Detachment deleted again.")

    def _redo_clear_all(self, backup):
        """Redo case: re-applies a [X] Clear All that was just undone."""
        self.cfg.saved_cracks.clear()
        self.cfg.saved_detachments.clear()
        self.cfg.saved_ignores.clear()
        self.cfg.action_history.append(('clear_all', backup))
        self._reset_json_shapes_on_disk()
        print("[REDO] Canvas cleared again.")

    def _handle_redo_key(self):
        """[R]: redo-only (building-group assignment is now automatic,
        see auto_assign_building_group_by_similarity)."""
        self.cfg.translate_state["active"] = False
        self.cfg.translate_state["start"] = None
        self.cfg.translate_state["idx"] = None

        if not self.cfg.redo_history:
            print("[REDO] No action to restore in this image's history.")
            return
        action_type, restored = self.cfg.redo_history.pop()
        if action_type == 'clear_all':
            self._redo_clear_all(restored)
        elif action_type == 'crack_snapshot':
            self.cfg.action_history.append(('crack_snapshot', self._swap_crack_snapshot(restored)))
            print("[REDO] Cut/Join re-applied.")
        elif not self._redo_ignore_action(action_type, restored):
            self._redo_restore_crack_or_detachment(action_type, restored)
            self._redo_redelete_crack_or_detachment(action_type, restored)
        self.recalculate_masks()
        self.refresh_zoom_viewport()

    def _handle_manual_group_override_key(self):
        """[B]: lets the operator type any building-group number by
        hand, overriding the automatic on-load assignment."""
        self.cfg.translate_state["active"] = False
        self.cfg.translate_state["start"] = None
        self.cfg.translate_state["idx"] = None
        self.start_manual_building_group_entry()
        self.refresh_zoom_viewport()

    def _handle_w_import_key(self):
        """[W]: projects fractures from the best matching previous
        session onto the current photo."""
        print(f"\n[W-COMMAND] Scanning the '{JSON_DIR_NAME}' folder...")
        base_img, orig_json = self.find_last_processed_session_asset()
        if base_img and orig_json:
            success = self.warp_and_adapt_json_to_new_image(
                base_img, self.cfg.CURRENT_IMAGE_PATH, orig_json, self.cfg.JSON_OUTPUT_PATH
            )
            if success:
                self.load_labelme_format()
                cv2.setWindowProperty(self._window_name, cv2.WND_PROP_TOPMOST, 1)
        else:
            print("[WARNING] Cannot project: no previous asset found.")
            self._signal_import_warning("IMPORT NOT PERFORMED: no previous session found to project.")

    def _handle_navigate_without_saving(self, direction):
        """Codes 4/5 (Next/Previous Image buttons): moves the queue
        without exporting/archiving anything."""
        verb = "next" if direction == "next" else "previous"
        print(f"\n[NAVIGATE] Moving to the {verb} image WITHOUT saving.")
        self.cfg.translate_state["active"] = False
        self.cfg.translate_state["idx"] = None
        self.cfg.translate_state["start"] = None
        self.cfg.navigate_direction = direction
        return True

    def _handle_switch_mode_key(self):
        """Code 6 (Switch Mode button): exits the current image's loop
        without saving, flagging run()'s outer loop to rebuild image_queue
        for the other mode (1 <-> 2) instead of just advancing."""
        print("\n[SWITCH MODE] Switching data source without restarting the application...")
        self.cfg.translate_state["active"] = False
        self.cfg.translate_state["idx"] = None
        self.cfg.translate_state["start"] = None
        self.cfg.switch_mode_requested = True
        return True

    def _handle_reset_pipeline_key(self):
        """Code 30 [Reset pipeline training]: photos came back to 'Images', so the queue is reloaded."""
        if not self.run_reset_pipeline():
            return False
        self.cfg.translate_state["active"] = False
        self.cfg.reload_queue_requested = True
        return True

    def _handle_auto_split_key(self):
        """Code 28 [Auto split]: photos left 'Images', so run()'s outer loop reloads the queue (as after Validation)."""
        if not self.run_auto_split():
            return False
        self.cfg.translate_state["active"] = False
        self.cfg.reload_queue_requested = True
        return True

    def _handle_validation_key(self):
        """Code 17 [Validation]: once photos were moved out of 'Images', run()'s outer loop reloads the queue."""
        if not self.run_training_validation():
            return False
        self.cfg.translate_state["active"] = False
        self.cfg.reload_queue_requested = True
        return True

    def process_keypress(self, key_raw):
        """Handles a single key press, real or synthetic (from a GUI button/menu, see _pending_keys). Returns True if the caller should advance to the next image, False otherwise.
        """
        key_clean = key_raw & 0xFF

        if self._handle_file_view_key(key_raw):   # v2.11.0: a file is on the canvas (view only)
            return False

        if self.cfg.manual_group_entry_state["active"]:
            self._handle_manual_group_entry_keypress(key_clean)
            return False

        if self._handle_crack_branch_merge_key(key_clean):   # v1.5.0: Shift+C / code 135 end [Merge crack branches]
            return False
        if self._handle_sam_mode_key(key_clean):   # v2.0.1: H/G/A/L/D and the menu codes of [SAM click to accept]
            return False
        self._handle_sam_accept_key(key_clean)   # v2.0.0: another command ends [SAM click to accept]
        self._cancel_crack_relabel_for_key(key_clean)   # v1.3.0: Cut, Join, a tool ... cancel a pending Ctrl/Cmd+C/U
        self._close_crack_extremes_for_key(key_clean)   # v1.4.0: another command closes [Edit extremes] (saved)

        if key_raw == 27:
            self._handle_escape_key()

        elif key_clean in [13, 10, ord('q'), ord('Q')]:
            return self._handle_save_and_next_key()

        elif key_clean in [ord('s'), ord('S')]:
            return self._handle_save_key()

        elif key_clean in [ord('l'), ord('L')]:
            self._handle_manual_align_key()

        elif key_clean in [ord('r'), ord('R')]:
            self._handle_redo_key()

        elif key_clean in [ord('b'), ord('B')]:
            self._handle_manual_group_override_key()

        elif key_clean in [ord('w'), ord('W')]:
            self._handle_w_import_key()

        elif key_clean == 4:
            return self._handle_navigate_without_saving("next")

        elif key_clean == 5:
            return self._handle_navigate_without_saving("previous")

        elif key_clean == 6:
            return self._handle_switch_mode_key()

        elif key_clean == 14:
            self._toggle_viewed_windows()

        elif key_clean == 15:
            self._toggle_zoom_window()

        elif key_clean == 16:
            self._toggle_crack_report()

        elif key_clean == 17:
            return self._handle_validation_key()

        elif key_clean == ALT_ROUTE_CODE:
            self._alt_route_button()

        elif key_clean == CRACK_FILTER_CODE:
            self._crack_filter_button()

        elif key_clean == BUILDING_PORTION_CODE:
            self._building_portion_button()

        elif key_clean == ERASER_CODE:
            self._toggle_eraser()

        elif key_clean == REMOVE_UNCERTAIN_CODE:
            self._remove_uncertain_cracks()

        elif key_clean == UNCERTAIN_TRACE_CODE:   # v1.1.0: next cracks traced as uncertain (red)
            self._toggle_uncertain_trace_mode()

        elif key_clean == CRACK_LABELS_CODE:   # v1.3.0: hover a crack to read its data
            self._toggle_crack_labels()

        elif key_clean == WARN_UNCERTAIN_CODE:   # v1.3.0: weak new cracks proposed as uncertain
            self._toggle_warn_uncertain()

        elif key_clean in (CRACK_EXTREMES_CODE, CRACK_EXTREMES_KEY):   # v1.4.0 [4]: drag a crack's end dots
            self._toggle_crack_extremes()

        elif key_clean == HIDE_UNCERTAIN_OVERLAY_CODE:   # v1.4.0: hide only the red (uncertain) fill
            self._toggle_uncertain_overlay()

        elif key_clean == HIDE_NORMAL_OVERLAY_CODE:   # v1.4.0: hide only the blue (normal) fill
            self._toggle_normal_overlay()

        elif key_clean == HIDE_IGNORE_GRID_CODE:   # v2.8.0: hide the glass and hatching of the ignore regions
            self._toggle_ignore_grid()

        elif key_clean == XML_REFERENCE_CODE:   # v1.5.0: XML damage regions as a tracing guide
            self._toggle_xml_reference()

        elif key_clean == MERGE_BRANCH_CODE:   # v1.5.0: main crack + branches, Shift+C exits
            self._start_crack_branch_merge()

        elif key_clean == SAM_AUTOSEG_CODE:   # v2.0.0: SAM segments the photo, JSON and masks written
            self._run_sam_autoseg()

        elif key_clean == SAM_ACCEPT_CODE:   # v2.0.0: click the real cracks, SAM segments them
            self._toggle_sam_accept()

        elif key_clean == REVIEW_CODE:   # v2.0.1: mark / unmark the photo as to be reviewed
            self._toggle_review_flag()

        elif key_clean == REVIEW_BY_DATE_CODE:   # v2.0.1: every photo saved up to a date -> to be reviewed
            self.mark_review_by_date()

        elif key_clean == SAM_SETTINGS_CODE:   # v2.0.0: SAM checkpoint / model factory / Python
            self._edit_sam_settings()

        elif key_clean in RELABEL_TARGET_BY_CODE:   # v1.3.0: Ctrl/Cmd+C / Ctrl/Cmd+U, then click a crack
            self._toggle_crack_relabel(RELABEL_TARGET_BY_CODE[key_clean])

        elif key_clean == CV_FOLDS_CODE:
            self.make_cv_folds()

        elif key_clean == AUTO_SPLIT_CODE:
            return self._handle_auto_split_key()

        elif key_clean == GROUP_PHOTOS_CODE:   # v2.0.1: tag the photos of the same building (__BLDGnnn)
            self.run_group_similar_photos()

        elif key_clean == DELETE_IMAGE_CODE:   # v2.0.1: the photo leaves the dataset (moved to 'Deleted images')
            return self.run_delete_image()

        elif key_clean == ACTIVE_LEARNING_CODE:   # v2.0.1: new Mode-1 queue of the most uncertain photos
            return self.run_active_learning()

        elif key_clean == BUILDING_FILTER_CODE:   # v2.3.0: queue of the photos of one building group
            return self.run_building_filter()

        elif key_clean == ISSUE_LOG_CODE:   # v2.4.0: every save asks the problems of the segmentation (on / off)
            self.toggle_issue_log()

        elif key_clean == ISSUE_LOG_VIEW_CODE:   # v2.4.0: the issue table over the image, like the manual
            self._toggle_issue_log_view()

        elif key_clean == ISSUE_OPEN_CODE:   # v2.5.0: the photo of the selected issue row on screen
            return self.open_issue_photo()

        elif key_clean == SAM_RECOMPUTE_MAP_CODE:   # v2.0.1: the crack map of this photo computed again, here
            self.recompute_sam_map_here()

        elif key_clean == AUTO_IGNORE_CODE:   # v2.0.1: ignore regions around trees, fences, people ... (SegFormer)
            if getattr(self.cfg, "FEATURE_AUTO_IGNORE", True):
                self.run_auto_ignore()

        elif key_clean == LEONARDO_CODE:   # v2.0.1: connect / send / start / fetch an active-learning round
            self.run_leonardo()

        elif key_clean == GO_TO_IMAGE_CODE:
            return self._handle_go_to_image_key()

        elif key_clean == RESET_PIPELINE_CODE:
            return self._handle_reset_pipeline_key()

        elif key_clean == DATASET_BROWSER_CODE:   # v1.0.9: list of the sets, moves between them
            self._toggle_dataset_browser()
            return False

        elif key_clean in SPLIT_BY_CODE:
            return self._handle_dataset_split_key(key_clean)

        elif key_clean == ord('$'):
            self._apply_alt_route()

        else:
            self.handle_keyboard(key_raw)

        return False

    def _create_display_window(self, window_name):
        """Creates/configures the main OpenCV display window. A GUI wrapper overrides this to keep it alive off-screen for geometry queries while displaying frames in its own embedded widget instead.
        """
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
        cv2.setMouseCallback(window_name, self.mouse_callback)

    def _display_frame(self, window_name, frame):
        """Shows one fully-composited frame. Default: cv2.imshow(). A GUI wrapper overrides this to draw into its own embedded widget instead.
        """
        cv2.imshow(window_name, frame)

    def _initialize_run_session(self):
        """Steps 0-2 of run(): GSD edge width, resumed building index,
        the image queue, and the display window. Returns total_files."""
        # A no-op while IMAGE_GSD_MM_PER_PX is unset; resolves before anything else runs.
        self.resolve_crack_edge_width_from_gsd()

        # Retrieves the last building index used, on restart
        self.cfg.CURRENT_BUILDING_INDEX = self.resume_last_building_index()
        if self.cfg.CURRENT_BUILDING_INDEX is not None:
            print(f"[RESUME] Restored last building group: BLDG{self.cfg.CURRENT_BUILDING_INDEX:03d}")

        # 1. Initializes the image queue
        self.build_chronological_queue()

        # 2. Configures the graphics window (fullscreen by default)
        window_name = "Crack Detector Workspace"
        self._create_display_window(window_name)
        self._window_name = window_name

        return len(self.cfg.image_queue)

    def _sync_queue_path_after_rename(self, queue_pos):
        """Keeps the queue's path in sync after initialize_image_session() may have auto-renamed the file on disk (building-group tagging)."""
        self.cfg.image_queue[queue_pos] = self.cfg.CURRENT_IMAGE_PATH

    def _start_image_session(self, queue_pos, index, total_files):
        """Loads one image into the working session and renders its first frame.
        """
        img_path = self.cfg.image_queue[queue_pos]
        self._apply_building_filter_mode(img_path)   # v2.3.0: all the photos of a group, each in its own mode
        self.initialize_image_session(img_path)
        self._sync_queue_path_after_rename(queue_pos)

        self.render_scene(index, total_files)
        self._wait_key(1)
        self._pump_extra_events()

    def _reset_per_image_timer_state(self):
        self.cfg.image_load_time = time.time()
        self.cfg.total_elapsed_paused_time = 0.0
        self.cfg.timer_is_paused = False

    def _drain_pending_keys(self):
        """Dispatches any synthetic key codes a GUI button queued through process_keypress(). Returns True if one triggered advancing images."""
        next_file_triggered = False
        while self._pending_keys and not next_file_triggered:
            next_file_triggered = self.process_keypress(self._pending_keys.pop(0))
        return next_file_triggered

    def _run_single_image_loop(self, index, total_files):
        """The interactive per-image loop: renders and waits for a keystroke, until one signals it's time to advance to another image."""
        image_save_counter = 0
        SHOW_MODE_ERROR = False
        next_file_triggered = False

        while not next_file_triggered:
            self.render_scene(index, total_files, show_error_banner=SHOW_MODE_ERROR, error_time=self.cfg.save_timestamp)

            # Pumps any external GUI panel's event loop and dispatches any
            # synthetic key codes it queued, through the same process_keypress().
            self._pump_extra_events()
            next_file_triggered = self._drain_pending_keys()
            if next_file_triggered:
                break

            key_raw = self._wait_key(30)
            if key_raw != -1:
                next_file_triggered = self.process_keypress(key_raw)

    def _advance_queue_position(self, queue_pos):
        """Chooses which direction to move for the next iteration: backward only for the Previous Image action, forward otherwise.
        A Mode 1 save already removed the image from the queue, so the next one is at queue_pos."""
        if self.cfg.queue_item_consumed:
            self.cfg.queue_items_done += 1
        if self.cfg.navigate_target is not None:   # v1.0.9 [Go to image]
            queue_pos = min(max(0, self.cfg.navigate_target), max(0, len(self.cfg.image_queue) - 1))
            self.cfg.navigate_target = None
        elif self.cfg.navigate_direction == "previous":
            queue_pos = max(0, queue_pos - 1)
        elif not self.cfg.queue_item_consumed:
            queue_pos += 1
        self.cfg.navigate_direction = None
        self.cfg.queue_item_consumed = False
        return queue_pos

    def _advance_or_switch_mode(self, queue_pos, total_files):
        """After each image's loop: rebuilds image_queue for the other
        mode if Switch Mode was requested (code 6), otherwise advances
        queue_pos normally. Returns the (queue_pos, total_files) to
        continue run()'s outer loop with."""
        if self.cfg.reload_queue_requested:
            return self._reload_queue_after_validation()
        if self.cfg.switch_mode_requested:
            self.cfg.switch_mode_requested = False
            self.cfg.queue_item_consumed = False
            target_mode = "2" if self.cfg.modalita_scelta == "1" else "1"
            if self._rebuild_queue_for_mode(target_mode, ask_review_filter=True):
                queue_pos = self._mode_start_position()
            return queue_pos, len(self.cfg.image_queue)
        return self._advance_queue_position(queue_pos), total_files

    def _last_segmented_queue_position(self):
        """Queue position of the photo whose JSON was saved most recently (0 if none has one)."""
        best_pos, best_mtime = 0, None
        for pos, img_path in enumerate(self.cfg.image_queue):
            base = os.path.splitext(os.path.basename(img_path))[0]
            for json_name in (f"{base}.json", f"{base}-seg.json"):
                json_path = os.path.join(self.cfg.OUTPUT_FOLDER, json_name)
                if os.path.exists(json_path):
                    mtime = os.path.getmtime(json_path)
                    if best_mtime is None or mtime > best_mtime:
                        best_pos, best_mtime = pos, mtime
        return best_pos

    def _mode_start_position(self):
        """Where a freshly (re)built queue starts: Mode 2 on the last segmented photo, Mode 1 on the first.
        v2.0.1: Mode 2 with only the photos [To be reviewed] starts on the first of them (they are all to see).
        v2.5.0: a photo opened from the issue table starts the queue on itself."""
        start = getattr(self.cfg, "queue_start_photo", None)
        self.cfg.queue_start_photo = None
        if start and start in self.cfg.image_queue:
            return self.cfg.image_queue.index(start)
        if self.cfg.modalita_scelta == "2" and self.cfg.review_state.get("filter") == "review":
            print(f"[MODE 2] {len(self.cfg.image_queue)} photo(s) to be reviewed, from the first.")
            return 0
        if self.cfg.modalita_scelta == "2":
            pos = self._last_segmented_queue_position()
            print(f"[MODE 2] Resuming from the last segmented image: "
                  f"{os.path.basename(self.cfg.image_queue[pos]) if self.cfg.image_queue else '-'}")
            return pos
        return 0

    def _reload_queue_after_validation(self):
        """After [Validation] moved photos away: rebuilds the current mode's queue (empty = queue finished)."""
        self.cfg.reload_queue_requested = False
        self.cfg.queue_item_consumed = False
        self.cfg.navigate_direction = None
        if not self._rebuild_queue_for_mode(self.cfg.modalita_scelta):
            self.cfg.image_queue = []
            return 0, 0
        return self._mode_start_position(), len(self.cfg.image_queue)

    def _write_final_csv_report(self):
        """Step 4 of run(): appends every buffered report_data_summary
        entry to the CSV, once, at the end of the whole session."""
        if not self.cfg.report_data_summary:
            return
        csv_output_path = os.path.join(self.cfg.SCRIPT_DIR, "segmentation_summary_report.csv")
        try:
            f_exists = os.path.exists(csv_output_path)
            with open(csv_output_path, mode='a', newline='', encoding='utf-8') as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=['filename', 'cracks_count', 'cracks_length_cm', 'detachments_count', 'detachments_area_cm2', 'scale_used', 'time_spent_minutes']
                )
                if not f_exists:
                    writer.writeheader()
                for entry in self.cfg.report_data_summary:
                    writer.writerow(entry)
            print(f"\n[AUTOMATED REPORT] Report updated! Path: {csv_output_path}")
        except Exception as csv_error:
            print(f"[REPORT EXCEPTION] Error writing CSV: {csv_error}")

    def _finalize_run(self):
        """The finally block: closes every window and gives it a
        moment to actually go away before exiting."""
        cv2.destroyAllWindows()
        for _ in range(5):
            self._wait_key(1)
        print("Workspace safely closed. Exiting.")

    def _queue_end_message(self, finished_mode, target_mode, skipped_count):
        """Text shown when the queue runs out, offering the other mode or exit."""
        if finished_mode == "1":
            lines = ["All images in the 'Images' folder have been processed."]
            if skipped_count:
                lines.append(f"{skipped_count} skipped image(s) are still in the 'Images' folder.")
        else:
            lines = ["You have reached the last already-segmented image."]
        target_label = "review the already segmented images" if target_mode == "2" else "load new images"
        lines.append(f"\nSwitch to Mode {target_mode} ({target_label})?")
        if self._keep_open_when_queue_empty():
            lines.append("Yes = switch mode, No = stay here (Validation, Switch Mode or Quit from the sidebar/menu).")
        else:
            lines.append("Yes = switch mode, No = exit the application.")
        return "\n".join(lines)

    def _prompt_queue_exhausted(self, finished_mode, target_mode, skipped_count):
        """Asks whether to switch to target_mode once the queue is exhausted. Returns True to switch, False to exit. A GUI wrapper overrides this with a dialog.
        """
        print("\n" + self._queue_end_message(finished_mode, target_mode, skipped_count))
        try:
            answer = input(f"Type {target_mode} to switch to mode {target_mode}, or ENTER to exit: ")
            return answer.strip() == target_mode
        except Exception:
            return False

    def _notify_mode_switch_unavailable(self, target_mode):
        """Tells the operator the other mode has nothing to show. A GUI wrapper overrides this with a dialog."""
        print(f"[INFO] No images available for mode {target_mode}. Exiting.")

    def _offer_mode_switch_at_queue_end(self):
        """End of queue: asks to switch to the other mode or exit, instead of closing abruptly. Returns True if a new queue was loaded."""
        finished_mode = self.cfg.modalita_scelta
        target_mode = "2" if finished_mode == "1" else "1"
        skipped_count = len(self.cfg.image_queue) if finished_mode == "1" else 0
        if not self._prompt_queue_exhausted(finished_mode, target_mode, skipped_count):
            return False
        if self._rebuild_queue_for_mode(target_mode, ask_review_filter=True) and self.cfg.modalita_scelta == target_mode:
            return True
        self._notify_mode_switch_unavailable(target_mode)
        return False

    def _queue_display_position(self, queue_pos):
        """(n, N) for the HUD's "FILE: n/N": images already saved this pass
        count as done, so n keeps rising even though Mode 1 removes them from the queue."""
        done = self.cfg.queue_items_done
        return done + queue_pos + 1, done + len(self.cfg.image_queue)

    def _process_queue(self, queue_pos, total_files):
        """Walks image_queue until queue_pos runs off either end."""
        # A manually-advanced index (not a for-loop) so Previous Image can move queue_pos backward.
        while 0 <= queue_pos < len(self.cfg.image_queue):
            index, total_files = self._queue_display_position(queue_pos)
            self._start_image_session(queue_pos, index, total_files)
            self._reset_per_image_timer_state()
            self._run_single_image_loop(index, total_files)
            queue_pos, total_files = self._advance_or_switch_mode(queue_pos, total_files)

    def _keep_open_when_queue_empty(self):
        """False in the plain OpenCV window (the run ends with the queue); a GUI wrapper returns True
        so the app stays open with no photo left, e.g. to run Validation after a restart."""
        return False

    def _render_idle_screen(self):
        """The frame shown while no photo is left: what happened and what can be done now."""
        frame = np.full((900, 1200, 3), 32, dtype=np.uint8)
        lines = [("No photo left to process in Mode " + str(self.cfg.modalita_scelta), 1.0, (235, 235, 235)),
                 ("", 0.7, (0, 0, 0)),
                 ("Validation : select the photos suitable for training", 0.7, (170, 255, 200)),
                 ("Auto split : every segmented photo into Training / Validation / Test set", 0.7, (200, 230, 255)),
                 ("Switch Mode : review the segmented photos / load new ones", 0.7, (170, 220, 255)),
                 ("Quit (Esc) : close the application", 0.7, (200, 200, 200))]
        y = 360
        for text, scale, color in lines:
            if text:
                cv2.putText(frame, text, (120, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
            y += 50
        self._display_frame(self._window_name, frame)

    def _handle_idle_key(self, key):
        """One key/button while idle. True once a new queue is loaded (Switch Mode or Validation)."""
        code = key & 0xFF
        if key == 27:
            self._handle_escape_key()
        elif code == 6:
            target_mode = "2" if self.cfg.modalita_scelta == "1" else "1"
            if self._rebuild_queue_for_mode(target_mode, ask_review_filter=True):
                return True
            self._notify_mode_switch_unavailable(target_mode)
        elif code == 17:
            if self.run_training_validation() and self._rebuild_queue_for_mode(self.cfg.modalita_scelta):
                return True
        elif code == CV_FOLDS_CODE:   # v1.0.8: folds need no photo on screen
            self.make_cv_folds()
        elif code == AUTO_SPLIT_CODE:  # v1.0.8: idle screen, nothing to reload
            self.run_auto_split()
        elif code == GROUP_PHOTOS_CODE:   # v2.0.1: renames photos of 'Images' only, nothing to reload
            self.run_group_similar_photos()
        elif code == ACTIVE_LEARNING_CODE:   # v2.0.1: loads the photos to label next
            if self.run_active_learning():
                return True
        elif code == BUILDING_FILTER_CODE:   # v2.3.0: loads the photos of one building group
            if self.run_building_filter():
                return True
        elif code == ISSUE_LOG_CODE:   # v2.4.0: on / off, nothing to reload
            self.toggle_issue_log()
        elif code == ISSUE_LOG_VIEW_CODE:   # v2.4.0: the issue table
            self._toggle_issue_log_view()
        elif code == ISSUE_OPEN_CODE:   # v2.5.0: loads the photo of the issue row
            if self.open_issue_photo():
                return True
        elif code == LEONARDO_CODE:   # v2.0.1: the Leonardo window
            self.run_leonardo()
        elif code == REVIEW_BY_DATE_CODE:   # v2.0.1: marks only, nothing to reload
            self.mark_review_by_date()
        elif code == RESET_PIPELINE_CODE:   # v1.0.9: the photos come back: load the queue again
            if self.run_reset_pipeline() and self._rebuild_queue_for_mode(self.cfg.modalita_scelta):
                return True
        elif code == DATASET_BROWSER_CODE:
            self._toggle_dataset_browser()
        return False

    def _wait_for_new_queue(self):
        """Queue finished: keeps the window open on an idle screen until Switch Mode or Validation
        loads new photos (True). Quit/Esc or closing the window exits. False without a GUI."""
        if not self._keep_open_when_queue_empty():
            return False
        print("[INFO] No photo left: the window stays open -- Validation, Switch Mode or Quit.")
        self.cfg.image_queue = []
        self.cfg.queue_idle = True
        try:
            while True:
                self._render_idle_screen()
                self._pump_extra_events()
                keys = list(self._pending_keys)
                self._pending_keys.clear()
                key = self._wait_key(30)
                if key != -1:
                    keys.append(key)
                for k in keys:
                    if self._handle_idle_key(k):
                        return True
        finally:
            self.cfg.queue_idle = False

    def run(self):
        try:
            total_files = self._initialize_run_session()
            self._process_queue(0, total_files)
            while True:
                if not self._offer_mode_switch_at_queue_end() and not self._wait_for_new_queue():
                    break
                self.cfg.queue_items_done = 0
                self._process_queue(self._mode_start_position(), len(self.cfg.image_queue))

            print("\n--- PIPELINE EXHAUSTED ---")

            # 4. CSV report generation
            self._write_final_csv_report()

        except Exception as e:
            print(f"[MAIN THREAD CRASH] Interruption: {e}", file=sys.stderr)

        finally:
            self._finalize_run()


if __name__ == "__main__":
    CrackSegmentation().run()
