"""file_view.py
v2.11.0 [Open] on the Info panel, mixed into CrackSegmentation (smart_segmentation.py): shows one file of the photo on
screen (original, binary, segmented, uncertain or ignore, see photo_files.py) on the canvas, in place of the annotated photo.
View only: the tools do not react to the mouse. Zoom, pan, reset zoom and fullscreen work and keep the area on screen, so the
same spot can be compared in every file. [Esc] or the button above the canvas goes back to the photo; any other command
does so too and is then carried out. The annotations are never touched.
"""
import os

import cv2

from photo_files import PHOTO_FILE_LABEL_BY_KIND

FILE_VIEW_BGR = (0, 255, 255)
_PAN_BY_KEY = {0: (0.0, -0.08), 1: (0.0, 0.08), 2: (-0.08, 0.0), 3: (0.08, 0.0)}   # up, down, left, right


class FileViewMixin:
    """Shows a file on the canvas. Relies on PhotoFilesMixin and CrackSegmentation's cfg and zoom helpers."""

    def open_photo_file(self, kind):
        """Puts that file of the photo on the canvas. False when it is missing or unreadable."""
        path = self.photo_file_path(kind)
        label = PHOTO_FILE_LABEL_BY_KIND[kind]
        image = cv2.imread(path) if path else None
        if image is None:
            print(f" [FILE VIEW] {label}: {'not readable' if path else 'not found'}.")
            return False
        if image.shape[:2] != (self.cfg.H_img, self.cfg.W_img):   # the zoom box is in photo coordinates
            image = cv2.resize(image, (self.cfg.W_img, self.cfg.H_img), interpolation=cv2.INTER_NEAREST)
        self.cfg.file_view = {"kind": kind, "path": path, "photo": self.cfg.CURRENT_IMAGE_PATH, "image": image}
        self._file_view_changed()
        print(f" [FILE VIEW] {label}: {os.path.basename(path)} (view only, Esc goes back to the photo).")
        return True

    def close_file_view(self):
        """The annotated photo comes back. True when a file was on the canvas."""
        if self.cfg.file_view is None:
            return False
        self.cfg.file_view = None
        self._file_view_changed()
        print(" [FILE VIEW] Closed: back to the photo.")
        return True

    def _file_view_changed(self):
        """Hook: the GUI shows / hides the bar with the name of the file."""

    def _handle_file_view_key(self, key_raw):
        """True when the key was used by the view. Any other command closes the view and is carried out as usual."""
        if self.cfg.file_view is None:
            return False
        key = key_raw & 0xFF
        if key_raw == 27:
            self.close_file_view()
        elif key in _PAN_BY_KEY:
            self.pan_view_by_fraction(*_PAN_BY_KEY[key])
        elif key in (ord('+'), ord('=')):
            self._zoom_in()
        elif key in (ord('-'), ord('o'), ord('O')):
            self._zoom_out()
        elif key in (ord('0'), ord('z'), ord('Z')):
            self._zoom_reset()
        elif key in (ord('f'), ord('F')):
            self._toggle_fullscreen()
        else:
            self.close_file_view()
            return False
        return True

    def _render_file_view(self):
        """Draws the file, cropped to the zoom box, instead of the scene. False when no file is open."""
        view = self.cfg.file_view
        if view is None:
            return False
        if view["photo"] != self.cfg.CURRENT_IMAGE_PATH:   # the photo changed or was renamed
            self.close_file_view()
            return False
        h, w = view["image"].shape[:2]
        roi = self._compute_zoom_roi(view["image"], h, w)
        shrink = roi.shape[1] > 1200
        mask = view["kind"] in ("binary", "uncertain", "ignore")
        # INTER_AREA keeps thin cracks visible when shrunk; NEAREST shows the real mask pixels when enlarged.
        how = cv2.INTER_AREA if shrink else (cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR)
        win_out = cv2.resize(roi, (1200, 900), interpolation=how)
        self._put_hud_text(win_out, f"VIEW ONLY: {PHOTO_FILE_LABEL_BY_KIND[view['kind']]}", (15, 60), FILE_VIEW_BGR)
        self._composite_and_display(win_out)
        return True
