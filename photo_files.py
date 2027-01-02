"""photo_files.py
v2.9.0 files of the photo on screen, mixed into CrackSegmentation (smart_segmentation.py) and listed on the [Info] panel:
the original photo ('Images') and what the last save wrote in 'Binary files' -- binary mask (-crack_mask.png), segmented
overlay (-seg), uncertain mask (-crack_uncertain_mask.png) and ignore mask (-ignore_mask.png).
v2.10.0: shown as a path relative to the data folder; [Path] on the panel switches a file to its absolute path and back.
v2.12.0 [Save as] (File menu): a copy of one of these files in another folder, with the name chosen; the file itself stays.
"""
import os
import shutil

from config import BINARY_DIR_NAME, IMAGES_DIR_NAME, JSON_DIR_NAME

# (kind, label on the Info panel, ending of the file name; None = the photo itself), in on-screen order.
PHOTO_FILES = (
    ("original", "Original file", None),
    ("binary", "Binary file", "-crack_mask"),
    ("segmented", "Segmented file", "-seg"),
    ("uncertain", "Uncertain file", "-crack_uncertain_mask"),
    ("ignore", "Ignore file", "-ignore_mask"),
)
PHOTO_FILE_KIND_BY_LABEL = {label: kind for kind, label, _ in PHOTO_FILES}
PHOTO_FILE_LABEL_BY_KIND = {kind: label for kind, label, _ in PHOTO_FILES}
OPTIONAL_PHOTO_FILES = ("uncertain", "ignore")   # listed only when the photo has one
PHOTO_FILE_MISSING = "not saved yet"


class PhotoFilesMixin:
    """Paths of the files of the current photo. Relies on CrackSegmentation's cfg."""

    def photo_file_path(self, kind):
        """Absolute path of one file of the photo on screen, or None when it does not exist."""
        photo = self.cfg.CURRENT_IMAGE_PATH
        if not photo:
            return None
        suffix = {k: s for k, _, s in PHOTO_FILES}[kind]
        if suffix is None:
            path = photo
        else:
            base, ext = os.path.splitext(os.path.basename(photo))
            name = f"{base}{suffix}{ext if kind == 'segmented' else '.png'}"
            path = os.path.join(str(self.cfg.SCRIPT_DIR), self.cfg.folder_seg_img, name)
        return os.path.abspath(path) if os.path.isfile(path) else None

    def photo_file_shown_path(self, path, absolute=False):
        """v2.10.0: a file as the Info panel shows it: relative to the data folder, or absolute."""
        if absolute:
            return path
        try:
            return os.path.relpath(path, os.path.abspath(str(self.cfg.SCRIPT_DIR)))
        except ValueError:   # Windows: another drive
            return path

    # --- v2.12.0 [Save as] ------------------------------------------------------------------

    def _ask_save_as_path(self, label, path):
        """Where to put the copy, or None to cancel. The GUI overrides this with the system's Save dialog."""
        try:
            return input(f"Copy of {os.path.basename(path)} ({label}) to [ENTER = cancel]: ").strip() or None
        except EOFError:
            return None

    def _confirm_copy_of_last_save(self, label):
        """The photo has unsaved changes: True = copy the file as last saved. The GUI overrides this."""
        print(f" [SAVE AS] Unsaved changes: the {label.lower()} is copied as last saved.")
        return True

    def _notify_save_as(self, message):
        print(f" [SAVE AS] {message}")

    def _save_as_refusal(self, target):
        """Why the copy cannot go to target, or None. A copy in a data folder would become one more photo or mask."""
        folder = os.path.realpath(os.path.dirname(target))
        if not os.path.isdir(folder):
            return f"This folder does not exist: {os.path.dirname(target)}"
        root = os.path.realpath(str(self.cfg.SCRIPT_DIR))
        for name in (IMAGES_DIR_NAME, BINARY_DIR_NAME, JSON_DIR_NAME):
            data = os.path.join(root, name)
            if folder == data or (os.path.isdir(data) and os.path.samefile(folder, data)):
                return f"'{name}' holds the files of the program: choose another folder for the copy."
        return None

    def save_photo_file_as(self, kind):
        """Copies one file of the photo where the operator says. Returns the path of the copy, or None."""
        label = PHOTO_FILE_LABEL_BY_KIND[kind]
        source = None if self.cfg.queue_idle else self.photo_file_path(kind)
        if source is None:
            self._notify_save_as("No photo on screen." if self.cfg.queue_idle
                                 else f"{label}: this photo has none (not saved yet, or nothing of this kind).")
            return None
        if kind != "original" and self.has_unsaved_changes() and not self._confirm_copy_of_last_save(label):
            return None
        target = self._ask_save_as_path(label, source)
        if not target:
            return None
        ext = os.path.splitext(source)[1]
        target = os.path.abspath(os.path.expanduser(target))
        if os.path.splitext(target)[1].lower() != ext.lower():
            target += ext   # a plain copy keeps its format
            if os.path.exists(target):   # the dialog asked about overwriting another name
                self._notify_save_as(f"{os.path.basename(target)} is already in that folder: choose another name.")
                return None
        why = self._save_as_refusal(target)
        if why is None:
            try:
                shutil.copy2(source, target)
            except OSError as e:
                why = f"The copy could not be written: {e}"
        if why is not None:
            self._notify_save_as(why)
            return None
        print(f" [SAVE AS] {label} copied to: {target}")
        return target

    def photo_files(self):
        """[(kind, label, path)] for the Info panel: path is None for a binary / segmented file not saved yet; the
        uncertain and ignore masks are listed only when they exist."""
        rows = [(kind, label, self.photo_file_path(kind)) for kind, label, _ in PHOTO_FILES]
        return [row for row in rows if row[2] or row[0] not in OPTIONAL_PHOTO_FILES]
