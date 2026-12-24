"""photo_files.py
v2.9.0 files of the photo on screen, mixed into CrackSegmentation (smart_segmentation.py) and listed on the [Info] panel:
the original photo ('Images') and what the last save wrote in 'Binary files' -- binary mask (-crack_mask.png), segmented
overlay (-seg), uncertain mask (-crack_uncertain_mask.png) and ignore mask (-ignore_mask.png).
"""
import os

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

    def photo_files(self):
        """[(kind, label, path)] for the Info panel: path is None for a binary / segmented file not saved yet; the
        uncertain and ignore masks are listed only when they exist."""
        rows = [(kind, label, self.photo_file_path(kind)) for kind, label, _ in PHOTO_FILES]
        return [row for row in rows if row[2] or row[0] not in OPTIONAL_PHOTO_FILES]
