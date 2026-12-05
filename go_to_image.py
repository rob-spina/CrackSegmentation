"""go_to_image.py
v1.0.9 [Go to image] (toolbar, File menu, code 29), mixed into CrackSegmentation (smart_segmentation.py).
Jumps straight to the first image, the last image or a chosen image of the queue, in Mode 1 and Mode 2,
without saving (like Previous / Next Image). The chosen image is picked from a list showing 10 names at a
time: choosing the 10th name of a page shows the next 10, choosing the 1st one of a page (after the first)
shows the previous 10; buttons page back and forth as well. The paging lives in PagedChooser so the GUI
dialog and the terminal fallback behave the same.

v2.7.0: the window also has a box where the name of a photo is typed or pasted, with a menu next to it saying whether
that photo is already segmented (it has a JSON in 'JSON files') or not. [Go] opens it, in Mode 2 or Mode 1, with the
photos of its building around it, exactly as [Open photo] of the issue table does. A photo that is not in 'Images'
(moved to a set, deleted), that is not the kind the menu says, or whose name matches several photos, is not opened and
the window says why.
"""
import os

from config import IMAGES_DIR_NAME


GO_TO_IMAGE_CODE = 29
PAGE_SIZE = 10
# v2.7.0: the menu next to the name box (index 1 = the photo already has a JSON).
NAME_KIND_LABELS = ("Not segmented", "Already segmented")
PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
OUTPUT_SUFFIXES = ("-crack_mask", "-seg")   # v2.7.0: endings of the files the program writes in 'Binary files'
NAME_MARK = "name"   # first item of the tuple a chooser returns for a named photo


def resolve_photo_name(names, text):
    """v2.7.0: the photo a typed or pasted text means, among the file names of 'Images'. The text may be a whole path, in
    quotes, with or without the extension, in any letter case. Returns ('ok', name), ('none', None), ('many', [names])
    or ('empty', None)."""
    typed = os.path.basename(str(text or "").strip().strip("\"'").replace("\\", "/")).strip()
    if not typed:
        return "empty", None
    lower = typed.lower()
    exact = [n for n in names if n.lower() == lower]
    if len(exact) == 1:
        return "ok", exact[0]
    if len(exact) > 1:
        return "many", exact
    stem = os.path.splitext(lower)[0] if lower.endswith(PHOTO_EXTENSIONS) else lower
    by_stem = [n for n in names if os.path.splitext(n)[0].lower() == stem]
    if not by_stem:
        # v2.7.0: the name of an output file ('<photo>-seg.jpg' overlay, '<photo>-crack_mask.png' mask, both in
        # 'Binary files') means the photo it comes from.
        for suffix in OUTPUT_SUFFIXES:
            if stem.endswith(suffix) and len(stem) > len(suffix):
                stem = stem[:-len(suffix)]
                by_stem = [n for n in names if os.path.splitext(n)[0].lower() == stem]
                break
    if len(by_stem) == 1:
        return "ok", by_stem[0]
    return ("many", by_stem) if by_stem else ("none", None)


class PagedChooser:
    """10-at-a-time view over a list of names (0-based indices into it)."""

    def __init__(self, names, start_index=0, page_size=PAGE_SIZE):
        self.names = list(names)
        self.page_size = page_size
        self.page = self.page_of(start_index)

    @property
    def page_count(self):
        return max(1, -(-len(self.names) // self.page_size))

    def page_of(self, index):
        return min(max(0, index), max(0, len(self.names) - 1)) // self.page_size

    def page_range(self):
        """(first, last) 0-based indices shown on the current page."""
        first = self.page * self.page_size
        return first, min(len(self.names), first + self.page_size) - 1

    def labels(self):
        """'n. name' entries of the current page (n counted from 1, as on the HUD)."""
        first, last = self.page_range()
        return [f"{i + 1}. {self.names[i]}" for i in range(first, last + 1)]

    def next_page(self):
        self.page = min(self.page_count - 1, self.page + 1)

    def previous_page(self):
        self.page = max(0, self.page - 1)

    def choose(self, position_on_page):
        """0-based queue index of the entry chosen on the page; choosing the last entry of a full page moves
        the list to the next 10, choosing the first entry of a later page moves it to the previous 10."""
        first, last = self.page_range()
        index = min(last, first + max(0, position_on_page))
        if index == last and last - first + 1 == self.page_size and self.page < self.page_count - 1:
            self.next_page()
        elif index == first and self.page > 0:
            self.previous_page()
        return index

    @staticmethod
    def index_from_label(label):
        """'12. DJI_0349.JPG' -> 11; None when the text does not start with a number."""
        head = str(label).split(".", 1)[0].strip()
        return int(head) - 1 if head.isdigit() else None


class GoToImageMixin:
    """[Go to image]. Relies on CrackSegmentation's cfg and queue bookkeeping."""

    def _queue_names(self):
        return [os.path.basename(p) for p in self.cfg.image_queue]

    def _current_queue_index(self):
        try:
            return self.cfg.image_queue.index(self.cfg.CURRENT_IMAGE_PATH)
        except ValueError:
            return 0

    def _choose_image_index(self, names, current):
        """0-based index of the image to show, or None if cancelled. A GUI wrapper overrides this with a
        dialog (first / last / paged list); this terminal version takes 'f', 'l' or a number."""
        chooser = PagedChooser(names, current)
        print("\n".join(chooser.labels()))
        try:
            answer = input(f"Go to image: f = first, l = last, or a number 1-{len(names)} [ENTER = cancel]: ")
        except EOFError:
            return None
        answer = answer.strip()
        if answer.lower() in ("f", "first"):
            return 0
        if answer.lower() in ("l", "last"):
            return len(names) - 1
        if answer.isdigit():
            return int(answer) - 1 if 1 <= int(answer) <= len(names) else None
        if not answer:
            return None
        # v2.7.0: anything else is the name of a photo; one more question says if it is already segmented.
        try:
            kind = input("Is it already segmented (has a JSON)? [y/N]: ").strip().lower()
        except EOFError:
            return None
        return (NAME_MARK, answer, kind in ("y", "yes", "s", "si"))

    def _images_folder_names(self):
        folder = os.path.join(str(self.cfg.SCRIPT_DIR), IMAGES_DIR_NAME)
        if not os.path.isdir(folder):
            return []
        return sorted(f for f in os.listdir(folder) if f.lower().endswith(PHOTO_EXTENSIONS))

    def _resolve_named_image(self, text, segmented):
        """v2.7.0: (name, None) of the photo of 'Images' that text means and that is of the kind asked
        (segmented = it has a JSON), or (None, why-not)."""
        status, found = resolve_photo_name(self._images_folder_names(), text)
        if status == "empty":
            return None, "Type or paste the name of an image."
        if status == "none":
            return None, f"'{str(text).strip()}' is not in 'Images' (moved to a set, deleted, or the name is different)."
        if status == "many":
            return None, "Several photos match: " + ", ".join(found[:4]) + (" ..." if len(found) > 4 else "") \
                + ". Type the whole name."
        has_json = self._mode_for_photo(os.path.join(str(self.cfg.SCRIPT_DIR), IMAGES_DIR_NAME, found)) == "2"
        if segmented and not has_json:
            return None, f"{found} has no JSON in 'JSON files': it is not segmented. Choose '{NAME_KIND_LABELS[0]}'."
        if not segmented and has_json:
            return None, f"{found} is already segmented (it has a JSON). Choose '{NAME_KIND_LABELS[1]}'."
        return found, None

    def _go_to_named_image(self, text, segmented):
        """v2.7.0: opens the photo named in the [Go to image] window, with its building around it (as [Open photo]
        of the issue table). True when the queue moves to it."""
        name, why = self._resolve_named_image(text, segmented)
        if name is None:
            self._notify_issue_open(why)
            return False
        self.request_open_issue_photo(name)
        return self.open_issue_photo()

    def _handle_go_to_image_key(self):
        """Code 29 [Go to image]. True when another image was chosen: the image loop exits without saving
        and run()'s queue walk continues from the chosen position."""
        names = self._queue_names()
        if self.cfg.queue_idle or not names:
            print(" [GO TO IMAGE] No image in the queue.")
            return False
        current = self._current_queue_index()
        target = self._choose_image_index(names, current)
        if isinstance(target, tuple) and target and target[0] == NAME_MARK:   # v2.7.0: a photo named in the window
            return self._go_to_named_image(target[1], target[2])
        if target is None or not (0 <= target < len(names)) or target == current:
            return False
        print(f"\n[GO TO IMAGE] Image {target + 1}/{len(names)} ({names[target]}), WITHOUT saving the current one.")
        self.cfg.translate_state["active"] = False
        self.cfg.translate_state["idx"] = None
        self.cfg.translate_state["start"] = None
        self.cfg.navigate_target = target
        return True
