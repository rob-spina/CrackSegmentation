"""issue_log.py
v2.4.0 [Issue log] (left sidebar "Dataset" section, code 164) and [Show segmentation issues] (menu bar
"Issues", code 165), mixed into CrackSegmentation.

While the issue log is on, every save ([S], Save+next) in Mode 1 or Mode 2 asks which problems the segmentation
of the photo had -- masonry joints traced as cracks, edges / cornices / roads traced, rubble, crazing, missing
cracks ... -- and writes them to '<data folder>/segmentation_issues.csv', one row per photo and category:

    N, image, category, problem, mode, destination, status

  - N: progressive number of the row (kept when the row is updated);
  - image: the photo file name;
  - category / problem: a category of ISSUE_CATEGORIES with its standard description, plus the note typed in
    the window (zone, what was done), or "X" (other) with a free description;
  - mode: 1 or 2, the mode the photo was saved in;
  - destination: the set the photo is meant for -- Training set, Validation set, Test set -- or "none" when
    the split is not decided yet (v2.4.0). It is only written down: the photo is not moved. The window proposes
    the set already chosen for the photo, else the set that already holds photos of the same building
    (__BLDGnnn), so a building does not end up in two sets.
  - status: "in progress" while the photo is being fixed, "done" once fixed (v2.5.0, marked in the table),
    empty while still to do;
  - problem_it: the problem in Italian (v2.5.1), shown with the Italian flag; empty = the standard description is
    translated and the note is shown as it was written.

v2.6.0: the table can be filtered (filter_rows) by category, group (building tag __BLDGnnn), problem (text),
mode, destination and status.

Saving the same photo again shows its categories already ticked: the photo's rows are replaced by the new choice
(untick everything to take the photo off the list). "Skip" leaves the list as it is. The table can be shown over
the image from the menu bar (Issues > Show segmentation issues), like the user manual.
"""
import csv
import os
import re

ISSUE_LOG_CODE = 164
ISSUE_LOG_VIEW_CODE = 165
ISSUE_LOG_FILE = "segmentation_issues.csv"
ISSUE_FIELDS = ("N", "image", "category", "problem", "mode", "destination", "status", "problem_it")
# The columns of the table: problem_it is not a column of its own, it is the 'problem' shown in Italian (v2.5.1).
DISPLAY_FIELDS = ISSUE_FIELDS[:-1]
DONE = "done"   # v2.5.0 status of a row already fixed (empty = still to do)
IN_PROGRESS = "in progress"   # v2.5.0 status of a photo being fixed now
STATUSES = ("", IN_PROGRESS, DONE)
ISSUE_OPEN_CODE = 166   # v2.5.0 [Open photo] of the issue table: the photo of the selected row on screen
# Column names of the first 2.4.0 builds (Italian): still read, written back in English.
LEGACY_FIELDS = {"n": "N", "immagine": "image", "categoria": "category", "problema": "problem", "modalità": "mode",
                 "destinazione": "destination"}
NO_DESTINATION = "none"
# Destination keys (as in cfg.DATASET_SPLIT_DIRS) in the order shown in the window; None = split not decided yet.
DESTINATION_KEYS = ("training", "validation", "test", None)
OTHER_CATEGORY = "X"
# Category letter -> standard description (English since 2.4.0; the Italian wording of the first builds is translated when read).
ISSUE_CATEGORIES = (
    ("A", "masonry joints traced as cracks"),
    ("B", "edges, corners, cornices, roads or streaks traced"),
    ("C", "rubble or collapse traced: area to ignore"),
    ("D", "crazing traced as cracks"),
    ("E", "real cracks not traced"),
    ("F", "cracks traced badly (path, width or gaps)"),
)
CATEGORY_TEXT = dict(ISSUE_CATEGORIES)
# Standard descriptions of the first 2.4.0 builds (Italian) -> English, applied when a file is read.
LEGACY_TEXTS = (
    ("fughe di muratura tracciate come fessure", "masonry joints traced as cracks"),
    ("bordi, spigoli, cornici, strade o striature tracciati", "edges, corners, cornices, roads or streaks traced"),
    ("macerie o crollo tracciati: zona da ignorare", "rubble or collapse traced: area to ignore"),
    ("cavillatura tracciata come fessure", "crazing traced as cracks"),
    ("fessure vere non tracciate", "real cracks not traced"),
    ("fessure tracciate male (percorso, larghezza o interruzioni)", "cracks traced badly (path, width or gaps)"),
)


# v2.4.0: the issue table can be shown in Italian (the file always stays in English).
HEADINGS = {
    "en": {"N": "N", "image": "image", "category": "category", "problem": "problem", "mode": "mode",
           "destination": "destination", "status": "status"},
    "it": {"N": "N", "image": "immagine", "category": "categoria", "problem": "problema", "mode": "modalità",
           "destination": "destinazione", "status": "stato"},
}
STATUS_SHOWN = {"en": {DONE: "\u2713 done", IN_PROGRESS: "\u25D0 in progress"},
                "it": {DONE: "\u2713 fatto", IN_PROGRESS: "\u25D0 in corso"}}
DESTINATION_IT = {NO_DESTINATION: "nessuna", "Training set": "Training set", "Validation set": "Validation set",
                  "Test set": "Test set"}


def display_row(row, lang="en"):
    """The values of a row as shown in the table: in Italian the standard problem text and 'none' are translated
    (the note typed by the user stays as it was written)."""
    values = {k: row.get(k, "") for k in ISSUE_FIELDS}
    if lang == "it" and (values.get("problem_it") or "").strip():
        values["problem"] = values["problem_it"].strip()
    elif lang == "it":
        problem = values["problem"]
        for it_text, en_text in LEGACY_TEXTS:
            if problem.startswith(en_text):
                values["problem"] = it_text + problem[len(en_text):]
                break
        values["destination"] = DESTINATION_IT.get(values["destination"], values["destination"])
    values["status"] = STATUS_SHOWN.get(lang, STATUS_SHOWN["en"]).get(values["status"], values["status"])
    return values


def is_done(row):
    return (row.get("status") or "").strip() == DONE


def is_in_progress(row):
    return (row.get("status") or "").strip() == IN_PROGRESS


def set_row_status(path, numbers, status):
    """v2.5.0: gives the rows whose N is in numbers the status '' (to do), 'in progress' or 'done'.
    Returns how many changed."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    numbers = {str(n) for n in numbers}
    rows = read_issues(path)
    changed = 0
    for r in rows:
        if r["N"] in numbers and (r.get("status") or "").strip() != status:
            r["status"] = status
            changed += 1
    if changed:
        write_issues(path, rows)
    return changed


def set_status(path, numbers, done=True):
    """v2.5.0: marks the rows whose N is in numbers as done (or back to do). Returns how many changed."""
    return set_row_status(path, numbers, DONE if done else "")


# v2.6.0: filter of the issue table.
FILTER_FIELDS = ("category", "group", "problem", "mode", "destination", "status")
NO_GROUP = "none"   # photos without a building tag
TODO = "to do"      # status of a row with no mark
_BLDG = re.compile(r"__BLDG(\d+)", re.IGNORECASE)


def group_of(row):
    """The building group of a row: 'BLDG024' from the tag __BLDG024 of the photo name, NO_GROUP without a tag."""
    match = _BLDG.search(row.get("image") or "")
    return f"BLDG{int(match.group(1)):03d}" if match else NO_GROUP


def status_of(row):
    """'done', 'in progress' or 'to do' (the file keeps an empty status for to do)."""
    return (row.get("status") or "").strip() or TODO


def field_value(row, field):
    """The value of a row for one of FILTER_FIELDS (the problem is the English text and the Italian one)."""
    if field == "group":
        return group_of(row)
    if field == "status":
        return status_of(row)
    if field == "problem":
        return f"{row.get('problem', '')}\n{row.get('problem_it', '')}"
    return (row.get(field) or "").strip()


def filter_choices(rows):
    """For each of FILTER_FIELDS except 'problem' (free text), the values found in rows, sorted."""
    choices = {}
    for field in FILTER_FIELDS:
        if field != "problem":
            choices[field] = sorted({field_value(r, field) for r in rows})
    return choices


def filter_rows(rows, criteria):
    """The rows that satisfy every non-empty criterion (field -> value). 'problem' matches as a case-insensitive
    piece of text; the other fields must be equal."""
    active = {f: str(v).strip() for f, v in (criteria or {}).items() if f in FILTER_FIELDS and str(v).strip()}
    kept = []
    for r in rows:
        ok = True
        for field, wanted in active.items():
            have = field_value(r, field)
            if (wanted.lower() not in have.lower()) if field == "problem" else (have != wanted):
                ok = False
                break
        if ok:
            kept.append(r)
    return kept


def issue_log_path(data_dir):
    return os.path.join(str(data_dir), ISSUE_LOG_FILE)


def read_issues(path):
    """The rows of the issue log (list of dicts with ISSUE_FIELDS), [] when the file does not exist."""
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = []
        for r in csv.DictReader(fh):
            r = {LEGACY_FIELDS.get(k, k): v for k, v in r.items() if k is not None}
            if (r.get("destination") or "").strip() == "nessuna":   # first 2.4.0 builds
                r["destination"] = NO_DESTINATION
            problem = (r.get("problem") or "").strip()
            for old, new in LEGACY_TEXTS:
                if problem.startswith(old):
                    r["problem"] = new + problem[len(old):]
                    break
            rows.append({k: (r.get(k) or "").strip() for k in ISSUE_FIELDS})
        return rows


def write_issues(path, rows):
    """Writes the rows sorted by n (UTF-8 with BOM, so Excel shows the accents)."""
    rows = sorted(rows, key=lambda r: _as_int(r["N"]))
    path = os.path.realpath(path)   # a link to the list elsewhere (e.g. the Documents data folder) stays a link
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=ISSUE_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in ISSUE_FIELDS})
    os.replace(tmp, path)


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def problem_text(category, note="", other=""):
    """'<standard description> -- <note>'; for category X the free description (plus the note)."""
    base = other.strip() if category == OTHER_CATEGORY else CATEGORY_TEXT.get(category, "")
    note = note.strip()
    if base and note:
        return f"{base} -- {note}"
    return base or note


def destination_label(key, split_dirs):
    """'Test set' for 'test' (names from cfg.DATASET_SPLIT_DIRS), 'none' for None."""
    return split_dirs.get(key, NO_DESTINATION) if key else NO_DESTINATION


def destination_key(label, split_dirs):
    """The inverse of destination_label: None for 'none' / empty / unknown."""
    for key, name in split_dirs.items():
        if label == name:
            return key
    return None


def building_sets(data_dir, split_dirs, tag):
    """The set keys whose 'Images' already holds a photo of the building tag (e.g. 'BLDG024')."""
    if not tag:
        return []
    pattern = re.compile(rf"__{re.escape(tag)}(?!\d)", re.IGNORECASE)
    found = []
    for key, name in split_dirs.items():
        folder = os.path.join(str(data_dir), name, "Images")
        if os.path.isdir(folder) and any(pattern.search(f) for f in os.listdir(folder)):
            found.append(key)
    return found


def problem_text_it(category, note="", other=""):
    """The Italian problem: the Italian standard description (category X: the free description) -- note."""
    if category == OTHER_CATEGORY:
        base = other.strip()
    else:
        en = CATEGORY_TEXT.get(category, "")
        base = next((it for it, e in LEGACY_TEXTS if e == en), en)
    note = note.strip()
    if base and note:
        return f"{base} -- {note}"
    return base or note


def photo_issues(rows, photo):
    return [r for r in rows if r["image"] == photo]


def set_photo_issues(path, photo, mode, picks, destination=NO_DESTINATION):
    """Replaces the rows of one photo with picks = [(category, problem)], all with the same destination (set name
    or 'none'). A category already logged for the photo keeps its n; new ones get the next numbers.
    Returns the photo's new rows."""
    rows = read_issues(path)
    old = {r["category"]: r for r in photo_issues(rows, photo)}
    kept = [r for r in rows if r["image"] != photo]
    next_n = max([_as_int(r["N"]) for r in rows] + [0]) + 1
    new_rows = []
    for pick in picks:
        category, problem = pick[0], pick[1]
        problem_it = pick[2] if len(pick) > 2 else ""   # v2.5.1: optional Italian text
        status = ""
        if category in old:
            n, status = old[category]["N"], old[category].get("status", "")   # v2.5.0: a done mark is kept
        else:
            n, next_n = str(next_n), next_n + 1
        new_rows.append({"N": n, "image": photo, "category": category, "problem": problem,
                         "mode": str(mode), "destination": destination or NO_DESTINATION, "status": status,
                         "problem_it": problem_it})
    write_issues(path, kept + new_rows)
    return new_rows


def delete_issue_rows(path, numbers):
    """Deletes the rows whose n is in numbers. Returns how many were deleted."""
    numbers = {str(n) for n in numbers}
    rows = read_issues(path)
    kept = [r for r in rows if r["N"] not in numbers]
    if len(kept) != len(rows):
        write_issues(path, kept)
    return len(rows) - len(kept)


class IssueLogMixin:
    """[Issue log] / [Show segmentation issues]. Relies on CrackSegmentation's cfg."""

    def issue_log_file(self):
        return issue_log_path(self.cfg.SCRIPT_DIR)

    def issue_log_on(self):
        return bool(getattr(self.cfg, "issue_log_on", False))

    def toggle_issue_log(self):
        """Code 164: switches the question at every save on / off (for this session)."""
        self.cfg.issue_log_on = not self.issue_log_on()
        if self.cfg.issue_log_on:
            print(f" [ISSUE LOG] On: every save asks the problems of the segmentation -> {self.issue_log_file()}")
        else:
            print(" [ISSUE LOG] Off: saves no longer ask anything.")
        return self.cfg.issue_log_on

    def suggested_destination(self, photo, current_rows):
        """(key or None, hint): the set already written for the photo, else the set holding its building."""
        split_dirs = self.cfg.DATASET_SPLIT_DIRS
        for r in current_rows:
            if r.get("destination"):
                return destination_key(r["destination"], split_dirs), ""
        from building_filter import building_tag
        tag = building_tag(photo)
        found = building_sets(self.cfg.SCRIPT_DIR, split_dirs, tag)
        if not found:
            return None, ""
        names = ", ".join(split_dirs[k] for k in found)
        hint = f"{tag} already has photos in {names}" + (": choose the same set." if len(found) == 1 else
                                                          " -- the building is already split, check it.")
        return found[0], hint

    def _ask_segmentation_issues(self, photo, current_rows):
        """([(category, problem)], destination key or None) -- [] = no problem (the photo leaves the list) --
        or None = skip. A GUI wrapper overrides this with a window; this terminal version asks the letters."""
        for letter, text in ISSUE_CATEGORIES:
            print(f"   {letter}  {text}")
        print(f"   {OTHER_CATEGORY}  other (describe it)")
        now = ",".join(r["category"] for r in current_rows)
        try:
            answer = input(f" [ISSUE LOG] {photo}: categories (e.g. A,C; '-' = none; ENTER = skip)"
                           + (f" [now {now}]" if now else "") + ": ").strip().upper()
        except EOFError:
            return None
        if not answer:
            return None
        if answer == "-":
            return []
        letters = [a.strip() for a in answer.replace(";", ",").split(",") if a.strip()]
        valid = [a for a in letters if a in CATEGORY_TEXT or a == OTHER_CATEGORY]
        other = ""
        if OTHER_CATEGORY in valid:
            try:
                other = input(" [ISSUE LOG] Describe the other problem: ")
            except EOFError:
                other = ""
        try:
            note = input(" [ISSUE LOG] Note (zone, what was done; ENTER = none): ")
        except EOFError:
            note = ""
        picks = []
        for a in dict.fromkeys(valid):
            text = problem_text(a, note, other)
            if text:
                picks.append((a, text))
        suggested, hint = self.suggested_destination(photo, current_rows)
        if hint:
            print(f" [ISSUE LOG] {hint}")
        names = self.cfg.DATASET_SPLIT_DIRS
        try:
            answer = input(" [ISSUE LOG] Destination: t = training, v = validation, s = test, n = not decided"
                           f" (ENTER = {destination_label(suggested, names)}): ").strip().lower()
        except EOFError:
            answer = ""
        destination = {"t": "training", "v": "validation", "s": "test", "n": None}.get(answer, suggested)
        return picks, destination

    def log_segmentation_issues(self):
        """Called after every successful save: asks and writes the problems when the issue log is on."""
        photo_path = getattr(self.cfg, "CURRENT_IMAGE_PATH", None)
        if not self.issue_log_on() or not photo_path:
            return None
        photo = os.path.basename(photo_path)
        path = self.issue_log_file()
        try:
            current = photo_issues(read_issues(path), photo)
            answer = self._ask_segmentation_issues(photo, current)
            if answer is None:
                print(f" [ISSUE LOG] {photo}: skipped, list unchanged.")
                return None
            picks, destination = answer
            rows = set_photo_issues(path, photo, getattr(self.cfg, "modalita_scelta", "") or "", picks,
                                    destination_label(destination, self.cfg.DATASET_SPLIT_DIRS))
        except (OSError, csv.Error) as e:
            print(f" [ISSUE LOG] Could not update {path}: {e}")
            return None
        if rows:
            print(f" [ISSUE LOG] {photo}: " + ", ".join(r["category"] for r in rows)
                  + f", destination {rows[0]['destination']} -> {path}")
        else:
            print(f" [ISSUE LOG] {photo}: no problem, not in the list.")
        return rows

    def request_open_issue_photo(self, image):
        """v2.5.0 [Open photo]: remembers which photo code 166 must open."""
        self.cfg.issue_open_request = image

    def _ask_save_before_opening_photo(self, _name=None):
        """True = save first, False = leave the photo as last saved, None = cancel. The GUI overrides this."""
        try:
            answer = input("This photo has unsaved changes. Save them before opening the other photo? "
                           "[y = save / n = don't save / ENTER = cancel]: ").strip().lower()
        except EOFError:
            return None
        return {"y": True, "s": True, "n": False}.get(answer)

    def _notify_issue_open(self, message):
        print(f" [ISSUE LOG] {message}")

    def open_issue_photo(self):
        """Code 166: puts the photo of the issue row on screen, with its building group around it (each photo in the
        mode it needs, as Filter by building > All). True when the queue moves to it."""
        from config import IMAGES_DIR_NAME
        from building_filter import building_tag, building_groups_in, filtered_photos, BUILDING_FILTER_ALL
        cfg = self.cfg
        image = getattr(cfg, "issue_open_request", None)
        cfg.issue_open_request = None
        if not image:
            return False
        path = os.path.join(str(cfg.SCRIPT_DIR), IMAGES_DIR_NAME, image)
        if not os.path.exists(path):
            self._notify_issue_open(f"{image} is not in 'Images' (moved to a set or excluded): it cannot be opened.")
            return False
        on_screen = not cfg.queue_idle and cfg.CURRENT_IMAGE_PATH
        if on_screen and os.path.abspath(cfg.CURRENT_IMAGE_PATH) == os.path.abspath(path):
            print(f" [ISSUE LOG] {image} is already on screen.")
            return False
        if on_screen and not self._settle_unsaved_changes("open photo", ask=self._ask_save_before_opening_photo):
            return False
        tag = building_tag(image)
        photos = filtered_photos(building_groups_in(cfg.SCRIPT_DIR), tag, BUILDING_FILTER_ALL) if tag else []
        if path not in photos:
            photos = [path]
        if tag:
            self._load_building_queue(tag, BUILDING_FILTER_ALL, photos)
        else:
            self._clear_building_filter()
            cfg.image_queue[:] = photos
            cfg.queue_items_done = 0
        cfg.modalita_scelta = self._mode_for_photo(path)
        if cfg.queue_idle:
            cfg.queue_start_photo = path
        else:
            cfg.navigate_target = photos.index(path)
            cfg.queue_item_consumed = False
        print(f" [ISSUE LOG] Opening {image}" + (f" ({tag}: {len(photos)} photo(s) in the queue)." if tag else "."))
        return True

    def _toggle_issue_log_view(self):
        """Code 165. Without a window: prints the table. The GUI shows it over the image, like the manual."""
        path = self.issue_log_file()
        rows = read_issues(path)
        if not rows:
            print(f" [ISSUE LOG] No problem logged yet ({path}).")
            return
        print(f"\n{'N':>4}  {'mode':<4} cat  image  [destination] / problem   ({path})")
        for r in rows:
            print(f"{r['N']:>4}  {r['mode']:<4} {r['category']:<4} {r['image']}  [{r['destination']}]\n"
                  f"{'':>15}{r['problem']}")
