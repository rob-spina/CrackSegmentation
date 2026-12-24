# CrackSegmentation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22948008.svg)](https://doi.org/10.5281/zenodo.22948008)

Interactive Python / OpenCV tool for **manually segmenting and annotating structural cracks and detachments** on photos of building facades (e.g. drone survey imagery).

It produces [LabelMe](https://github.com/wkentaro/labelme)-compatible annotations and binary masks that can be used directly to train or fine-tune segmentation models.

<!-- Add a screenshot here: ![CrackSegmentation screenshot](docs/screenshot.png) -->

## Features

- **Two tracing tools**: cracks as polylines, detachments as closed polygons. Detachment contours are traced with an A* path search guided by the real image edges.
- **Two working modes**: new photos traced from scratch, or already-segmented photos reopened for correction.
- **Building groups**: photos of the same building are grouped automatically (SIFT features + RANSAC homography), so the same cracks can be tracked across different shots.
- **Crack import between photos**: project cracks from a previously saved photo of the same group onto the current one, with plausibility guards that silently drop implausible projections.
- **Snap and re-trace helpers**: elastic translation with automatic snap to the real fracture edge, and batch re-tracing of imported cracks.
- **Cross-photo consistency check**: cracks whose shape is incompatible between photos of the same group can be discarded (always after operator confirmation).
- **Training-mask generation**: the exported crack mask follows the two real edges of each crack, with a configurable band width. Per-stretch manual widening is available, and the band can be derived automatically from the image GSD.
- **Measurements**: crack length and detachment area once the image scale is calibrated.
- **Embedded PDF user manual** inside the main window (optional, requires PyMuPDF).
- **AI auto-segmentation** (since 2.0.0): one button runs a fine-tuned SAM crack model on the photo and turns its mask into editable cracks, with JSON and binary masks written right away (PyTorch in a separate Python, see below).

## Downloads

Pre-built, self-contained packages are available on the [Releases page](https://github.com/rob-spina/CrackSegmentation/releases) — no separate Python installation required on the target machine.

**macOS** — `CrackSegmentation.dmg`
Open it in Finder, drag `CrackSegmentation` onto the Applications shortcut, eject, then launch from Applications/Launchpad. Don't run the `.dmg` itself as a script. It's unsigned (no paid Apple Developer certificate): if Gatekeeper blocks the first launch, allow it via **System Settings › Privacy & Security › "Open Anyway"**, or right-click the app and choose **Open**.

**Windows** — `CrackSegmentation-Setup.exe`
Run the installer and follow the wizard. It's unsigned: if SmartScreen flags it, click **More info › Run anyway** — expected for independently built software, not a sign of a problem.

**Linux (Debian/Ubuntu, amd64)** — `cracksegmentation_*_amd64.deb`
```bash
sudo apt install ./cracksegmentation_*_amd64.deb
# or: sudo dpkg -i ./cracksegmentation_*_amd64.deb && sudo apt-get install -f
```
Then launch via the Applications menu or by typing `cracksegmentation` in a terminal. Unsigned: your system may warn about an unknown source, which is expected for a locally built package.

**Linux (other distributions, amd64)** — `CrackSegmentation-linux-x86_64.tar.gz`
Portable build, no package manager required — works on Fedora, openSUSE, Arch, and others.
```bash
tar -xzvf CrackSegmentation-linux-x86_64.tar.gz
./CrackSegmentation/CrackSegmentation
```

Prefer running from source, or need another platform? See Installation below — each platform can also be built directly from source using the scripts in `packaging/` (`build_mac.sh`, `build_linux.sh`, `build_windows.bat`).

**Where to put your photos (pre-built packages only).** Unlike running from source (where `Images/` lives next to the script — see Quick start below), a pre-built package creates its data folder automatically on first launch, normally at:
```
Documents/CrackSegmentation/Images        (macOS/Linux)
Documents\CrackSegmentation\Images        (Windows)
```
Just drop your photos in there and (re)launch the app. If `Documents` isn't writable on your system (e.g. a broken OneDrive/cloud-sync redirect on Windows), the app automatically falls back to a per-user app-data folder instead (`%LOCALAPPDATA%\CrackSegmentation` on Windows) — the exact path it's using is always shown in full in the "No valid file found in: ..." message if the folder is still empty.

## Installation

Requires Python 3.10+ and Tkinter (bundled with most Python distributions; on Debian/Ubuntu: `sudo apt install python3-tk`).

```bash
git clone https://github.com/<your-username>/CrackSegmentation.git
cd CrackSegmentation

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -r requirements-optional.txt   # optional: PDF manual panel
```

## Tested Configurations

The application has been verified to launch and run correctly on the following real-world machines:

| OS | Device | Processor | RAM | Notes |
|----|--------|-----------|-----|-------|
| macOS Tahoe | MacBook Pro (MacBookPro17,1) | Apple M1 (8-core: 4P+4E) | 8 GB | Model no. MYD92T/A |
| Windows 11 Home | HP Laptop 15s-fq5xxx | Intel Core i7-1255U @ 1.70 GHz | 16 GB | 64-bit, x64 |
| Ubuntu 24.04.4 LTS | Victus by HP Gaming Laptop 16-r1xxx | Intel Core i7-14700HX | 16 GB | NVIDIA GeForce RTX 4050 Max-Q (AD107M) |

## Quick start

No sample photos are included in this repository (facade photos are typically private / third-party data). Before running the tool:

1. Create an `Images/` folder in the project root (the value of `IMAGE_FOLDER` in `config.py`) and place the facade photos you want to segment inside it.
2. Run the tool:

   ```bash
   python smart_segmentation.py
   ```

3. Trace cracks and detachments, then save with **S** (stays on the photo), **Q** or **Enter** (moves on to the next photo). The JSON goes to `JSON files/`, the masks to `Binary files/`; the photo stays in `Images/`.

**Go to image** (toolbar or File menu, since 1.0.9), in Mode 1 and Mode 2: jumps to the **First** or **Last** image of the queue, or to one picked from a drop-down list showing 10 names at a time. Picking the 10th name shows the next 10, picking the 1st one shows the previous 10, and the ◀ 10 / 10 ▶ buttons page as well. Like Previous / Next Image, the photo on screen is not saved. (since 2.7.0) Below the list there is a box to type or paste the name of a photo (a whole path, with or without the extension, any letter case), with a menu next to it: **Not segmented** / **Already segmented** (the photo has a JSON in `JSON files`). *Go* (or Enter) opens it, in Mode 1 or Mode 2, with the photos of its building around it, as *Open photo* does in the issue table. The name of an output file in `Binary files` (`<photo>-seg.jpg`, `<photo>-crack_mask.png`) opens the photo it comes from. If the photo is not in `Images`, is not the kind the menu says, or the name fits several photos, the window says why and stays open.

**Sidebars** (since 1.0.8): the buttons for the commands not on the toolbar are split between two sidebars, one on each side of the canvas, grouped by purpose. Right, *More Features*: **Tools** (Crack, Detachment, Ignore region, Uncertain crack), **Edit cracks** (Cut, Join, Link, Eraser, Remove uncertain, Alternative route, Snap, Width-edit, Retrace), **Inspect cracks** (Show cracks by number, Crack report, HWAV). Left, *View & Dataset*: **View** (blue overlay, markers, Zoom window, Reset zoom, Fullscreen), **Building & scale** (Assign building, Building portion, Compatibility check, Set scale), **Dataset** (Switch Mode, Validation, Training / Test / Validation set, Auto split, Reset pipeline training, Dataset browser, CV folds). When the canvas is narrower than the 1200 px frame (e.g. on a laptop screen), the frame is shown slightly smaller so that no part of the photo is cut off; clicks still land on the exact pixel. Since 1.2.0 each sidebar has a small flat sidebar icon at the top (a window with its side panel filled; grey, highlighted on hover): click the left one and the left sidebar is hidden and the photo extends to the left, the right one likewise to the right; hide both and the photo takes the whole width (enlarged as long as it fits the height). A thin strip with the icon stays on that side (its panel now empty, with an arrow) to bring the sidebar back.

The complete list of shortcuts is available in the in-app help menu. The most used ones:

| Key | Action |
|-----|--------|
| Click, click | Crack tool (`C`): click the start and the end of a crack, the route is traced along the edge. **Shift+click** in between (since 1.0.7) adds as many points as needed that the route must pass through, when it would otherwise follow a shadow line: through them the route follows the thin dark line of the crack on the photo (`TRACE_GUIDE_*` in `config.py`); `U` removes the last one |
| `S` / `Q` / `Enter` | Save the current photo and move to the next one |
| `C` / `D` / `I` | Crack tool / Detachment tool / Ignore region tool (occluded area) |
| `Y` | Close the detachment or ignore polygon |
| `W` / `L` | Import cracks from a previously saved photo of the same building group |
| `T` | Elastic translation with automatic snap to the real fracture edge |
| `V` | Batch re-trace of imported cracks onto the real edges (with plausibility check) |
| `G` | Compare cracks across photos of the same group and discard incompatible ones (also runs automatically after each save) |
| `B` | Manually assign a building group number |
| `A` | Widen the training mask on a single crack stretch; refine with `+` / `-` and `[` `]` `{` `}` |
| `K` | Enter the image scale manually |
| `1` / `2` | Cut a crack part / Join (re-route or reconnect) — two clicks |
| Interrupted crack (automatic) | (since 1.2.0) When you click the last point of a crack, the route is checked against the photo: if it crosses a stretch with no crack (a gap of at least `CRACK_GAP_MIN_PX`, 10 px by default), an orange **INTERRUPTED CRACK** message appears and the trace is stored as **separate cracks**, one per continuous piece, without the gap. **Save** (`S`) writes them as separate shapes in the JSON, with the gap left black in the PNG masks (in Uncertain mode they are written at once, as every uncertain trace); one `U` undoes the whole trace. `SPLIT_INTERRUPTED_CRACKS = False` in `config.py` turns it off |
| Uncertain crack (right sidebar) | (since 1.1.0) Press it **before** tracing: every crack traced while it is on is saved as uncertain by the operator, whatever its reliability, and drawn in **red** (the trace in progress is red too, and the HUD shows `UNCERTAIN MODE`). As soon as each trace is completed the JSON (label `crack_incerta`, flags `uncertain` and `uncertain_manual`) and the binary masks, including `-crack_uncertain_mask.png`, are updated. Press it again to go back to normal tracing. The mark survives reopening the photo, Cut, Join and Link; **Remove uncertain** removes these cracks too |
| Warn uncertain (right sidebar) | (since 1.3.0) Press it **before** tracing: when a trace is completed, a crack below `WARN_UNCERTAIN_RELIABILITY_PCT` / `WARN_UNCERTAIN_CONFIDENCE` opens a window proposing to save it as uncertain (Yes = uncertain, JSON and masks updated right away; No = normal crack). Above the limits nothing appears. Cracks are no longer marked uncertain automatically (`CRACK_UNCERTAIN_AUTO = False`) |
| Crack labels (right sidebar) | (since 1.3.0) While on, resting the cursor on a crack number or along a crack shows a temporary window with its length, width, reliability, confidence, multi-view, uncertain / ignored status; it disappears when the cursor moves away. Press again to switch off |
| Ctrl/Cmd + click (Crack tool) | (since 1.3.0) Starts a trace next to a crack's start/end marker without deleting that crack |
| `Ctrl+C` (`Cmd+C` on macOS), then click | (since 1.3.0) Makes an existing normal (blue) crack **uncertain** (red): click its line or its number. Also Ctrl/Cmd+click on the **Crack tool** sidebar button, or the Tools menu. One crack per press: after the click everything works as usual again (e.g. deleting the crack by its marker); press the combination again, or choose any other command (Cut, Join, a tool ...), to cancel. JSON and masks (including `-crack_uncertain_mask.png`) are updated after the change; `U` undoes |
| `Ctrl+U` (`Cmd+U` on macOS), then click | (since 1.3.0) Makes an uncertain (red) crack **normal** (blue) again, the same way; also Ctrl/Cmd+click on the **Uncertain crack** sidebar button, or the Tools menu |
| Edit extremes (right sidebar, `4`) | (since 1.4.0) The crack numbers disappear and every crack end becomes a large red dot. Click (or press and drag) a dot: the other dots disappear; then click the point the crack should reach and it is lengthened along the crack edge, or click on the crack itself to shorten it. Clicking the same dot again releases it and all the dots come back. Clicks away from the dots trace new cracks as usual, and the dots also work with Zoom window on. `U` undoes each change; pressing the button or `4` again (or choosing another command) brings the numbers back and writes the JSON and binary masks |
| Click on a crack line (Crack tool) | (since 1.4.0) Hides that crack's markers (numbered start square and end dot); a second click on the crack shows them again. Hidden markers cannot delete the crack. Shift+click or Ctrl/Cmd+click on the line starts a trace there instead. On screen only, not saved |
| Hide uncertain overlay / Hide normal overlay (left sidebar) | (since 1.4.0) Hide only the red fill of the uncertain cracks, or only the blue fill of the normal ones; `N` still hides both. Markers, numbers and exported files are unchanged |
| Save as (File menu) | (since 2.12.0) Saves a copy of the original, binary, segmented, uncertain or ignore file of the photo in another folder, with the name you choose. The data folders (`Images`, `Binary files`, `JSON files`) are refused, and the copy is the one of the last save |
| Info panel: files of the photo (`J`) | (since 2.9.0) The first lines of the panel are the names of the original photo, the binary mask, the segmented overlay and, when the photo has them, the uncertain and ignore masks. Since 2.10.0 they are shown with their path relative to the data folder; **⇄ Path** switches to the absolute path and back, and the square copies the path as shown. Since 2.11.0 **▶ Open** shows the file on the canvas in place of the photo (view only; zoom and pan work, `Esc` goes back to the photo) |
| Hide ignore grid (left sidebar) | (since 2.8.0) Hides the grey glass and the hatching of the ignore regions, so the photo under them can be seen; their outline stays. On screen only: regions, JSON and `-ignore_mask.png` are unchanged |
| XML reference (left sidebar) | (since 1.5.0) Draws the damage regions of `XML files/<name>.xml` (Pascal VOC-style boxes and polygons) over the photo as a tracing guide: crack regions in yellow, other damage classes in cyan, with their labels. On screen only: never saved to the JSON, the masks or the exported images |
| Merge crack branches (right sidebar) | (since 1.5.0) Click the **main** crack (its line or its number), then every nearby crack to add as its **branch**. A branch that stops short of the main crack (or of one of its branches) is joined to it, along the real edge or with a straight bridge as Link does, up to `BRANCH_MERGE_MAX_GAP_PX`; a crack that is already the main crack of other branches brings them along. The cracks stay separate lines (every edit tool still works on them) but form one crack object: their markers read N, N.1, N.2 ... JSON and masks are written after every branch; `U` undoes the last one. **Shift+click** on the button or **Shift+C** (or the Tools menu) ends the mode; choosing another command ends it too |
| To be reviewed by date (left sidebar, Dataset) | (since 2.1.0) Marks TO BE REVIEWED, at once, every segmented photo whose JSON was last saved on or before a date (default today = everything labelled so far, e.g. to go over it again with a new SAM model). A window asks the date (YYYY-MM-DD or DD/MM/YYYY) and a note, then shows how many photos are in `Images` (Mode 2 loads only these: choose *Only the photos to be reviewed*) and how many in Training / Validation / Test set (marked too; *Reset pipeline training* brings them back). Photos already marked keep their note; the JSON files keep their saving date. *Remove* takes away only the marks given by date |
| Delete image (left sidebar, Dataset) | (since 2.1.0) Takes an unsuitable photo out of the dataset: after confirmation the photo, its JSON and its masks/overlay are moved to `Deleted images` (never erased) and the next photo opens |
| To be reviewed (left sidebar, Dataset) | (since 2.1.0) Marks the photo on screen as doubtful (a crack traced in a doubtful way, a doubt about the whole photo), with an optional note; pressed again it removes the mark. The status bar shows `TO BE REVIEWED` and the button stays pressed while the photo is marked. The photo keeps its name: the marks are kept in `to_be_reviewed.json` in the data folder and in the photo's JSON (`"flags": {"to_be_reviewed": true, "review_note": "..."}`). In Mode 2 (at start-up and with Switch Mode), when some segmented photos are marked and some are not, a dialog asks whether to load only the photos to be reviewed, only the others, or all of them. Validation and Auto split never move a marked photo (it stays in `Images` until the mark is removed; Auto split then puts it in its building group's set); Training / Test / Validation set ask before moving it |
| Filter by building (left sidebar, Dataset) | (since 2.3.0) Loads only the photos of one building group (the `__BLDGnnn` tag of the photo name). A window lists the groups found in `Images` with their counts and offers three choices: *Photos already labelled* (opened as in Mode 2, with their JSON), *Photos to label* (Mode 1) or *All* (default): each photo then opens in the mode it needs, and a photo labelled in Mode 1 stays in the queue, so a whole building can be walked back and forth. The status bar shows `BUILDING BLDGnnn` while the filter is on; Switch Mode, Validation and the other commands that rebuild the queue turn it off. Photos without a tag, or already in Training / Validation / Test set, are not listed |
| Issue log (left sidebar, Dataset) | (since 2.4.0) While on (button pressed), every save in Mode 1 or Mode 2 opens a window with the problems of the segmentation to tick: A masonry joints traced as cracks, B edges / cornices / roads / streaks traced, C rubble or collapse, D crazing, E real cracks not traced, F cracks traced badly, X other (free text), plus a note (zone, what was done). They go to `segmentation_issues.csv` in the data folder, one row per photo and category, with the columns `N, image, category, problem, mode, destination, status, problem_it`. The same window asks the destination set (Training, Validation, Test set or *Not decided yet* = `none`): it is only written down, the photo is not moved; it proposes the set already chosen for the photo, else the set that already holds photos of the same building. Saving the photo again shows its categories ticked and replaces its rows; nothing ticked takes the photo off the list; *Skip* leaves the list as it is |
| Issues (toolbar, next to Manual; also Issues > Show segmentation issues in the menu bar) | (since 2.4.0) Shows `segmentation_issues.csv` as a table in place of the photo, between the two sidebars (they stay usable); the selected rows can be deleted (e.g. once the photo is fixed). Pressed again, or *Close*, brings the photo back. (since 2.5.0) *✓ Done* (or a double-click on a row) marks the rows already fixed: green with a ✓ in the new `status` column (`done` in the file); *◐ In progress* (or Shift + double-click) turns a row orange (`in progress`) while the photo is being fixed; *↺ To do* takes any mark off, *Hide done* shows only what is left. *▶ Open photo* (bar under the title) closes it and puts the photo of the selected row on screen, with its building group in the queue. (since 2.5.1) Right-click: copy the selected rows (tab-separated) or the image names; an optional Italian note (`problem_it`) is shown with the Italian flag. (since 2.6.0) right-click also has *Copy problem* (the whole problem of the selected rows, in the language shown). (since 2.6.0) *▾ Filter* (bar under the title) opens a bar to show only some rows, by category, group (building tag `__BLDGnnn`), problem (text), mode, destination and status; the filters combine, the button shows how many are on, *Clear filter* shows every row again |
| Active learning (left sidebar, Dataset) | (since 2.2.0) One round of the labelling loop: takes the newest `SAM model/rounds/round_NN/best_lora.pth` as the SAM model (none = the model in use, round 0), ranks the photos still to label by the model's uncertainty (crack maps from Leonardo, or computed here after a confirmation) and loads the `ACTIVE_LEARNING_BATCH` (50) most uncertain in Mode 1 with SAM click to accept on; Test set IoU / F1 per round in `SAM model/rounds/history.csv`. The Leonardo side is `docs/sam_model/active_learning_round_leonardo.sbatch` (export with `active_learning_prep.py`, fine-tuning from the previous round, new crack maps). Since 2.1.0 each 512 tile is enlarged x2 (to SAM's 1024 input) before the model sees it, in training (`train.py --upscale 2`, `UPSCALE` in the round script / Leonardo window) and in the maps: thin cracks are seen at twice the size, for the same compute. The factor is saved in `train_args.json` next to `best_lora.pth` and read back by the app (`SAM_UPSCALE = None`; a number forces it); maps at x2 go to `probability maps/lora-<sha>-x2` |
| Leonardo (left sidebar, Dataset) | (since 2.2.0) Runs an active-learning round on Leonardo from the app: a window with the connection fields (user, e-mail, hosts, local source and remote destination folders, round, starting weights, epochs) and four actions — Connect (`step ssh login` through the browser when the SSH certificate is missing or expired), Send data + start round (rsync of the dataset folders, retried; `git pull` + `sbatch` of the round script; the job id is kept), Job status, Fetch results (rounds + crack maps back). The fields can be kept in `~/.crack_segmentation/leonardo.json`; no password is ever asked or stored |
| SAM click to accept (right sidebar, AI) | (since 2.0.0) Semi-automatic SAM, photo after photo: **only the cracks you click are saved**. When the mode opens (since 2.1.0) every crack the model sees is coloured by how sure the model is (mean probability of the region): **orange** >= `SAM_ACCEPT_AUTO_MIN_MEAN` (0.65), **dark yellow** >= `SAM_ACCEPT_DARK_MIN_MEAN` (0.45), **light yellow** below; the crack under the mouse is outlined in cyan (what a click takes). While the mode is on, the keyboard's **H** hides / shows every colour, **G** the yellow ones, **A** the orange ones, **L** discards every light-yellow crack and **D** every dark-yellow one (also in the Tools menu; sidebar buttons keep their meaning). A click accepts a crack (`"source": "sam_click"`, never uncertain), and a dragged window (10×10 to 12000×12000 screen px) accepts only the coloured parts inside it (shown colours only); **1** (or **Ctrl/Cmd+click** on the button) accepts every orange crack at once, **2** every dark-yellow one, **3** every light-yellow one, **4** all of them (buttons under the SAM button); a **Threshold dial** (round, like a colour wheel; **[** / **]**) re-cuts the crack map live at a lower threshold (more and longer cracks, fewer false negatives) or a higher one (fewer false positives), with the counts per colour, while the accepted cracks never change, plus a **Max crack width** (`SAM_ACCEPT_MAX_WIDTH_PX`, 40 px): wider parts of the map — an open lesion, missing plaster, gaps between stones — are shown as their 5 px orange centre line (accepted as a crack of that width) or hidden; **0** turns the limit on / off, and the orange / dark-yellow thresholds are on the dial too; **Recompute crack map here** computes the photo's map again on this computer and replaces the cached one (e.g. a Leonardo map that looks wrong); **Exclude crack** (**X**) turns clicks into removals: a click on a crack, accepted ones too, removes it and rewrites JSON and PNG masks at once, and a dragged window (10×10 to 12000×12000 screen px) removes everything inside it, for every colour (accepted cracks are cut as with the Eraser). With the numbers shown (Space) a click on a crack's number deletes it. Accepted / deleted cracks are saved with the photo (Enter / S), when the mode is turned off or another photo is opened from it (`SAM_ACCEPT_SAVE_EACH_CHANGE = True` saves after every click); `U` undoes; your own cracks and ignore regions are left alone. A photo that still has cracks added automatically by 2.0.0 (`"source": "sam"`) asks once whether to remove them. The mode stays on from photo to photo (Enter / Q / Go to image) until the button is pressed again. The crack map is computed once per photo, or taken from `sam_batch.py --prob-only` |
| SAM auto-segment (right sidebar, AI) | (since 2.0.0) Runs the fine-tuned SAM crack model (non-promptable) on the photo on screen, by overlapping tiles as in `cv_domain_adapt.py`. Its mask is turned into cracks: each blob is reduced to its centre line (main line, then branches), and SAM's own shape is kept as the crack width, so the exported crack mask is the model's mask. The JSON and binary masks are written right away, as with `S`; the cracks carry `"source": "sam"` and `sam_mean_prob` and stay editable (Cut, Join, Eraser ...). Cracks with mean probability below `SAM_UNCERTAIN_MEAN_PROB` are saved as uncertain (red). Your own cracks and ignore regions are left alone. Pressing it again replaces the previous SAM cracks (after a confirmation); one `U` undoes the run; `Esc` while it runs cancels it. The first time, after a confirmation, the model is **downloaded automatically** into `SAM model` in the data folder: Meta's SAM ViT-H weights (about 2.4 GB) and the crack weights from this repository's Releases (see the [model card](docs/sam_model/MODEL_CARD.md)). `Esc` stops the download and the next press resumes it. **Ctrl/Cmd+click** (or the Tools menu) opens **SAM model settings**, to use files of your own instead: for the SAM + LoRA model of the cracksam_lora project, `best_lora.pth`, the base SAM weights (`sam_vit_h_4b8939.pth` ...), model type, LoRA rank and the folder with its `model.py` / `sam_lora.py` / `tiling.py`, bundled in `cracksam/` (inference is the same as its `infer.py`); or a single checkpoint with the `cv_domain_adapt.py` interface. Plus the Python with PyTorch and segment-anything that runs `sam_infer.py`. Stored in `sam_model.json`; `SAM_TILE_PX` must match the training `--tile-size` |
| Eraser (right sidebar) | (since 1.0.8) A red window follows the mouse: press and drag it over a crack to erase the part it touches; a crack crossed in the middle is split in two. `[` / `]` make the window smaller / larger (10 to 1200 screen px since 2.1.0: steps of 10 up to 100, 50 up to 400, then 100). The JSON and binary masks are updated on release; `U` undoes |
| Remove uncertain [?] (sidebar) | (since 1.0.8) After a confirmation, deletes every crack on screen marked `[?]` (uncertain; cracks hidden by **Show cracks by number** are kept), and updates the JSON and binary masks right away; `U` undoes |
| `3` | Link: click one crack and then another, at an end or anywhere on the blue line, to merge them into one; clicked inside a crack, its shorter leftover stays a separate crack. The JSON and binary masks are updated right away |
| `$` | Use the route shown by the **Alternative route** sidebar button (see below) |
| `R` | Redo |

**Show cracks by number** (sidebar, since 1.0.7): type one or more crack numbers separated by `;` (e.g. `3;7;12`) to show only those cracks — blue fill, markers and the `J` list; hidden cracks cannot be clicked by the tools. Leave the field empty to show every crack again. Display only: the JSON, the binary masks and the `-seg` preview always contain every crack.

**Import between different viewpoints** (since 1.0.7): when `W` / `L` find only a rough alignment between two photos of the same building taken from far apart (a close-up and a wide oblique view), the current photo is re-seen in memory from the source photo's viewpoint and matched again, which makes the alignment precise; the photo itself is never changed (`WARP_PREWARP_*` in `config.py`). Cracks running out of the current photo's view are cut at its edge.

**Building portion** (sidebar or `5`, since 1.0.7): for a photo that matches the other photos of its group only in part. Turning it on tints **orange** the part of the photo shown by the other already-segmented photos of the group, and pre-sets the window around it (`COMPATIBLE_AREA_MAX_DIM` in `config.py`); adjust it or drag a window over the shared part of the building (drag inside it to move it, click outside it to remove it, press `5` again when done). While the window is set, `W` / `L` align on that part only and import only the shapes lying mostly inside it (`IMPORT_PORTION_MIN_INSIDE` in `config.py`).

**Alternative route** (sidebar, since 1.0.7): each press shows another edge route between the start and the end of the crack traced last, in its own color (red, green, orange, ...). When no other route is left, the button's arrow turns from ▶ to ◀ and further presses step back through the routes already shown. Press `$` to make the route on screen the crack's new path (blue) and close the tool; a click on the photo closes it keeping the old route, and `U` undoes the change.

## Output files

For every saved photo `<name>`:

| File | Content |
|------|---------|
| `JSON files/<name>.json` | LabelMe annotation (`linestrip` shapes for cracks, polygons for detachments and ignore regions), with the image embedded as base64. A crack merged with **Link** carries a `links` list (`from`/`to` points of each bridged gap, `method` `edge` or `straight`). Since 1.5.0 a main crack and its branches (**Merge crack branches**) share one `group_id`, with the flag `branch_main` on the main crack and `branch` on each branch |
| `Binary files/<name>-crack_mask.png` | Binary crack mask, single channel, same resolution as the photo (0 = background, 255 = crack). Since 1.0.8 a photo saved with no crack gets an all-black one (a negative example; `CRACK_MASK_WRITE_EMPTY` in `config.py`) |
| `Binary files/<name>-detachment_mask.png` | Binary filled-area mask of the detachments (same format) |
| `Binary files/<name>-crack_uncertain_mask.png` | Only the cracks marked uncertain (same band as the crack mask), e.g. as an ignore region in training. Written when `CRACK_UNCERTAIN_EXPORT_MASK` is on and at least one crack is uncertain |
| `Binary files/<name>-ignore_mask.png` | (since 1.0.7) Filled mask of the ignore regions (255 = exclude from loss and metrics). Written when `IGNORE_EXPORT_MASK` is on and the photo has at least one ignore region |
| `Binary files/<name>-seg.jpg` | Colored overlay for visual inspection |

Mask files are written only when the photo contains at least one active element.

Data folders (since 1.0.5):

| Folder | Content |
|--------|---------|
| `Images/` | Every original photo. Photos are never moved: Mode 1 lists the ones without a JSON yet, Mode 2 the ones with a JSON |
| `Binary files/` | Every exported PNG/overlay (crack, detachment, uncertain and ignore masks, `-seg` overlay) |
| `JSON files/` | Every LabelMe JSON |
| `Training set/` | (since 1.0.8) Photos sent there with the **Training set** button (Mode 2), with their JSON and exports, in the same `Images/`, `JSON files/`, `Binary files/` layout |
| `Test set/`, `Validation set/` | (since 1.0.8) Photos sent there with the **Test set** / **Validation set** buttons (Mode 2), in `Images/`; their JSON and masks stay in `JSON files/` and `Binary files/` |
| `Suitable for training/` | (since 1.0.6) Photos picked by **Validation**, with their JSON and exports, in the same `Images/`, `Binary files/`, `JSON files/` layout, plus a `validation_report_<date>.csv` per run |

Photos are moved out of `Images/` only by the dataset buttons and by **Validation**. **Training set**, **Test set** and **Validation set** (sidebar, Mode 2, since 1.0.8) move the photo on screen to that folder, creating it when missing, and show the next photo; Training set also moves its JSON and `Binary files/` exports, Test and Validation set only the photo. Existing files are never overwritten (`_1`, `_2`, ... is appended), and unsaved changes are offered for saving first. When that set already holds photos of the same building group (`__BLDGnnn`), or the group is already in another set (the same building in two sets), those photos are listed and the move waits for a confirmation. Hovering any of the three buttons shows how many photos each set already holds, and the total.

**Auto split** (left sidebar or File menu, since 1.0.9) splits **every** segmented photo of `Images/` (photo with its JSON) into the three sets in one go, instead of one photo at a time: it asks the Training / Validation / Test percentages (default `AUTO_SPLIT_PERCENT = "70/15/15"` in `config.py`; `80/0/20` when cross-validation replaces the validation set), keeps every building group (`__BLDGnnn`) in one set, leaves a group that already has photos in a set (moved by hand) in that set, and deals the groups so that every set gets a similar share of drone photos and of photos without cracks. It shows the plan (photos, buildings, drone photos, photos without cracks per set) and moves the files only after a confirmation, as the single buttons do. It works in either mode, also on the "No photo left" screen.

**Reset pipeline training** (left sidebar or File menu, since 1.0.9) undoes the split: after a confirmation showing how many photos each set holds, every file of `Training set/`, `Validation set/` and `Test set/` goes back to `Images/`, `JSON files/` and `Binary files/`, so Auto split or the single buttons can start again. The cross-validation output (`folds.csv` and `folds/`) describes a split that no longer exists and is removed. A file whose name already exists in the working folder is never overwritten: it stays in its set and is listed. Emptied set folders are removed. It works in either mode, also on the "No photo left" screen, and the image queue is reloaded.

**Dataset browser** (left sidebar or File menu, since 1.0.9) covers the photo, like the manual, with a white scrollable list of every photo in the three sets, grouped by set, with its building group number (`__BLDGnnn`) and a note for drone photos and photos without cracks. Select one or more photos (Ctrl/Shift + click; a set's title row selects all its photos) and press **Training set**, **Validation set** or **Test set** to move them, after a confirmation. With **Whole building** ticked (the default) every photo of the same buildings moves too, so no building ends up in two sets. The layout of the sets is kept: to Training set the photo goes with its JSON and masks, from Training set to Validation or Test set the JSON and masks go back to `JSON files/` and `Binary files/`, between Validation and Test set only the photo moves. Nothing is overwritten. Press **CV folds** again after changing the Training set. **✕ Close** (or the button again) brings the photo back.

**CV folds** (sidebar or File menu, since 1.0.8) prepares cross-validation on the photos of `Training set/`: it asks the number of folds (default `CV_FOLDS = 5` in `config.py`), splits the photos so that every building group (`__BLDGnnn`) falls in a single fold (a photo without a group is a group of its own), shows the photos and buildings per fold, and after a confirmation writes `Training set/folds.csv`. Each row holds the photo, its group, its fold and the paths of its JSON, crack, uncertain and ignore masks (relative to `Training set/`, empty when missing). It also copies each fold into `Training set/folds/fold_1` .. `fold_K`, each with its photos, JSON and exports in the usual `Images/`, `JSON files/`, `Binary files/` layout, ready for a training script that wants one folder per fold (round k: `fold_k` for validation, the other folders for training). Pressed again, `folds.csv` and the `folds/` folder are replaced; `Training set/` itself is never changed. A photo saved with **no crack** traced (a wall with downpipes, cables, railings or joints but no crack) is a *negative example*: its JSON has no crack and its crack mask is all black (older saves have none), and `folds.csv` marks it with `negative = 1` so that training uses it with an all-background label, even when the mask file is missing. The **Validation** button (sidebar, available as soon as every photo in `Images/` has its JSON, whichever photo is on screen) is a different tool: a photo qualifies when its cracks reach the `VALIDATION_*` thresholds in `config.py` (mean reliability, mean confidence, share of uncertain cracks), and of several near-identical photos only the best-scoring one is kept.

Folders from earlier versions (`segmentated images/`, `already processed images/`) are migrated automatically at startup: each file is moved to the matching new folder, nothing is overwritten or deleted, and an old folder is removed only once it is empty.

## Configuration

Main tunables live in `config.py`:

| Constant | Meaning |
|----------|---------|
| `IMAGE_FOLDER` | Folder containing the photos to segment |
| `CRACK_MASK_AUTO_EDGE_ENABLED` | Enable automatic detection of the two crack edges in the exported mask |
| `CRACK_AUTO_EDGE_MAX_OFFSET_PX` | Maximum offset per side (pixels) of the automatic crack band |
| `CRACK_MASK_DILATION_PX` | Uniform dilation of the exported crack mask |
| `IMAGE_GSD_MM_PER_PX` | Ground sample distance in mm/pixel. `0.0` = not set (the two pixel constants above are used as-is) |
| `CRACK_TARGET_PHYSICAL_WIDTH_MM` | Physical crack width the exported band should represent once the GSD is known |
| `CRACK_UNCERTAIN_RELIABILITY_PCT` | Cracks below this reliability (%) are saved as uncertain. `None` disables the rule |
| `CRACK_UNCERTAIN_CONFIDENCE` | Cracks below this confidence (0-1) are saved as uncertain. `None` (default) disables the rule |
| `CRACK_UNCERTAIN_LABEL` | Label of uncertain cracks (default `crack_incerta`, photo name appended) |
| `CRACK_UNCERTAIN_EXPORT_MASK` | Also write `<name>-crack_uncertain_mask.png` |
| `IGNORE_LABEL` | Label of ignore regions (default `ignore`, photo name appended) |
| `IGNORE_EXPORT_MASK` | Also write `<name>-ignore_mask.png` |
| `CRACK_MULTIVIEW_ENABLED` | Check every crack in the other photos of its building group at save |
| `CRACK_MULTIVIEW_MAX_VIEWS` | Maximum number of other photos checked |
| `CRACK_MULTIVIEW_CONFIRM_CONFIDENCE` | Confidence a crack must reach in another photo to count as confirmed there |
| `CRACK_UNCERTAIN_MULTIVIEW_RATIO` | Cracks confirmed in fewer than this share of the checked photos are saved as uncertain. `None` (default) disables the rule |

When `IMAGE_GSD_MM_PER_PX` is set, the band width in pixels is derived automatically from it, with a safety ceiling against input errors.

### Crack quality scores

Every crack shape in the JSON carries these scores, also shown per crack in the **J** panel (`Crack N: 85% c0.97 v3/4`, `[?]` = uncertain):

- `reliability_pct` (0-100): share of the traced line backed by dark texture in the adaptive-threshold mask. Textured plaster, joints and shadows can score high; faint real cracks can score low.
- `confidence` (0-1): mean percentile rank of a dark-ridge (Sato) filter response along the line, against the wall around each stretch. About 0.5 = no more line-like than the surroundings; close to 1 = clearly the most line-like structure in the area. A heuristic computed from the photo alone, not a calibrated probability.

- `multiview` (`views_checked`, `views_confirmed`, `confidence`): at save, the crack is projected into the other photos of its building group (SIFT + homography, then a local texture alignment) and its confidence is measured there. A real crack stays in place on the wall, while shadows, reflections and dirt move or vanish with light and viewpoint. A photo confirms the crack when its confidence there reaches `CRACK_MULTIVIEW_CONFIRM_CONFIDENCE`; photos that cannot be aligned, or where the crack is out of frame, are not counted. It measures the photos, not the annotations, so a crack imported with **W**/**L** is not confirmed just because it was copied. Permanent lines such as joints are confirmed too. `null` when the photo has no building group or no other photo of the group is available; computed at save, so the panel shows `v` only after saving.

An uncertain crack gets the `CRACK_UNCERTAIN_LABEL` label and `"flags": {"uncertain": true}`; the regular crack mask still contains every crack. Scores and labels are recomputed at every save.

### Ignore regions

Some parts of a facade cannot be annotated reliably: a safety net, scaffolding, cables or vegetation in front of the wall. Cracks there are only partly visible, so marking those pixels as background would teach a model the wrong thing, and a correct prediction there would be scored as a false positive.

Press **I** (or the **Ignore region** sidebar button): a small dialog asks for the shape and, for rectangles, which sides to extend to the photo edges.

- **Rectangle** / **Square**: click two opposite corners (a live preview follows the cursor). Every side ticked in the dialog (*left*, *right*, *top*, *bottom*) is pushed exactly onto that photo edge, so a safety net across the bottom of the photo is one rectangle with left, right and bottom ticked: only its top edge needs placing. With nothing ticked the region can sit anywhere in the photo. A square uses the longer side of the two clicks.
- **Free polygon**: click the corners (straight edges, no edge snapping) and close with **Y**; corners near a photo edge snap onto it.

The dialog remembers the last choice; Cancel leaves the current tool unchanged. **U** cancels the corner(s) in progress, or the last saved region; with nothing in progress, a click inside a saved region deletes it (the most recent one where regions overlap). To draw a region overlapping another, place its first corner outside the existing one. Regions are drawn as magenta-hatched glass. (since 2.6.0) A click on the outline of a region, away from a corner, adds a point there that you can drag at once, so any region can be given any shape or extent; on a rectangle or square, whose sides already move on a plain click, hold **Shift** to add the point. **U** undoes the added point and the move together.

Each region is saved in the JSON as a `polygon` shape with label `ignore_<photo>` and `"flags": {"ignore": true}`, and exported as `<name>-ignore_mask.png`. In training, exclude those pixels from the loss; in evaluation, exclude them from the metrics. They play no role at inference. Ignore regions belong to their own photo: **W**/**L** imports never project them onto another photo, and Validation does not count them as detachments.

Stop crack traces at the edge of the occluded area rather than tracing through it. `I` used to be an alias of `+` (zoom in); since 1.0.7 zoom in is `+` or `=`.

## Companion tools

**`compare_and_filter_cracks.py`** compares cracks across two or more photos of the same building group and removes those whose shape deviates beyond a configurable threshold. It updates the JSON (a `.bak` backup is created), the binary mask and, if the original photo can be found, the overlay. Use `--dry-run` to preview the changes and `--images-dir` to point to the original photos.

```bash
python compare_and_filter_cracks.py --help
```

**`crack_segmentation_evaluator.py`** evaluates the quality of segmentation outputs, on a single image pair or in batch mode, with JSON / CSV reports.

```bash
python crack_segmentation_evaluator.py --help
```

**`sam_infer.py`** (since 2.0.0) is what the SAM auto-segment button runs, in the Python chosen in SAM model settings (it needs PyTorch, which the app itself does not bundle). It can also be run by hand on one photo and writes the crack probability map as an 8-bit PNG:

```bash
python3 sam_infer.py --image photo.jpg --out photo_prob.png --code-dir ~/echo-twin \
    --sam-checkpoint sam_vit_h_4b8939.pth --model-type vit_h --lora-r 4 --lora-weights best_lora.pth \
    [--tile 512 --overlap 128 --batch-size 4 --device auto]
# or a single checkpoint: --backend module --checkpoint model.pt [--model-factory my_model.py:build_model]
```

**`sam_batch.py`** runs SAM auto-segment on a whole data folder from the command line, with the model loaded once: every photo of `Images` gets its JSON and binary masks, ready to be checked in the app (mode 2). Photos that already have a JSON are skipped, unless `--existing update` (keeps the operator's cracks, replaces an earlier SAM run). A per-photo report is written to `sam_batch_report.csv`. With `--prob-only` it only computes the crack maps (kept in `SAM model/probability maps`, where the app reuses them, so SAM click to accept is instant) and ranks the photos by the model's uncertainty, to annotate the most useful ones first. For hundreds of 4K photos, run it on a GPU, e.g. with `docs/sam_model/sam_batch_leonardo.sbatch` on Leonardo (CINECA):

```bash
python3 sam_batch.py --data-dir ~/Documents/CrackSegmentation \
    --sam-checkpoint sam_vit_h_4b8939.pth --lora-weights cracksam_vit_h_lora_r4.pth [--limit 30]
```

**`cv_domain_adapt.py`** adapts the crack model to the 4K drone photos by tiling, with cross-validation by building (the folds written by the CV folds button).

## Project layout

```
CrackSegmentation/
├── Images/                            # your original photos — not included, create it locally (see Quick start)
├── Binary files/                      # exported masks and overlays (created on first save)
├── JSON files/                        # LabelMe annotations (created on first save)
├── smart_segmentation.py              # main interactive tool
├── config.py                          # tunable constants and shared state
├── crack_segmentation_gui.py          # GUI layer (Tkinter window, PDF manual panel)
├── compare_and_filter_cracks.py       # cross-photo crack consistency filter
├── sam_autoseg.py                     # SAM auto-segment button: mask -> editable cracks, JSON and masks
├── sam_infer.py                       # SAM inference on one photo (run in a Python with PyTorch)
├── sam_weights.py                     # automatic download of the SAM model weights
├── sam_batch.py                       # SAM auto-segment for a whole folder (command line, e.g. on Leonardo)
├── sam_accept.py                      # SAM click to accept: click the real cracks, the model segments them
├── review_flags.py                    # To be reviewed: mark doubtful photos, Mode 2 loads only / not these
├── delete_image.py                    # Delete image: move an unsuitable photo to 'Deleted images'
├── building_filter.py                 # Filter by building: only the photos of one building group (2.3.0)
├── issue_log.py                       # Issue log: problems of the segmentation at every save -> segmentation_issues.csv (2.4.0)
├── active_learning.py                 # Active learning: newest round's model -> the most uncertain photos to label
├── active_learning_prep.py            # exports Training + Validation set for cracksam_lora train.py (Leonardo)
├── leonardo_link.py                   # Leonardo: log in, send the dataset, start the round, fetch the results
├── cracksam/                          # SAM + LoRA model code (model.py, sam_lora.py, tiling.py)
├── cv_domain_adapt.py                 # domain adaptation of the crack model to 4K drone photos
├── crack_segmentation_evaluator.py    # segmentation quality evaluator
├── tests_support/                     # test doubles (fake_tkinter.py, fake_fitz.py, ...)
├── docs/
│   └── manual_source/                 # HTML source of the PDF manual, see below
├── .github/                           # CI workflow, issue and pull request templates
├── CONTRIBUTING.md
├── requirements.txt
└── requirements-optional.txt
```

The PDF manual (`Crack_Segmentation_User_Manual.pdf`, in the repo root) is generated from `docs/manual_source/manual.html` — see [`docs/manual_source/README.md`](docs/manual_source/README.md) for how to edit it and regenerate the PDF.

## Notes

- Code comments, docstrings, on-screen (HUD) text, and console messages are all in English.
- The PDF manual panel degrades gracefully: without PyMuPDF (or without the PDF file) the rest of the application works normally.

## Contributing

Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and the code conventions used in this project.

## Authors & Credits

This software was developed within the framework of the **ECHO-TWIN** project by the INAF (Istituto Nazionale di Astrofisica) Research Group.

| Name | Contribution |
|------|--------------|
| **Roberto Spina** <sup>1,2</sup> | Code Architecture, Software Design & Lead Development |
| **Fabio Vitello** <sup>1</sup> | Project Coordination & Supervision |
| **Eva Sciacca** <sup>1</sup> | Project Coordination & Supervision |
| **Leonardo Pelonero** <sup>1</sup> | General Support |
| **Salvatore Scavo** <sup>1</sup> | General Support |

<sup>1</sup> INAF – Catania Astrophysical Observatory &nbsp;&nbsp; <sup>2</sup> Order of Geologists of Sicily (National Register)

**AI Disclosure.** This application utilizes artificial intelligence models for certain stages of the workflow, specifically for analysis, technical content generation, and development support. The AI components do not replace scientific validation nor do they influence results in a deterministic manner: they are used as assistance tools, not as sources of truth.

## License

Released under the [MIT License](LICENSE).

The optional dependency [PyMuPDF](https://github.com/pymupdf/PyMuPDF) is distributed by Artifex under AGPL-3.0 or a commercial license. It is not included in this repository and is not required to run the tool. If you redistribute a build that bundles it, check that the AGPL terms are met.

