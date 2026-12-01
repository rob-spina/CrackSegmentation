## CrackSegmentation 2.6.0

### New

- **Issue table: Filter.** A new **▾ Filter** button on the bar under the title of the issue table opens a bar to show only some of the rows, by:
  - **Category** (A–F, X),
  - **Group** (the building tag `__BLDGnnn` of the photo; photos without a tag are under *(no group)*),
  - **Problem contains** (a piece of text, not case-sensitive, looked for in the English and in the Italian problem),
  - **Mode** (1 or 2),
  - **Destination** (Training set, Validation set, Test set, none),
  - **Status** (to do, in progress, done).

  The filters combine (a row must satisfy all of them). Every box lists *All* and the values found in the issue log. The button shows how many filters are on (**▾ Filter (2)**) even when the bar is closed, the line under the table says how many rows are shown, **Clear filter** shows everything again. The filter works together with **Hide done**, with the marks (Done, In progress, To do), Delete rows and Open photo, and with the Italian flag (*Filtro*, *Categoria*, *Gruppo*, *Problema contiene*, *Modalità*, *Destinazione*, *Stato*). The counts in the header stay those of the whole list; the file `segmentation_issues.csv` is not changed.
- **Issue table: Copy problem.** The right-click menu has a new **Copy problem** entry (*Copia problema* in Italian): it copies the whole problem of the selected rows (not the wrapped text shown in the cell), in the language shown, one per line.
- **Ignore regions: add points on the outline.** With the Ignore tool, a click on the outline of a saved region (not on a corner) adds a point there and you can drag it right away, so every region can be given any shape or extent. On a rectangle or square, whose sides already move on a plain click, hold **Shift** to add the point (it then becomes a free polygon). **U** undoes the added point together with its move; **R** redoes it. A click well inside a region still deletes it, a corner still drags as before.

Nothing else changes from 2.5.1: see the [2.5.1 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.5.1).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.5.1, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.6.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.6.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.6.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.6.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.6.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.6.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
