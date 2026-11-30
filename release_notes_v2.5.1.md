## CrackSegmentation 2.5.1

Fix release for 2.5.0.

### Fixed

- **Issue table: Open photo was cut off.** Between the two sidebars the header had no room for the **Open photo** button. The header now keeps only the title, the flags and Close; the counts have a thin line of their own, and every action is a small button on the bar below, **▶ Open photo** first, with shorter labels: **✓ Done**, **◐ In progress**, **↺ To do**, **Hide done**, **🗑 Delete rows** (in Italian: Apri foto, Fatta, In corso, Da fare, Nascondi fatte, Cancella righe).
- **Issue table in Italian: the notes stayed in English.** With the Italian flag only the standard description of a problem was translated, not the note after it. A row can now keep its problem in Italian too (new column `problem_it`): the issue window has a second, optional box **Nota in italiano**, and the Italian flag shows that text. Without it, the standard description is translated and the note is shown as it was written.

- **Issue table: long problems were cut.** A long problem is now written on two or three lines inside its row (the rows get taller only when needed, and are wrapped again when the window or a sidebar changes width); the problem column takes all the free width, the table scrolls sideways, and the whole problem of the selected row is also shown in a box under the table.

### New

- **Right-click on the issue table**: a menu to **copy the selected rows** (tab-separated, ready to paste with Ctrl/Cmd+V in a mail, a document or a spreadsheet; also with the column names), **copy the image names**, open the photo and mark the rows done / in progress / to do. Ctrl/Cmd+C copies the selected rows too.

Nothing else changes from 2.5.0: see the [2.5.0 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.5.0).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.5.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.5.1-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.5.1-windows-Setup.exe`, or the portable `CrackSegmentation-2.5.1-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.5.1_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.5.1_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.5.1-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
