## CrackSegmentation 2.7.0

### New

- **Go to image: open a photo by its name.** The **Go to image** window has a new box under the list where the name of a photo is typed or pasted (a whole path, with or without the extension, in any letter case), and a menu next to it: **Not segmented** or **Already segmented** (the photo has a JSON in `JSON files`; the menu starts on *Already segmented* when you are in Mode 2). **Go** (or Enter) opens the photo in Mode 1 or Mode 2 as the menu says, with the other photos of its building in the queue, as **Open photo** does in the issue table; if the photo on screen has unsaved changes you are asked what to do.
  - With the box empty the window works as before (First, Last, the list of 10).
  - If the photo is not in `Images` (moved to a set, deleted, or a different name), is not the kind the menu says (so a photo that already has a JSON is never opened by mistake in Mode 1), or the name fits several photos, the window says why and stays open.
  - From the terminal: type the name instead of the number; it then asks if the photo is already segmented.
- **Photo info: copy buttons.** In the **Info** panel (J) a small square ❐ next to every field (File, Tool, Zoom, ...) copies its value to the clipboard; the square shows a ✓ for a moment. For *File* only the photo name is copied (`23/23 (a__BLDG014.jpg)` gives `a__BLDG014.jpg`).
- **Go to image: also the name of an overlay or a mask.** Typing or pasting the name of a file the program wrote in `Binary files` (`<photo>-seg.jpg`, the overlay, or `<photo>-crack_mask.png`, the mask) now opens the photo it comes from; before, such a name was reported as not in `Images`.

Nothing else changes from 2.6.0: see the [2.6.0 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.6.0).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.6.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.7.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.7.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.7.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.7.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.7.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.7.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
