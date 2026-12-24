## CrackSegmentation 2.9.0

### New

- **Photo info: the files of the photo.** The **Info** panel (J) now starts with the names of the files of the photo on screen: **Original file** (it was *File*), **Binary file** (`-crack_mask.png`), **Segmented file** (`-seg`, the overlay) and, only when the photo has them, **Uncertain file** (`-crack_uncertain_mask.png`) and **Ignore file** (`-ignore_mask.png`). The square next to each one copies its name.
  - A file that no save has written yet is shown as *not saved yet*.
  - The position in the queue (`3/10`), before on the *File* line, is now on its own line, **Photo**.

Nothing else changes from 2.8.0: see the [2.8.0 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.8.0).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.8.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.9.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.9.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.9.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.9.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.9.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.9.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
