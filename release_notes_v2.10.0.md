## CrackSegmentation 2.10.0

### New

- **Photo info: path of every file.** In the **Info** panel (J) the files of the photo (original, binary, segmented, uncertain, ignore) are now shown with their path relative to the data folder (`Binary files/<photo>-crack_mask.png`). A new **⇄ Path** button next to the square switches that file to its absolute path; pressed again, it goes back to the relative one.
  - The square ❐ copies the path as shown, relative or absolute.
  - Long paths go on more than one line, so the buttons stay in the window.

### Fixed

- Text typed in the **Problem** box of the filter of the **Issues** table was also taken as commands of the program: an `s` saved the photo, an `x` cleared its cracks, Esc closed the program (since 2.6.0). Now the keys typed in that box stay there; Enter or Esc leaves the box.

Nothing else changes from 2.9.0: see the [2.9.0 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.9.0).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.9.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.10.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.10.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.10.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.10.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.10.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.10.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
