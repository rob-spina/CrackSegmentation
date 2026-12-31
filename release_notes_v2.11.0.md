## CrackSegmentation 2.11.0

### New

- **Photo info: open a file on the canvas.** In the **Info** panel (J) a new **▶ Open** button next to **⇄ Path** shows that file (original, binary, segmented, uncertain, ignore) in place of the annotated photo. A bar above the canvas says which file it is.
  - View only: the tools do not react to the mouse and the annotations are not touched.
  - Zoom (`+` / `-` / `0`), the arrow keys, the wheel and fullscreen work, and the area on screen is kept, so the same spot can be compared in every file.
  - **✕ Back to the photo** or `Esc` returns to the photo (while a file is open `Esc` does not close the program); any other command does so too and is then carried out.

Nothing else changes from 2.10.0: see the [2.10.0 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.10.0).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.10.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.11.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.11.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.11.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.11.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.11.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.11.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
