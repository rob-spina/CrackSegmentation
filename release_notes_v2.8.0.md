## CrackSegmentation 2.8.0

### New

- **Hide ignore grid.** A new button in the left sidebar (**View** section, also in the **View** menu) hides the grey glass and the hatching drawn over the ignore regions, so the photo under them can be seen. The magenta outline stays, so you still know where the regions are; press the button again to show the grid.
  - On screen only: the regions, the JSON and `<photo>-ignore_mask.png` do not change.
  - The button leaves the current tool and mode on (Ignore region, SAM click to accept, Merge crack branches...).

Nothing else changes from 2.7.0: see the [2.7.0 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.7.0).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.7.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.8.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.8.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.8.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.8.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.8.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.8.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
