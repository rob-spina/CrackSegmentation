## CrackSegmentation 2.5.0

### What's new in 2.5.0

#### Done marks in the issue table
The rows of the issue table (**Issues** button) that have already been fixed can now be marked: select them and press **Mark as done**, or double-click a row. They turn green with a ✓ in the new **status** column (written as `done` in `segmentation_issues.csv`). **Mark as to do** takes the mark off, and **Hide done rows** shows only what is still to do. The header counts how many problems are done. A done mark stays when the photo is saved again with the same category. Lists written by 2.4.0 are read as they are (status empty).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.4.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.5.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.5.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.5.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.5.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.5.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.5.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
