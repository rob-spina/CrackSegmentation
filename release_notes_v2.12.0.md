## CrackSegmentation 2.12.0

### New

- **Save as.** The **File** menu has a new entry, **Save as (copy in another folder)**, with the files of the photo on screen: original, binary, segmented, uncertain, ignore. It opens the system's Save window and writes a copy with the name and in the folder you choose; the file of the program stays where it is.
  - The copy keeps the format of the file (the extension is added if missing).
  - If the photo has changes not saved yet, the program says that the copy will be the one of the last save and asks whether to go on.
  - The data folders (`Images`, `Binary files`, `JSON files`) are refused, because a copy there would be taken for one more photo or mask.

Nothing else changes from 2.11.0: see the [2.11.0 notes](https://github.com/rob-spina/CrackSegmentation/releases/tag/v2.11.0).

### Model weights

The crack weights are still `cracksam_vit_h_lora_r4.pth` from the v2.0.0 release (SAM ViT-H + LoRA rank 4, validation IoU 0.72 on Facade390), downloaded by the app the first time. See the [model card](https://github.com/rob-spina/CrackSegmentation/blob/main/docs/sam_model/MODEL_CARD.md).

Authors: Roberto Spina, Fabio Vitello, Eva Sciacca, Leonardo Pelonero, Salvatore Scavo (INAF).

### Requirements

As in 2.0.0 to 2.11.0, the app does not include PyTorch: the SAM model runs in a separate Python with `torch`, `torchvision` and `segment-anything`.

### Downloads

- **macOS (Apple Silicon)**: `CrackSegmentation-2.12.0-macos-arm64.dmg`. Not notarized by Apple: on first launch, open **System Settings → Privacy & Security** and click **Open Anyway** (only needed once).
- **Windows**: `CrackSegmentation-2.12.0-windows-Setup.exe`, or the portable `CrackSegmentation-2.12.0-windows-portable.zip`. Unsigned: if SmartScreen flags it, click **More info → Run anyway**.
- **Linux (Debian/Ubuntu, amd64)**: `cracksegmentation_2.12.0_amd64.deb`. Install with `sudo apt install ./cracksegmentation_2.12.0_amd64.deb`.
- **Linux (other distributions, amd64)**: `CrackSegmentation-2.12.0-linux-x86_64.tar.gz`. Extract it and run `./CrackSegmentation/CrackSegmentation`.
