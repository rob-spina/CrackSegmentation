# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Crack & Detachment Segmentation tool (GUI shell).

IMPORTANT: PyInstaller does NOT cross-compile. Run this spec ONCE on a real
Mac to produce the .app, ONCE on a real Windows PC to produce the .exe, and
ONCE on a real Linux (Ubuntu/Debian) machine to produce the Linux binary
-- see build_mac.sh / build_windows.bat / build_linux.sh in this same
folder for the exact commands. There is no way to produce one platform's
build from another with PyInstaller.

Usage (from this "packaging" folder, after `pip install -r
../requirements.txt`):

    pyinstaller crack_segmentation_gui.spec

Output lands in packaging/dist/CrackSegmentation/ (onedir build -- see the
notes in build_mac.sh/build_windows.bat for why onedir was chosen over
onefile for this app).

CONSOLE WINDOW: back ON by default (console=True below) as a precaution
after a real-Mac crash report ("CrackSegmentation quit unexpectedly")
right after console=False was introduced. Not yet confirmed as the
actual cause, but it's the newest, most speculative change in that
delivery (a "nice to have" cleanup, not something requested) and a
windowed (no-console) macOS build can behave differently around
sys.stdout/sys.stderr -- reverting it removes one variable while the
real cause is tracked down, and having a console back also means any
Python-level traceback is visible directly instead of only in a system
crash log. The app's own window still has a status strip mirroring every
print()'d message either way (see _StatusBarStream in
crack_segmentation_gui.py) -- nothing about that is affected by this
setting. Once the crash is understood, this can safely go back to
console=False if that turns out to be unrelated.
"""
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

block_cipher = None

# v1.4.2 USER REPORT: recent PyMuPDF reads data files of its own on import (pymupdf/layout/resources/...);
# PyInstaller did not copy them, so the manual failed with FileNotFoundError. Every PyMuPDF data file is bundled.
try:
    PYMUPDF_DATAS = collect_data_files("pymupdf")
except Exception:
    PYMUPDF_DATAS = []   # PyMuPDF not installed: the app shows the manual's fallback message

# This spec lives in <project>/packaging/ -- the actual source files
# (crack_segmentation_gui.py, smart_segmentation.py, config.py,
# compare_and_filter_cracks.py) live one directory up.
SRC_DIR = str(Path(SPECPATH).resolve().parent)

a = Analysis(
    [str(Path(SRC_DIR) / "crack_segmentation_gui.py")],
    pathex=[SRC_DIR],
    binaries=[],
    # Bundles the PDF user manual and the ECHO-TWIN logo (startup dialog)
    # into the root of the packaged app, next to the executable --
    # _resolve_app_resource_dir() (crack_segmentation_gui.py) resolves to
    # that same folder in a frozen build, so both are found the exact same
    # way they are when run from source.
    datas=[
        (str(Path(SRC_DIR) / "Crack_Segmentation_User_Manual.pdf"), "."),
        (str(Path(SRC_DIR) / "Crack_Segmentation_User_Manual_IT.pdf"), "."),   # v2.4.0: Italian manual (flags)
        (str(Path(SRC_DIR) / "echo_twin_logo.png"), "."),
        # v2.0.0 [SAM auto-segment]: plain scripts run by the operator's own Python with PyTorch (never imported
        # by the app, which does not bundle torch); sam_autoseg._sam_script_path() finds them in this folder.
        (str(Path(SRC_DIR) / "sam_infer.py"), "."),
        (str(Path(SRC_DIR) / "ignore_infer.py"), "."),   # v2.0.1 [Auto ignore], run in the SAM Python
        (str(Path(SRC_DIR) / "cv_domain_adapt.py"), "."),
        # The SAM + LoRA model code (model.py, sam_lora.py, tiling.py), also run by that Python.
        (str(Path(SRC_DIR) / "cracksam" / "model.py"), "cracksam"),
        (str(Path(SRC_DIR) / "cracksam" / "sam_lora.py"), "cracksam"),
        (str(Path(SRC_DIR) / "cracksam" / "tiling.py"), "cracksam"),
    ] + PYMUPDF_DATAS,
    hiddenimports=[
        # scikit-image lazily imports several of its own compiled
        # extensions; PyInstaller's static analysis sometimes misses
        # these. If the built app crashes on startup with a
        # ModuleNotFoundError for anything under skimage.*, add the
        # missing dotted name to this list and rebuild.
        "skimage.morphology",
        "skimage.graph",          # v1.0.7 guided tracing (route_through_array)
        "skimage.graph._mcp",
        "skimage.graph.mcp",
        "skimage.graph.heap",
        "skimage.morphology._skeletonize",
        "skimage.filters",
        "skimage.filters.rank",
        "skimage.filters.rank.core_cy",
        # Sato ridge filter (crack confidence score) and its Hessian helpers.
        "skimage.filters.ridges",
        "skimage.feature",
        "skimage.feature.corner",
        "skimage.feature.corner_cy",
        "skimage.draw",
        "skimage.measure",
        "skimage._shared.geometry",
        # Tkinter's dialog/messagebox submodules are used by
        # crack_segmentation_gui.py but not always auto-detected.
        "tkinter.simpledialog",
        "tkinter.messagebox",
        "tkinter.filedialog",     # v2.0.0 SAM model settings
        "certifi",                # v2.0.0 CA bundle for the SAM weights download (sam_weights.py)
        "tkinter.ttk",
        # Pillow's Tk-image bridge, used to blit each finished frame into
        # the embedded canvas -- has its own PyInstaller quirks on some
        # platforms, so listed explicitly rather than relying on autodetect.
        "PIL.ImageTk",
        "PIL._tkinter_finder",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CrackSegmentation",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # see the CONSOLE WINDOW note above
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="CrackSegmentation",
)

# macOS only: also wrap the onedir build into a proper double-clickable
# CrackSegmentation.app bundle. On Windows/Linux this block is skipped;
# packaging/dist/CrackSegmentation/CrackSegmentation.exe (or the
# extension-less binary on Linux) is already the right thing to run.
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="CrackSegmentation.app",
        icon=None,  # drop an .icns file next to this spec and point this at it for a custom icon
        bundle_identifier="local.crackseg.gui",
        info_plist={
            "NSHighResolutionCapable": "True",
            "CFBundleShortVersionString": "2.10.0",
            "NSHumanReadableCopyright": "Internal tool",
        },
    )
