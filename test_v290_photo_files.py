"""test_v290_photo_files.py

Headless tests for the files of the photo on the Info panel:
  2.9.0  original, binary, segmented, uncertain and ignore files, the last two only when the photo has them;
  2.10.0 [Path]: relative path by default, absolute after a press, relative again after another.

Run with:  python3 -m unittest test_v290_photo_files -v
"""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests_support"))

import fake_tkinter  # noqa: F401  (installs the tkinter double)
import crack_segmentation_gui as gm
from photo_files import PHOTO_FILE_MISSING
import test_gui_panel_wiring as wiring

NAME = "a__BLDG005"
ALL_LABELS = ["Original file", "Binary file", "Segmented file", "Uncertain file", "Ignore file"]


class PhotoFilesCase(unittest.TestCase):
    """A data folder with one photo and the files a save writes."""

    def setUp(self):
        self.dir = os.path.realpath(tempfile.mkdtemp(prefix="crackseg_files_"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        for d in ("Images", "JSON files", "Binary files"):
            os.makedirs(os.path.join(self.dir, d))
        self.photo = os.path.join(self.dir, "Images", NAME + ".JPG")
        cv2.imwrite(self.photo, np.full((90, 120, 3), 100, np.uint8))
        self.app = wiring.make_app(self)
        cfg = self.app.cfg
        cfg.SCRIPT_DIR, cfg.CURRENT_IMAGE_PATH, cfg.queue_idle = self.dir, self.photo, False
        cfg.W_img, cfg.H_img = 120, 90
        cfg.zoom_factor, cfg.zoom_box = 1.0, [0, 0, 120, 90]
        cfg.saved_cracks = []
        self.app._info_texts = (f"FILE: 3/10 ({NAME}.JPG) | Tool: CRACK | Zoom: 1.0x", "Cracks Length: 0.00 cm")

    def binary(self, ending):
        return os.path.join(self.dir, "Binary files", NAME + ending)

    def write_all(self, *endings):
        for i, ending in enumerate(endings or ("-crack_mask.png", "-seg.JPG", "-crack_uncertain_mask.png",
                                               "-ignore_mask.png")):
            cv2.imwrite(self.binary(ending), np.full((90, 120), 50 * (i + 1), np.uint8))

    def fields(self):
        return dict(self.app.info_panel_data()[0])


class TestInfoFiles(PhotoFilesCase):

    def test_photo_not_saved_yet(self):
        fields = self.fields()
        self.assertIn(NAME + ".JPG", fields["Original file"])
        self.assertEqual(fields["Binary file"], PHOTO_FILE_MISSING)
        self.assertEqual(fields["Segmented file"], PHOTO_FILE_MISSING)
        self.assertNotIn("Uncertain file", fields)
        self.assertNotIn("Ignore file", fields)

    def test_every_file_in_order_before_the_other_data(self):
        self.write_all()
        names = [name for name, _ in self.app.info_panel_data()[0]]
        self.assertEqual(names[:6], ALL_LABELS + ["Photo"])
        fields = self.fields()
        for label, ending in zip(ALL_LABELS[1:], ("-crack_mask.png", "-seg.JPG", "-crack_uncertain_mask.png",
                                                  "-ignore_mask.png")):
            self.assertTrue(fields[label].endswith(NAME + ending), label)
        self.assertEqual(fields["Photo"], "3/10")
        self.assertNotIn("File", fields)

    def test_only_the_masks_the_photo_has(self):
        self.write_all("-crack_mask.png", "-ignore_mask.png")
        fields = self.fields()
        self.assertIn("Ignore file", fields)
        self.assertNotIn("Uncertain file", fields)

    def test_files_of_another_photo_are_not_listed(self):
        cv2.imwrite(os.path.join(self.dir, "Binary files", "b-ignore_mask.png"), np.zeros((9, 9), np.uint8))
        self.assertIsNone(self.app.photo_file_path("ignore"))

    def test_no_copy_button_for_a_missing_file(self):
        self.app._info_panel.refresh(force=True)
        self.assertIn("Original file", self.app._info_panel.copy_buttons)
        self.assertNotIn("Binary file", self.app._info_panel.copy_buttons)


class TestPathButton(PhotoFilesCase):

    def setUp(self):
        super().setUp()
        self.write_all()
        self.panel = self.app._info_panel
        self.panel.refresh(force=True)

    def shown(self, name):
        return self.panel.field_labels[name].cget("text")

    def test_relative_by_default(self):
        self.assertEqual(self.shown("Original file"), os.path.join("Images", NAME + ".JPG"))
        self.assertEqual(self.shown("Ignore file"), os.path.join("Binary files", NAME + "-ignore_mask.png"))
        self.assertEqual(list(self.panel.path_buttons), ALL_LABELS, "only the files have the button")

    def test_absolute_then_relative_again(self):
        relative = self.shown("Binary file")
        self.panel.path_buttons["Binary file"].command()
        self.assertEqual(self.shown("Binary file"), self.binary("-crack_mask.png"))
        self.assertEqual(self.shown("Original file"), os.path.join("Images", NAME + ".JPG"), "one line at a time")
        self.panel.refresh(force=True)
        self.assertEqual(self.shown("Binary file"), self.binary("-crack_mask.png"), "kept when the panel is redrawn")
        self.panel.path_buttons["Binary file"].command()
        self.assertEqual(self.shown("Binary file"), relative)

    def test_the_square_copies_the_path_on_screen(self):
        copied = []
        with mock.patch.object(self.panel, "copy_value", side_effect=lambda value, button=None: copied.append(value)):
            self.panel.copy_buttons["Segmented file"].kw["command"]()
            self.panel.toggle_path("Segmented file", "segmented")
            self.panel.copy_buttons["Segmented file"].kw["command"]()
        self.assertEqual(copied, [os.path.join("Binary files", NAME + "-seg.JPG"), self.binary("-seg.JPG")])

    def test_no_button_for_a_file_not_saved(self):
        os.remove(self.binary("-crack_mask.png"))
        self.panel.refresh(force=True)
        self.assertNotIn("Binary file", self.panel.path_buttons)

    def test_file_gone_after_the_panel_was_drawn(self):
        os.remove(self.binary("-seg.JPG"))
        self.panel.toggle_path("Segmented file", "segmented")
        self.assertEqual(self.shown("Segmented file"), PHOTO_FILE_MISSING)


if __name__ == "__main__":
    unittest.main()
