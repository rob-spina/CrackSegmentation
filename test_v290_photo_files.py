"""test_v290_photo_files.py

Headless tests for the files of the photo on the Info panel:
  2.9.0  original, binary, segmented, uncertain and ignore files, the last two only when the photo has them;
  2.10.0 [Path]: relative path by default, absolute after a press, relative again after another;
  2.11.0 [Open]: the file on the canvas, view only, zoom and pan kept, Esc and any other command go back.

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


class TestOpenOnCanvas(PhotoFilesCase):

    def setUp(self):
        super().setUp()
        self.write_all()
        self.cfg = self.app.cfg
        self.frames = []
        self.app._display_frame = lambda window, frame: self.frames.append(frame)

    def test_open_button_hides_the_panel_and_shows_the_file(self):
        self.app._toggle_info_overlay()
        self.app._info_panel.open_buttons["Uncertain file"].command()
        self.assertFalse(self.app._info_panel_visible)
        self.assertEqual(self.cfg.file_view["kind"], "uncertain")
        self.assertTrue(self.app._canvas.file_bar.gridded)
        self.app.render_scene(1, 1)
        self.assertEqual(int(self.frames[-1][450, 600].mean()), 150, "the pixels of the uncertain mask")

    def test_every_file_opens(self):
        for kind, value in (("original", 100), ("binary", 50), ("segmented", 100), ("uncertain", 150), ("ignore", 200)):
            self.assertTrue(self.app.open_photo_file(kind))
            self.app.render_scene(1, 1)
            self.assertAlmostEqual(int(self.frames[-1][450, 600].mean()), value, delta=2, msg=kind)

    def test_the_mouse_reaches_no_tool(self):
        self.app.open_photo_file("binary")
        with mock.patch.object(self.app, "_update_crack_label_hover") as hover:
            self.app.mouse_callback(cv2.EVENT_MOUSEMOVE, 10, 10, 0, None)
            self.app.mouse_callback(cv2.EVENT_LBUTTONDOWN, 10, 10, 0, None)
        hover.assert_not_called()

    def test_zoom_and_pan_keep_the_view(self):
        self.app.open_photo_file("binary")
        self.cfg.zoom_center = [60, 45]
        for key in (ord('+'), ord('+'), 3, 1):
            self.assertFalse(self.app.process_keypress(key))
        self.assertIsNotNone(self.cfg.file_view)
        self.assertEqual(self.cfg.zoom_factor, 2.0)
        self.assertGreater(self.cfg.zoom_center[0], 60)
        self.app.process_keypress(ord('0'))
        self.assertEqual(self.cfg.zoom_factor, 1.0)

    def test_esc_goes_back_and_does_not_quit(self):
        self.app.open_photo_file("ignore")
        self.app.process_keypress(27)
        self.assertIsNone(self.cfg.file_view)
        self.assertFalse(self.app._canvas.file_bar.gridded)
        with self.assertRaises(SystemExit):
            self.app.process_keypress(27)

    def test_closing_the_window_still_quits(self):
        self.app.open_photo_file("ignore")
        self.app._on_window_close()
        with self.assertRaises(SystemExit):
            self.app.process_keypress(self.app._pending_keys.pop())

    def test_another_command_goes_back_and_runs(self):
        self.app.open_photo_file("binary")
        with mock.patch.object(self.app, "_handle_save_key", return_value=False) as save:
            self.app.process_keypress(ord('S'))
        save.assert_called_once()
        self.assertIsNone(self.cfg.file_view)

    def test_another_photo_closes_the_view(self):
        self.app.open_photo_file("binary")
        self.cfg.CURRENT_IMAGE_PATH = self.photo + "x"
        self.assertFalse(self.app._render_file_view())
        self.assertIsNone(self.cfg.file_view)

    def test_missing_or_unreadable_file(self):
        os.remove(self.binary("-ignore_mask.png"))
        self.assertFalse(self.app.open_photo_file("ignore"))
        with open(self.binary("-crack_mask.png"), "w") as fh:
            fh.write("not an image")
        self.assertFalse(self.app.open_photo_file("binary"))
        self.assertIsNone(self.cfg.file_view)


if __name__ == "__main__":
    unittest.main()
