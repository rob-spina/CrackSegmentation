"""test_v270_go_to_named_image.py

Headless tests for the 2.7.0 box of [Go to image]: the name of a photo typed or pasted, with a menu saying whether the
photo is already segmented (has a JSON) or not.
  - resolve_photo_name: exact name, any letter case, without extension, a pasted path, quotes, several matches;
  - the check against the menu (segmented / not segmented) and the reasons given when a photo cannot be opened;
  - key 29 with a named photo opens it like [Open photo] (Mode 2 / Mode 1, building group in the queue);
  - the dialog: the box and the menu, the default of the menu, Go with a name, a wrong name keeps the window open;
  - the terminal fallback.

Run with:  python3 -m unittest test_v270_go_to_named_image -v
"""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests_support"))

import go_to_image as gti
from test_gui_shell_parity import make_app


class TestResolvePhotoName(unittest.TestCase):

    NAMES = ["a__BLDG005.jpg", "B.JPG", "c.png", "dup.jpg", "dup.png", "DJI_0349.JPG"]

    def test_exact_and_letter_case(self):
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "a__BLDG005.jpg"), ("ok", "a__BLDG005.jpg"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "dji_0349.jpg"), ("ok", "DJI_0349.JPG"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "b.jpg"), ("ok", "B.JPG"))

    def test_without_extension(self):
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "a__BLDG005"), ("ok", "a__BLDG005.jpg"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "DJI_0349"), ("ok", "DJI_0349.JPG"))

    def test_pasted_path_quotes_and_spaces(self):
        self.assertEqual(gti.resolve_photo_name(self.NAMES, '  "/Users/x/Images/c.png" '), ("ok", "c.png"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "C:\\photos\\c.png"), ("ok", "c.png"))

    def test_name_of_an_output_file_means_its_photo(self):
        # v2.7.0: the overlay / mask names (in 'Binary files') are accepted, with or without extension
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "a__BLDG005-seg.jpg"), ("ok", "a__BLDG005.jpg"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "A__bldg005-SEG"), ("ok", "a__BLDG005.jpg"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "a__BLDG005-crack_mask.png"), ("ok", "a__BLDG005.jpg"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "/x/Binary files/c-seg.jpg"), ("ok", "c.png"))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "zzz-seg.jpg"), ("none", None))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "-seg.jpg"), ("none", None))

    def test_several_matches(self):
        status, found = gti.resolve_photo_name(self.NAMES, "dup")
        self.assertEqual((status, found), ("many", ["dup.jpg", "dup.png"]))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "dup.png"), ("ok", "dup.png"))

    def test_none_and_empty(self):
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "zzz.jpg"), ("none", None))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "a__"), ("none", None), "no partial names")
        self.assertEqual(gti.resolve_photo_name(self.NAMES, "   "), ("empty", None))
        self.assertEqual(gti.resolve_photo_name(self.NAMES, None), ("empty", None))


class _Data(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="crackseg_goname_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        for d in ("Images", "JSON files", "Binary files"):
            os.makedirs(os.path.join(self.dir, d))
        for name, labelled in (("a__BLDG005.jpg", False), ("b__BLDG005.jpg", True), ("c__BLDG007.jpg", True),
                               ("d.jpg", True), ("e.jpg", False)):
            cv2.imwrite(os.path.join(self.dir, "Images", name), np.full((10, 10, 3), 100, np.uint8))
            if labelled:
                with open(os.path.join(self.dir, "JSON files", os.path.splitext(name)[0] + ".json"), "w") as fh:
                    json.dump({"shapes": []}, fh)
        self.app = make_app()
        self.app.cfg.SCRIPT_DIR = self.dir
        self.app.cfg.queue_idle = False
        self.app.cfg.action_history = []
        self.img = lambda n: os.path.join(self.dir, "Images", n)
        self.app.cfg.image_queue = [self.img("c__BLDG007.jpg"), self.img("d.jpg")]
        self.app.cfg.CURRENT_IMAGE_PATH = self.img("c__BLDG007.jpg")
        self.messages = []
        self.app._notify_issue_open = self.messages.append


class TestCheck(_Data):

    def test_segmented_photo_with_the_right_menu_entry(self):
        self.assertEqual(self.app._resolve_named_image("b__BLDG005", True), ("b__BLDG005.jpg", None))

    def test_not_segmented_photo_with_the_right_menu_entry(self):
        self.assertEqual(self.app._resolve_named_image("E.JPG", False), ("e.jpg", None))

    def test_segmented_chosen_but_there_is_no_json(self):
        name, why = self.app._resolve_named_image("e.jpg", True)
        self.assertIsNone(name)
        self.assertIn("not segmented", why)
        self.assertIn("Not segmented", why)

    def test_not_segmented_chosen_but_there_is_a_json(self):
        name, why = self.app._resolve_named_image("d.jpg", False)
        self.assertIsNone(name)
        self.assertIn("already segmented", why)
        self.assertIn("Already segmented", why)

    def test_missing_photo_and_empty_text(self):
        self.assertIn("not in 'Images'", self.app._resolve_named_image("gone.jpg", False)[1])
        self.assertIn("Type or paste", self.app._resolve_named_image("", False)[1])

    def test_a_photo_moved_to_a_set_is_not_found(self):
        os.makedirs(os.path.join(self.dir, "Training set"))
        shutil.move(self.img("e.jpg"), os.path.join(self.dir, "Training set", "e.jpg"))
        self.assertIn("not in 'Images'", self.app._resolve_named_image("e.jpg", False)[1])

    def test_several_matches(self):
        cv2.imwrite(self.img("e.png"), np.full((10, 10, 3), 100, np.uint8))
        name, why = self.app._resolve_named_image("e", False)
        self.assertIsNone(name)
        self.assertIn("e.jpg", why)
        self.assertIn("e.png", why)


class TestOpen(_Data):

    def _go(self, text, segmented):
        with mock.patch.object(self.app, "_choose_image_index",
                               return_value=(gti.NAME_MARK, text, segmented)) as choose, \
                redirect_stdout(io.StringIO()):
            moved = self.app.process_keypress(gti.GO_TO_IMAGE_CODE)
        return moved, choose

    def test_opens_a_segmented_photo_in_mode_2_with_its_building(self):
        moved, _ = self._go("b__BLDG005.jpg", True)
        self.assertTrue(moved, "the image loop exits")
        self.assertEqual(self.app.cfg.image_queue, [self.img("a__BLDG005.jpg"), self.img("b__BLDG005.jpg")])
        self.assertEqual(self.app.cfg.navigate_target, 1)
        self.assertEqual(self.app.cfg.modalita_scelta, "2")

    def test_opens_a_photo_not_segmented_in_mode_1(self):
        moved, _ = self._go("e.jpg", False)
        self.assertTrue(moved)
        self.assertEqual(self.app.cfg.image_queue, [self.img("e.jpg")])
        self.assertEqual(self.app.cfg.modalita_scelta, "1")

    def test_wrong_menu_entry_opens_nothing_and_says_why(self):
        moved, _ = self._go("e.jpg", True)
        self.assertFalse(moved)
        self.assertIsNone(self.app.cfg.navigate_target)
        self.assertEqual(len(self.messages), 1)
        self.assertIn("not segmented", self.messages[0])

    def test_the_photo_already_on_screen_does_not_move(self):
        self.assertFalse(self._go("c__BLDG007.jpg", True)[0])

    def test_the_plain_index_still_works(self):
        with mock.patch.object(self.app, "_choose_image_index", return_value=1):
            self.assertTrue(self.app.process_keypress(gti.GO_TO_IMAGE_CODE))
        self.assertEqual(self.app.cfg.navigate_target, 1)

    def test_terminal_fallback_asks_if_segmented(self):
        names = self.app._queue_names()
        for kind, expected in (("y", True), ("", False), ("n", False)):
            with mock.patch("builtins.input", side_effect=["d.jpg", kind]), mock.patch("builtins.print"):
                self.assertEqual(self.app._choose_image_index(names, 0), (gti.NAME_MARK, "d.jpg", expected), kind)
        with mock.patch("builtins.input", return_value="99"), mock.patch("builtins.print"):
            self.assertIsNone(self.app._choose_image_index(names, 0), "a number out of range is not a name")


class TestDialog(unittest.TestCase):

    NAMES = [f"IMG_{i:03d}.JPG" for i in range(1, 26)]

    def setUp(self):
        import fake_tkinter  # noqa: F401
        from test_gui_panel_wiring import make_app as make_gui_app
        import crack_segmentation_gui as gm
        self.gm = gm
        self.app = make_gui_app(self)

    def _dialog(self, check=None, segmented_default=False):
        return self.gm._GoToImageDialog(self.app._tk_root, self.NAMES, 3, check=check,
                                        segmented_default=segmented_default)

    def test_box_and_menu(self):
        d = self._dialog()
        self.assertEqual(d.kind_combo.kw["values"], ["Not segmented", "Already segmented"])
        self.assertEqual(d.kind_combo.get(), "Not segmented")
        self.assertEqual(d.name_entry.get(), "")
        self.assertEqual(self._dialog(segmented_default=True).kind_combo.get(), "Already segmented")

    def test_empty_box_keeps_the_list_choice(self):
        d = self._dialog(check=lambda *a: self.fail("not called"))
        d.combo.pick(6)
        d._go()
        self.assertEqual(d.result, 6)

    def test_go_with_a_name(self):
        seen = []
        d = self._dialog(check=lambda text, seg: (seen.append((text, seg)), ("IMG_007.JPG", None))[1])
        d.name_entry.insert(0, "  img_007  ")
        d.kind_combo.set("Already segmented")
        d._go()
        self.assertEqual(seen, [("img_007", True)])
        self.assertEqual(d.result, (self.gm.NAME_MARK, "IMG_007.JPG", True))

    def test_the_name_wins_over_the_list(self):
        d = self._dialog(check=lambda text, seg: ("IMG_007.JPG", None))
        d.combo.pick(2)
        d.name_entry.insert(0, "IMG_007.JPG")
        d._go()
        self.assertEqual(d.result[0], self.gm.NAME_MARK)

    def test_a_wrong_name_keeps_the_window_open_and_says_why(self):
        d = self._dialog(check=lambda text, seg: (None, "IMG_007.JPG is already segmented (it has a JSON)."))
        d.name_entry.insert(0, "IMG_007.JPG")
        d._go()
        self.assertIsNone(d.result)
        self.assertIn("already segmented", d.name_error.kw["text"])

    def test_cancel(self):
        d = self._dialog()
        d.name_entry.insert(0, "x")
        d._cancel()
        self.assertIsNone(d.result)

    def test_the_app_dialog_uses_its_own_check_and_the_current_mode(self):
        captured = {}

        class _Stop(Exception):
            pass

        def fake_dialog(master, names, current, check=None, segmented_default=False):
            captured.update(check=check, default=segmented_default)
            raise _Stop

        self.app.cfg.modalita_scelta = "2"
        with mock.patch.object(self.gm, "_GoToImageDialog", fake_dialog):
            with self.assertRaises(_Stop):
                self.app._choose_image_index(self.NAMES, 3)
        self.assertEqual(captured["check"], self.app._resolve_named_image)
        self.assertTrue(captured["default"])


if __name__ == "__main__":
    unittest.main()
