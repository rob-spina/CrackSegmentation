"""test_v280_ignore_grid.py

Headless tests for 2.8.0 [Hide ignore grid] (code 167): the grey glass and the hatching of the ignore regions are hidden
on screen, the outline, the regions, the JSON shapes and the exported mask do not change.

Run with:  python3 -m unittest test_v280_ignore_grid -v
"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests_support"))

import fake_tkinter  # noqa: F401  (installs the tkinter double)
import crack_segmentation_gui as gm
from crack_relabel import RELABEL_KEEP_KEYS
from ignore_regions import HIDE_IGNORE_GRID_CODE, IGNORE_OUTLINE_BGR
from sam_accept import SAM_ACCEPT_KEEP_KEYS
from test_gui_shell_parity import make_app


class TestHideIgnoreGrid(unittest.TestCase):

    def setUp(self):
        self.app = make_app()
        cfg = self.app.cfg
        cfg.W_img, cfg.H_img = 1200, 900
        cfg.zoom_box = [0, 0, 1200, 900]
        cfg.current_tool = "crack"
        cfg.saved_ignores = [{"path": [(100, 100), (500, 100), (500, 400), (100, 400)], "active": True}]

    def _draw(self):
        win = np.full((900, 1200, 3), 120, np.uint8)
        self.app._draw_ignore_regions(win, 22)
        return win

    def _press(self):
        with redirect_stdout(io.StringIO()) as out:
            self.app.process_keypress(HIDE_IGNORE_GRID_CODE)
        return out.getvalue()

    def test_shown_by_default(self):
        self.assertTrue(self.app.cfg.show_ignore_grid)
        self.assertTrue(np.any(self._draw()[150:350, 150:450] != 120))

    def test_hidden_grid_leaves_the_photo_and_the_outline(self):
        self.assertIn("hidden", self._press())
        win = self._draw()
        self.assertTrue(np.all(win[105:395, 105:495] == 120), "the photo inside the region is untouched")
        self.assertEqual(tuple(int(v) for v in win[100, 300]), IGNORE_OUTLINE_BGR)

    def test_second_press_shows_it_again(self):
        before = self._draw()
        self._press()
        self.assertIn("visible", self._press())
        self.assertTrue(np.array_equal(before, self._draw()))

    def test_regions_json_and_mask_do_not_change(self):
        shapes, mask = self.app._build_ignore_shapes(), self.app._build_ignore_area_mask()
        self._press()
        self.assertEqual(self.app._build_ignore_shapes(), shapes)
        self.assertTrue(np.array_equal(self.app._build_ignore_area_mask(), mask))

    def test_view_command_keeps_the_modes_on(self):
        self.assertIn(HIDE_IGNORE_GRID_CODE, RELABEL_KEEP_KEYS)
        self.assertIn(HIDE_IGNORE_GRID_CODE, SAM_ACCEPT_KEEP_KEYS)

    def test_button_and_menu(self):
        view = dict(gm._LEFT_SIDEBAR_SECTIONS)["View"]
        self.assertIn(HIDE_IGNORE_GRID_CODE, [entry[3] for entry in view])
        self.assertIn(HIDE_IGNORE_GRID_CODE, [code for _, code in gm._VIEW_COMMANDS])
        pressed = gm._SIDEBAR_TOGGLE_STATES[HIDE_IGNORE_GRID_CODE]
        self.assertFalse(pressed(self.app.cfg))
        self._press()
        self.assertTrue(pressed(self.app.cfg), "the button looks pressed while the grid is hidden")


if __name__ == "__main__":
    unittest.main()
