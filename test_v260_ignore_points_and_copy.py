"""test_v260_ignore_points_and_copy.py

Headless tests for two 2.6.0 additions:
  1. Issue table, right-click menu: [Copy problem] copies the whole problem of the selected rows (English or Italian).
  2. Ignore regions: a click on the outline of a region adds a point there that can be dragged at once (Shift on a
     rectangle / square, whose sides already move); undo / redo; JSON export; corners and deletion still work.

Run with:  python3 -m unittest test_v260_ignore_points_and_copy -v
"""
import io
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests_support"))
import fake_tkinter  # noqa: F401

import issue_log as il
import crack_segmentation_gui as gm
from test_gui_shell_parity import make_app
from test_v107_ignore import _poly_app, _rect_app, _click, _draw_square


class TestCopyProblem(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="crackseg_copyproblem_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = il.issue_log_path(self.dir)
        il.set_photo_issues(self.path, "a.jpg", "2", [("A", "masonry joints traced as cracks -- left wall"), ("B", "cornice")])
        il.set_photo_issues(self.path, "b.jpg", "1", [("C", "rubble")])

    def _panel(self):
        app = make_app()
        app.cfg.SCRIPT_DIR = self.dir
        app._toggle_issue_log_view = lambda: None
        panel = gm.IssueLogPanel(fake_tkinter.Tk(), app)
        panel.refresh()
        return panel

    def test_menu_has_copy_problem_after_the_copy_entries(self):
        labels = [label for kind, label, _ in self._panel()._row_menu().items if kind == "command"]
        self.assertIn("Copy problem", labels)
        self.assertEqual(labels[:4], ["Copy row(s)", "Copy row(s) with column names", "Copy problem",
                                      "Copy image name(s)"])

    def test_copies_the_problem_of_the_selected_rows(self):
        panel = self._panel()
        items = panel.tree.get_children()
        panel.tree.selection_set(items[0], items[2])
        text = panel.copy_problems()
        self.assertEqual(len(text.splitlines()), 2)
        self.assertIn("left wall", text)
        self.assertIn("rubble", text)
        self.assertNotIn("a.jpg", text, "only the problem, not the other columns")
        self.assertIn("2 problem(s) copied", panel.status.kw["text"])

    def test_the_whole_problem_is_copied_not_the_wrapped_one(self):
        long_note = "word " * 80
        il.set_photo_issues(self.path, "c.jpg", "1", [("F", long_note.strip())])
        panel = self._panel()
        panel.tree.selection_set(panel.tree.get_children()[-1])
        text = panel.copy_problems()
        self.assertNotIn("\n", text)
        self.assertNotIn("…", text)
        self.assertTrue(text.endswith("word"))

    def test_nothing_selected(self):
        panel = self._panel()
        self.assertEqual(panel.copy_problems(), "")
        self.assertIn("Select", panel.status.kw["text"])

    def test_italian(self):
        panel = self._panel()
        with redirect_stdout(io.StringIO()):
            panel.set_language("it")
        labels = [label for kind, label, _ in panel._row_menu().items if kind == "command"]
        self.assertIn("Copia problema", labels)
        panel.tree.selection_set(panel.tree.get_children()[0])
        text = panel.copy_problems()
        self.assertTrue(text.startswith("fughe di muratura tracciate come fessure"), text)
        self.assertIn("1 problemi copiati", panel.status.kw["text"])


def _mouse(app, event, p, flags=0):
    wx, wy = app.transform_real_to_window_coords(*p)
    app.mouse_callback(event, wx, wy, flags, None)


def _press_drag_release(app, p_from, p_to, flags=0):
    _mouse(app, cv2.EVENT_LBUTTONDOWN, p_from, flags)
    _mouse(app, cv2.EVENT_MOUSEMOVE, p_to, flags)
    _mouse(app, cv2.EVENT_LBUTTONUP, p_to, flags)


def _close(a, b, tol=3):
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


# A four-corner polygon that is not an axis-aligned rectangle (a rectangle moves its sides on a plain click).
SHAPE = [(40, 40), (140, 60), (150, 140), (30, 130)]


class TestIgnoreAddPoint(unittest.TestCase):

    def _square(self):
        app = _poly_app()
        _draw_square(app, SHAPE)
        self.assertEqual(len(app.cfg.saved_ignores[0]['path']), 4)
        return app

    def test_click_on_an_edge_adds_a_point_and_drag_moves_it(self):
        app = self._square()
        _press_drag_release(app, (90, 50), (90, 20))
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 5)
        self.assertTrue(_close(path[1], (90, 20)), path)
        self.assertTrue(_close(path[0], SHAPE[0]) and _close(path[2], SHAPE[1]), "the old corners stay")
        self.assertEqual(len(app.cfg.saved_ignores), 1, "the region was not deleted")
        self.assertIsNone(app.cfg.ignore_drag)

    def test_point_goes_between_the_right_corners_on_every_edge(self):
        for mid, index in (((90, 50), 1), ((145, 100), 2), ((90, 135), 3), ((35, 85), 4)):
            app = self._square()
            _press_drag_release(app, mid, mid)
            path = app.cfg.saved_ignores[0]['path']
            self.assertEqual(len(path), 5, mid)
            self.assertTrue(_close(path[index], mid), (mid, path))

    def test_undo_and_redo_the_whole_edit(self):
        app = self._square()
        _press_drag_release(app, (90, 50), (90, 20))
        app.process_keypress(ord('u'))
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 4, "undo removes the added point too")
        for got, want in zip(path, SHAPE):
            self.assertTrue(_close(got, want))
        app.process_keypress(ord('r'))
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 5)
        self.assertTrue(_close(path[1], (90, 20)), path)

    def test_a_point_can_be_added_without_moving_it(self):
        app = self._square()
        _press_drag_release(app, (90, 50), (90, 50))
        self.assertEqual(len(app.cfg.saved_ignores[0]['path']), 5)
        app.process_keypress(ord('u'))
        self.assertEqual(len(app.cfg.saved_ignores[0]['path']), 4)

    def test_the_new_point_is_a_normal_corner_afterwards(self):
        app = self._square()
        _press_drag_release(app, (90, 50), (90, 20))
        _press_drag_release(app, (90, 20), (100, 10))
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 5, "grabbing the corner does not add another point")
        self.assertTrue(_close(path[1], (100, 10)), path)

    def test_more_points_on_the_same_region(self):
        app = self._square()
        _press_drag_release(app, (90, 50), (90, 20))
        _press_drag_release(app, (145, 100), (170, 100))
        self.assertEqual(len(app.cfg.saved_ignores[0]['path']), 6)

    def test_corner_still_drags_and_does_not_add(self):
        app = self._square()
        _press_drag_release(app, (40, 40), (30, 30))
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 4)
        self.assertTrue(_close(path[0], (30, 30)), path)

    def test_click_deep_inside_still_deletes(self):
        app = self._square()
        _click(app, 90, 90)
        self.assertEqual(app.cfg.saved_ignores, [])

    def test_click_far_from_the_outline_outside_starts_a_new_polygon(self):
        app = self._square()
        _click(app, 200, 200)
        self.assertEqual(len(app.cfg.saved_ignores), 1)
        self.assertEqual(len(app.cfg.temp_nodes), 1)

    def test_nothing_is_added_while_a_polygon_is_in_progress(self):
        app = self._square()
        _click(app, 200, 200)
        _click(app, 90, 50)   # a corner of the new polygon, even though it lies on the old outline
        self.assertEqual(len(app.cfg.saved_ignores[0]['path']), 4)
        self.assertEqual(len(app.cfg.temp_nodes), 2)

    def test_json_and_mask_follow_the_new_shape(self):
        app = self._square()
        before = int(app._build_ignore_area_mask().sum() // 255)
        _press_drag_release(app, (90, 50), (90, 20))
        shape = app._build_ignore_shapes()[0]
        self.assertEqual(len(shape["points"]), 5)
        self.assertGreater(int(app._build_ignore_area_mask().sum() // 255), before)

    def test_mode_message_mentions_the_outline(self):
        app = self._square()
        self.assertIn("outline", app._ignore_mode_message())


class TestIgnoreAddPointOnRectangles(unittest.TestCase):

    def _rect(self):
        app = _rect_app()
        app.process_keypress(ord('i'))
        _click(app, 60, 50)
        _click(app, 160, 120)
        self.assertEqual(len(app.cfg.saved_ignores[0]['path']), 4)
        return app

    def test_plain_click_on_a_side_still_moves_the_side(self):
        app = self._rect()
        _press_drag_release(app, (110, 50), (110, 30))
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 4)
        self.assertTrue(abs(min(p[1] for p in path) - 30) <= 3, path)

    def test_shift_click_on_a_side_adds_a_point(self):
        app = self._rect()
        _press_drag_release(app, (110, 50), (110, 25), flags=cv2.EVENT_FLAG_SHIFTKEY)
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 5)
        self.assertTrue(_close(path[1], (110, 25)), path)
        self.assertFalse(app._is_axis_rectangle(path), "now a free polygon")
        app.process_keypress(ord('u'))
        self.assertTrue(app._is_axis_rectangle(app.cfg.saved_ignores[0]['path']))

    def test_shift_click_on_a_corner_still_drags_the_corner(self):
        app = self._rect()
        _press_drag_release(app, (60, 50), (50, 40), flags=cv2.EVENT_FLAG_SHIFTKEY)
        path = app.cfg.saved_ignores[0]['path']
        self.assertEqual(len(path), 4)
        self.assertLessEqual(min(p[0] for p in path), 52, path)
        self.assertLessEqual(min(p[1] for p in path), 42, path)


if __name__ == "__main__":
    unittest.main()
