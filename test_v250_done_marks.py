"""test_v250_done_marks.py

Headless tests for the 2.5.0 done marks of the issue table (issue_log.py, IssueLogPanel):
  - the new 'status' column of segmentation_issues.csv ('done' or empty), older files read with it empty;
  - Mark as done / Mark as to do on the selected rows, double-click toggles a row, done rows green with a tick;
  - Mark as in progress / Shift + double-click: orange rows ('in progress'), counted in the header;
  - Hide done rows; a done mark survives saving the photo again with the same category.

Run with:  python3 -m unittest test_v250_done_marks -v
"""
import io
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests_support"))
import fake_tkinter  # noqa: F401

import issue_log as il
import crack_segmentation_gui as gm
from test_gui_shell_parity import make_app


class _Data(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="crackseg_done_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = il.issue_log_path(self.dir)
        il.set_photo_issues(self.path, "a.jpg", "2", [("A", "x"), ("B", "y")])
        il.set_photo_issues(self.path, "b.jpg", "1", [("C", "z")])


class TestCsv(_Data):

    def test_status_column(self):
        with open(self.path, encoding="utf-8-sig") as fh:
            self.assertEqual(fh.readline().strip(), "N,image,category,problem,mode,destination,status")
        self.assertEqual(il.set_status(self.path, ["1", "3"]), 2)
        self.assertEqual([il.is_done(r) for r in il.read_issues(self.path)], [True, False, True])
        self.assertEqual(il.set_status(self.path, ["1"]), 0, "already done")
        self.assertEqual(il.set_status(self.path, ["1"], done=False), 1)
        self.assertFalse(il.is_done(il.read_issues(self.path)[0]))

    def test_old_file_without_status(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("N,image,category,problem,mode,destination\n1,a.jpg,A,x,2,none\n")
        self.assertEqual(il.read_issues(self.path)[0]["status"], "")

    def test_done_mark_kept_when_saved_again(self):
        il.set_status(self.path, ["1"])
        il.set_photo_issues(self.path, "a.jpg", "2", [("A", "x -- again"), ("D", "w")])
        rows = {r["category"]: r for r in il.read_issues(self.path) if r["image"] == "a.jpg"}
        self.assertTrue(il.is_done(rows["A"]))
        self.assertFalse(il.is_done(rows["D"]))

    def test_display(self):
        row = il.read_issues(self.path)[0]
        row["status"] = il.DONE
        self.assertEqual(il.display_row(row, "en")["status"], "✓ done")
        self.assertEqual(il.display_row(row, "it")["status"], "✓ fatto")
        self.assertEqual(il.HEADINGS["it"]["status"], "stato")


class TestPanel(_Data):

    def _panel(self):
        app = make_app()
        app.cfg.SCRIPT_DIR = self.dir
        app._toggle_issue_log_view = lambda: None
        panel = gm.IssueLogPanel(fake_tkinter.Tk(), app)
        panel.refresh()
        return panel

    def test_mark_selected_rows(self):
        panel = self._panel()
        items = panel.tree.get_children()
        panel.tree.selection_set(items[0], items[2])
        self.assertEqual(panel.mark_selected(True), 2)
        items = panel.tree.get_children()
        self.assertEqual(panel.tree.item(items[0])["tags"], ("done",))
        self.assertEqual(panel.tree.item(items[0])["values"][6], "✓ done")
        self.assertIn("2 done", panel.summary.kw["text"])
        panel.tree.selection_set(items[0])
        self.assertEqual(panel.mark_selected(False), 1)
        self.assertEqual(panel.mark_selected.__self__.tree.item(panel.tree.get_children()[0])["values"][6], "")

    def test_nothing_selected(self):
        panel = self._panel()
        self.assertEqual(panel.mark_selected(True), 0)
        self.assertIn("Select", panel.status.kw["text"])

    def test_double_click_toggles(self):
        panel = self._panel()
        first = panel.tree.get_children()[1]
        panel.tree.selection_set(first)
        self.assertEqual(panel._toggle_clicked_row(None), 1)
        self.assertTrue(il.is_done(il.read_issues(self.path)[1]))
        panel.tree.selection_set(panel.tree.get_children()[1])
        panel._toggle_clicked_row(None)
        self.assertFalse(il.is_done(il.read_issues(self.path)[1]))

    def test_hide_done_rows(self):
        il.set_status(self.path, ["2"])
        panel = self._panel()
        self.assertEqual(len(panel.tree.get_children()), 3)
        panel.hide_done.set(True)
        panel.refresh()
        self.assertEqual(len(panel.tree.get_children()), 2)
        self.assertIn("3 problem(s)", panel.summary.kw["text"], "the counts are of the whole list")

    def test_italian_buttons(self):
        panel = self._panel()
        with redirect_stdout(io.StringIO()):
            panel.set_language("it")
        self.assertEqual(panel.done_button.kw["text"], "✓ Segna come fatta")
        self.assertEqual(panel.tree.headings["status"]["text"], "stato")


class TestInProgress(_Data):

    def _panel(self):
        app = make_app()
        app.cfg.SCRIPT_DIR = self.dir
        app._toggle_issue_log_view = lambda: None
        panel = gm.IssueLogPanel(fake_tkinter.Tk(), app)
        panel.refresh()
        return panel

    def test_csv(self):
        self.assertEqual(il.set_row_status(self.path, ["2"], il.IN_PROGRESS), 1)
        rows = il.read_issues(self.path)
        self.assertTrue(il.is_in_progress(rows[1]))
        self.assertFalse(il.is_done(rows[1]))
        self.assertEqual(il.display_row(rows[1], "en")["status"], "\u25D0 in progress")
        self.assertEqual(il.display_row(rows[1], "it")["status"], "\u25D0 in corso")
        with self.assertRaises(ValueError):
            il.set_row_status(self.path, ["1"], "maybe")

    def test_button_and_colour(self):
        panel = self._panel()
        panel.tree.selection_set(panel.tree.get_children()[0])
        self.assertEqual(panel.mark_status(il.IN_PROGRESS), 1)
        first = panel.tree.get_children()[0]
        self.assertEqual(panel.tree.item(first)["tags"], ("progress",))
        self.assertIn("1 in progress, 0 done", panel.summary.kw["text"])
        self.assertEqual(panel.progress_button.kw["text"], "\u25D0 Mark as in progress")

    def test_shift_double_click(self):
        panel = self._panel()
        panel.tree.selection_set(panel.tree.get_children()[2])
        self.assertEqual(panel._toggle_clicked_row_in_progress(None), "break")
        self.assertTrue(il.is_in_progress(il.read_issues(self.path)[2]))
        panel.tree.selection_set(panel.tree.get_children()[2])
        panel._toggle_clicked_row(None)            # plain double-click: in progress -> done
        self.assertTrue(il.is_done(il.read_issues(self.path)[2]))
        panel.tree.selection_set(panel.tree.get_children()[2])
        panel._toggle_clicked_row_in_progress(None)   # done -> in progress
        panel.tree.selection_set(panel.tree.get_children()[2])
        panel._toggle_clicked_row_in_progress(None)   # in progress again -> back to do
        self.assertEqual(il.read_issues(self.path)[2]["status"], "")

    def test_in_progress_not_hidden(self):
        il.set_row_status(self.path, ["1"], il.IN_PROGRESS)
        il.set_row_status(self.path, ["2"], il.DONE)
        panel = self._panel()
        panel.hide_done.set(True)
        panel.refresh()
        self.assertEqual(len(panel.tree.get_children()), 2)


class TestOpenPhoto(unittest.TestCase):
    """v2.5.0 [Open photo]: the photo of the selected issue row on screen, with its building group around it."""

    def setUp(self):
        import json
        import cv2
        import numpy as np
        self.dir = tempfile.mkdtemp(prefix="crackseg_open_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        for d in ("Images", "JSON files", "Binary files"):
            os.makedirs(os.path.join(self.dir, d))
        for name, labelled in (("a__BLDG005.jpg", False), ("b__BLDG005.jpg", True), ("c__BLDG007.jpg", True),
                               ("d.jpg", True)):
            cv2.imwrite(os.path.join(self.dir, "Images", name), np.full((10, 10, 3), 100, np.uint8))
            if labelled:
                with open(os.path.join(self.dir, "JSON files", os.path.splitext(name)[0] + ".json"), "w") as fh:
                    json.dump({"shapes": []}, fh)
        self.app = make_app()
        self.app.cfg.SCRIPT_DIR = self.dir
        self.app.cfg.queue_idle = False
        self.app.cfg.CURRENT_IMAGE_PATH = os.path.join(self.dir, "Images", "c__BLDG007.jpg")
        self.app.cfg.action_history = []
        self.img = lambda n: os.path.join(self.dir, "Images", n)

    def _open(self, name):
        self.app.request_open_issue_photo(name)
        with redirect_stdout(io.StringIO()):
            return self.app.open_issue_photo()

    def test_opens_the_photo_in_its_building(self):
        self.assertTrue(self._open("b__BLDG005.jpg"))
        self.assertEqual(self.app.cfg.image_queue, [self.img("a__BLDG005.jpg"), self.img("b__BLDG005.jpg")])
        self.assertEqual(self.app.cfg.navigate_target, 1)
        self.assertEqual(self.app.cfg.modalita_scelta, "2", "labelled photo: Mode 2")
        self.assertTrue(self.app.building_filter_mixed())

    def test_untagged_photo_alone(self):
        self.assertTrue(self._open("d.jpg"))
        self.assertEqual(self.app.cfg.image_queue, [self.img("d.jpg")])

    def test_from_the_idle_screen(self):
        self.app.cfg.queue_idle = True
        self.assertTrue(self._open("b__BLDG005.jpg"))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.app._mode_start_position(), 1)
        self.assertIsNone(self.app.cfg.queue_start_photo)

    def test_missing_or_already_on_screen(self):
        self.assertFalse(self._open("gone__BLDG005.jpg"))
        self.assertFalse(self._open("c__BLDG007.jpg"))

    def test_code_166_moves_the_queue(self):
        self.app.request_open_issue_photo("a__BLDG005.jpg")
        with redirect_stdout(io.StringIO()):
            self.assertTrue(self.app.process_keypress(il.ISSUE_OPEN_CODE))

    def test_button_closes_the_table_and_sends_the_code(self):
        path = il.issue_log_path(self.dir)
        il.set_photo_issues(path, "b__BLDG005.jpg", "2", [("A", "x")])
        calls = []
        self.app._toggle_issue_log_view = lambda: calls.append("close")
        self.app._send = lambda code: calls.append(code)
        panel = gm.IssueLogPanel(fake_tkinter.Tk(), self.app)
        panel.refresh()
        self.assertIsNone(panel.open_selected(), "nothing selected")
        panel.tree.selection_set(panel.tree.get_children()[0])
        self.assertEqual(panel.open_selected(), "b__BLDG005.jpg")
        self.assertEqual(calls, ["close", il.ISSUE_OPEN_CODE])
        self.assertEqual(self.app.cfg.issue_open_request, "b__BLDG005.jpg")


if __name__ == "__main__":
    unittest.main()
