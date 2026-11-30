"""test_v250_done_marks.py

Headless tests for the 2.5.0 done marks of the issue table (issue_log.py, IssueLogPanel):
  - the new 'status' column of segmentation_issues.csv ('done' or empty), older files read with it empty;
  - Mark as done / Mark as to do on the selected rows, double-click toggles a row, done rows green with a tick;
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


if __name__ == "__main__":
    unittest.main()
