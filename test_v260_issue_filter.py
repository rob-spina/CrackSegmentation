"""test_v260_issue_filter.py

Headless tests for the 2.6.0 filter of the issue table (issue_log.py, IssueLogPanel):
  - filter_rows by category, group (building tag), problem (text), mode, destination and status, alone and combined;
  - the Filter button shows / hides the filter bar, its label counts the active filters;
  - the boxes offer 'All' and the values of the list; picking one filters the table; Clear filter resets;
  - the filter works with Hide done, survives a refresh and the Italian flag.

Run with:  python3 -m unittest test_v260_issue_filter -v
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
        self.dir = tempfile.mkdtemp(prefix="crackseg_filter_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = il.issue_log_path(self.dir)
        # N=1,2 a__BLDG007.jpg (mode 2) A,B; N=3 b.jpg (mode 1) C; N=4 c__BLDG012.jpg (mode 1) A
        il.set_photo_issues(self.path, "a__BLDG007.jpg", "2", [("A", "joints on the left"), ("B", "cornice")])
        il.set_photo_issues(self.path, "b.jpg", "1", [("C", "rubble")])
        il.set_photo_issues(self.path, "c__BLDG012.jpg", "1", [("A", "joints everywhere")])
        il.set_row_status(self.path, ["1"], il.DONE)
        il.set_row_status(self.path, ["3"], il.IN_PROGRESS)

    def numbers(self, rows):
        return [r["N"] for r in rows]


class TestFilterRows(_Data):

    def rows(self):
        return il.read_issues(self.path)

    def test_no_criteria_keeps_everything(self):
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {})), ["1", "2", "3", "4"])
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"category": "", "group": "  "})),
                         ["1", "2", "3", "4"])

    def test_category(self):
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"category": "A"})), ["1", "4"])

    def test_group(self):
        self.assertEqual(il.group_of({"image": "a__BLDG007.jpg"}), "BLDG007")
        self.assertEqual(il.group_of({"image": "x__bldg7.jpg"}), "BLDG007")
        self.assertEqual(il.group_of({"image": "b.jpg"}), il.NO_GROUP)
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"group": "BLDG007"})), ["1", "2"])
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"group": il.NO_GROUP})), ["3"])

    def test_problem_is_a_case_insensitive_piece_of_text(self):
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"problem": "JOINTS"})), ["1", "4"])
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"problem": "cornice"})), ["2"])

    def test_problem_matches_the_italian_note_too(self):
        rows = self.rows()
        rows[1]["problem_it"] = "cornicione sporgente"
        self.assertEqual(self.numbers(il.filter_rows(rows, {"problem": "sporgente"})), ["2"])

    def test_mode_destination_status(self):
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"mode": "1"})), ["3", "4"])
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"destination": il.NO_DESTINATION})),
                         ["1", "2", "3", "4"])
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"status": il.DONE})), ["1"])
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"status": il.IN_PROGRESS})), ["3"])
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"status": il.TODO})), ["2", "4"])

    def test_criteria_are_combined(self):
        self.assertEqual(self.numbers(il.filter_rows(self.rows(), {"category": "A", "mode": "1"})), ["4"])
        self.assertEqual(il.filter_rows(self.rows(), {"category": "B", "mode": "1"}), [])

    def test_choices(self):
        choices = il.filter_choices(self.rows())
        self.assertEqual(choices["category"], ["A", "B", "C"])
        self.assertEqual(choices["group"], ["BLDG007", "BLDG012", il.NO_GROUP])
        self.assertEqual(choices["mode"], ["1", "2"])
        self.assertNotIn("problem", choices)


class _Panel(_Data):

    def _panel(self):
        app = make_app()
        app.cfg.SCRIPT_DIR = self.dir
        app._toggle_issue_log_view = lambda: None
        panel = gm.IssueLogPanel(fake_tkinter.Tk(), app)
        panel.refresh()
        return panel

    def shown(self, panel):
        return [panel.tree.item(i)["values"][0] for i in panel.tree.get_children()]

    def pick(self, panel, field, text):
        box = panel._filter_boxes[field]
        box.pick(box.kw["values"].index(text))


class TestPanel(_Panel):

    def test_button_toggles_the_bar(self):
        panel = self._panel()
        self.assertEqual(panel.filter_button.kw["text"], "▾ Filter")
        self.assertTrue(panel.toggle_filter_bar())
        self.assertFalse(panel.toggle_filter_bar())

    def test_boxes_offer_all_and_the_values(self):
        panel = self._panel()
        self.assertEqual(panel._filter_boxes["category"].kw["values"], ["All", "A", "B", "C"])
        self.assertEqual(panel._filter_boxes["group"].kw["values"], ["All", "BLDG007", "BLDG012", "(no group)"])
        self.assertEqual(panel._filter_boxes["status"].kw["values"], ["All", "to do", "in progress", "done"])
        self.assertEqual(panel._filter_boxes["category"].get(), "All")

    def test_pick_a_category(self):
        panel = self._panel()
        self.pick(panel, "category", "A")
        self.assertEqual(self.shown(panel), ["1", "4"])
        self.assertEqual(panel.filter_button.kw["text"], "▾ Filter (1)")
        self.assertIn("2 of 4", panel.status.kw["text"])
        self.assertIn("4 problem(s)", panel.summary.kw["text"], "the counts are of the whole list")

    def test_group_and_status_combined(self):
        panel = self._panel()
        self.pick(panel, "group", "BLDG007")
        self.pick(panel, "status", "to do")
        self.assertEqual(self.shown(panel), ["2"])
        self.assertEqual(panel.filter_button.kw["text"], "▾ Filter (2)")

    def test_problem_text(self):
        panel = self._panel()
        box = panel._filter_boxes["problem"]
        box.insert(0, "rubble")
        box._bindings["<KeyRelease>"](None)
        self.assertEqual(self.shown(panel), ["3"])

    def test_no_match(self):
        panel = self._panel()
        self.pick(panel, "category", "B")
        self.pick(panel, "mode", "1")
        self.assertEqual(self.shown(panel), [])
        self.assertIn("0 of 4", panel.status.kw["text"])

    def test_clear_filter(self):
        panel = self._panel()
        self.pick(panel, "category", "A")
        panel._filter_boxes["problem"].insert(0, "joints")
        panel.clear_filter()
        self.assertEqual(self.shown(panel), ["1", "2", "3", "4"])
        self.assertEqual(panel.filter_button.kw["text"], "▾ Filter")
        self.assertEqual(panel._filter_boxes["category"].get(), "All")
        self.assertEqual(panel._filter_boxes["problem"].get(), "")

    def test_filter_survives_a_refresh_and_a_marking(self):
        panel = self._panel()
        self.pick(panel, "category", "A")
        items = panel.tree.get_children()
        panel.tree.selection_set(items[1])
        panel.mark_selected(True)
        self.assertEqual(self.shown(panel), ["1", "4"])
        self.assertEqual(panel._filter_boxes["category"].get(), "A")

    def test_hide_done_works_with_the_filter(self):
        panel = self._panel()
        self.pick(panel, "category", "A")
        panel.hide_done.set(True)
        panel.refresh()
        self.assertEqual(self.shown(panel), ["4"])

    def test_a_value_that_is_gone_is_dropped(self):
        panel = self._panel()
        self.pick(panel, "category", "C")
        il.delete_issue_rows(self.path, ["3"])
        panel.refresh()
        self.assertEqual(self.shown(panel), ["1", "2", "4"])
        self.assertEqual(panel._filter_boxes["category"].get(), "All")

    def test_italian(self):
        panel = self._panel()
        self.pick(panel, "status", "done")
        with redirect_stdout(io.StringIO()):
            panel.set_language("it")
        self.assertEqual(panel.filter_button.kw["text"], "▾ Filtro (1)")
        self.assertEqual(panel._filter_boxes["status"].get(), "fatto")
        self.assertEqual(panel._filter_boxes["group"].kw["values"][0], "Tutti")
        self.assertEqual(panel._filter_boxes["group"].kw["values"][-1], "(nessun gruppo)")
        self.assertEqual(panel._filter_labels["group"].kw["text"], "Gruppo")
        self.assertEqual(panel.filter_clear_button.kw["text"], "Azzera filtro")
        self.assertEqual(self.shown(panel), ["1"])
        self.assertIn("1 righe su 4", panel.status.kw["text"])


if __name__ == "__main__":
    unittest.main()
