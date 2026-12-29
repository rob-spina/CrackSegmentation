"""test_v2100_typed_text.py

Headless test for 2.10.0: the text typed in the Problem box of the filter of Issues is not a command of the program.

Run with:  python3 -m unittest test_v2100_typed_text -v
"""
import unittest
from unittest import mock

import test_gui_panel_wiring as wiring


class TypedTextCase(unittest.TestCase):

    def setUp(self):
        self.app = wiring.make_app(self)
        self.app._pending_keys.clear()
        self.box = self.app._issue_panel._filter_boxes["problem"]

    def press(self, widget, char):
        self.app._on_keypress(mock.Mock(widget=widget, keysym=char, char=char, state=0))

    def test_text_in_the_box_is_not_a_command(self):
        for char in "sxu5":
            self.press(self.box, char)
        self.assertEqual(self.app._pending_keys, [])
        self.press(self.app._canvas.canvas, "x")
        self.assertEqual(self.app._pending_keys, [ord("x")])

    def test_keys_are_commands_again_when_the_table_is_closed(self):
        self.app._issue_panel_visible = True
        with mock.patch.object(self.app._canvas.canvas, "focus_set", create=True) as focus:
            self.app._hide_issue_panel()
        focus.assert_called_once()


if __name__ == "__main__":
    unittest.main()
