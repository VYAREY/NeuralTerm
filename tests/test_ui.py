import io
import os
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from unittest.mock import patch

import neuralterm
from neuralterm import ui

GRAPHICS = bool(find_spec("PIL") and find_spec("matplotlib"))


class Terminal(io.StringIO):
    def isatty(self):
        return True


@patch.dict(os.environ, {"WT_SESSION": "test", "COLUMNS": "88", "LINES": "20"}, clear=True)
class PublicAPITests(unittest.TestCase):
    def test_terminal_ignores_inline_image_capabilities(self):
        out = Terminal()
        with patch.dict("sys.modules", {"PIL": None, "matplotlib": None, "tkinter": None}):
            with ui.terminal(epochs=1, batches=2, stream=out) as run:
                run.update(loss=.6, accuracy=.8)
                run.update(loss=.4, accuracy=.9)
                self.assertEqual(run.mode, "unicode")
        for label in ["TERMINAL", "BATCH", "LOSS", "ACCURACY", "100.0%"]:
            self.assertIn(label, out.getvalue())
        for seq in ["\x1bP", "\x1b_G", "\x1b[?1049h"]:
            self.assertNotIn(seq, out.getvalue())

    def test_public_shortcuts(self):
        self.assertIs(neuralterm.terminal, ui.terminal)
        self.assertIs(neuralterm.graphics, ui.graphics)
        with ui.dashboard(epochs=1, batches=1, stream=Terminal()) as run:
            self.assertEqual(run.mode, "unicode")
            run.update(loss=.4)

    def test_unavailable_graphics_is_explicit(self):
        stderr = io.StringIO()
        with patch.dict("sys.modules", {"neuralterm._graphics": None}), redirect_stderr(stderr):
            with ui.graphics(epochs=1, batches=1, stream=Terminal()) as run:
                self.assertEqual(run.mode, "unicode")
                run.update(loss=.6)
        self.assertIn("Using terminal", stderr.getvalue())

    def test_custom_colors(self):
        run = ui.terminal(epochs=1, batches=5, batch_theme="ice", loss_theme="rose",
                          accuracy_theme="gold", theme="mint")
        self.assertEqual(run.chart.theme, neuralterm.PALETTES["rose"])
        self.assertEqual(run.acc_colors, neuralterm.PALETTES["gold"])
        self.assertEqual(run.matrix.theme, neuralterm.PALETTES["ice"])
        self.assertEqual(run.bar.theme, neuralterm.PALETTES["mint"])
        with self.assertRaises(RuntimeError):
            run.snapshot()

    @unittest.skipUnless(GRAPHICS, "graphics extra required")
    def test_headless_snapshot(self):
        with ui.terminal(epochs=1, batches=1, stream=io.StringIO()) as run:
            run.update(loss=.5, accuracy=.8)
        self.assertEqual(run.snapshot().size, (760, 320))

    @unittest.skipUnless(GRAPHICS and find_spec("tkinter"), "graphics extra and Tk required")
    def test_window_then_terminal(self):
        with patch("neuralterm.preview_window.TrainingWindow") as window:
            win = window.return_value
            win.closed = False
            with ui.dashboard(epochs=1, batches=2, renderer="graphics", stream=Terminal()) as run:
                run.update(loss=.9, accuracy=.8)
                self.assertEqual(run.mode, "window")
                self.assertEqual(win.update.call_args.args[0].size, (760, 320))
                run.set_renderer("terminal")
                run.update(loss=.2, accuracy=.9)
                self.assertEqual(list(run.history), [.9, .2])
            win.close.assert_called_once()


@unittest.skipUnless(os.getenv("NEURALTERM_GUI_TEST") == "1", "requires a desktop")
class DesktopTest(unittest.TestCase):
    def test_real_window(self):
        with ui.graphics(epochs=1, batches=2, stream=io.StringIO()) as run:
            self.assertEqual(run.mode, "window")
            run.update(loss=.5, accuracy=.65)
            window = run._window
            self.assertTrue(window.root.winfo_ismapped())
            self.assertEqual(window.label.image.width(), 760)
            window.root.after(0, window.close)
            run.update(loss=.25, accuracy=.75)
            self.assertTrue(window.closed)
            self.assertEqual(run.mode, "plain")
