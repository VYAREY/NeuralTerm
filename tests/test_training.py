import io
import os
import unittest
from unittest.mock import patch
from importlib.util import find_spec

from neuralterm import TrainingDashboard


class Terminal(io.StringIO):
    def isatty(self):
        return True


class TrainingTests(unittest.TestCase):
    def test_epoch_and_final_step(self):
        out = io.StringIO()
        with TrainingDashboard(epochs=2, batches=48, stream=out) as ui:
            self.assertEqual((ui.matrix.columns,ui.matrix.rows), (8,6))
            for n in range(96):
                ui.update(loss=1/(n+1), accuracy=.87)
                self.assertEqual(ui.epoch, n//48+1)
                self.assertEqual(ui.batch, n%48+1)
                self.assertEqual(ui._cells(), ui.batch)
            with self.assertRaises(ValueError):
                ui.update(loss=0)
        self.assertIn("Done | Epoch 2/2  batch 48/48  loss 0.0104  acc 87.0%  100.0%", out.getvalue())
        self.assertNotIn("\x1b", out.getvalue())

    def test_bad_metrics_do_not_count(self):
        with TrainingDashboard(epochs=1,batches=1,stream=io.StringIO()) as ui:
            for loss, acc in ((float("nan"),None),(.2,17),(.2,-.01)):
                with self.assertRaises(ValueError):
                    ui.update(loss=loss,accuracy=acc)
            self.assertEqual(ui.step,0)
        with self.assertRaises(RuntimeError):
            ui.update(loss=.2)

    def test_bounded_history(self):
        with TrainingDashboard(epochs=1,batches=50000,stream=io.StringIO()) as ui:
            for n in range(50000):
                ui.update(loss=n)
            self.assertEqual(len(ui.history),512)
            self.assertEqual(len(ui._recent),96)
            self.assertEqual(ui.history[-1],49999)

    @patch.dict(os.environ, {'TERM_PROGRAM':'vscode','COLUMNS':'80','LINES':'18'},clear=True)
    def test_vscode_without_settings(self):
        out=Terminal()
        with TrainingDashboard(epochs=1,batches=4,stream=out) as ui:
            self.assertEqual(ui.mode,"unicode")
            ui.update(loss=.8)
            ui.update(loss=.12)
        self.assertIn("Stopped",out.getvalue())
        self.assertIn("\x1b[?25h",out.getvalue())
        self.assertIn('0.1200',out.getvalue())

    @patch.dict(os.environ, {'COLUMNS':'40','LINES':'7'},clear=True)
    def test_small_tty(self):
        out=Terminal()
        with TrainingDashboard(epochs=1,batches=1,stream=out) as ui:
            ui.update(loss=.125)
            self.assertLess(ui._text(.5).height,7)
            self.assertLess(ui._text(.5).width,40)

    @unittest.skipUnless(find_spec('PIL'),'optional pixel renderer')
    @patch.dict(os.environ, {'TERM_PROGRAM':'vscode','COLUMNS':'90','LINES':'26',
                             'NEURALTERM_RENDERER':'pixel'},clear=True)
    def test_vscode_pixel(self):
        out=Terminal()
        with TrainingDashboard(epochs=1,batches=2,stream=out) as ui:
            self.assertEqual(ui.mode,"pixel")
            ui.update(loss=.5)
            ui.update(loss=.125,accuracy=.9)
        s=out.getvalue()
        self.assertIn("batch 2/2  loss 0.1250",s)
        self.assertEqual(s.count("\x1bP0;0;0q"),3)
        self.assertIn("\x1b[?1049l",s)
        self.assertIn("Done",s)

    @patch.dict(os.environ, {'TERM':'xterm','COLUMNS':'80','LINES':'24'},clear=True)
    def test_aborted_loop(self):
        out=Terminal()
        with self.assertRaises(KeyboardInterrupt):
            with TrainingDashboard(epochs=1,batches=48,stream=out) as ui:
                ui.update(loss=1)
                raise KeyboardInterrupt
        self.assertIn("\x1b[?25h",out.getvalue())
        self.assertNotIn("Done",out.getvalue())
