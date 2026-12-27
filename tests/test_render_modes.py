import io
import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from neuralterm import TrainingDashboard


class TTY(io.StringIO):
    def isatty(self):
        return True


@patch.dict(os.environ, {"TERM_PROGRAM":"vscode","COLUMNS":"90","LINES":"10"},clear=True)
class ModeTests(unittest.TestCase):
    def test_short_terminal(self):
        with TrainingDashboard(epochs=5, batches=48, renderer="lite", batch_style="spiral",
                               stream=TTY()) as ui:
            for n in range(24):
                ui.update(loss=1/(n+1),accuracy=n/48)
            f=ui._text(1)
            self.assertLess(f.height,10)
            self.assertEqual(f.plain().count('■'),24)
            for s in ("BATCH","LOSS","ACCURACY","LITE"):
                self.assertIn(s,f.plain())
            self.assertNotEqual(f.rows[0],ui._text(2).rows[0])

    def test_resizing(self):
        with TrainingDashboard(epochs=2, batches=48, renderer="lite", stream=TTY()) as ui:
            ui.update(loss=1,accuracy=.5)
            for w,h in [(32,7),(48,8),(80,9),(80,10),(76,16),(110,23)]:
                os.environ.update(COLUMNS=str(w),LINES=str(h))
                ui._next=0
                ui.update(loss=.5)
                f=ui._text(1)
                self.assertLess(f.height,h)
                self.assertLess(f.width,w)
                self.assertIn('Batch', f.plain())
            self.assertFalse(ui.acc_history)
            self.assertEqual(ui.step,7)

    def test_missing_extra_falls_back(self):
        with patch.dict('sys.modules',{'neuralterm._graphics':None}):
            with TrainingDashboard(epochs=1,batches=48,renderer='ansi',stream=TTY()) as ui:
                self.assertEqual(ui.mode,"unicode")
                ui.update(loss=1)
                self.assertIn("missing",ui._text(1).plain())

    @unittest.skipUnless(find_spec('matplotlib') and find_spec('PIL'),'optional graphics')
    def test_switch_renderer(self):
        term=TTY()
        with TrainingDashboard(epochs=2,batches=48,renderer="lite",protocol="sixel",stream=term) as ui:
            ui.update(loss=.4,accuracy=.8)
            self.assertEqual(ui.set_renderer("ansi"),"ansi")
            self.assertEqual(ui._image(1).size,(712,120))
            ui.update(loss=.3,accuracy=.9)
            self.assertEqual(ui.set_renderer("lite"),"unicode")
            self.assertEqual(ui.step,2)
            self.assertEqual(list(ui.history),[.4,.3])
            self.assertEqual(list(ui.acc_history),[.8,.9])
        self.assertIn('\x1b[?1049l',term.getvalue())
        self.assertIn('Stopped',term.getvalue())

    @unittest.skipUnless(find_spec('matplotlib') and find_spec('PIL'),'optional graphics')
    def test_graphics_layouts(self):
        with TrainingDashboard(epochs=1,batches=48,renderer="ansi",stream=TTY(),
                               bar_style="silk_threads", chart_style="phosphor_line") as ui:
            ui.update(loss=.9)
            ui.update(loss=.8,accuracy=.92)
            ui.update(loss=.7,accuracy=.96)
            for size in [(472,120),(760,150),(610,245),(760,320)]:
                ui._width,ui._height=size
                image=ui._image(.77)
                self.assertEqual(image.size,size)
                self.assertGreater(len(image.getcolors(1000000)),40)

    @unittest.skipUnless(find_spec('matplotlib') and find_spec('PIL'),'optional graphics')
    def test_graphics_works_without_image_protocol(self):
        for protocol in ("auto","ansi"):
            for cols,rows in ((60,10),(90,13),(100,24)):
                with self.subTest(protocol=protocol,cols=cols,rows=rows):
                    os.environ.update(COLUMNS=str(cols), LINES=str(rows))
                    term=TTY()
                    with TrainingDashboard(epochs=1,batches=48,renderer='ansi',
                                           protocol=protocol,stream=term) as ui:
                        ui.update(loss=.5,accuracy=.5)
                        ui.update(loss=.2,accuracy=.8)
                        ui.set_renderer('lite')
                        ui.set_renderer('ansi')
                        frame=ui._live._latest
                        self.assertLess(frame.height,rows)
                        self.assertLess(frame.width,cols)
                        for part in ('BATCH','LOSS','ACC','2/48','80.0%','0.2000','GRAPHICS / ANSI'):
                            self.assertIn(part,frame.plain())
                    s=term.getvalue()
                    self.assertNotIn('\x1bP',s)
                    self.assertNotIn('\x1b_G',s)
                    self.assertNotIn('\x1b[?1049h',s)

    @unittest.skipUnless(find_spec('matplotlib') and find_spec('PIL') and find_spec('tkinter'),'graphics and Tk')
    def test_live_window_without_terminal(self):
        with patch("neuralterm.preview_window.TrainingWindow") as window:
            win=window.return_value
            win.closed=False
            with TrainingDashboard(epochs=1,batches=3,renderer="window",stream=io.StringIO()) as ui:
                ui.update(loss=.4,accuracy=.7)
                self.assertEqual(win.update.call_args.args[0].size,(760,320))
                win.closed=True
                ui._next=0
                ui.update(loss=.3,accuracy=.8)
                self.assertEqual(ui.mode,"plain")
                ui.update(loss=.2,accuracy=.9)
            win.close.assert_called_once()
