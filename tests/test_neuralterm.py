import io
import math
import os
import unittest
from unittest.mock import patch

from neuralterm import *
from neuralterm.core import Cell, DIM


class CoreTests(unittest.TestCase):
    def test_braille_mapping(self):
        c=PixelCanvas(1,1);c.set(0,0,(255,0,0));c.set(1,3,(0,0,255))
        self.assertEqual(c.frame().plain(),chr(0x2800+1+128))
        self.assertEqual(c.frame().rows[0][0].color,(128,0,128))

    def test_ansi(self):
        f=Frame.text('hello',(1,2,3))
        with patch.dict(os.environ,{},clear=True):
            self.assertIn('\x1b[38;2;1;2;3m',f.ansi())
            self.assertIn('\x1b[38;5;',f.ansi(depth=256))
            self.assertEqual(f.ansi(False),'hello')
        with patch.dict(os.environ,{'NO_COLOR':'1'}): self.assertEqual(f.ansi(),'hello')

    def test_layout(self):
        a,b=Frame.text('a\nb'),Frame.text('123')
        f=beside(a,b,gap=1);self.assertEqual(f.plain(),'a 123\nb    ')
        self.assertEqual(stack(a,b,gap=1).height,4)


class WidgetTests(unittest.TestCase):
    def test_every_bar(self):
        for style in PROGRESS_STYLES:
            with self.subTest(style=style):
                bar=ProgressBar(style=style,width=28,show_percent=False)
                a,b,c=(bar.render(p,time=.7) for p in (0,64,100))
                self.assertEqual(a.width,28);self.assertEqual(b.width,28)
                self.assertNotEqual(a,b);self.assertNotEqual(b,c)
                self.assertFalse(any(cell.color not in (None,DIM) for row in a.rows for cell in row))

    def test_every_batch_style(self):
        for style in BATCH_STYLES:
            with self.subTest(style=style):
                b=BatchMatrix(97,columns=12,style=style)
                f=b.render(64,values=list(range(97)))
                text=f.plain();self.assertEqual(sum(text.count(c) for c in ('■','●','⣿')),64)
                self.assertEqual(text.count('◆'),1)
                self.assertEqual(b.render(97).plain().count('◆'),0)
                self.assertEqual(len(set(b._order)),97)

    def test_every_spinner(self):
        for style in SPINNER_STYLES:
            with self.subTest(style=style):
                s=Spinner(style);frames=[s.render(i*.31).plain() for i in range(12)]
                self.assertGreater(len(set(frames)),1)
                self.assertTrue(any(f.strip() for f in frames))

    def test_every_chart(self):
        values=[math.sin(i/3)+2 for i in range(28)]
        for style in CHART_STYLES:
            with self.subTest(style=style):
                c=Chart(style=style,width=20,height=4)
                f=c.render(values,series=[values] if style in ('dual_trace','stacked_bands') else [])
                self.assertEqual((f.width,f.height),(20,4));self.assertTrue(f.plain().strip())

    def test_every_field(self):
        values=[[math.sin(x*y/4) for x in range(9)] for y in range(5)]
        for style in FIELD_STYLES:
            with self.subTest(style=style):
                f=ActivationMap(style=style,width=20,height=4).render(values)
                self.assertEqual((f.width,f.height),(20,4));self.assertTrue(f.plain().strip())

    def test_validation(self):
        for v in (-1,101,float('nan')):
            with self.assertRaises(ValueError): ProgressBar().render(v)
        with self.assertRaises(ValueError): BatchMatrix(10).render(11)
        with self.assertRaises(ValueError): Chart(style='dual_trace').render([1])
        with self.assertRaises(ValueError): Chart().render([float('inf')])
        with self.assertRaises(ValueError): ActivationMap().render([[1],[1,2]])


class LiveTests(unittest.TestCase):
    def test_pipe_prints_snapshot(self):
        out=io.StringIO()
        with Live(stream=out) as live:
            live.update(Frame.text('first'));live.update(Frame.text('last'))
        self.assertEqual(out.getvalue(),'last\n')

    def test_tty_restores_cursor_and_shrinks(self):
        class FakeTTY(io.StringIO):
            def isatty(self): return True
        out=FakeTTY()
        with patch.dict(os.environ,{'TERM':'xterm'}):
            with self.assertRaises(RuntimeError):
                with Live(stream=out) as live:
                    live.update(Frame.text('a\nb'),force=True)
                    live.update(Frame.text('c'),force=True)
                    raise RuntimeError('test')
        self.assertIn('\x1b[?25l',out.getvalue());self.assertTrue(out.getvalue().endswith('\x1b[0m\x1b[?25h'))


class DemoTests(unittest.TestCase):
    def test_gallery_all_categories(self):
        from neuralterm.demo import GROUPS,gallery,training_dashboard
        for cat,styles in GROUPS.items():
            f=gallery(cat,'curated',.64,.3,width=80)
            self.assertLessEqual(f.width,80)
            self.assertTrue(all(style in f.plain() for style in styles))
        f=training_dashboard('ice',.45,0,width=80)
        self.assertLessEqual(f.width,80);self.assertLessEqual(f.height,22)


if __name__=='__main__': unittest.main()
