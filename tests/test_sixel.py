import io
import os
import unittest
from unittest.mock import patch
from neuralterm.demo import main
from neuralterm.transport import detect_protocol, sixel_sequence

try:
    from PIL import Image
except ImportError:
    Image = None


class TTY(io.StringIO):
    def isatty(self):
        return True


class RoutingTests(unittest.TestCase):
    def test_terminal_selection(self):
        self.assertEqual(detect_protocol({'WT_SESSION':'test'}), 'sixel')
        self.assertEqual(detect_protocol({'TERM':'xterm-kitty'}), 'kitty')
        self.assertIsNone(detect_protocol({'TMUX':'yes','WT_SESSION':'test'}))
        self.assertIsNone(detect_protocol({}))

    def test_safe_redirect(self):
        with patch('sys.stdout', io.StringIO()) as out, patch('sys.stderr',io.StringIO()):
            main(['dashboard','--renderer','pixel','--protocol','sixel','--animate'])
            self.assertIn('TRAINING',out.getvalue())
            self.assertNotIn('\x1b',out.getvalue())

    def test_unknown_terminal(self):
        with patch.dict(os.environ,{},clear=True), patch('sys.stdout',TTY()) as out:
            main(['--check'])
            self.assertIn('--renderer window',out.getvalue())
            self.assertNotIn('\x1b',out.getvalue())


@unittest.skipIf(Image is None,'install pixel extra')
class SixelTests(unittest.TestCase):
    def test_runs_and_last_row(self):
        seq=sixel_sequence(Image.new('RGB',(8,7),'red'))
        self.assertIn('!8~-#0!8@',seq)
        self.assertIn('#0;2;100;0;0',seq)
        self.assertTrue(seq.endswith('\x1b\\'))

    def test_visual_check(self):
        with patch.dict(os.environ,{'WT_SESSION':'test'},clear=True), patch('sys.stdout',TTY()) as out:
            main(['--check'])
            s=out.getvalue()
            self.assertIn('SIXEL',s)
            self.assertIn('\x1bP0;0;0q"1;1;180;30',s)
            self.assertNotIn('\x1b[?1049h',s)

    def test_windows_gallery_does_not_reserve_blank_lines(self):
        with patch.dict(os.environ,{'WT_SESSION':'test'},clear=True), patch('sys.stdout',TTY()) as out:
            main(['bars','--renderer','pixel'])
            s=out.getvalue()
            self.assertIn('\x1bP0;0;0q',s)
            self.assertNotIn('\n\n',s)
            self.assertNotIn('\x1b_G',s)

    def test_live_cleanup(self):
        from neuralterm.pixel import PixelLive
        out=TTY()
        with self.assertRaises(KeyboardInterrupt):
            with PixelLive(stream=out, columns=20, rows=2,protocol='sixel') as live:
                for color in ('red','blue'):
                    live.update(Image.new('RGB',(20,12),color))
                raise KeyboardInterrupt
        s=out.getvalue()
        self.assertEqual(s.count('\x1b[2;1H\x1bP'),2)
        self.assertNotIn('\x1b_G',s)
        self.assertIn('\x1b[?1049l\x1b[?25h',s)

    def test_window_route(self):
        with patch('neuralterm.preview_window.show_window') as show:
            main(['dashboard','--renderer','window','--animate'])
            render=show.call_args.args[0]
            self.assertEqual(render(.3,0).size,(760,390))
            self.assertNotEqual(render(.3,0).tobytes(),render(.6,1).tobytes())
