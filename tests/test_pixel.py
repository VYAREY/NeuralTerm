import base64
import io
import re
import unittest

try:
    from PIL import Image
    from neuralterm.pixel import PixelRenderer,PixelLive,kitty_sequence,kitty_delete,gallery_image,dashboard_image
    HAS_PIXEL=True
except ImportError:
    HAS_PIXEL=False

from neuralterm import ProgressBar, PixelCanvas, PROGRESS_STYLES
from neuralterm.demo import GROUPS


@unittest.skipUnless(HAS_PIXEL,'install pixel extra')
class PixelTests(unittest.TestCase):
    def test_native_bars_endpoints(self):
        r=PixelRenderer()
        for style in PROGRESS_STYLES:
            with self.subTest(style=style):
                widget=ProgressBar(style=style)
                a,b,c=(r.progress(widget,p,width=240,height=40,time=.9) for p in (0,64,100))
                self.assertEqual(a.size,(240,40))
                self.assertNotEqual(a.tobytes(),b.tobytes())
                self.assertNotEqual(b.tobytes(),c.tobytes())

    def test_all_gallery_categories_and_narrow_width(self):
        for cat,styles in GROUPS.items():
            with self.subTest(category=cat):
                im=gallery_image(cat,styles,'curated',.64,.8,width=760)
                self.assertEqual(im.width,760);self.assertGreater(im.height,100)
                self.assertGreater(len(im.getcolors(16777216)),5)
                self.assertEqual(gallery_image(cat,styles[:1],'ice',.64,0,width=320).width,320)
        self.assertEqual(dashboard_image('ice',.64,0,320).size,(320,390))

    def test_exact_rgb_dots(self):
        canvas=PixelCanvas(1,1);canvas.set(0,0,(255,0,0));canvas.set(1,0,(0,255,0))
        image=PixelRenderer().dots(canvas.frame(),width=20,height=40)
        colors = {color for _, color in image.getcolors(800)}
        self.assertIn((255,0,0), colors)
        self.assertIn((0,255,0), colors)

    def test_protocol_chunking_roundtrip(self):
        im=gallery_image('bars',GROUPS['bars'],'curated',.64,0,width=760)
        seq=kitty_sequence(im,image_id=70,columns=80,rows=40)
        parts=re.findall(r'\x1b_G([^;]*);([^\x1b]*)\x1b\\',seq)
        self.assertGreater(len(parts),1);self.assertTrue(all(len(p[1])<=4096 for p in parts))
        self.assertIn('a=T,f=100',parts[0][0]);self.assertIn('i=70',parts[0][0]);self.assertIn('C=1',parts[0][0])
        self.assertTrue(all(p[0]=='m=1' for p in parts[1:-1]));self.assertEqual(parts[-1][0],'m=0')
        decoded=Image.open(io.BytesIO(base64.b64decode(''.join(p[1] for p in parts))))
        self.assertEqual(decoded.tobytes(),im.tobytes())

    def test_live_cleanup_on_error(self):
        class TTY(io.StringIO):
            def isatty(self):return True
        out=TTY()
        with self.assertRaises(RuntimeError):
            with PixelLive(stream=out,protocol="kitty",columns=20,rows=3) as live:
                live.update(Image.new('RGB',(100,50),'red'))
                live.update(Image.new('RGB',(100,50),'blue'))
                raise RuntimeError('simulated exception')
        self.assertIn('\x1b[?1049h',out.getvalue());self.assertIn('\x1b[?1049l',out.getvalue())
        self.assertIn(kitty_delete(live.image_id),out.getvalue())


if __name__=='__main__':unittest.main()
