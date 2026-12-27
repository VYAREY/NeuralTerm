"""Optional native pixel graphics for image-capable terminals (SIXEL and Kitty).

No browser, server, or screenshots. Images are rendered locally from numeric data.
Install the extra with ``pip install -e '.[pixel]'``.
"""
from __future__ import annotations

import base64
import io
import math
import os
import secrets
import shutil
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .transport import detect_protocol, sixel_sequence, vt_output
from .core import Frame, Palette, PALETTES, blend, clamp, dither, noise, DIM
from .widgets import ProgressBar, BatchMatrix, Chart, Spinner, ActivationMap, _progress

BG = (11, 12, 14)
PANEL = (18, 19, 22)
TRACK = (34, 36, 41)
MUTED = (145, 150, 163)
FG = (232, 234, 239)


def _font(size: int, bold: bool = False):
    for candidate in (('DejaVuSansMono-Bold.ttf' if bold else 'DejaVuSansMono.ttf'),
                      ('consolab.ttf' if bold else 'consola.ttf'), 'Menlo.ttc'):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _rect(draw, x, y, w, h, color):
    if w >= 1 and h >= 1:
        draw.rectangle((round(x), round(y), max(round(x), round(x+w)-1), max(round(y), round(y+h)-1)), fill=color)


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='PNG', compress_level=2)
    return buffer.getvalue()


class PixelRenderer:
    """Produce real RGB images, independently of terminal protocol or font."""
    def progress(self, widget: ProgressBar, completed: float, *, width: int = 384,
                 height: int = 40, time: float = 0) -> Image.Image:
        if width < 24 or height < 8:
            raise ValueError('pixel progress requires width >= 24 and height >= 8')
        p = _progress(completed, widget.total)
        s, c = widget.style, widget.theme
        im = Image.new('RGB', (width, height), BG); draw = ImageDraw.Draw(im)
        W, H = width-8, height-8; X, Y = 4, 4; edge = W*p
        active = lambda x: x < edge
        ramp = lambda x: blend(c.low, c.high, clamp(x/max(1, edge)))
        if s in ('solid_block', 'spectrum'):
            _rect(draw,X,Y,W,H,TRACK)
            for x in range(round(edge)):
                _rect(draw,X+x,Y,1,H,c.high if s=='solid_block' else ramp(x))
            return im
        if s in ('dither_edge','dot_gradient','checker_bloom','grain_front','braille_tide','hatching','falling_bits'):
            step = 5 if s=='checker_bloom' else (3 if s in ('grain_front','dither_edge','falling_bits') else 4)
            for y in range(0,H,step):
                for x in range(0,W,step):
                    d = edge-x-step/2; f = x/max(1,edge); on = d>=0
                    if s=='dither_edge': on=dither(x//step,y//step,.5+d/15)
                    elif s=='grain_front': on=noise(x,y,int(time*8))<clamp(.5+d/24)
                    elif s=='dot_gradient': on=on and dither(x//step,y//step,.25+.75*f)
                    elif s=='checker_bloom': on=on and (x//step+y//step)%2==0
                    elif s=='braille_tide': on=on and dither(x//step,y//step,.68+.28*math.sin(x*.05+y*.2+time*2))
                    elif s=='hatching': on=on and (x//step+y//step)%4<2
                    elif s=='falling_bits': on=on and noise(x,y,int(time*5))<.2+.75*(1-y/H)
                    on=on and p>0
                    color=blend(c.mid,c.high,.2+.8*clamp(f)) if on else TRACK
                    if s in ('dot_gradient','braille_tide'):
                        draw.ellipse((X+x,Y+y,X+x+1,Y+y+1),fill=color)
                    else:
                        _rect(draw,X+x,Y+y,min(step-1,W-x),min(step-1,H-y),color)
            return im
        if s in ('ion_bands','silk_threads','liquid_edge','twin_rail'):
            n = {'ion_bands':6,'silk_threads':max(6,H//2),'liquid_edge':max(6,H//2),'twin_rail':2}[s]
            for row in range(n):
                y0=round(row*H/n);y1=round((row+1)*H/n);rh=max(1,y1-y0-1)
                phase = (row*.87 if s=='liquid_edge' else row*2.7)
                displacement = min(W*.07,edge,W-edge)*math.sin(phase+time*2)
                if s=='twin_rail': displacement *= .35
                end=round(clamp(edge+displacement,0,W));_rect(draw,X,Y+y0,W,rh,TRACK)
                for x in range(end):
                    _rect(draw,X+x,Y+y0,1,rh,blend(c.low,c.high,(x/max(1,end))**1.5))
            return im
        if s=='binary_stream':
            font_size=max(8,H//3);font=_font(font_size); dx=max(5,round(font.getlength('0')))
            for row,y in enumerate(range(0,max(1,H-font_size+1),max(10,font_size))):
                for x in range(0,W-dx+1,dx):
                    on=active(x+dx/2);ch='1' if noise(x,row,int(time*5))>.5 else '0'
                    draw.text((X+x,Y+y),ch,font=font,fill=ramp(x) if on else TRACK,anchor='lt')
            return im
        if s=='dotted_ruler':
            cy=Y+H//2;_rect(draw,X,cy,W,1,TRACK);_rect(draw,X,cy,edge,2,c.mid)
            for j in range(21):
                x=X+round(j*(W-1)/20);hh=H*.75 if j%5==0 else H*.35
                _rect(draw,x,cy-hh/2,1,hh,c.mid if j/20<=p else TRACK)
            if p>0:draw.ellipse((X+edge-3,cy-3,X+edge+3,cy+3),fill=c.high)
            return im
        n={'vertical_scan':76,'signal_pulse':62,'led_bank':24,'terminal_blocks':16,'diamond_chain':24,'phosphor_trace':68,'packet_flow':22,'mosaic':44,'orbit_rail':24}[s]
        for j in range(n):
            x=X+round(j*W/n);nxt=X+round((j+1)*W/n);cell=max(1,nxt-x);on=(j+.5)/n<=p
            color=blend(c.mid,c.high,j/max(1,n-1)) if on else TRACK
            if s=='phosphor_trace' and on: color=blend(c.low,c.high,.23+.77*(.5+.5*math.cos(time*4-j*.26))**4)
            if s in ('led_bank','orbit_rail','diamond_chain'):
                cy=Y+H/2;cx=x+cell/2;r=min(cell*.34,H*.25)
                if s=='orbit_rail':_rect(draw,x,cy,cell,1,color)
                if s=='diamond_chain':draw.polygon([(cx,cy-r),(cx+r,cy),(cx,cy+r),(cx-r,cy)],fill=color)
                else:draw.ellipse((cx-r,cy-r,cx+r,cy+r),fill=color)
            elif s=='signal_pulse':
                h=H*(.22+.78*abs(math.sin(j*.47+time*2)));_rect(draw,x,Y+(H-h)/2,cell-1,h,color)
            elif s=='mosaic':
                for row in range(4):
                    y=Y+round(row*H/4);_rect(draw,x,y,cell-1,round(H/4)-1,blend(c.low,c.high,.35+.65*row/3) if on else TRACK)
            elif s=='packet_flow':
                _rect(draw,x,Y+H*.23,cell-2,H*.54,color)
                if on:_rect(draw,x+1,Y+H*.23+1,max(1,cell-4),2,c.high)
            else:_rect(draw,x,Y+2,max(1,cell-1),H-4,color)
        return im

    def batches(self, widget: BatchMatrix, completed: int, *, width: int=384,
                height: int=108, values=None) -> Image.Image:
        frame=widget.render(completed,values=values)
        im=Image.new('RGB',(width,height),BG);draw=ImageDraw.Draw(im)
        step=min((width-12)/widget.columns,(height-8)/widget.rows)
        ox=(width-widget.columns*step)/2;oy=(height-widget.rows*step)/2
        for y,row in enumerate(frame.rows):
            for x,cell in enumerate(row[::2]):
                if cell.char==' ':continue
                col=TRACK if cell.color==DIM else cell.color or TRACK
                xx=ox+x*step;yy=oy+y*step;gap=max(1,step*.12)
                if widget.style=='led_matrix':
                    draw.ellipse((xx+gap,yy+gap,xx+step-gap,yy+step-gap),fill=col)
                elif widget.style=='braille_blocks':
                    for j in range(2):
                        for k in range(3):
                            _rect(draw,xx+j*step/2+gap,yy+k*step/3+gap,step/2-gap*1.5,step/3-gap*1.5,col)
                else:_rect(draw,xx+gap,yy+gap,step-2*gap,step-2*gap,col)
        return im

    def dots(self, frame: Frame, *, width: int=384, height: int=108, round_dots: bool=False) -> Image.Image:
        """Render exact pre-Braille RGB dots, not a screenshot or glyph approximation."""
        if frame.pixels is None:
            raise ValueError('frame does not contain a dot raster')
        source=frame.pixels;rows=len(source);cols=len(source[0]);im=Image.new('RGB',(width,height),BG)
        draw=ImageDraw.Draw(im);step=min(width/cols,height/rows);ox=(width-cols*step)/2;oy=(height-rows*step)/2
        for y,row in enumerate(source):
            for x,color in enumerate(row):
                if color is None:continue
                xx=ox+x*step;yy=oy+y*step;size=max(1,step*.8)
                if round_dots and step>=3:draw.ellipse((xx,yy,xx+size-1,yy+size-1),fill=color)
                else:_rect(draw,xx,yy,size,size,color)
        return im

    def chart(self, widget: Chart, values, *, series=(), width=384,height=108,time=0):
        # Match the physical image aspect instead of terminal character aspect.
        w=max(4,width//4); h=max(2,height//8)
        dense=Chart(style=widget.style,width=w,height=h,theme=widget.theme)
        return self.dots(dense.render(values,series=series,time=time),width=width,height=height)

    def spinner(self, widget: Spinner, *, width=130,height=58,time=0):
        dense=Spinner(widget.style,width=16,height=4,theme=widget.theme)
        return self.dots(dense.render(time),width=width,height=height)

    def field(self, widget: ActivationMap, matrix, *, width=384,height=108):
        dense=ActivationMap(style=widget.style,width=max(4,width//6),height=max(2,height//12),theme=widget.theme)
        return self.dots(dense.render(matrix),width=width,height=height)


def kitty_sequence(image: Image.Image, *, image_id: int, columns: int, rows: int) -> str:
    """Generate chunked inline PNG commands; no file/clipboard access required."""
    if not 1<=image_id<=2**32-1 or columns<1 or rows<1:raise ValueError('invalid placement')
    payload=base64.b64encode(png_bytes(image)).decode('ascii')
    chunks=[payload[i:i+4096] for i in range(0,len(payload),4096)]
    return ''.join(f'\x1b_G'+(f'a=T,f=100,t=d,q=2,i={image_id},c={columns},r={rows},C=1,' if j==0 else '')+f'm={int(j<len(chunks)-1)};{chunk}\x1b\\' for j,chunk in enumerate(chunks))


def kitty_delete(image_id: int) -> str:
    return f'\x1b_Ga=d,d=I,i={image_id},q=2;\x1b\\'


def _protocol(name):
    if name == 'auto':
        name = detect_protocol()
    if name not in ('kitty', 'sixel'):
        raise ValueError("Unknown terminal. Set protocol='sixel' or protocol='kitty' explicitly.")
    return name


class PixelLive:
    """Fixed-size live region. Switch screens only after the first frame encodes."""
    def __init__(self, *, stream=None, columns: int, rows: int, protocol='auto'):
        self.stream = sys.stdout if stream is None else stream
        if columns < 1 or rows < 1:
            raise ValueError('invalid image dimensions')
        self.columns, self.rows = columns, rows
        self.protocol = _protocol(protocol)
        self.image_id = secrets.randbelow(2**30)+1
        self._active = self._shown = False

    def __enter__(self):
        if not self.stream.isatty():
            raise RuntimeError('pixel mode requires an image-capable TTY')
        if self._active:
            raise RuntimeError('PixelLive is already active')
        self._vt = vt_output(self.stream)
        self._vt.__enter__()
        self._active = True
        self._shown = False
        return self

    def update(self, image: Image.Image, *, status: str | None = None):
        if not self._active:
            raise RuntimeError('use PixelLive as a context manager')
        if self.protocol == 'sixel':
            payload = sixel_sequence(image)
        else:
            payload = (kitty_delete(self.image_id) if self._shown else '') + kitty_sequence(
                image, image_id=self.image_id, columns=self.columns, rows=self.rows)
        if not self._shown:
            self._shown = True
            self.stream.write('\x1b[?1049h\x1b[?25l')
            if status is None:
                status = '[' + self.protocol.upper() + '] Ctrl+C | blank? --renderer window'
        if status is not None:
            clean = ''.join(c for c in status if c.isprintable())
            self.stream.write('\x1b[H\x1b[2K' + clean)
        self.stream.write('\x1b[2;1H' + payload)
        self.stream.flush()

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._shown:
                stop = '\x1b\\' if exc_type else ''
                delete = kitty_delete(self.image_id) if self.protocol == 'kitty' else ''
                self.stream.write(stop + delete + '\x1b[?1049l\x1b[?25h\x1b[0m')
                self.stream.flush()
        finally:
            self._active = False
            self._vt.__exit__(exc_type, exc, tb)
        return False


def show_image(image: Image.Image, *, columns: int, rows: int, stream=None, protocol='auto'):
    """SIXEL advances the cursor itself. Only Kitty needs reserved lines."""
    stream = sys.stdout if stream is None else stream
    if not stream.isatty():
        raise RuntimeError('pixel mode requires a TTY; use --preview')
    if _protocol(protocol) == 'sixel':
        payload = '\r' + sixel_sequence(image) + '\n'
    else:
        iid = secrets.randbelow(2**30)+1
        payload = ('\r' + '\n'*rows + f'\x1b[{rows}F' +
                   kitty_sequence(image,image_id=iid,columns=columns,rows=rows) +
                   f'\x1b[{rows}E')
    with vt_output(stream):
        stream.write(payload)
        stream.flush()


def _card(draw, image, title, caption, value, graphic, x,y,w,h):
    draw.rounded_rectangle((x,y,x+w-1,y+h-1),radius=6,fill=PANEL,outline=(42,44,50),width=1)
    font=_font(13,True);small=_font(11)
    draw.text((x+12,y+11),title,font=font,fill=FG,anchor='lt')
    image.paste(graphic,(x+12,y+35))
    draw.text((x+12,y+h-18),caption,font=small,fill=MUTED,anchor='lt')
    draw.text((x+w-12,y+h-18),value,font=small,fill=FG,anchor='rt')


def gallery_image(category: str, styles, theme: str, p: float, t: float, *, width=760, page=1, pages=1):
    from .demo import sample_loss,sample_field
    palette_names=tuple(PALETTES);renderer=PixelRenderer();cols=2 if width>=520 else 1
    if category=='spinners':cols=4 if width>=640 else 2
    gap=8;pad=12;cw=(width-pad*2-gap*(cols-1))//cols
    gh=40 if category=='bars' else 58 if category=='spinners' else 94
    ch=gh+65;rows=math.ceil(len(styles)/cols);height=48+rows*ch+max(0,rows-1)*gap+pad
    im=Image.new('RGB',(width,height),BG);draw=ImageDraw.Draw(im)
    draw.text((pad,10),'neural/term  /  '+category.upper(),font=_font(17,True),fill=FG,anchor='lt')
    draw.text((width-pad,13),f'{page}/{pages}   ·   DEMO',font=_font(11),fill=MUTED,anchor='rt')
    for i,style in enumerate(styles):
        color=palette_names[i%len(palette_names)] if theme=='curated' else theme
        gw=cw-24;x=pad+(i%cols)*(cw+gap);y=48+(i//cols)*(ch+gap)
        if category=='bars':graphic=renderer.progress(ProgressBar(style=style,theme=color),p*100,width=gw,height=gh,time=t);caption='progress';value=f'{p:.0%}'
        elif category=='batches':
            done=round(p*96);graphic=renderer.batches(BatchMatrix(96,columns=12,style=style,theme=color),done,width=gw,height=gh,values=sample_loss(96));caption='batches';value=f'{done}/96'
        elif category=='spinners':graphic=renderer.spinner(Spinner(style,theme=color),width=gw,height=gh,time=t+i*.19);caption='process';value=''
        elif category=='charts':
            vals=sample_loss();series=[]
            if style=='dual_trace':series=[[v+.14+.025*math.cos(j) for j,v in enumerate(vals)]]
            if style=='stacked_bands':series=[[.2+.15*math.sin(j*.27) for j in range(len(vals))]]
            if style=='stair_plot':vals=[.003,.003,.001,.001,.0003,.0003,.0001,.0001]
            graphic=renderer.chart(Chart(style=style,theme=color),vals,series=series,width=gw,height=gh,time=t);caption='sample series';value=f'{len(vals)} pts'
        else:graphic=renderer.field(ActivationMap(style=style,theme=color),sample_field(),width=gw,height=gh);caption='sample tensor';value='20×40'
        _card(draw,im,style,caption,value,graphic,x,y,cw,ch)
    return im


def dashboard_image(theme: str,p: float,t: float,width: int):
    from .demo import sample_loss
    renderer=PixelRenderer();theme='ice' if theme=='curated' else theme
    pad=12;w=width-24;half=(w-8)//2
    im=Image.new('RGB',(width,390),BG);draw=ImageDraw.Draw(im)
    draw.text((pad,12),'neural/term  /  TRAINING',fill=FG,font=_font(18,True),anchor='lt')
    draw.text((pad,37),'resnet18 · synthetic telemetry',fill=MUTED,font=_font(11),anchor='lt')
    epochs=p*20;done=96 if p==1 else int((epochs%1)*96)
    bar=renderer.progress(ProgressBar(20,style='dither_edge',theme=theme),epochs,width=w-24,height=36,time=t)
    _card(draw,im,'EPOCH PROGRESS','epoch',f'{min(20,int(epochs)+1)}/20  ·  {p:.1%}',bar,pad,60,w,101)
    batch=renderer.batches(BatchMatrix(96,columns=12,style='serpentine',theme='orchid'),done,width=half-24,height=100)
    _card(draw,im,'BATCH MATRIX','batches',f'{done}/96',batch,pad,169,half,165)
    history=sample_loss(max(1,round(p*64)));chart=renderer.chart(Chart(style='dither_area',theme='mint'),history,width=w-half-8-24,height=100)
    _card(draw,im,'TRAIN LOSS','loss',f'{history[-1]:.4f}',chart,pad+half+8,169,w-half-8,165)
    im.paste(renderer.spinner(Spinner('helix',theme=theme),width=90,height=33,time=t),(pad,345))
    draw.text((pad+100,354),'forward / backward',fill=FG,font=_font(12),anchor='lt')
    return im


def run_pixel(args, groups, parser):
    terminal=shutil.get_terminal_size((100,36));cols=max(1,terminal.columns-1)
    window = args.renderer == 'window'
    cw, ch = (8, 15) if args.protocol == 'sixel' else (9, 18)
    width = 760 if window else max(280, min(920, cols*cw))
    maxheight = 600 if window else (terminal.lines-3)*ch
    if args.check:
        from . import __version__
        print(f'NeuralTerm {__version__} / {args.protocol.upper()} - expect cyan, violet and green. If missing, use --renderer window.', flush=True)
        im = Image.new('RGB',(180,30),BG)
        for i, color in enumerate(('#62c8ff','#a483ff','#84f6bb')):
            im.paste(color,(i*60,0,i*60+58,30))
        show_image(im,columns=20,rows=2,protocol=args.protocol)
        return
    if args.preview:
        width=760
        styles=() if args.category=='dashboard' else ((args.style,) if args.style else groups[args.category])
        im=dashboard_image(args.theme,args.progress/100,0,width) if args.category=='dashboard' else gallery_image(args.category,styles,args.theme,args.progress/100,0,width=width)
        im.save(args.preview);print(f'Saved {args.preview}');return
    if not window and (terminal.columns<40 or terminal.lines<12):parser.error('enlarge terminal before running pixel mode')
    if args.category=='dashboard':
        styles=();pages=1
    else:
        styles=(args.style,) if args.style else groups[args.category]
        gridcols=(4 if width>=640 else 2) if args.category=='spinners' else (2 if width>=520 else 1)
        gh=40 if args.category=='bars' else 58 if args.category=='spinners' else 94
        perpage=max(1,(maxheight-60)//(gh+73))*gridcols
        pages=math.ceil(len(styles)/perpage)
        if not 1<=args.page<=pages:parser.error(f'page must be 1..{pages}')
        styles=styles[(args.page-1)*perpage:args.page*perpage]
    if args.category=='dashboard' and args.page!=1:parser.error('dashboard has one page')
    def render(p,t):
        if args.category == 'dashboard':
            frame = dashboard_image(args.theme,p,t,width)
        else:
            frame = gallery_image(args.category,styles,args.theme,p,t,width=width,page=args.page,pages=pages)
        if not window and frame.height > maxheight:
            frame.thumbnail((width, maxheight), Image.Resampling.LANCZOS)
        return frame

    if window:
        from .preview_window import show_window
        return show_window(render, args, parser)
    im = render(args.progress/100,0)
    placement = dict(columns=min(cols, math.ceil(im.width/cw)), rows=math.ceil(im.height/ch),
                     protocol=args.protocol)
    if args.animate:
        try:
            with PixelLive(**placement) as live:
                start = time.monotonic()
                live.update(im)
                while time.monotonic()-start < args.seconds:
                    time.sleep(.075)
                    t = min(args.seconds, time.monotonic()-start)
                    p = (args.progress/100+t*.07*args.speed)%1
                    im = render(p,t*args.speed)
                    live.update(im)
        except KeyboardInterrupt:
            return
    print(f'[{args.protocol.upper()}] If blank, try --renderer window', flush=True)
    show_image(im, **placement)
