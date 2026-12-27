"""Composable terminal widgets. All displayed measurements come from caller input."""
from __future__ import annotations

import math
from collections.abc import Sequence
from .core import (RGB, DIM, Cell, Frame, Palette, PixelCanvas, palette, clamp,
                   blend, dither, noise, finite, beside)

PROGRESS_STYLES = ('solid_block', 'dither_edge', 'vertical_scan', 'dot_gradient',
    'ion_bands', 'silk_threads', 'checker_bloom', 'grain_front', 'liquid_edge',
    'signal_pulse', 'led_bank', 'terminal_blocks', 'diamond_chain', 'twin_rail',
    'phosphor_trace', 'binary_stream', 'braille_tide', 'packet_flow', 'spectrum',
    'hatching', 'dotted_ruler', 'mosaic', 'falling_bits', 'orbit_rail')
BATCH_STYLES = ('raster', 'serpentine', 'column_scan', 'spiral', 'radial_bloom',
    'diagonal_sweep', 'shuffled', 'heat_cells', 'braille_blocks', 'led_matrix')
SPINNER_STYLES = ('orbit', 'helix', 'scanner', 'rain', 'core', 'ripple', 'spark',
    'cascade', 'equalizer', 'serpent', 'lattice', 'quads', 'breathing', 'glyph',
    'crosshair', 'trident', 'comet', 'tide', 'packet', 'clock', 'cell_bloom',
    'flux', 'heartbeat', 'steps')
CHART_STYLES = ('dither_area', 'pixel_skyline', 'phosphor_line', 'dual_trace',
    'stacked_bands', 'dot_histogram', 'scatter_field', 'stair_plot', 'waveform', 'dot_columns')
FIELD_STYLES = ('layer_heatmap', 'attention_matrix', 'weight_distribution',
    'latent_field', 'feature_planes', 'layer_flow')


def _style(style: str, available: tuple[str, ...]) -> str:
    key = style.lower().replace('-', '_').replace(' ', '_')
    if key not in available:
        raise ValueError(f'unknown style {style!r}; choose from {", ".join(available)}')
    return key


def _progress(done: float, total: float) -> float:
    if not math.isfinite(done) or not math.isfinite(total) or total <= 0 or not 0 <= done <= total:
        raise ValueError('require finite 0 <= completed <= total and total > 0')
    return done / total


class ProgressBar:
    def __init__(self, total: float = 100, *, style: str = 'dither_edge', width: int = 36,
                 height: int = 2, theme: str | Palette = 'ice', show_percent: bool = True):
        self.style = _style(style, PROGRESS_STYLES)
        self.total = total
        _progress(0, total)
        self.width, self.height, self.theme = width, height, palette(theme)
        self.show_percent = show_percent
        PixelCanvas(width, height)

    def render(self, completed: float, *, time: float = 0) -> Frame:
        p = _progress(completed, self.total)
        s, c = self.style, self.theme
        if s in ('solid_block', 'terminal_blocks', 'led_bank', 'diamond_chain', 'spectrum',
                 'binary_stream', 'dotted_ruler', 'orbit_rail', 'phosphor_trace', 'vertical_scan'):
            chars = {'solid_block': ('█', '░'), 'terminal_blocks': ('■', '□'),
                     'led_bank': ('●', '○'), 'diamond_chain': ('◆', '◇'), 'spectrum': ('█', '░'),
                     'binary_stream': ('1', '·'), 'dotted_ruler': ('━', '┄'), 'orbit_rail': ('●', '○'),
                     'phosphor_trace': ('▌', '┆'), 'vertical_scan': ('┃', '┆')}
            on, off = chars[s]
            row = []
            for x in range(self.width):
                f = x / max(1, self.width - 1)
                active = (x + .5) / self.width <= p
                ch = on if active else off
                color = blend(c.mid, c.high, f) if active else DIM
                if s == 'spectrum' and active:
                    color = blend(c.low, c.high, f / max(p, .001))
                if s == 'binary_stream' and active:
                    ch = '1' if noise(x, 0, int(time * 4)) > .5 else '0'
                if s == 'dotted_ruler':
                    ch = ('╋' if active else '┼') if x % 5 == 0 else ch
                if s == 'orbit_rail' and x % 2:
                    ch = '─'
                if s == 'phosphor_trace' and active:
                    color = blend(c.low, c.high, .2 + .8 * (.5 + .5 * math.cos(time * 4 - x * .28)) ** 4)
                if s == 'solid_block':
                    fraction=clamp(p*self.width-x)
                    ch=' ▏▎▍▌▋▊▉█'[round(fraction*8)] if fraction>0 else off
                    color=c.high if fraction>0 else DIM
                row.append(Cell(ch, color))
            result = Frame((tuple(row),))
        else:
            canvas = PixelCanvas(self.width, self.height)
            W, H = canvas.width, canvas.height
            edge = p * W
            for y in range(H):
                for x in range(W):
                    distance = edge - x - .5
                    filled = distance >= 0
                    f = x / max(edge, 1)
                    level = clamp(.18 + .82 * f)
                    color = blend(c.mid, c.high, level)
                    wiggle = min(W * .07, edge, W - edge)
                    if s == 'dither_edge':
                        filled = dither(x, y, .5 + distance / 7)
                    elif s == 'dot_gradient':
                        filled = filled and dither(x, y, .25 + .75 * f)
                    elif s in ('ion_bands', 'silk_threads', 'liquid_edge', 'twin_rail'):
                        frequency = {'ion_bands': 1.4, 'silk_threads': 2.8, 'liquid_edge': .7, 'twin_rail': .5}[s]
                        filled = x + .5 < edge + wiggle * math.sin(y * frequency + time * 2)
                        if s == 'twin_rail' and y == H//2:
                            filled = False
                        if s == 'ion_bands' and y % 3 == 2:
                            filled = False
                        color = blend(c.low, c.high, clamp(f) ** 2)
                    elif s == 'checker_bloom':
                        filled = filled and (x//2+y//2) % 2 == 0
                    elif s == 'grain_front':
                        filled = noise(x, y, int(time * 5)) < clamp(.5 + distance / 10)
                    elif s == 'signal_pulse':
                        amplitude = H * (.18 + .78 * abs(math.sin(x * .22 + time * 2)))
                        filled = filled and abs(y-(H-1)/2) < amplitude / 2 and x % 3 != 2
                    elif s == 'braille_tide':
                        filled = filled and dither(x, y, .65 + .3*math.sin(x*.15+y*.6+time*2))
                    elif s == 'packet_flow':
                        filled = filled and x % 8 != 7 and 1 <= y < H-1
                        color = blend(c.mid, c.high, (y % 3)/2)
                    elif s == 'hatching':
                        filled = filled and (x+y) % 4 < 2
                    elif s == 'mosaic':
                        filled = filled and x % 5 != 4 and y % 3 != 2
                        color = blend(c.low, c.high, .35 + .65*y/max(1,H-1))
                    elif s == 'falling_bits':
                        filled = filled and noise(x,y,int(time*3)) < .25 + .7*(1-y/H)
                    if p == 0:
                        filled = False
                    if filled:
                        canvas.set(x, y, color)
                    elif y == H - 1 and x % 2 == 0 and x >= edge:
                        canvas.set(x, y, DIM)
            result = canvas.frame()
        if not self.show_percent:
            return result
        return beside(result, Frame.text(f'{p:6.1%}', c.high), gap=1)


class BatchMatrix:
    def __init__(self, total: int, *, columns: int = 12, style: str = 'raster',
                 theme: str | Palette = 'orchid'):
        if not isinstance(total, int) or not isinstance(columns, int) or not 1 <= total <= 10000 or not 1 <= columns <= 150:
            raise ValueError('total and columns must be positive integers (max 10000/150)')
        self.total, self.columns = total, min(columns, total)
        self.style, self.theme = _style(style, BATCH_STYLES), palette(theme)
        self.rows = math.ceil(total / self.columns)
        self._order = sorted(range(total), key=self._key)

    def _key(self, k: int) -> float:
        x, y = k % self.columns, k // self.columns
        s = self.style
        if s == 'serpentine': return y*self.columns + (self.columns-1-x if y%2 else x)
        if s == 'column_scan': return x*self.rows+y
        if s == 'radial_bloom': return math.hypot((x-(self.columns-1)/2)/1.4, y-(self.rows-1)/2)
        if s == 'diagonal_sweep': return x+y*1.35
        if s == 'shuffled': return noise(x, y)
        if s == 'spiral':
            d = min(x, self.columns-1-x, y, self.rows-1-y)
            r, b = self.columns-1-d, self.rows-1-d
            if y == d: offset = x-d
            elif x == r: offset = r-d+y-d
            elif y == b: offset = r-d+b-d+r-x
            else: offset = 2*(r-d)+b-d+b-y
            return d*(2*self.columns+2*self.rows)+offset
        return k

    def render(self, completed: int, *, values: Sequence[float] | None = None) -> Frame:
        if not isinstance(completed, int):
            raise ValueError('completed must be an integer')
        _progress(completed, self.total)
        vals = finite(values) if values is not None else None
        if vals is not None and len(vals) < completed:
            raise ValueError('values must include each completed batch')
        lo, hi = (min(vals[:completed]), max(vals[:completed])) if vals and completed else (0., 1.)
        rank = {key: i for i, key in enumerate(self._order)}
        rows = []
        c = self.theme
        for y in range(self.rows):
            row = []
            for x in range(self.columns):
                k = y*self.columns+x
                if k >= self.total:
                    row.extend((Cell(), Cell())); continue
                n = rank[k]
                done, current = n < completed, n == completed
                glyph = '■' if done else '·'
                if self.style == 'led_matrix': glyph = '●' if done else '○'
                if self.style == 'braille_blocks': glyph = '⣿' if done else '⠂'
                if current: glyph = '◆'
                color = c.high if current else c.mid if done else DIM
                if self.style == 'heat_cells' and done and vals is not None:
                    color = blend(c.low, c.high, (vals[n] - lo) / (hi - lo or 1))
                row.extend((Cell(glyph,color), Cell()))
            rows.append(tuple(row))
        return Frame(tuple(rows))


class Spinner:
    def __init__(self, style: str = 'orbit', *, width: int = 8, height: int = 2,
                 theme: str | Palette = 'orchid'):
        self.style, self.theme = _style(style, SPINNER_STYLES), palette(theme)
        self.width, self.height = width, height
        PixelCanvas(width, height)

    def render(self, time: float = 0) -> Frame:
        canvas = PixelCanvas(self.width, self.height)
        W, H, s, c = canvas.width, canvas.height, self.style, self.theme
        t = time*2.7 + .7
        for y in range(H):
            for x in range(W):
                dx, dy = (x+.5)/W*8-4, (y+.5)/H*8-4
                r, a = math.hypot(dx,dy), math.atan2(dy,dx)
                v = 0.
                if s == 'orbit': v = max(0,1-((a+t)%(2*math.pi))/4) if abs(r-3)<.7 else 0
                elif s == 'helix': v = 1-min(abs(dy-2.7*math.sin(dx*1.5-t)),abs(dy+2.7*math.sin(dx*1.5-t)))
                elif s == 'scanner': v = 1-abs(dx-(t*3%8-4))/1.2
                elif s == 'rain': v = (1-((y-t*(1+noise(x,0)))%H)/max(1,H/2))*noise(x,1)
                elif s == 'core': v = 1-abs(r-(2+.8*math.sin(t)))
                elif s == 'ripple': v = 1-abs(r-(t%5))/.8
                elif s == 'spark': v = noise(x,y,int(t*4)) if noise(x,y,int(t*4))>.82 else 0
                elif s == 'cascade': v = 1-abs((dx+dy)-(t*4%16-8))/1.2
                elif s == 'equalizer': v = .8 if dy > 3-6*abs(math.sin(dx*1.4+t)) else 0
                elif s == 'serpent': v = 1-((t*W*2-(y*W+(W-1-x if y%2 else x)))%(W*H))/max(3,W)
                elif s == 'lattice': v = .8 if (x+y+int(t))%2==0 and abs(dx)<3 and abs(dy)<3 else 0
                elif s == 'quads': v = 1 if (x//max(1,W//4)+y//max(1,H//2)*4+int(t))%5==0 else 0
                elif s == 'breathing': v = 1 if r<3.6 and dither(x,y,.5+.45*math.sin(t)) else 0
                elif s == 'glyph': v = 1 if noise(x,y,int(t))>.57 and abs(dx)<3 else 0
                elif s == 'crosshair': v = .9 if min(abs(math.sin(a-t)),abs(math.cos(a-t)))*r<.6 else 0
                elif s == 'trident': v = .9 if abs(math.sin((a-t)*1.5))*r<.55 and r<3.5 else 0
                elif s == 'comet': v = (1-((t*3-dx)%9)/2)*max(0,1-abs(dy)/1.7)
                elif s == 'tide': v = 1-abs(dy-2.6*math.sin(dx*1.5-t))
                elif s == 'packet': v = 1 if abs(dx-(t*3%8-4))<1.6 and abs(dy)<2 else 0
                elif s == 'clock': v = 1 if abs(math.sin(a-t))*r<.65 and math.cos(a-t)>0 and r<4 else 0
                elif s == 'cell_bloom': v = 1 if max(abs(dx),abs(dy))<1+2.5*(.5+.5*math.sin(t)) else 0
                elif s == 'flux': v = (1-abs(math.sin(a*2+r-t*2))*2)*max(0,1-r/5)
                elif s == 'heartbeat':
                    u = (dx+4+t*2)%8
                    v = 1-abs(dy-(-3*math.exp(-((u-3.5)/.5)**2)+2*math.exp(-((u-4.5)/.5)**2)))
                elif s == 'steps': v = 1 if dy > 3-((int(dx+4)+int(t*2))%8) else 0
                if v > .12:
                    canvas.set(x,y,blend(c.low,c.high,v))
        return canvas.frame()


class Chart:
    """Draw real sequences; secondary sequences are required for multiseries styles."""
    def __init__(self, *, style: str = 'dither_area', width: int = 44, height: int = 6,
                 theme: str | Palette = 'ice'):
        self.style, self.theme = _style(style, CHART_STYLES), palette(theme)
        self.width,self.height=width,height
        PixelCanvas(width,height)

    def render(self, values: Sequence[float], *, series: Sequence[Sequence[float]] = (), time: float = 0) -> Frame:
        vals=finite(values)
        if not vals:
            return Frame.text('(no samples)', DIM)
        others=[finite(v) for v in series]
        if any(len(v)!=len(vals) for v in others):
            raise ValueError('all series must have the same number of samples')
        s,c=self.style,self.theme
        if s in ('dual_trace','stacked_bands') and not others:
            raise ValueError(f'{s} requires at least one secondary series')
        if s == 'stacked_bands' and any(v<0 for a in [vals,*others] for v in a):
            raise ValueError('stacked bands require nonnegative values')
        if s == 'dot_histogram':
            low,high=min(vals),max(vals); n=min(self.width*2,24); bins=[0.]*n
            for v in vals: bins[min(n-1,int((v-low)/(high-low or 1)*n))]+=1
            vals=bins;others=[]
        allvalues=vals+[x for a in others for x in a]
        if s in ('dither_area','pixel_skyline','dot_histogram','dot_columns','stacked_bands'):
            lo,hi=min(0.,min(allvalues)),max(0.,max(allvalues))
        else:
            lo,hi=min(allvalues),max(allvalues)
        if s=='stacked_bands': hi=max(sum(group) for group in zip(vals,*others))
        if hi==lo: hi=lo+1
        canvas=PixelCanvas(self.width,self.height);W,H=canvas.width,canvas.height
        def y(v): return round((H-1)*(1-clamp((v-lo)/(hi-lo))))
        def sample(a,x):
            if len(a)==1: return a[0]
            f=x/max(1,W-1)*(len(a)-1);i=int(f)
            return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(f-i)
        if s in ('phosphor_line','dual_trace','waveform','stair_plot'):
            for idx,a in enumerate([vals,*others] if s=='dual_trace' else [vals]):
                color=blend(c.mid,c.high,idx/max(1,len(others)))
                for x in range(1,W):
                    ya,yb=y(sample(a,x-1)),y(sample(a,x))
                    if s=='stair_plot':
                        ya=y(a[min(len(a)-1,int((x-1)/max(1,W-1)*(len(a)-1)))]);yb=y(a[min(len(a)-1,int(x/max(1,W-1)*(len(a)-1)))])
                        canvas.line(x-1,ya,x,ya,color);canvas.line(x,ya,x,yb,color)
                    else: canvas.line(x-1,ya,x,yb,color)
        elif s=='scatter_field':
            for i,v in enumerate(vals): canvas.set(round(i/max(1,len(vals)-1)*(W-1)),y(v),c.high)
        elif s=='stacked_bands':
            for x in range(W):
                start=0.
                for i,a in enumerate([vals,*others]):
                    end=start+sample(a,x)
                    for yy in range(y(end),y(start)): canvas.set(x,yy,blend(c.low,c.high,(i+1)/(len(others)+1)))
                    start=end
        else:
            zero=y(0)
            for x in range(W):
                if s in ('pixel_skyline','dot_columns','dot_histogram'):
                    v=vals[min(len(vals)-1,int(x/W*len(vals)))];
                else: v=sample(vals,x)
                top=y(v);a,b=sorted((zero,top))
                for yy in range(a,b+1):
                    f=1-abs(yy-top)/max(1,abs(zero-top));density=.15+.85*f
                    if s=='dither_area' and not dither(x,yy,density): continue
                    if s in ('dot_histogram','dot_columns') and (x%3==2 or yy%2): continue
                    canvas.set(x,yy,blend(c.low,c.high,f))
        return canvas.frame()


class ActivationMap:
    """Render supplied 2D numeric arrays, not hypothetical internal reasoning."""
    def __init__(self, *, style: str = 'layer_heatmap', width: int = 40, height: int = 6,
                 theme: str | Palette = 'mint'):
        self.style,self.theme=_style(style,FIELD_STYLES),palette(theme)
        self.width,self.height=width,height
        PixelCanvas(width,height)

    def render(self, matrix: Sequence[Sequence[float]]) -> Frame:
        rows=[finite(row) for row in matrix]
        if not rows or not rows[0] or any(len(row)!=len(rows[0]) for row in rows):
            raise ValueError('matrix must be nonempty and rectangular')
        s,c=self.style,self.theme;canvas=PixelCanvas(self.width,self.height);W,H=canvas.width,canvas.height
        values=[x for row in rows for x in row];lo,hi=min(values),max(values);maxabs=max(abs(lo),abs(hi)) or 1
        for y in range(H):
            for x in range(W):
                v=rows[min(len(rows)-1,y*len(rows)//H)][min(len(rows[0])-1,x*len(rows[0])//W)]
                a=clamp((v-lo)/(hi-lo)) if hi!=lo else (.5 if hi else 0)
                if s=='weight_distribution':
                    a=abs(v)/maxabs;color=blend(c.low if v<0 else c.mid,c.high,a)
                else: color=blend(c.low,c.high,a)
                if s=='attention_matrix': active=dither(x,y,a)
                elif s=='latent_field': active=dither(x,y,a*a)
                elif s=='feature_planes': active=dither(x,y,a) and x%4!=3
                elif s=='layer_flow': active=dither(x,y,a) and y%3!=2
                else: active=dither(x,y,.1+.9*a) if a>0 else False
                if active: canvas.set(x,y,color)
        return canvas.frame()
