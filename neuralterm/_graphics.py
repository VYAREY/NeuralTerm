"""Optional Matplotlib Agg and Pillow renderer. No pyplot or GUI event loop."""
from __future__ import annotations

from functools import lru_cache

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform
from PIL import Image, ImageDraw, ImageFilter

from .core import blend, dither
from .pixel import PixelRenderer, _font, FG, MUTED, BG, PANEL

RULE = (44, 46, 54)
font = lru_cache(maxsize=20)(_font)


def trace(samples, colors, size, style):
    """Render a single series, preserving spikes and the actual last sample."""
    w, h = size
    image = Image.new("RGB", size, PANEL)
    draw = ImageDraw.Draw(image)
    for y in range(5, h-2, max(9,(h-10)//3)):
        for x in range(5,w-2,5):
            draw.point((x,y),fill=(59,62,70))
    low, high = min(samples), max(samples)
    if style == "dither_area":
        low, high = min(0, low), max(0, high)
    count = len(samples)
    pts = [(5+(w-11)*i/max(1,count-1),
            5+(h-11)*((v-low)/(high-low) if high>low else .5))
           for i,v in enumerate(samples)]
    if count > 1:
        if style == "dither_area":
            zero = 5+(h-11)*(-low/(high-low) if high>low else .5)
            mask = Image.new("1",size)
            ImageDraw.Draw(mask).polygon([(x,h-1-y) for x,y in pts] +
                                        [(pts[-1][0],h-1-zero),(5,h-1-zero)],fill=1)
            for x in range(5,w-4,2):
                for y in range(3,h-2,2):
                    density = abs(y-(h-1-zero))/h
                    if mask.getpixel((x,y)) and dither(x//2,y//2,.14+density):
                        draw.point((x,y),fill=blend(colors.low,colors.mid,density))
        agg = RendererAgg(w,h,72)
        gc = agg.new_gc()
        gc.set_joinstyle("round")
        gc.set_linewidth(1.7)
        gc.set_foreground(tuple(v/255 for v in colors.high),isRGBA=False)
        agg.draw_path(gc,Path(pts),IdentityTransform())
        gc.restore()
        rgba = Image.frombytes("RGBA",size,agg.buffer_rgba().tobytes())
        alpha = rgba.getchannel("A")
        image.paste(colors.mid,(0,0,w,h),alpha.filter(ImageFilter.GaussianBlur(2.2)))
        image.paste(rgba,(0,0),alpha)
    x,y = pts[-1]
    y = h-1-y
    draw.ellipse((x-3,y-3,x+3,y+3),fill=colors.high)
    draw.ellipse((x-1,y-1,x+1,y+1),fill=FG)
    return image


def dashboard(ui, elapsed, size=None):
    w, h = size or (ui._width, ui._height)
    compact = h < 245
    out = Image.new("RGB",(w,h),BG)
    draw = ImageDraw.Draw(out)
    art = PixelRenderer()
    accent = ui.colors.high
    def text(x,y,s,color=FG,sz=12,bold=False,right=False):
        draw.text((x,y),s,font=font(sz,bold),fill=color,anchor="rt" if right else "lt")

    def fit(s, space, sz):
        while s and font(sz,True).getlength(s)>space:
            s=s[:-1]
        return s

    gap = 8 if compact else 12
    size = 12 if compact or w<620 else 14
    y = gap
    # Active step and model name are kept outside the graph raster.
    spinner = art.spinner(ui.spinner,width=50,height=18 if compact else 24,time=elapsed)
    out.paste(spinner,(gap,y-2))
    info = f"Epoch {ui.epoch}/{ui.epochs}   {ui.progress:.1%}"
    text(w-gap,y+2,info,accent,size,True,True)
    title = fit(ui.name,w-88-font(size,True).getlength(info),size)
    text(gap+57,y+2,title,FG,size,True)
    y += 21 if compact else 34
    bar_h = 17 if compact else min(39,h//8)
    out.paste(art.progress(ui.bar,ui.step,width=w-2*gap+8,height=bar_h+8,time=elapsed),
              (gap-4,y-4))
    y += bar_h+gap
    end = h-gap if compact else h-42
    header = 23 if compact else 37
    body_h = end-y-header-4
    first = min((w-4*gap)//3,max(132,int(body_h*1.35)+12))
    cols = 2 if ui.accuracy is not None else 1
    rest = (w-first-(cols+2)*gap)//cols

    def panel(x, width, title, value, color, im):
        draw.rounded_rectangle((x,y,x+width-1,end-1),radius=6,fill=PANEL,outline=RULE)
        sy = y+(6 if compact else 12)
        fs = 11 if width<160 else size
        text(x+8,sy,title,MUTED,fs)
        text(x+width-8,sy,value,color,fs,True,True)
        out.paste(im,(x+5,y+header))

    grid = ui._grid(max(3, (body_h-8)//7),max(8,(first-22)//5))
    matrix = art.batches(grid,ui._cells(),values=ui._recent,width=first-10,height=body_h)
    panel(gap,first,"BATCH",f"{ui.batch}/{ui.batches}",ui.matrix.theme.high,matrix)
    x = first+2*gap
    if ui.chart.style in ("phosphor_line","dither_area"):
        loss = trace(ui.history,ui.chart.theme,(rest-10,body_h),ui.chart.style)
    else:
        loss = art.chart(ui.chart,ui.history,width=rest-10,height=body_h)
    panel(x,rest,"LOSS",f"{ui.history[-1]:.4f}",ui.chart.theme.high,loss)
    if cols == 2:
        acc = trace(ui.acc_history,ui.acc_colors,(rest-10,body_h),"dither_area")
        panel(x+rest+gap,rest,"ACC",f"{ui.accuracy:.1%}",ui.acc_colors.high,acc)
    if not compact:
        text(gap,h-27,f"STEP {ui.step}/{ui.total}",FG,12,True)
        text(w-gap,h-27,ui._timing(elapsed),MUTED,12,False,True)
    return out


def _term_graph(values, colors, style, width, height):
    """Sample an Agg line into a 2x4 dot grid per terminal cell."""
    from .core import PixelCanvas
    from .widgets import Chart
    if style not in ("phosphor_line", "dither_area"):
        return Chart(width=width,height=height,theme=colors,style=style).render(values)
    canvas = PixelCanvas(width, height)
    w, h = canvas.width, canvas.height
    # Keep peaks by sampling the highest-contrast trace pixel in each 2x2 tile.
    bitmap = trace(values, colors, (w*2+8,h*2+8),style)
    tiles = bitmap.load()
    for x in range(w):
        for y in range(h):
            col = max((tiles[x*2+4+dx,y*2+4+dy] for dx in (0,1) for dy in (0,1)),
                      key=sum)
            level = sum(col)
            if level > 285:
                canvas.set(x, y, col)
            elif level > 138 and dither(x,y,.19+.45*(1-y/h)):
                canvas.set(x, y, blend(colors.low,colors.mid,.4))
    return canvas.frame()


def terminal_dashboard(ui, elapsed):
    """Draw text labels and chart cells without sending an inline image."""
    from .core import Frame, stack, beside
    from .widgets import ProgressBar, Spinner
    w = min(112, ui.cols-2)
    roomy = ui.rows >= 16
    bar_height = 2 if roomy else 1
    height = min(9, ui.rows-6-bar_height-2*int(roomy))
    # Header, counts, progress, labels, body, footer, cursor.
    accent = ui.colors.high
    def split(title, value, width, color):
        v = value[:width]
        label = title[:max(0,width-len(v)-1)]
        return beside(Frame.text(label.ljust(width-len(v)),MUTED),Frame.text(v,color),gap=0)
    spin = Spinner(ui.spinner.style,theme=ui.spinner.theme,width=7,height=1).render(elapsed)
    head = beside(spin,split(ui.name,"GRAPHICS / ANSI",w-8,accent),gap=1)
    counts = split(f"Epoch {ui.epoch}/{ui.epochs}   Step {ui.step}/{ui.total}",
                   f"{ui.progress:.1%}",w,accent)
    bar = ProgressBar(ui.total,width=w,height=bar_height,style=ui.bar.style,
                      theme=ui.colors,show_percent=False).render(ui.step,time=elapsed)
    grid = ui._grid(height,min(32,w-36))
    mat = grid.render(ui._cells(), values=ui._recent)
    if mat.height > height:
        # Keep all batches visible in very short terminals.
        grid = ui._grid(height,32)
        mat = grid.render(ui._cells(),values=ui._recent)
    if mat.width > w-36:
        mat = Frame(tuple(row[::2] for row in mat.rows))
    mw = max(13,mat.width)
    def panel(title, value, color, body, width):
        label = split(title,value,width,color)
        off = (width-body.width)//2
        pad = (height-body.height)//2
        rows = [()] * pad + list(body.rows)
        rows += [()] * (height-len(rows))
        from .core import Cell
        data = Frame(tuple((Cell(),)*off + r + (Cell(),)*(width-off-len(r)) for r in rows))
        if roomy:
            return stack(label,Frame.text("─"*width,RULE),data)
        return stack(label,data)
    charts = [panel("BATCH",f"{ui.batch}/{ui.batches}",grid.theme.high,mat,mw)]
    gap = 2
    accuracy = ui.accuracy is not None
    remain = w-mw-gap
    lw = (remain-gap)//2 if accuracy else remain
    loss = _term_graph(ui.history,ui.chart.theme,ui.chart.style,lw,height)
    charts.append(panel("LOSS",f"{ui.history[-1]:.4f}",ui.chart.theme.high,loss,lw))
    if accuracy:
        aw = remain-gap-lw
        acc = _term_graph(ui.acc_history,ui.acc_colors,"dither_area",aw,height)
        charts.append(panel("ACC",f"{ui.accuracy:.1%}",ui.acc_colors.high,acc,aw))
    tail = split("Complete" if ui.step == ui.total else "Training",ui._timing(elapsed),w,FG)
    return stack(head,counts,bar,*([Frame.text("")] if roomy else []),
                 beside(*charts,gap=gap),tail)
