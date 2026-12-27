"""Rebuild the README and gallery figures from NeuralTerm's own renderers."""
import io
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw

from neuralterm import PALETTES, BatchMatrix, Chart, ProgressBar, Spinner, ui
from neuralterm.core import blend
from neuralterm.demo import GROUPS, sample_loss
from neuralterm.pixel import BG, FG, PixelRenderer, _font, gallery_image
from neuralterm._graphics import dashboard

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
MUTED = (167, 174, 193)
RULE = (47, 50, 58)


def style_sheet():
    art = PixelRenderer()
    im = Image.new("RGB", (1024, 1018), BG)
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=15, color=FG, bold=False, anchor="lt"):
        draw.text((x, y), value, font=_font(size, bold), fill=color, anchor=anchor)

    def heading(y, number, name, key):
        draw.line((36, y, 988, y), fill=RULE)
        text(36, y+19, number, 15, PALETTES["mint"].mid, True)
        text(76, y+19, name, 15, FG, True)
        text(988, y+19, key, 15, MUTED, anchor="rt")

    for i, mask in enumerate(["10001", "11001", "10101", "10011", "10001"]):
        for j, v in enumerate(mask):
            color = blend(PALETTES["mint"].mid, PALETTES["ice"].high, (i+j)/8)
            x, y = 36 + j*8, 31 + i*8
            draw.rectangle((x, y, x+5, y+5), fill=color if v=="1" else RULE)
    text(90, 38, "NeuralTerm", 31, FG, True)
    text(988, 45, "STYLE INDEX   /   01", 15, MUTED, anchor="rt")
    for i, (name, pal) in enumerate(PALETTES.items()):
        x = 36 + 121*i
        for j, col in enumerate((pal.low, pal.mid, pal.high)):
            draw.rectangle((x+35*j, 100, x+35*j+33, 117), fill=col)
        text(x, 131, name, 15, MUTED)

    heading(170, "01", "PROGRESS", "bar_style")
    bars = [("ion_bands","ember"), ("dot_gradient","mint"),
            ("silk_threads","rose"), ("signal_pulse","ice"),
            ("checker_bloom","orchid"), ("grain_front","gold"),
            ("vertical_scan","phosphor"), ("liquid_edge","monochrome")]
    for i, (name, theme) in enumerate(bars):
        x, y = 36 + 496*(i%2), 227 + (i//2)*72
        text(x, y, name)
        text(x+456, y, "64%", 15, PALETTES[theme].high, anchor="rt")
        bar = ProgressBar(style=name, theme=theme)
        im.paste(art.progress(bar, 64, width=464, height=36, time=.8), (x-4,y+19))

    heading(520, "02", "BATCHES", "batch_style")
    for i, (name, theme) in enumerate(zip(
            ("spiral", "led_matrix", "heat_cells", "diagonal_sweep"),
            ("orchid", "mint", "rose", "ice"))):
        x = 32 + 240*i
        grid = BatchMatrix(96, columns=12, style=name, theme=theme)
        im.paste(art.batches(grid, 61, width=240, height=104, values=sample_loss(96)), (x,566))
        text(x+120, 682, name, 15, FG, anchor="mt")

    heading(718, "03", "METRICS", "chart_style")
    for i, (name, theme) in enumerate(zip(
            ("dither_area", "phosphor_line", "dot_columns"), ("mint", "rose", "ice"))):
        x = 36 + 324*i
        data = [v + .06*math.cos(j*.53) for j,v in enumerate(sample_loss(84))]
        if i == 1:
            data = [math.sin(j*.23) + .4*math.cos(j*.47) for j in range(84)]
        elif i == 2:
            data = [.62 + .18*math.sin(j*.19) + .12*math.cos(j*.28) for j in range(84)]
        im.paste(art.chart(Chart(style=name, theme=theme), data, width=304, height=72), (x,765))
        text(x+152, 850, name, anchor="mt")

    heading(883, "04", "SPINNERS", "spinner_style")
    for i, (name, theme) in enumerate(zip(
            ("helix","rain","equalizer","orbit","heartbeat","lattice"),
            ("ice","phosphor","ember","orchid","rose","mint"))):
        x = 112 + i*160
        im.paste(art.spinner(Spinner(name,theme=theme), width=96,height=44,time=.61), (x-48,927))
        text(x, 980, name, anchor="mt")
    im.save(OUT/"styles.png")


def training_preview():
    rng = random.Random(42)
    frames = []
    with ui.terminal(epochs=5, batches=48, name="ResNet-18 / simulated training",
                     theme="rose", batch_style="spiral", bar_style="silk_threads",
                     chart_style="phosphor_line", stream=io.StringIO()) as run:
        for i in range(1, 241):
            loss = 1.94*math.exp(-4.2*i/240) + .1 + rng.uniform(-.034,.034)
            acc = .97 - .84*math.exp(-4*i/240) + rng.uniform(-.018,.018)
            run.update(loss=loss, accuracy=acc)
            if i % 3 == 0:
                frames.append(dashboard(run, i/30, size=(760, 320)))
            if i == 174:
                frames[-1].save(OUT/"dashboard.png")
                run.cols, run.rows = 86, 20
                frame = run._text(i/30)
                term = Image.new("RGB", (36+10*frame.width, 36+21*frame.height), BG)
                draw = ImageDraw.Draw(term)
                font = _font(16)
                for y, row in enumerate(frame.rows):
                    for x, cell in enumerate(row):
                        px, py = 18+10*x, 18+21*y
                        bits = ord(cell.char) - 0x2800
                        if 0 <= bits < 256:
                            # Some monospaced fonts lack Braille glyphs.
                            for k, bit in enumerate((1, 8, 2, 16, 4, 32, 64, 128)):
                                if bits & bit:
                                    a, b = px+1+k%2*5, py+k//2*5+1
                                    draw.rectangle((a,b,a+2,b+2), fill=cell.color or FG)
                        else:
                            draw.text((px,py), cell.char, font=font, fill=cell.color or FG)
                term.save(OUT/"terminal.png")
    frames[0].save(OUT/"training.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=[100]*(len(frames)-1)+[1300], optimize=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    style_sheet()
    for group, styles in GROUPS.items():
        gallery_image(group, styles, "curated", .64, .8, width=920).save(OUT/f"{group}.png")
    training_preview()
