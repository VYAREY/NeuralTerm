"""Small, framework-independent monitor. One update represents one finished batch."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack
import math
import os
import shutil
import sys
import time
from typing import Literal, TextIO

from .core import Frame, WHITE, Palette, beside, stack, palette
from .live import Live
from .transport import detect_protocol, vt_output
from .widgets import BatchMatrix, Chart, ProgressBar, Spinner

Renderer = Literal["auto", "pixel", "unicode", "plain", "lite", "graphics", "window", "terminal", "ansi"]


class TrainingDashboard:
    """Use as a context manager and call update once per batch.

    Loss is the scalar loss for this step. Optional accuracy is a fraction
    between 0 and 1. History keeps the latest 512 losses. Rendering is
    rate-limited independently of metric collection.
    """

    def __init__(self, *, epochs: int, batches: int, name: str = "training",
                 renderer: Renderer = "auto", protocol: Literal["auto", "sixel", "kitty", "ansi"] = "auto",
                 theme: str | Palette = "ice", batch_theme: str | Palette = "orchid",
                 loss_theme: str | Palette = "mint", accuracy_theme: str | Palette = "ice",
                 bar_style: str = "dither_edge",
                 batch_style: str = "serpentine", chart_style: str = "dither_area",
                 spinner_style: str = "helix", fps: float = 6, stream: TextIO | None = None):
        if any(type(n) is not int or n < 1 for n in (epochs, batches)):
            raise ValueError("epochs and batches must be positive integers")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        if renderer not in ("auto", "pixel", "unicode", "plain", "graphics", "lite", "window", "terminal", "ansi"):
            raise ValueError("unknown renderer")
        if protocol not in ("auto", "kitty", "sixel", "ansi"):
            raise ValueError("unknown protocol")
        if chart_style.lower().replace(" ", "_").replace("-", "_") in ("dual_trace", "stacked_bands"):
            raise ValueError("choose a single-series loss chart")
        self.name = "".join(c for c in name if c.isprintable())[:36]
        self.epochs, self.batches = epochs, batches
        self.total = epochs * batches
        self.stream = sys.stdout if stream is None else stream
        self.renderer, self.protocol = renderer, protocol
        self.interval = 1 / fps
        self.acc_colors = palette(accuracy_theme)
        self.acc_history: deque[float] = deque(maxlen=512)
        self.colors = palette(theme)
        self.bar = ProgressBar(self.total, style=bar_style, theme=theme)
        n = min(96, batches)
        self.matrix = BatchMatrix(n, columns=min(n, 12, max(1, round(math.sqrt(n*1.5)))),
                                  style=batch_style, theme=batch_theme)
        self.chart = Chart(style=chart_style, theme=loss_theme)
        self.spinner = Spinner(spinner_style, theme=theme)
        self._active = False
        self.step = 0
        self.history: deque[float] = deque(maxlen=512)
        self.accuracy: float | None = None

    @property
    def epoch(self) -> int:
        return max(0, self.step-1)//self.batches + 1

    @property
    def batch(self) -> int:
        return (self.step-1) % self.batches + 1 if self.step else 0

    @property
    def progress(self) -> float:
        return self.step / self.total

    def _mode(self) -> str:
        self.fallback = ""
        self._protocol = None
        requested = self.renderer
        if requested == "auto":
            requested = os.getenv("NEURALTERM_RENDERER", "terminal")
        if requested in ("graphics", "window"):
            try:
                from ._graphics import dashboard
                from .preview_window import TrainingWindow
                import tkinter
                try:
                    self._window = TrainingWindow()
                except (tkinter.TclError, RuntimeError) as exc:
                    self.fallback = f"window unavailable ({exc})"
                else:
                    return "window"
            except ImportError as exc:
                self.fallback = f"missing {exc.name or 'graphics dependencies'}"
            print(f"NeuralTerm: {self.fallback}. Using terminal. "
                  "Graphics needs the graphics extra, Tk and a desktop display.",
                  file=sys.stderr)
            requested = "terminal"
        if not self.stream.isatty() or os.getenv("TERM") == "dumb" or self.rows < 3:
            return "plain"
        if requested == "plain" or self.cols < 32:
            return "plain"
        # Only the opt-in legacy backends may issue inline image commands.
        if requested in ("pixel", "ansi"):
            self._protocol = self.protocol
            if self.protocol == "auto":
                self._protocol = "ansi" if requested == "ansi" else detect_protocol()
            if not self._protocol:
                self.fallback = "unknown terminal"
            elif self.cols < 60 or self.rows < (10 if requested == "ansi" else 15):
                self.fallback = "enlarge terminal"
            else:
                try:
                    if requested == "ansi":
                        from ._graphics import dashboard
                        if self._protocol == "ansi":
                            "⣿■◆─".encode(getattr(self.stream, "encoding", None) or "utf-8")
                        return "ansi"
                    if self._protocol != "ansi":
                        from .pixel import PixelLive
                        return "pixel"
                except UnicodeError:
                    return "plain"
                except ImportError as exc:
                    self.fallback = f"missing {exc.name or 'graphics extra'}"
        try:
            "⣿■◆".encode(getattr(self.stream, "encoding", None) or "utf-8")
        except UnicodeError:
            return "plain"
        return "unicode"

    def __enter__(self) -> TrainingDashboard:
        if self._active:
            raise RuntimeError("dashboard is already active")
        self.cols, self.rows = shutil.get_terminal_size((80,24))
        self.step = 0
        self.history.clear()
        self.acc_history.clear()
        self.accuracy = None
        self._recent = []
        self._next = 0.0
        self._open()
        self._start = time.monotonic()
        self._active = True
        return self

    def _open(self):
        self.mode = self._mode()
        with ExitStack() as stack_ctx:
            self._inline = self.mode in ("pixel","ansi") and self._protocol != "ansi"
            self._text_mode = self.mode == "unicode" or (self.mode == "ansi" and not self._inline)
            if self.mode == "window":
                self._width, self._height = 760, 320
                stack_ctx.callback(self._window.close)
            elif self._inline:
                from .pixel import PixelLive
                cw, ch = (8,15) if self._protocol == "sixel" else (9,18)
                self._width = min(760, (self.cols-1)*cw)
                self._height = min(390, (self.rows-3)*ch)
                scale = self._height / 390
                if self.mode == "ansi":
                    self._height = min(320, (self.rows-2)*ch)
                    scale = 1
                self._place = dict(stream=self.stream, protocol=self._protocol,
                                   columns=math.ceil(self._width*scale/cw),
                                   rows=math.ceil(self._height/ch))
                self._live = stack_ctx.enter_context(PixelLive(**self._place))
            elif self._text_mode:
                stack_ctx.enter_context(vt_output(self.stream))
                self._live = stack_ctx.enter_context(Live(stream=self.stream))
            else:
                print(f"Training | {self.epochs} epochs x {self.batches} batches", file=self.stream, flush=True)
            self._ctx = stack_ctx.pop_all()

    def set_renderer(self, renderer: Renderer) -> str:
        """Switch display without losing history or training progress."""
        if renderer not in ("auto", "pixel", "unicode", "plain", "graphics", "lite", "window", "terminal", "ansi"):
            raise ValueError("unknown renderer")
        if not self._active:
            raise RuntimeError("open the dashboard before switching")
        self.renderer = renderer
        self._reopen(shutil.get_terminal_size((80,24)))
        if self.step and self.mode != "plain":
            self._draw(time.monotonic()-self._start)
        return self.mode

    def _reopen(self, size):
        if self._text_mode:
            self._live.clear()
        self._ctx.close()
        self.cols, self.rows = size
        self._open()

    def update(self, *, loss: float, accuracy: float | None = None) -> None:
        """Record one completed batch. Use accuracy=0.93 for 93 percent."""
        if not self._active:
            raise RuntimeError("use TrainingDashboard inside a with block")
        if self.step >= self.total:
            raise ValueError("more updates than epochs * batches")
        loss = float(loss)
        if not math.isfinite(loss):
            raise ValueError("loss must be finite")
        if accuracy is not None:
            accuracy = float(accuracy)
            if not 0 <= accuracy <= 1:
                raise ValueError("accuracy must be in [0, 1]")
        self.step += 1
        self.accuracy = accuracy
        if accuracy is None:
            self.acc_history.clear()
        else:
            self.acc_history.append(accuracy)
        self.history.append(loss)
        if self.batch == 1:
            self._recent.clear()
        if self._cells() > len(self._recent):
            self._recent.append(loss)
        now = time.monotonic()
        if self.mode != "window" and now >= self._next and self.stream.isatty():
            size = shutil.get_terminal_size((80,24))
            if size != (self.cols, self.rows):
                self._reopen(size)
        if self.mode == "plain":
            self._next = now + self.interval if now >= self._next else self._next
            if self.step == 1 or self.batch == self.batches:
                print(self._status(), file=self.stream, flush=True)
        elif now >= self._next or self.batch == self.batches:
            self._draw(now-self._start)
            self._next = time.monotonic() + self.interval

    def _cells(self) -> int:
        return self.batch * self.matrix.total // self.batches

    def _status(self) -> str:
        acc = "" if self.accuracy is None else f"  acc {self.accuracy:.1%}"
        return (f"Epoch {self.epoch}/{self.epochs}  batch {self.batch}/{self.batches}"
                f"  loss {self.history[-1]:.4f}{acc}  {self.progress:.1%}")

    def _timing(self, t: float) -> str:
        rate = self.step/max(t, .001)
        eta = round((self.total-self.step)/rate)
        return f"{rate:.1f} it/s   ETA {eta//60:02d}:{eta%60:02d}"

    def _draw(self, t: float) -> None:
        if self.mode == "window":
            self._window.update(self._image(t))
            if self._window.closed:
                self.set_renderer("terminal")
            elif self.step == 1 or self.batch == self.batches:
                print(self._status(),file=self.stream,flush=True)
        elif self._inline:
            status = self._status()
            if self.mode == "ansi":
                status = f"GRAPHICS   step {self.step}/{self.total}   {self._timing(t)}" if self._height < 224 else "GRAPHICS   " + status
            self._live.update(self._image(t), status=status[:self.cols-1])
        elif self.mode == "ansi":
            from ._graphics import terminal_dashboard
            self._live.update(terminal_dashboard(self,t),force=True)
        else:
            self._live.update(self._text(t), force=True)

    def _grid(self, rows, max_cols):
        """Reflow the full grid when additional columns can save rows."""
        n = self.matrix.total
        if self.matrix.rows <= rows or n > rows*max_cols:
            return self.matrix
        cols = min((k for k in range(math.ceil(n/rows),max_cols+1) if n%k == 0),
                   default=math.ceil(n/rows))
        return BatchMatrix(n, columns=cols, style=self.matrix.style, theme=self.matrix.theme)

    def _text(self, t: float) -> Frame:
        from .core import PixelCanvas
        width = min(100, self.cols-2)
        def line(s, color=WHITE):
            return Frame.text(s[:width], color)
        bar = ProgressBar(self.total, width=width-7, style=self.bar.style,
                          theme=self.bar.theme, height=1).render(self.step,time=t)
        counts = f"Epoch {self.epoch}/{self.epochs}   Batch {self.batch}/{self.batches}"
        metrics = f"Loss {self.history[-1]:.4f}"
        if self.accuracy is not None:
            metrics += f"   Acc {self.accuracy:.1%}"
        if self.rows < 5:
            return stack(line(f"{self.progress:.0%}  loss {self.history[-1]:.4f}"),bar)
        if self.rows < 7:
            return stack(line(counts),bar,line(metrics))
        spin = Spinner(self.spinner.style,theme=self.spinner.theme,width=6,height=1).render(t)
        title = ("LITE  /  " if self.renderer == "lite" else "TERMINAL  /  ") + (self.fallback or self.name)
        heading = beside(spin,line(title[:width-7],self.colors.high),gap=1)
        frames = [heading] if self.rows >= 8 else []
        if not frames:
            frames.append(beside(spin,line(counts[:width-7]),gap=1))
        else:
            frames.append(line(counts))
        frames.append(bar)
        timing = self._timing(t)
        if width >= len(timing)+len(metrics)+2:
            metrics = metrics.ljust(width-len(timing))+timing
        frames.append(line(metrics,self.chart.theme.high))
        available = self.rows-len(frames)-1
        labels = available >= 4
        h = min(8,available-int(labels))
        layout = self._grid(h, min(32,width-15))
        matrix = layout.render(self._cells(), values=self._recent)
        if matrix.height > h or matrix.width+15 > width or (self.accuracy is not None and matrix.width+32>width):
            # First remove horizontal padding. For short panels, pack dots
            # in their original positions, keeping spiral order and all cells.
            if matrix.height <= h:
                matrix = Frame(tuple(row[::2] for row in matrix.rows))
            else:
                canvas = PixelCanvas(layout.columns,h)
                for y,row in enumerate(matrix.rows):
                    for x,cell in enumerate(row[::2]):
                        if cell.char not in (" ", "·", "○", "⠂"):
                            canvas.set(2*x, y*(4*h)//matrix.height, cell.color)
                matrix = canvas.frame()
        gap = 2
        mw = max(5, matrix.width) if labels else matrix.width
        w = width-mw-gap
        dual = self.accuracy is not None and w >= 30
        lw = (w-gap)//2 if dual else w
        loss = Chart(style=self.chart.style,width=lw,height=h,theme=self.chart.theme).render(self.history)
        def titled(name, graph, color):
            return stack(Frame.text(name[:mw if name == "BATCH" else graph.width],color),graph) if labels else graph
        panels = [titled("BATCH",matrix,self.matrix.theme.high),
                  titled("LOSS",loss,self.chart.theme.high)]
        if dual:
            acc = Chart(style="dither_area",width=w-lw-gap,height=h,
                        theme=self.acc_colors).render(self.acc_history)
            panels.append(titled("ACCURACY",acc,self.acc_colors.high))
        frames.append(beside(*panels,gap=gap))
        if self.rows > sum(f.height for f in frames)+1 and width < 56:
            frames.append(line(timing))
        return stack(*frames)

    def snapshot(self):
        """Return the latest desktop frame as a Pillow image, even on a headless host."""
        if not self.step:
            raise RuntimeError("record a batch before requesting a snapshot")
        from ._graphics import dashboard
        elapsed = time.monotonic() - self._start if self._active else self._elapsed
        return dashboard(self, elapsed, size=(760, 320))

    def _image(self, t: float):
        if self.mode in ("ansi", "window"):
            from ._graphics import dashboard
            return dashboard(self, t)
        from .pixel import Image, ImageDraw, BG, FG, MUTED, PixelRenderer, _font, _card
        w = self._width
        image = Image.new("RGB",(w,390),BG)
        draw = ImageDraw.Draw(image)
        render = PixelRenderer()
        draw.text((12,12),"neural/term  /  TRAINING",font=_font(18,True),fill=FG,anchor="lt")
        draw.text((12,37),self.name,font=_font(12),fill=MUTED,anchor="lt")
        if self.accuracy is not None:
            draw.text((w-12,13),f"ACC {self.accuracy:.1%}",font=_font(16,True),
                      fill=self.chart.theme.high,anchor="rt")
        draw.text((w-12,37),f"step {self.step}/{self.total}",font=_font(12),fill=FG,anchor="rt")
        progress = render.progress(self.bar,self.step,width=w-48,height=36,time=t)
        _card(draw,image,"TRAINING PROGRESS","epoch",f"{self.epoch}/{self.epochs}  /  {self.progress:.1%}",
              progress,12,60,w-24,101)
        left = (w-32)//2
        matrix = render.batches(self.matrix,self._cells(),width=left-24,height=100,values=self._recent)
        _card(draw,image,"BATCH MATRIX","batches",f"{self.batch}/{self.batches}",matrix,12,169,left,165)
        right = w-left-32
        loss = render.chart(self.chart,self.history,width=right-24,height=100)
        _card(draw,image,"TRAIN LOSS",f"last {len(self.history)}",f"{self.history[-1]:.4f}",
              loss,20+left,169,right,165)
        image.paste(render.spinner(self.spinner,width=80,height=32,time=t),(12,346))
        draw.text((104,356),"complete" if self.step == self.total else "training",
                  font=_font(13),fill=FG,anchor="lt")
        draw.text((w-12,356),self._timing(t),font=_font(13),fill=self.colors.high,anchor="rt")
        if self._height < 390:
            image.thumbnail((w,self._height), Image.Resampling.LANCZOS)
        return image

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._elapsed = time.monotonic() - self._start
        self._active = False
        try:
            if self._text_mode and self.step and exc_type is None and self.batch != self.batches:
                self._draw(time.monotonic()-self._start)
        finally:
            self._ctx.__exit__(exc_type, exc, tb)
        if self.step and exc_type is None:
            if self._inline:
                from .pixel import show_image
                show_image(self._image(time.monotonic()-self._start), **self._place)
            label = "Done" if self.step == self.total else "Stopped"
            print(f"{label} | {self._status()}",file=self.stream,flush=True)
        return False
