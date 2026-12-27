"""Portable terminal primitives. One Unicode Braille glyph is a 2×4 pixel cell."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import math
import os

RGB = tuple[int, int, int]
BLACK: RGB = (12, 13, 16)
DIM: RGB = (55, 59, 67)
WHITE: RGB = (231, 234, 241)


def clamp(x: float, lo: float = 0, hi: float = 1) -> float:
    return max(lo, min(hi, x))


def blend(a: RGB, b: RGB, t: float) -> RGB:
    return tuple(round(x + (y - x) * clamp(t)) for x, y in zip(a, b))  # type: ignore[return-value]


@dataclass(frozen=True)
class Palette:
    low: RGB
    mid: RGB
    high: RGB


PALETTES = {
    'monochrome': Palette((91, 98, 109), (218, 223, 234), (255, 255, 255)),
    'ice': Palette((39, 68, 165), (78, 171, 255), (182, 232, 255)),
    'orchid': Palette((74, 42, 159), (146, 111, 247), (242, 184, 255)),
    'mint': Palette((23, 91, 76), (60, 211, 176), (194, 255, 222)),
    'ember': Palette((130, 27, 35), (245, 81, 48), (255, 221, 117)),
    'phosphor': Palette((43, 87, 47), (150, 218, 87), (237, 255, 166)),
    'rose': Palette((119, 36, 71), (240, 97, 145), (255, 208, 169)),
    'gold': Palette((100, 60, 24), (225, 158, 63), (255, 238, 168)),
}


def palette(value: str | Palette) -> Palette:
    if isinstance(value, Palette):
        return value
    if value not in PALETTES:
        raise ValueError(f'unknown palette {value!r}; choose from {", ".join(PALETTES)}')
    return PALETTES[value]


@dataclass(frozen=True)
class Cell:
    char: str = ' '
    color: RGB | None = None


@dataclass(frozen=True)
class Frame:
    rows: tuple[tuple[Cell, ...], ...]
    # Optional original dot raster, retained before Braille color quantization.
    pixels: tuple[tuple[RGB | None, ...], ...] | None = None

    @classmethod
    def text(cls, text: str, color: RGB | None = None) -> Frame:
        return cls(tuple(tuple(Cell(ch, color) for ch in row) for row in text.split('\n')))

    @property
    def width(self) -> int:
        return max((len(row) for row in self.rows), default=0)

    @property
    def height(self) -> int:
        return len(self.rows)

    def plain(self) -> str:
        return '\n'.join(''.join(cell.char for cell in row) for row in self.rows)

    def ansi(self, color: bool = True, depth: int = 24) -> str:
        if not color or 'NO_COLOR' in os.environ:
            return self.plain()
        output = []
        for row in self.rows:
            current = None
            chunks = []
            for cell in row:
                if cell.color != current:
                    current = cell.color
                    if current is None:
                        chunks.append('\x1b[39m')
                    elif depth == 256:
                        r, g, b = (round(v / 255 * 5) for v in current)
                        chunks.append(f'\x1b[38;5;{16+36*r+6*g+b}m')
                    else:
                        chunks.append(f'\x1b[38;2;{current[0]};{current[1]};{current[2]}m')
                chunks.append(cell.char)
            output.append(''.join(chunks) + '\x1b[0m')
        return '\n'.join(output)

    def __str__(self) -> str:
        return self.ansi()

    def __rich_console__(self, console, options):
        """Optional Rich protocol, imported only when a Rich Console uses this frame."""
        from rich.text import Text
        yield Text.from_ansi(self.ansi(color=True))


def stack(*frames: Frame, gap: int = 0) -> Frame:
    rows = []
    for i, frame in enumerate(frames):
        if i:
            rows.extend([tuple()] * gap)
        rows.extend(frame.rows)
    return Frame(tuple(rows))


def beside(*frames: Frame, gap: int = 2) -> Frame:
    rows = []
    for y in range(max((f.height for f in frames), default=0)):
        row = []
        for i, f in enumerate(frames):
            if i:
                row.extend(Cell() for _ in range(gap))
            cells = f.rows[y] if y < f.height else ()
            row.extend(cells)
            row.extend(Cell() for _ in range(f.width - len(cells)))
        rows.append(tuple(row))
    return Frame(tuple(rows))


class PixelCanvas:
    """One RGB value per logical dot; Braille packs eight dots into a character.

    Terminals support one foreground color per character, so each Braille cell
    combines the colors of the visible dots.
    """
    DOTS = ((1, 8), (2, 16), (4, 32), (64, 128))

    def __init__(self, width: int, height: int):
        if not 1 <= width <= 500 or not 1 <= height <= 200:
            raise ValueError('canvas dimensions must be 1..500 columns, 1..200 rows')
        self.width, self.height = width * 2, height * 4
        self.pixels: list[list[RGB | None]] = [[None] * self.width for _ in range(self.height)]

    def set(self, x: int, y: int, color: RGB):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.pixels[y][x] = color

    def rect(self, x: int, y: int, w: int, h: int, color: RGB):
        for yy in range(max(0, y), min(self.height, y + h)):
            for xx in range(max(0, x), min(self.width, x + w)):
                self.pixels[yy][xx] = color

    def line(self, x0: int, y0: int, x1: int, y1: int, color: RGB):
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            self.set(round(x0 + (x1 - x0) * i / steps), round(y0 + (y1 - y0) * i / steps), color)

    def frame(self) -> Frame:
        rows = []
        for y in range(0, self.height, 4):
            row = []
            for x in range(0, self.width, 2):
                mask, colors = 0, []
                for dy in range(4):
                    for dx in range(2):
                        c = self.pixels[y + dy][x + dx]
                        if c is not None:
                            mask |= self.DOTS[dy][dx]
                            colors.append(c)
                color = tuple(round(sum(c[i] for c in colors) / len(colors)) for i in range(3)) if colors else None
                row.append(Cell(chr(0x2800 + mask) if mask else ' ', color))
            rows.append(tuple(row))
        return Frame(tuple(rows), tuple(tuple(row) for row in self.pixels))


BAYER = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))


def dither(x: int, y: int, value: float) -> bool:
    return (BAYER[y % 4][x % 4] + .5) / 16 < clamp(value)


def noise(x: int, y: int, seed: int = 0) -> float:
    value = math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453
    return value - math.floor(value)


def finite(values: Iterable[float]) -> list[float]:
    result = [float(v) for v in values]
    if any(not math.isfinite(v) for v in result):
        raise ValueError('values must be finite')
    return result
