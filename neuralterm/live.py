"""Terminal-safe live rendering, with optional Rich interoperability."""
from __future__ import annotations

import sys
import os
import time
from typing import TextIO
from .core import Frame


class Live:
    """Refresh a bounded area in a TTY, print only the last snapshot in a pipe."""
    def __init__(self, *, stream: TextIO | None = None, fps: float = 12,
                 color: bool | None = None, depth: int = 24):
        if fps <= 0 or depth not in (24,256):
            raise ValueError('fps must be positive and depth must be 24 or 256')
        self.stream = sys.stdout if stream is None else stream
        self.tty = self.stream.isatty() and os.environ.get('TERM') != 'dumb'
        self.color = self.tty if color is None else color
        self.depth, self.interval = depth, 1/fps
        self._lines = 0
        self._last = 0.
        self._latest: Frame | None = None
        self._active = False

    def __enter__(self):
        if self._active:
            raise RuntimeError('Live instance is already active')
        self._active = True
        self._lines = 0
        self._last = 0.
        self._latest = None
        if self.tty:
            self.stream.write('\x1b[?25l')
            self.stream.flush()
        return self

    def update(self, frame: Frame, *, force: bool = False):
        if not self._active:
            raise RuntimeError('use Live as a context manager')
        self._latest = frame
        now = time.monotonic()
        if not self.tty or (not force and now-self._last < self.interval):
            return
        self._last = now
        self._draw(frame)

    def _draw(self, frame: Frame):
        if self._lines:
            self.stream.write(f'\x1b[{self._lines}F')
        rows = frame.ansi(self.color, self.depth).split('\n')
        n=max(self._lines,len(rows))
        for i in range(n):
            self.stream.write('\x1b[2K\r'+(rows[i] if i<len(rows) else '')+'\n')
        if n>len(rows):
            self.stream.write(f'\x1b[{n-len(rows)}F')
        self._lines=len(rows)
        self.stream.flush()

    def clear(self) -> None:
        """Erase this panel only, before switching to another renderer."""
        if self.tty and self._lines:
            self.stream.write(f'\x1b[{self._lines}F' + '\x1b[2K\n'*self._lines +
                              f'\x1b[{self._lines}F')
            self.stream.flush()
        self._lines = 0
        self._latest = None

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._latest is not None:
                if self.tty:
                    self._draw(self._latest)
                else:
                    self.stream.write(self._latest.ansi(self.color,self.depth)+'\n')
        finally:
            if self.tty:
                self.stream.write('\x1b[0m\x1b[?25h')
            self.stream.flush()
            self._active=False
        return False
