"""Small SIXEL encoder and terminal routing for NeuralTerm."""
from __future__ import annotations

import os
import re
from contextlib import contextmanager



def detect_protocol(env=None):
    """Estimate the host, without consuming keyboard input or waiting for a reply."""
    e = os.environ if env is None else env
    if e.get("TMUX") or e.get("STY") or e.get("TERM") == "dumb":
        return None
    if e.get("TERM_PROGRAM", "").lower() == "vscode":
        return "sixel"
    if e.get("KITTY_WINDOW_ID") or e.get("TERM") == "xterm-kitty":
        return "kitty"
    if e.get("WT_SESSION") or e.get("TERM_PROGRAM") == "Windows_Terminal":
        return "sixel"
    if e.get("TERM_PROGRAM") in ("WezTerm", "iTerm.app", "mintty"):
        return "sixel"
    return None


@contextmanager
def vt_output(stream):
    """Enable Windows virtual terminal output for this call and restore prior mode."""
    if os.name != 'nt' or not stream.isatty():
        yield
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
    except (AttributeError, OSError, ValueError):
        yield
        return
    mode = wintypes.DWORD()
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        # MSYS and some redirected terminals provide a pipe, with VT handled upstream.
        yield
        return
    if not kernel.SetConsoleMode(handle, wintypes.DWORD(mode.value | 5)):
        raise OSError("Cannot enable Windows VT output")
    try:
        yield
    finally:
        kernel.SetConsoleMode(handle, mode)


_RUNS = re.compile(rb'(.)\1{3,}')
_TABLE = bytes((n+63) % 256 for n in range(256))


def _rle(match):
    return b'!' + str(len(match[0])).encode('ascii') + match[1]


def sixel_sequence(image, colors=64):
    """Encode an opaque RGB image as a 7-bit DCS with square pixels and a global palette."""
    if not 2 <= colors <= 256:
        raise ValueError("SIXEL palette must have 2 to 256 colors")
    from PIL import Image
    src = image.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                                        dither=Image.Dither.NONE)
    w, h = src.size
    palette = src.getpalette()
    data = src.tobytes()
    out = bytearray(f'\x1bP0;0;0q"1;1;{w};{h}'.encode('ascii'))
    for i in sorted(set(data)):
        r, g, b = (round(v * 100 / 255) for v in palette[i*3:i*3+3])
        out.extend(f"#{i};2;{r};{g};{b}".encode('ascii'))
    for y in range(0, h, 6):
        if y:
            out.extend(b'-')
        planes = {}
        for j in range(min(6, h-y)):
            start = (y+j)*w
            bit = 1 << j
            for x, color in enumerate(data[start:start+w]):
                if color not in planes:
                    planes[color] = bytearray(w)
                planes[color][x] |= bit
        for n, (color, plane) in enumerate(planes.items()):
            if n:
                out.extend(b'$')
            out.extend(f'#{color}'.encode('ascii'))
            out.extend(_RUNS.sub(_rle, plane.rstrip(b'\x00').translate(_TABLE)))
    out.extend(b'\x1b\\')
    return out.decode('ascii')
