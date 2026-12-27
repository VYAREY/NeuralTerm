"""Opt-in keyboard control for interactive demos. Never read redirected stdin."""
from contextlib import contextmanager
import os
import sys


@contextmanager
def graphics_key():
    """Yield a non-blocking G key check and restore input mode on exit."""
    if not sys.stdin or not sys.stdin.isatty() or not sys.stdout.isatty():
        yield lambda: False
        return
    if os.name == 'nt':
        import msvcrt

        def pressed():
            if not msvcrt.kbhit():
                return False
            ch = msvcrt.getwch()
            if ch in ('\x00','\xe0'):
                msvcrt.getwch()
                return False
            return ch.lower() == 'g'

        yield pressed
        return
    import select
    import termios
    import tty
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        def pressed():
            if select.select([fd],[],[],0)[0]:
                return os.read(fd,1).lower() == b'g'
            return False
        yield pressed
    finally:
        termios.tcsetattr(fd,termios.TCSANOW,saved)
