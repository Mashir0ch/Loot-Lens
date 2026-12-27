import ctypes
import os
import sys
import traceback
from pathlib import Path

root = Path(__file__).resolve().parent
try:
    if sys.platform == 'win32':
        os.environ['TCL_LIBRARY'] = str(root/'python/tcl/tcl8.6')
        os.environ['TK_LIBRARY'] = str(root/'python/tcl/tk8.6')
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
        except AttributeError:
            ctypes.windll.user32.SetProcessDPIAware()
    if sys.platform == 'win32':
        import msvcrt
        guard = (root/'.lootlens.lock').open('a+b')
        try:
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            ctypes.windll.user32.MessageBoxW(None, 'Программа уже открыта или обновляется.', 'PoligonLoot', 48)
            sys.exit()
    from desktop import run
    run()
except Exception:
    if sys.platform == 'win32':
        ctypes.windll.user32.MessageBoxW(None, traceback.format_exc(), 'PoligonLoot', 16)
    else:
        raise
