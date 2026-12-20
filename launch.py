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
    from desktop import run
    run()
except Exception:
    if sys.platform == 'win32':
        ctypes.windll.user32.MessageBoxW(None, traceback.format_exc(), 'Loot Lens', 16)
    else:
        raise
