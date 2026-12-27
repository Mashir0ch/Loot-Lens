import ctypes
from ctypes import wintypes
import sys
import queue
import threading
import time
import json
from catalog import DIRECTORY

ACTIONS = {'capture':'Выделить область', 'teach':'Запомнить один предмет', 'repeat':'Пересчитать снимок'}
DEFAULT = {'capture':'Ctrl + Alt + S', 'teach':'Ctrl + Alt + D', 'repeat':'Ctrl + Alt + R'}
MODS = {'Ctrl':2,'Alt':1,'Shift':4}
KEYS = {chr(i):i for i in [*range(65,91),*range(48,58)]}
KEYS.update({f'F{i}':111+i for i in range(1,13)})
KEYS.update({'Delete':46,'Insert':45,'Home':36,'End':35,'PageUp':33,'PageDown':34})
PATH = DIRECTORY/'keys.json'


def decode(binding):
    *mods,key = binding.split(' + ')
    return 0x4000 | sum(MODS[m] for m in mods), KEYS[key]


class Shortcuts:
    def __init__(self, events):
        self.events = events
        self.request = queue.Queue()
        self.mapping = DEFAULT.copy()
        if PATH.exists():
            try:
                data = json.loads(PATH.read_text('utf8'))
                for action in ACTIONS:
                    if not isinstance(data[action],str):
                        raise ValueError
                    if data[action]:
                        decode(data[action])
                self.mapping = {k:data[k] for k in ACTIONS}
            except (OSError,KeyError,AttributeError,TypeError,ValueError):
                pass
        self.request.put(self.mapping)
        if sys.platform == 'win32':
            threading.Thread(target=self.worker,daemon=True).start()

    def change(self, mapping):
        temp = PATH.with_suffix('.tmp')
        temp.write_text(json.dumps(mapping),'utf8')
        temp.replace(PATH)
        self.mapping = mapping
        self.request.put(mapping)

    def worker(self):
        user = ctypes.windll.user32
        registered = {}
        msg = wintypes.MSG()
        while True:
            if not self.request.empty():
                mapping = self.request.get()
                for ident in registered:
                    user.UnregisterHotKey(None,ident)
                registered.clear()
                missing = []
                for i,(action,binding) in enumerate(mapping.items(),1):
                    if not binding:
                        continue
                    if user.RegisterHotKey(None,i,*decode(binding)):
                        registered[i] = action
                    else:
                        missing.append(binding)
                self.events.put(('keys',missing))
            while user.PeekMessageW(ctypes.byref(msg),None,0x0312,0x0312,1):
                if msg.wParam in registered:
                    self.events.put((registered[msg.wParam],None))
            time.sleep(.045)
