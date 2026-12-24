"""Portable Windows updater. Run through Updater.exe in the installation folder."""
import hashlib
import runpy
import sys
import io
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from queue import Queue, Empty
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
VERSION = '2.20'
REPO = 'Mashir0ch/Loot-Lens'
ARCHIVE = 'Loot-Lens-Update.zip'
FILES = ('recognition.py', 'catalog.py', 'desktop.py', 'keys.py', 'README.txt',
         'Start.cmd', 'items.json', 'icons.npz', 'sources.json', 'launch.py',
         'Updater.exe', 'updater.py')


def fetch(url, limit):
    request = Request(url, headers={'User-Agent': 'Loot-Lens-Updater/'+VERSION})
    with urlopen(request, timeout=30) as response:
        data = response.read(limit+1)
        if len(data) > limit or not response.url.startswith('https://'):
            raise ValueError('Некорректный ответ GitHub')
        return data


def version(tag):
    if not re.fullmatch(r'v[0-9]+\.[0-9]+(?:\.[0-9]+)?', tag):
        raise ValueError('Неверный номер версии')
    return tuple(map(int, tag[1:].split('.')))


def install(root, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Контрольная сумма архива не совпадает')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        with ZipFile(io.BytesIO(data)) as archive:
            if sorted(archive.namelist()) != sorted('LootLens/'+f for f in FILES):
                raise ValueError('Изменился формат обновления. Скачайте полную версию.')
            if sum(f.file_size for f in archive.infolist()) > 128*1024**2:
                raise ValueError('Архив слишком большой')
            for name in FILES:
                (stage/name).write_bytes(archive.read('LootLens/'+name))
        backup = Path(tempfile.mkdtemp(dir=root, prefix='backup-'))
        changed = []
        try:
            for name in FILES:
                if (root/name).exists():
                    shutil.copy2(root/name, backup/name)
            for name in FILES:
                os.replace(stage/name, root/name)
                changed.append(name)
        except Exception:
            for name in reversed(changed):
                if (backup/name).exists():
                    os.replace(backup/name, root/name)
                else:
                    (root/name).unlink()
            raise
        finally:
            # Keep the backup if rollback itself failed.
            if not changed or not any((backup/f).exists() for f in changed) or len(changed)==len(FILES):
                shutil.rmtree(backup, ignore_errors=True)


def update(progress):
    # Published alongside the archives in the same downloads commit.
    tag = fetch(f'https://raw.githubusercontent.com/{REPO}/refs/heads/downloads/latest.txt',
                64).decode('ascii').strip()
    if version(tag) <= version('v'+VERSION):
        return 'Уже установлена последняя версия '+VERSION
    progress('Загрузка '+tag+' с GitHub…')
    base = f'https://raw.githubusercontent.com/{REPO}/refs/heads/downloads/{tag}/'
    sums = fetch(base+'SHA256SUMS.txt', 8192).decode()
    match = re.search(r'(?m)^([a-f0-9]{64})  Loot-Lens-Update\.zip\r?$', sums)
    if not match:
        raise ValueError('Нет контрольной суммы обновления')
    data = fetch(base+ARCHIVE, 64*1024**2)
    progress('Проверка и установка…')
    install(ROOT, data, match[1])
    return 'Установлена версия '+tag+'. Запустите Start.cmd.'


def main(startup=False):
    import msvcrt
    for key, sub in [('TCL_LIBRARY','tcl8.6'), ('TK_LIBRARY','tk8.6')]:
        os.environ[key] = str(ROOT/'python/tcl'/sub)
    import tkinter as tk
    from tkinter import messagebox
    window = tk.Tk()
    window.title('Loot Lens • Обновление')
    window.protocol('WM_DELETE_WINDOW', lambda: None)
    label = tk.Label(window, text='Проверка версии на GitHub…', width=44, pady=24)
    label.pack()
    events = Queue()

    def worker():
        try:
            with (ROOT/'.lootlens.lock').open('a+b') as guard:
                try:
                    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    events.put(('busy', 'Loot Lens уже открыт или обновляется.'))
                    return
                result = update(lambda message: events.put(('progress', message)))
            events.put(('ok', result))
        except Exception as error:
            events.put(('error', str(error)))

    def poll():
        try:
            status, text = events.get_nowait()
            if status == 'progress':
                label.config(text=text)
            elif startup and status != 'busy':
                if status == 'error':
                    messagebox.showwarning('Loot Lens', 'Обновление недоступно. Запускаю установленную версию.\n'+text, parent=window)
                window.destroy()
                runpy.run_path(str(ROOT/'launch.py'),run_name='__main__')
                return
            else:
                dialog = messagebox.showinfo if status == 'ok' else messagebox.showerror
                dialog('Loot Lens', text, parent=window)
                window.destroy()
                return
        except Empty:
            pass
        window.after(100, poll)

    threading.Thread(target=worker).start()
    poll()
    window.mainloop()


if __name__ == '__main__':
    main("--startup" in sys.argv[1:])
