"""Exercise Open File and Rescan with real Tk, OCR and a disposable catalogue."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def check(app_root):
    sys.path.insert(0, str(app_root.resolve()))
    from PIL import Image
    import desktop
    import catalog

    case = ROOT / 'tests' / 'ocr-case.json'
    manifest = json.loads(case.read_text(encoding='utf-8-sig'))
    for sample in manifest['samples']:
        with Image.open(case.parent / sample['image']) as image:
            catalog.save(sample['name'], 123, image.convert('RGB').crop(sample['crop']))
    root = desktop.tk.Tk()
    errors = []
    root.report_callback_exception = lambda kind, exc, tb: errors.append(exc)
    app = desktop.App(root)
    try:
        root.update()
        path = str(case.parent / manifest['image'])
        with patch.object(desktop.filedialog, 'askopenfilename', return_value=path), \
                patch.object(desktop.messagebox, 'showerror', side_effect=AssertionError):
            for action in (app.open_file, app.repeat):
                action()
                end = time.monotonic() + 60
                while app.reading and time.monotonic() < end and not errors:
                    root.update()
                    time.sleep(.01)
                if errors:
                    raise errors[0]
                if app.reading:
                    raise TimeoutError(action.__name__)
                expected = manifest['expected']
                if len(app.stacks) != len(expected) or not app.table.get_children():
                    raise AssertionError((len(app.stacks), app.message['text']))
                for stack, values in zip(app.stacks, expected):
                    for key, value in values.items():
                        if getattr(stack, key) != value:
                            raise AssertionError((key, value, getattr(stack, key)))
                print(root.title(), action.__name__, [s.qty for s in app.stacks])
        # Never send the fixture or create a real issue. Exercise the actual
        # feedback button, thread, event queue and local backup with a blank image.
        import ssl
        from threading import Event
        started, release = Event(), Event()
        def slow_report(data):
            started.set()
            release.wait(20)
            raise ssl.SSLEOFError(8,'test')
        with tempfile.TemporaryDirectory(prefix='loot-feedback-') as output, \
                patch.object(desktop,'__file__',str(Path(output)/'desktop.py')), \
                patch.object(desktop,'REPORT_URL','https://example.invalid/report'), \
                patch.object(desktop,'post_report',side_effect=slow_report) as send, \
                patch.object(desktop.messagebox,'askyesnocancel',side_effect=[None,True]), \
                patch.object(desktop.messagebox,'askyesno',return_value=True) as backup, \
                patch.object(desktop.messagebox,'askretrycancel',side_effect=AssertionError):
            app.image = Image.new('RGB',(120,84),'green')
            app.stacks.clear()
            app.refresh()
            app.ask_feedback()
            app.no.invoke()
            send.assert_not_called()
            app.no.invoke()
            try:
                if not started.wait(10):
                    raise AssertionError('Upload not started')
                app.repeat()
                end = time.monotonic()+10
                while app.reading and time.monotonic()<end and not errors:
                    root.update()
                    time.sleep(.01)
                if app.reading or not app.pending_reports:
                    raise AssertionError('Report blocked scan or finished unexpectedly')
                app.no.invoke()
            finally:
                release.set()
            end = time.monotonic()+30
            while app.pending_reports and time.monotonic()<end and not errors:
                root.update()
                time.sleep(.01)
            if errors:
                raise errors[0]
            send.assert_called_once()
            backup.assert_called_once()
            if 'TLS' not in backup.call_args.args[1] or app.question['text']!='Сохранено в «Скрины»':
                raise AssertionError(app.question['text'])
            folder, = (Path(output)/'Скрины').iterdir()
            if sorted(p.name for p in folder.iterdir())!=['1-Выделение.png','2-Результат.png']:
                raise AssertionError('Missing or duplicate report files')
            with Image.open(folder/'1-Выделение.png') as image:
                if image.convert('RGB').tobytes()!=app.image.tobytes():
                    raise AssertionError('Wrong selection')
            print('Verified report consent, concurrent rescan, single TLS failure and two local files')
    finally:
        app.close()
        catalog.db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=ROOT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='loot-smoke-') as directory:
        os.environ['LOCALAPPDATA'] = directory
        check(args.app_root)
