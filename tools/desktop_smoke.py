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
