import unittest
from unittest.mock import patch
import updater


class VersionTest(unittest.TestCase):
    def test_static_version(self):
        def fetch(url, limit):
            self.assertEqual(url, f'https://raw.githubusercontent.com/{updater.REPO}/refs/heads/downloads/latest.txt')
            return ('v'+updater.VERSION+'\n').encode()
        with patch.object(updater, 'fetch', fetch):
            self.assertIn(updater.VERSION, updater.update(self.fail))

    def test_invalid_version(self):
        with patch.object(updater, 'fetch', return_value=b'../other'):
            with self.assertRaises(ValueError):
                updater.update(self.fail)


class InstallTest(unittest.TestCase):
    def test_interrupted_install(self):
        import hashlib
        import io
        import tempfile
        from pathlib import Path
        from zipfile import ZipFile

        replace = updater.os.replace
        for fail_restore in (False, True):
            with self.subTest(fail_restore=fail_restore), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                archive = io.BytesIO()
                with ZipFile(archive,'w') as bundle:
                    for name in updater.FILES:
                        (root/name).write_bytes(b'old')
                        bundle.writestr('LootLens/'+name,b'new')

                def move(src,dst):
                    if dst.name == 'desktop.py' or (fail_restore and dst.name == 'catalog.py'
                                                   and src.parent.name.startswith('backup-')):
                        raise PermissionError
                    replace(src,dst)

                data = archive.getvalue()
                with patch.object(updater.os,'replace',move):
                    with self.assertRaises(updater.RestoreError if fail_restore else PermissionError):
                        updater.install(root,data,hashlib.sha256(data).hexdigest())
                for name in updater.FILES:
                    if not fail_restore or name != 'catalog.py':
                        self.assertEqual((root/name).read_bytes(),b'old')
                backups = list(root.glob('backup-*'))
                self.assertEqual(len(backups),int(fail_restore))
                if fail_restore:
                    self.assertEqual((backups[0]/'catalog.py').read_bytes(),b'old')
