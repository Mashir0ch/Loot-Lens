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
