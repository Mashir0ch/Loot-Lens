"""Desktop logic checks with a private temporary catalog."""
import os
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image


class DesktopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with patch.dict(os.environ,LOCALAPPDATA=cls.tmp.name):
            import desktop
        cls.app = desktop
        if not desktop.catalog.DIRECTORY.is_relative_to(cls.tmp.name):
            raise RuntimeError('Test catalog must be isolated')

    @classmethod
    def tearDownClass(cls):
        cls.app.catalog.db.close()
        cls.tmp.cleanup()

    def test_prices(self):
        for raw,expected in [('1 250,5 ₽',125050), ('0',0),('1.23к',123000),('2 млн',200000000)]:
            self.assertEqual(self.app.price(raw),expected)
        for raw in ('1e999999999','0.001','-1','1_2','NaN'):
            with self.assertRaises(ValueError):
                self.app.price(raw)

    def test_sample_cache_and_renaming(self):
        catalog = self.app.catalog
        catalog.save('Коробка',None,Image.new('RGB',(74,76),'green'))
        self.assertNotIn('Коробка',catalog.prices())
        saved = catalog.samples()
        self.assertIs(saved,catalog.samples())
        catalog.save('Подарок',123,previous='Коробка')
        self.assertEqual(catalog.prices(),{'Подарок':123})
        self.assertEqual(catalog.samples()[0][0],'Подарок')
        with catalog.db:
            catalog.db.execute('INSERT INTO samples VALUES (?,?)',(b'bad','Подарок'))
        self.assertEqual(len(catalog.samples()),1)
        catalog.remove('Подарок',only_samples=True)
        self.assertFalse(catalog.samples())
        self.assertEqual(catalog.prices()['Подарок'],123)

    def test_report_size_and_errors(self):
        import base64, io
        from urllib.error import HTTPError, URLError
        original = Image.effect_noise((1800,1200),80).convert('RGB')
        data = base64.b64decode(self.app.report_png(original))
        self.assertLessEqual(len(data),1500000)
        with Image.open(io.BytesIO(data)) as decoded:
            decoded.verify()
        self.assertEqual(original.size,(1800,1200))
        self.assertIn('Лимит',self.app.report_error(HTTPError('',429,'',{},None)))
        self.assertIn('вовремя',self.app.report_error(URLError(TimeoutError())))
