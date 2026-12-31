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

    def test_report_post_verified_and_does_not_follow_redirects(self):
        import base64, io, json, ssl
        from email.message import Message
        from urllib.error import HTTPError
        from urllib.request import HTTPSHandler, addinfourl
        from updater import VERSION
        picture = Image.new('RGB',(64,80),'blue')
        seen = []
        def respond(handler, request):
            self.assertTrue(handler._context.check_hostname)
            self.assertEqual(handler._context.verify_mode,ssl.CERT_REQUIRED)
            self.assertEqual(request.get_method(),'POST')
            self.assertEqual(request.selector,'/report')
            self.assertEqual(request.get_header('User-agent'),'PoligonLoot/'+VERSION)
            self.assertEqual(request.get_header('Content-type'),'application/json')
            self.assertEqual(request.get_header('Accept'),'application/json')
            self.assertEqual(int(request.get_header('Content-length')),len(request.data))
            seen.append(json.loads(request.data))
            headers = Message()
            headers['Location'] = 'https://other.invalid/report'
            response = addinfourl(io.BytesIO(body),headers,request.full_url,status)
            response.msg = 'test'
            return response
        with patch.object(self.app,'USE_WINHTTP',False), \
                patch('urllib.request.getproxies',return_value={}), \
                patch.object(HTTPSHandler,'https_open',respond), \
                patch.object(self.app,'REPORT_URL','https://example.invalid/report'):
            body,status = b'{"number":12}',200
            self.assertEqual(self.app.save_feedback(picture,[],{},remote=True),12)
            self.assertEqual(seen[0]['version'],VERSION)
            for field in ('selection','result'):
                with Image.open(io.BytesIO(base64.b64decode(seen[0][field]))) as img:
                    img.verify()
            body,status = b'{"number":true}',200
            with self.assertRaises(ValueError):
                self.app.post_report(seen[0])
            for status in (302,307,403):
                with self.assertRaises(HTTPError) as caught:
                    self.app.post_report(seen[0])
                self.assertEqual(caught.exception.code,status)
                caught.exception.close()
            self.assertEqual(len(seen),5)

    def test_probe_distinguishes_head_responses(self):
        for code,detail in [(404,'Ожидаемый'),(403,'отклонил'),(407,'Прокси'),(503,'ответ на HEAD')]:
            with self.subTest(code=code), patch.object(self.app,'windows_report',return_value=(code,b'')) as probe:
                message = self.app.report_probe()
                probe.assert_called_once_with()
                self.assertIn(str(code),message)
                self.assertIn(detail,message)
                self.assertIn('POST не проверялась',message)

    def test_native_report_is_sent_once_and_probe_has_no_body(self):
        import json
        from urllib.error import HTTPError
        app = self.app
        data = dict(version='1.00',selection='synthetic',result='synthetic')
        with patch.object(app,'USE_WINHTTP',True), patch.object(app,'windows_report') as native:
            native.return_value = 404,b''
            self.assertIn('HTTP 404',app.report_probe())
            native.assert_called_once_with()
            for status in (302,307,308,403,407):
                native.reset_mock()
                native.return_value = status,b''
                with self.assertRaises(HTTPError) as caught:
                    app.post_report(data)
                self.assertEqual(caught.exception.code,status)
                native.assert_called_once()
                self.assertEqual(json.loads(native.call_args.args[0]),data)
            for code in (12002,12030,12175,12038,12045,12032):
                native.reset_mock()
                native.side_effect = app.ReportTransportError('ReceiveResponse',code)
                with self.assertRaises(app.ReportTransportError) as caught:
                    app.post_report(data)
                self.assertIn(str(code),app.report_error(caught.exception))
                native.assert_called_once()

    def test_report_error_diagnostics_do_not_reveal_credentials(self):
        import socket, ssl
        from urllib.error import HTTPError, URLError
        cert = ssl.SSLCertVerificationError(1,'private')
        cert.verify_code = 20
        checks = [(cert,'код 20'),(ssl.SSLEOFError(8,'private'),'оборвалось'),
                  (socket.gaierror(-2,'private'),'DNS'),(ConnectionResetError('private'),'мог дойти'),
                  (OSError('Tunnel connection failed: 407 private'),'407')]
        with patch('urllib.request.getproxies',return_value={'https':'https://private@proxy.invalid'}):
            for exc,expected in checks:
                message = self.app.report_error(URLError(exc))
                self.assertIn(expected,message)
                self.assertNotIn('private',message)
            self.assertIn('прокси',self.app.report_error(cert))
            for code in (403,407):
                error = self.app.report_error(HTTPError('',code,'private',{},None))
                self.assertIn(str(code),error)
                self.assertNotIn('TLS',error)

    def test_report_backup_is_single_and_stale_result_cannot_replace_status(self):
        from unittest.mock import Mock
        app = self.app.App.__new__(self.app.App)
        app.image = Image.new('RGB',(80,64),'green')
        app.question = Mock()
        app.question.__getitem__ = Mock(return_value='Отправляю…')
        app.root = Mock()
        old, current = object(),object()
        previous = (app.image.copy(),[],{})
        app.pending_reports = {old:previous,current:(app.image,[],{})}
        with patch.object(self.app.messagebox,'askyesno',return_value=True) as prompt, \
                patch.object(self.app,'save_feedback') as save:
            app.finish_report(old,None,'Ошибка')
            app.finish_report(old,None,'Ошибка')
            save.assert_called_once_with(*previous)
            prompt.assert_called_once()
            app.question.config.assert_not_called()
            app.finish_report(current,42,'')
            app.question.config.assert_called_once_with(text='Отчёт #42')
            self.assertFalse(app.pending_reports)
