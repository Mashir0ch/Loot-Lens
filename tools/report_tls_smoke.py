"""Exercise the packaged POST client over loopback with a temporary test CA."""
import argparse
import json
import os
import ssl
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError, URLError


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_CONNECT(self):
        self.server.calls.append('proxy')
        self.send_error(407)

    def do_HEAD(self):
        assert not int(self.headers.get('Content-Length',0))
        self.server.calls.append('HEAD '+self.path)
        self.send_error(404)

    def do_GET(self):
        self.server.calls.append('redirect')
        self.send_error(404)

    def do_POST(self):
        self.server.calls.append(self.path)
        assert self.connection.selected_alpn_protocol() in ('http/1.1',None)
        assert self.headers['Content-Type']=='application/json'
        assert self.headers['Accept']=='application/json'
        length = int(self.headers['Content-Length'])
        assert 0 < length <= 4100000
        data = json.loads(self.rfile.read(length))
        assert self.headers['User-Agent']=='PoligonLoot/'+self.server.version
        assert data['version']==self.server.version
        assert all(data[key].startswith('iVBORw0KGgo') for key in ('selection','result'))
        if not self.server.status:
            self.close_connection = True
            return
        self.send_response(self.server.status)
        if self.server.status==302:
            self.send_header('Location','/elsewhere')
        self.end_headers()
        self.wfile.write(b'{"number":39}')


@contextmanager
def serve(context=None):
    with HTTPServer(('127.0.0.1',0),Stub) as server:
        server.calls = []
        if context:
            server.socket = context.wrap_socket(server.socket,server_side=True)
        thread = Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def check(app_root, folder):
    sys.path.insert(0,str(app_root.resolve()))
    from PIL import Image
    import desktop
    from updater import VERSION

    key, cert = folder/'key.pem', folder/'cert.pem'
    subprocess.run(['openssl','req','-new','-newkey','rsa:2048','-nodes','-x509','-days','1',
                    '-subj','/CN=localhost','-addext','subjectAltName=IP:127.0.0.1,DNS:localhost',
                    '-keyout',str(key),'-out',str(cert)],check=True,capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert,key)
    context.set_alpn_protocols(['http/1.1'])
    system = ssl.create_default_context()
    assert system.check_hostname and system.verify_mode==ssl.CERT_REQUIRED
    if sys.platform=='win32':
        assert system.cert_store_stats()['x509_ca']>0
    print('Report client',VERSION,sys.version.split()[0],ssl.OPENSSL_VERSION,
          'system CA count',system.cert_store_stats()['x509_ca'])

    def send():
        return desktop.save_feedback(Image.new('RGB',(43,78),'red'),[],{},remote=True)

    with serve(context) as server, serve() as proxy:
        server.version,server.status = VERSION,200
        desktop.REPORT_URL = f'https://127.0.0.1:{server.server_port}/report'
        if (desktop.USE_WINHTTP and os.environ.get('RUNNER_ENVIRONMENT')=='github-hosted'
                and os.environ.get('GITHUB_ACTIONS')=='true'):
            print('Testing WinHTTP with an untrusted localhost issuer')
            desktop.REPORT_URL = f'https://localhost:{server.server_port}/report'
            try:
                send()
            except desktop.ReportTransportError as error:
                assert error.code in (12175,12045),error.code
            else:
                raise AssertionError('WinHTTP trusted an unknown issuer')
            assert not server.calls
            # Only the disposable hosted Windows job installs this freshly
            # generated localhost certificate, then removes that exact entry.
            der = folder/'localhost.cer'
            der.write_bytes(ssl.PEM_cert_to_DER_cert(cert.read_text()))
            def store(action):
                # Use the Windows certificate API on the disposable VM.
                script = """
                    $ErrorActionPreference = 'Stop'
                    $leaf = [Security.Cryptography.X509Certificates.X509Certificate2]::new($env:TEST_CERT)
                    $root = [Security.Cryptography.X509Certificates.X509Store]::new('Root','LocalMachine')
                    $root.Open('ReadWrite')
                    try { $root.ACTION($leaf) } finally { $root.Close() }
                """
                subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',
                                script.replace('ACTION',action)],check=True,timeout=25,
                               env=dict(os.environ,TEST_CERT=str(der)))
            store('Add')
            try:
                assert 'HTTP 404' in desktop.report_probe()
                assert send()==39
                for status in (302,307,403,407,413,429,502,503):
                    server.status = status
                    try:
                        send()
                    except HTTPError as error:
                        assert error.code==status
                    else:
                        raise AssertionError(status)
                assert server.calls==['HEAD /report']+['/report']*9,server.calls
                print('Verified WinHTTP HEAD, strict TLS, POST, redirects and error statuses')
            finally:
                store('Remove')
            server.status = 200
            server.calls.clear()
            desktop.REPORT_URL = f'https://127.0.0.1:{server.server_port}/report'
        desktop.USE_WINHTTP = False
        # Scope the proxy and trust settings to this test process. Neither
        # the system certificate store nor the production endpoint is touched.
        with patch.dict(os.environ,{'no_proxy':'127.0.0.1','NO_PROXY':'127.0.0.1'}):
            try:
                send()
            except URLError as error:
                assert isinstance(error.reason,ssl.SSLCertVerificationError)
                assert 'сертификат' in desktop.report_error(error)
            else:
                raise AssertionError('Accepted an untrusted issuer')
            assert not server.calls
            with patch.dict(os.environ,SSL_CERT_FILE=str(cert)):
                assert send()==39 and server.calls==['/report']
                rejected = (302,403,407,413,429,502,503)
                for status in rejected:
                    server.status = status
                    try:
                        send()
                    except HTTPError as error:
                        assert error.code==status
                        error.close()
                    else:
                        raise AssertionError(status)
                server.status = 0
                try:
                    send()
                except (ConnectionError,URLError) as error:
                    assert 'мог дойти' in desktop.report_error(error)
                else:
                    raise AssertionError('Missing response was accepted')
                with patch.dict(os.environ,{'no_proxy':'','NO_PROXY':'',
                        'https_proxy':f'http://127.0.0.1:{proxy.server_port}'}):
                    try:
                        send()
                    except URLError as error:
                        assert '407' in desktop.report_error(error)
                    else:
                        raise AssertionError('Proxy refusal was ignored')
                assert proxy.calls==['proxy']
                assert server.calls==['/report']*(2+len(rejected))
    print('Verified strict TLS, POST /report, no redirects, HTTP errors, disconnect and proxy 407')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root',type=Path,default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='loot-tls-') as temp:
        os.environ['LOCALAPPDATA'] = temp
        try:
            check(args.app_root,Path(temp))
        finally:
            if 'desktop' in sys.modules:
                sys.modules['desktop'].catalog.db.close()
