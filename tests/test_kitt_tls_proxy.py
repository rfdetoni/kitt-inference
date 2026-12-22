"""Exercise the LAN TLS bridge without loading a model or using a GPU."""
import http.client
import http.server
import os
from pathlib import Path
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TlsBridgeTest(unittest.TestCase):
    def test_http_without_key_forwards_request(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'OK')

            def log_message(self, *args):
                pass

        upstream = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=upstream.serve_forever, daemon=True)
        worker.start()
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        env = dict(os.environ)
        env.pop('KITT_INFERENCE_API_KEY', None)
        proc = subprocess.Popen(['python3', str(ROOT / 'tools/kitt_tls_proxy.py'), '--http',
                                 '--bind', '127.0.0.1', '--port', str(port),
                                 '--target-port', str(upstream.server_port)], env=env)
        try:
            for _ in range(100):
                try:
                    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=1)
                    conn.request('GET', '/v1/models')
                    response = conn.getresponse()
                    self.assertEqual((response.status, response.read()), (200, b'OK'))
                    conn.close()
                    break
                except OSError:
                    if proc.poll() is not None:
                        self.fail('HTTP bridge exited during startup')
                    time.sleep(.05)
            else:
                self.fail('HTTP bridge did not start')
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            conn.request('GET', '/v1/kitt/state/descriptor?slot=0')
            self.assertEqual(conn.getresponse().status, 403)
            conn.close()
            for headers in ({'Origin': 'https://example.invalid'}, {'Host': 'attacker.invalid'}):
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
                conn.request('GET', '/v1/models', headers=headers)
                with self.assertRaises(http.client.RemoteDisconnected):
                    conn.getresponse()
                conn.close()
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            upstream.shutdown()
            upstream.server_close()
            worker.join(10)

    def test_http_requires_key_and_forwards_request(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'OK')

            def log_message(self, *args):
                pass

        upstream = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=upstream.serve_forever, daemon=True)
        worker.start()
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        key = 'test-key-test-key-test-key-test-key'
        proc = subprocess.Popen(['python3', str(ROOT / 'tools/kitt_tls_proxy.py'), '--http',
                                 '--bind', '127.0.0.1', '--port', str(port),
                                 '--target-port', str(upstream.server_port)],
                                env=dict(os.environ, KITT_INFERENCE_API_KEY=key))
        try:
            for _ in range(100):
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=.1):
                        break
                except OSError:
                    if proc.poll() is not None:
                        self.fail('HTTP bridge exited during startup')
                    time.sleep(.05)
            for headers, expected in [({}, 401), ({'Authorization': 'Bearer ' + key}, 200)]:
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
                conn.request('GET', '/v1/models', headers=headers)
                response = conn.getresponse()
                self.assertEqual(response.status, expected)
                if expected == 200:
                    self.assertEqual(response.read(), b'OK')
                conn.close()
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            conn.request('POST', '/v1/kitt/state/import', body=b'secret fixture', headers={'Authorization': 'Bearer ' + key})
            self.assertEqual(conn.getresponse().status, 403)
            conn.close()
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            upstream.shutdown()
            upstream.server_close()
            worker.join(10)

    def test_tls_and_authorization_reach_local_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = Path(tmp) / 'cert.pem', Path(tmp) / 'key.pem'
            subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
                            '-days', '1', '-subj', '/CN=localhost',
                            '-addext', 'subjectAltName=IP:127.0.0.1',
                            '-keyout', str(key), '-out', str(cert)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            upstream = socket.socket()
            upstream.bind(('127.0.0.1', 0))
            upstream.listen()
            upstream.settimeout(10)
            received = []
            def respond():
                with upstream:
                    for _ in range(3):
                        conn, _ = upstream.accept()
                        with conn:
                            data = b''
                            while b'\r\n\r\n' not in data:
                                data += conn.recv(4096)
                            received.append(data.split(b'\r\n', 1)[0])
                            status = b'200 OK' if b'Authorization: Bearer test-key-test-key-test-key-test-key\r\n' in data else b'401 Unauthorized'
                            if data.startswith(b'POST '):
                                conn.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nab')
                                time.sleep(.1)
                                conn.sendall(b'cd')
                            else:
                                conn.sendall(b'HTTP/1.1 ' + status + b'\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
            worker = threading.Thread(target=respond, daemon=True)
            worker.start()
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0))
                port = probe.getsockname()[1]
            proc = subprocess.Popen(['python3', str(ROOT / 'tools/kitt_tls_proxy.py'),
                                     '--bind', '127.0.0.1', '--port', str(port),
                                     '--target-port', str(upstream.getsockname()[1]),
                                     '--cert', str(cert), '--key', str(key)],
                                    env=dict(os.environ, KITT_INFERENCE_API_KEY='test-key-test-key-test-key-test-key'))
            try:
                for _ in range(100):
                    try:
                        with socket.create_connection(('127.0.0.1', port), timeout=.1):
                            break
                    except OSError:
                        if proc.poll() is not None:
                            self.fail('TLS bridge exited during startup')
                        time.sleep(.05)
                context = ssl.create_default_context(cafile=str(cert))
                with self.assertRaises(ssl.SSLCertVerificationError):
                    with ssl.create_default_context().wrap_socket(socket.create_connection(('127.0.0.1', port)), server_hostname='127.0.0.1'):
                        pass
                c = http.client.HTTPSConnection('127.0.0.1', port, context=context, timeout=10)
                c.putrequest('GET', '/v1/models')
                c.putheader('Authorization', 'Bearer test-key-test-key-test-key-test-key')
                c.putheader('X-Api-Key', 'test-key-test-key-test-key-test-key')
                c.endheaders()
                self.assertEqual(c.getresponse().status, 401)
                c.close()
                for headers, expected in [({}, 401), ({'Authorization': 'Bearer test-key-test-key-test-key-test-key'}, 200)]:
                    c = http.client.HTTPSConnection('127.0.0.1', port, context=context, timeout=10)
                    c.request('GET', '/v1/models', headers=headers)
                    self.assertEqual(c.getresponse().status, expected)
                    c.close()
                c = http.client.HTTPSConnection('127.0.0.1', port, context=context, timeout=10)
                c.request('POST', '/v1/chat/completions', body=b'{}', headers={'Authorization': 'Bearer test-key-test-key-test-key-test-key'})
                response = c.getresponse()
                self.assertEqual(response.read(2), b'ab')
                self.assertEqual(response.read(), b'cd')
                c.close()
                c = http.client.HTTPSConnection('127.0.0.1', port, context=context, timeout=10)
                c.request('POST', '/v1/kitt/state/import', body=b'fixture', headers={'Authorization': 'Bearer test-key-test-key-test-key-test-key'})
                self.assertEqual((c.getresponse().status, received[-1].split(b' ')[1]), (200, b'/v1/kitt/state/import'))
                c.close()
                worker.join(10)
                self.assertFalse(worker.is_alive())
            finally:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
