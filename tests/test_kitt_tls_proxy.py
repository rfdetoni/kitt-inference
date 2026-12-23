"""Exercise the LAN TLS bridge without loading a model or using a GPU."""
from contextlib import redirect_stderr
import http.client
import io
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
    def test_sse_terminal_forwarded_and_eof_diagnostics_opt_in(self):
        from tools.kitt_tls_proxy import Server

        body = b': keep-alive\n\ndata: {"choices":[{"delta":{"content":"private fixture"}}]}\n\ndata: [DONE]\n\n'
        key = b'test-key-test-key-test-key-test-key'

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(body[:32]); self.wfile.flush()
                self.wfile.write(body[32:]); self.wfile.flush()

            def log_message(self, *args):
                pass

        with http.server.HTTPServer(('127.0.0.1', 0), Handler) as upstream:
            worker = threading.Thread(target=upstream.serve_forever, daemon=True)
            worker.start()
            try:
                for diagnostics in (False, True):
                    with self.subTest(diagnostics=diagnostics), Server(
                            ('127.0.0.1', 0), None, upstream.server_address, key, diagnostics) as bridge:
                        errors = io.StringIO()
                        with redirect_stderr(errors):
                            relay = threading.Thread(target=bridge.serve_forever, daemon=True)
                            relay.start()
                            try:
                                conn = http.client.HTTPConnection(*bridge.server_address, timeout=5)
                                conn.request('POST', '/v1/chat/completions', body=b'private prompt',
                                             headers={'Authorization': 'Bearer ' + key.decode()})
                                response = conn.getresponse()
                                self.assertEqual((response.status, response.read()), (200, body))
                                conn.close()
                            finally:
                                bridge.shutdown(); relay.join(5)
                        if diagnostics:
                            log = errors.getvalue()
                            self.assertIn('KITT LAN relay: upstream_eof', log)
                            self.assertIn('bytes_to_client=', log)
                            for sensitive in ('private fixture', 'private prompt', key.decode(), '127.0.0.1'):
                                self.assertNotIn(sensitive, log)
                        else:
                            self.assertEqual(errors.getvalue(), '')
            finally:
                upstream.shutdown(); worker.join(5)

    def test_connect_failure_metadata_is_logged_without_opt_in(self):
        from tools.kitt_tls_proxy import Server

        key = b'test-key-test-key-test-key-test-key'
        with socket.socket() as refused:
            refused.bind(('127.0.0.1', 0))  # reserved, but not listening
            with Server(('127.0.0.1', 0), None, refused.getsockname(), key) as bridge:
                errors = io.StringIO()
                with redirect_stderr(errors):
                    relay = threading.Thread(target=bridge.serve_forever, daemon=True)
                    relay.start()
                    try:
                        conn = http.client.HTTPConnection(*bridge.server_address, timeout=5)
                        conn.request('POST', '/v1/chat/completions', body=b'private prompt',
                                     headers={'Authorization': 'Bearer ' + key.decode()})
                        with self.assertRaises(http.client.RemoteDisconnected):
                            conn.getresponse()
                        conn.close()
                    finally:
                        bridge.shutdown(); relay.join(5)
                log = errors.getvalue()
                self.assertIn('KITT LAN relay: upstream_connect_error', log)
                for sensitive in ('private prompt', key.decode(), '127.0.0.1'):
                    self.assertNotIn(sensitive, log)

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
            for path in ('import', 'import-binary', 'export-binary'):
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
                conn.request('POST', '/v1/kitt/state/' + path, body=b'secret fixture',
                             headers={'Authorization': 'Bearer ' + key})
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
            binary = b'KITTSTB1' + bytes(range(256)) * 2048
            def respond():
                with upstream:
                    for _ in range(4):
                        conn, _ = upstream.accept()
                        with conn:
                            stream = conn.makefile('rb')
                            request = stream.readline().rstrip(b'\r\n')
                            headers = {}
                            while (line := stream.readline().rstrip(b'\r\n')):
                                name, value = line.split(b':', 1)
                                headers[name.lower()] = value.strip()
                            body = stream.read(int(headers.get(b'content-length', 0)))
                            stream.close()
                            received.append((request, headers, body))
                            status = b'200 OK' if headers.get(b'authorization') == b'Bearer test-key-test-key-test-key-test-key' else b'401 Unauthorized'
                            if request.startswith(b'POST /v1/kitt/state/import-binary '):
                                conn.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: application/vnd.kitt.state-binary\r\n'
                                    + f'Content-Length: {len(body)}\r\nConnection: close\r\n\r\n'.encode('ascii'))
                                for start in range(0, len(body), 16384):
                                    conn.sendall(body[start:start+16384])
                            elif request.startswith(b'POST '):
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
                self.assertEqual((c.getresponse().status, received[-1][0].split(b' ')[1]), (200, b'/v1/kitt/state/import'))
                c.close()
                c = http.client.HTTPSConnection('127.0.0.1', port, context=context, timeout=10)
                c.request('POST', '/v1/kitt/state/import-binary', body=binary, headers={
                    'Authorization': 'Bearer test-key-test-key-test-key-test-key',
                    'Content-Type': 'application/vnd.kitt.state-binary',
                })
                response = c.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader('Content-Type'), 'application/vnd.kitt.state-binary')
                self.assertEqual(response.read(), binary)
                self.assertEqual(received[-1][0].split(b' ')[1], b'/v1/kitt/state/import-binary')
                self.assertEqual(received[-1][1][b'content-type'], b'application/vnd.kitt.state-binary')
                self.assertEqual(received[-1][2], binary)
                c.close()
                worker.join(10)
                self.assertFalse(worker.is_alive())
            finally:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()
