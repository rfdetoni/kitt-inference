"""Opt-in integration check against the machine's Avahi daemon and LAN interface."""
import http.server
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import tempfile
import threading
import unittest
import uuid


@unittest.skipUnless(os.environ.get('KITT_INFERENCE_TEST_MDNS') == '1', 'requires an Avahi daemon and LAN')
class MdnsTest(unittest.TestCase):
    def test_advertise_and_withdraw(self):
        import dbus
        from dbus.mainloop.glib import DBusGMainLoop
        from gi.repository import GLib
        route = subprocess.check_output(['ip', '-4', 'route', 'get', '1.1.1.1'], text=True)
        ip = route.split(' src ')[1].split()[0]
        interface = route.split(' dev ')[1].split()[0]
        index = socket.if_nametoindex(interface)
        server_id, key = str(uuid.uuid4()), 'test-key-test-key-test-key-test-key'
        hostname = subprocess.check_output(['busctl', '--system', 'call', 'org.freedesktop.Avahi', '/',
                                            'org.freedesktop.Avahi.Server', 'GetHostNameFqdn'], text=True).split('"')[1]
        with tempfile.TemporaryDirectory() as directory:
            cert, private = Path(directory) / 'cert', Path(directory) / 'key'
            subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
                            '-subj', '/CN=test', '-addext', f'subjectAltName=IP:{ip},DNS:{hostname}',
                            '-keyout', str(private), '-out', str(cert)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    body = json.dumps({'server_id': server_id, 'loaded_model': 'fixture'}).encode()
                    self.send_response(200 if self.headers.get('Authorization') == 'Bearer ' + key else 401)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def log_message(self, *args):
                    pass
            server = http.server.HTTPServer((ip, 0), Handler)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, private)
            server.socket = context.wrap_socket(server.socket, server_side=True)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            DBusGMainLoop(set_as_default=True)
            bus = dbus.SystemBus()
            avahi = dbus.Interface(bus.get_object('org.freedesktop.Avahi', '/'), 'org.freedesktop.Avahi.Server')
            collision_group = None
            wanted_name = 'KITT ' + server_id[:8]
            if os.environ.get('KITT_INFERENCE_TEST_MDNS_COLLISION') == '1':
                collision_group = dbus.Interface(bus.get_object('org.freedesktop.Avahi', avahi.EntryGroupNew()),
                                                 'org.freedesktop.Avahi.EntryGroup')
                collision_group.AddService(index, 0, 0, wanted_name, '_kitt-inference._tcp', '', '',
                                           server.server_port % 65535 + 1, dbus.Array([], signature='ay'))
                collision_group.Commit()
                wanted_name += '-1'
            browser = bus.get_object('org.freedesktop.Avahi', avahi.ServiceBrowserNew(index, 0, '_kitt-inference._tcp', '', 0))
            found, removed, loop = [], [], GLib.MainLoop()
            def on_add(i, p, name, kind, domain, flags):
                if str(name) == wanted_name:
                    record = avahi.ResolveService(i, p, name, kind, domain, 0, 0)
                    found.extend(bytes(x).decode() for x in record[9])
                    loop.quit()
            def on_remove(i, p, name, kind, domain, flags):
                if str(name) == wanted_name:
                    removed.append(True)
                    loop.quit()
            browser.connect_to_signal('ItemNew', on_add, dbus_interface='org.freedesktop.Avahi.ServiceBrowser')
            browser.connect_to_signal('ItemRemove', on_remove, dbus_interface='org.freedesktop.Avahi.ServiceBrowser')
            proc = subprocess.Popen(['python3', str(Path(__file__).resolve().parents[1] / 'tools/kitt_mdns.py'),
                                     '--ip', ip, '--interface', interface, '--host', hostname,
                                     '--port', str(server.server_port), '--cert', str(cert)],
                                    env=dict(os.environ, KITT_INFERENCE_API_KEY=key),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            def run_for(seconds):
                timeout = GLib.timeout_add_seconds(seconds, lambda: (loop.quit(), False)[1])
                loop.run()
                if GLib.MainContext.default().find_source_by_id(timeout):
                    GLib.source_remove(timeout)
            try:
                run_for(12)
                if not found and proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
                self.assertTrue({'v=1', 'tls=1', 'uuid=' + server_id} <= set(found),
                                found if proc.poll() is None else proc.stdout.read())
                proc.terminate()
                proc.wait(timeout=5)
                run_for(8)
                self.assertTrue(removed, 'advertisement remained after shutdown')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
                proc.stdout.close()
                browser.Free(dbus_interface='org.freedesktop.Avahi.ServiceBrowser')
                if collision_group is not None:
                    collision_group.Free()
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == '__main__':
    unittest.main()
