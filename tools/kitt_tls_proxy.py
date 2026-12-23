#!/usr/bin/env python3
"""Bounded LAN transport for a local KITT listener with optional API key."""
import argparse
import hmac
import ipaddress
import os
import select
import socket
import socketserver
import ssl
import stat
import sys
import threading
import time


# State bytes contain conversation context. Unlike generic chat on an
# operator-trusted HTTP LAN, state transfer requires authenticated TLS.
def state_transfer_target(target):
    path = target.split(b'?', 1)[0]
    return path == b'/v1/kitt/state' or path.startswith(b'/v1/kitt/state/')


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(self, address, context, target, api_key, diagnostics=False):
        self.context, self.target, self.api_key = context, target, api_key
        self.diagnostics = diagnostics
        self.slots = threading.BoundedSemaphore(32)
        super().__init__(address, Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        # Only authenticated/accepted relay metadata is reported, never request
        # text, credentials, peer addresses or exception strings.
        relay_started = None
        phase = 'header'
        reason = None
        sent_upstream = sent_client = 0
        try:
            self.request.settimeout(10)
            with (self.server.context.wrap_socket(self.request, server_side=True) if self.server.context else self.request) as client:
                header = bytearray()
                deadline = time.monotonic() + 30
                while b'\r\n\r\n' not in header:
                    if len(header) >= 65536 or time.monotonic() >= deadline:
                        return
                    data = client.recv(min(16384, 65536 - len(header)))
                    if not data:
                        return
                    header.extend(data)
                head = bytes(header).split(b'\r\n\r\n', 1)[0]
                request_line = head.split(b'\r\n', 1)[0].split(b' ')
                if len(request_line) != 3:
                    return
                if state_transfer_target(request_line[1]) and (not self.server.context or not self.server.api_key):
                    client.sendall(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
                    return
                credentials = []
                for line in head.split(b'\r\n')[1:]:
                    name, sep, value = line.partition(b':')
                    if not sep:
                        return
                    if name.lower() == b'authorization':
                        value = value.strip(b' \t')
                        credentials.append(value[7:] if value.startswith(b'Bearer ') else b'')
                    elif name.lower() == b'x-api-key':
                        credentials.append(value.strip(b' \t'))
                if self.server.api_key and (len(credentials) != 1 or not hmac.compare_digest(credentials[0], self.server.api_key)):
                    client.sendall(b'HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
                    return
                if not self.server.api_key:
                    lines = head.split(b'\r\n')
                    hosts = [i for i, line in enumerate(lines[1:], 1) if line.partition(b':')[0].lower() == b'host']
                    expected_host = f'{self.server.server_address[0]}:{self.server.server_address[1]}'.encode('ascii')
                    if (len(hosts) != 1 or lines[hosts[0]].partition(b':')[2].strip().lower() != expected_host
                            or any(line.partition(b':')[0].lower() == b'origin' for line in lines[1:])):
                        return
                    lines[hosts[0]] = f'Host: 127.0.0.1:{self.server.target[1]}'.encode('ascii')
                    header = bytearray(b'\r\n'.join(lines) + b'\r\n\r\n' + bytes(header).split(b'\r\n\r\n', 1)[1])
                relay_started = time.monotonic()
                phase = 'upstream_connect'
                with socket.create_connection(self.server.target, timeout=10) as upstream:
                    client.settimeout(30)
                    upstream.settimeout(30)
                    phase = 'upstream_write'
                    upstream.sendall(header)
                    sent_upstream = len(header)
                    last_activity = time.monotonic()
                    while True:
                        phase = 'relay_wait'
                        ready, _, _ = select.select([client, upstream], [], [], 1)
                        if self.server.context and client.pending() and client not in ready:
                            ready.append(client)
                        if not ready and time.monotonic() - last_activity >= 900:
                            reason = 'idle_timeout'
                            break
                        for source in ready:
                            from_client = source is client
                            side = 'client' if from_client else 'upstream'
                            phase = side + '_read'
                            data = source.recv(65536)
                            if not data:
                                reason = side + '_eof'
                                return
                            phase = ('upstream' if from_client else 'client') + '_write'
                            (upstream if from_client else client).sendall(data)
                            if from_client:
                                sent_upstream += len(data)
                            else:
                                sent_client += len(data)
                            last_activity = time.monotonic()
        except (OSError, ssl.SSLError) as exc:
            reason = phase + ('_timeout' if isinstance(exc, TimeoutError) else '_error')
        finally:
            # An EOF alone cannot distinguish an ordinary HTTP close from a
            # truncated SSE reply. Keep normal closes quiet unless diagnostics
            # are explicitly requested; always report relay I/O failures.
            if relay_started is not None and reason is not None and (
                    self.server.diagnostics or reason not in ('client_eof', 'upstream_eof')):
                elapsed_ms = int((time.monotonic() - relay_started) * 1000)
                print(f'[{time.strftime("%H:%M:%S")}] KITT LAN relay: {reason} elapsed_ms={elapsed_ms} '
                      f'bytes_to_upstream={sent_upstream} bytes_to_client={sent_client}',
                      file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--target-port', type=int, required=True)
    parser.add_argument('--http', action='store_true', help='serve plaintext HTTP on a trusted LAN')
    parser.add_argument('--cert')
    parser.add_argument('--key')
    args = parser.parse_args()
    if args.http and (args.cert or args.key) or not args.http and not (args.cert and args.key):
        parser.error('use --http or provide both --cert and --key')
    address = ipaddress.ip_address(args.bind)
    if address.version != 4 or not address.is_private or address.is_unspecified or address.is_multicast:
        parser.error('--bind must be a specific private IPv4 address')
    if not 1 <= args.port <= 65535 or not 1 <= args.target_port <= 65535:
        parser.error('ports must be between 1 and 65535')
    api_key = os.environ.get('KITT_INFERENCE_API_KEY', '')
    if api_key and (len(api_key) < 32 or any(not 33 <= ord(c) <= 126 for c in api_key)):
        parser.error('KITT_INFERENCE_API_KEY must contain at least 32 printable ASCII characters without spaces')
    if not args.http and os.name == 'posix':
        key_stat = os.lstat(args.key)
        if not stat.S_ISREG(key_stat.st_mode) or key_stat.st_uid != os.getuid() or key_stat.st_mode & 0o077:
            parser.error('TLS private key must be owned by the current user and private')
    context = None
    if not args.http:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(args.cert, args.key)
    with Server((args.bind, args.port), context, ('127.0.0.1', args.target_port), api_key.encode('ascii'),
                diagnostics=os.environ.get('KITT_INFERENCE_LAN_DIAGNOSTICS') == '1') as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
