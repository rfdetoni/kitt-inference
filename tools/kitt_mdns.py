#!/usr/bin/env python3
"""Advertise a ready KITT LAN endpoint through local Avahi."""
import argparse
import http.client
import json
import os
import random
import signal
import socket
import ssl
import subprocess
import sys
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', required=True)
    parser.add_argument('--interface', required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--cert')
    parser.add_argument('--http', action='store_true')
    args = parser.parse_args()
    if args.http == bool(args.cert):
        parser.error('use --http or provide --cert')
    key = os.environ.get('KITT_INFERENCE_API_KEY', '')
    if key and (len(key) < 32 or any(not 33 <= ord(c) <= 126 for c in key)):
        parser.error('a strong KITT_INFERENCE_API_KEY is required')
    if not 1 <= args.port <= 65535:
        parser.error('invalid port')
    try:
        import dbus
        from dbus.mainloop.glib import DBusGMainLoop
        from gi.repository import GLib
    except ImportError as error:
        print(f'mDNS unavailable; direct HTTPS remains available: {error}', file=sys.stderr)
        return
    try:
        DBusGMainLoop(set_as_default=True)
        bus = dbus.SystemBus()
        avahi = dbus.Interface(bus.get_object('org.freedesktop.Avahi', '/'), 'org.freedesktop.Avahi.Server')
        if str(avahi.GetHostNameFqdn()).rstrip('.').lower() != args.host.rstrip('.').lower():
            raise ValueError('mDNS hostname changed')
        if not args.http:
            subprocess.run(['openssl', 'x509', '-in', args.cert, '-noout', '-checkhost', args.host],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        group = dbus.Interface(bus.get_object('org.freedesktop.Avahi', avahi.EntryGroupNew()), 'org.freedesktop.Avahi.EntryGroup')
        interface = socket.if_nametoindex(args.interface)
        context = None if args.http else ssl.create_default_context(cafile=args.cert)
    except (OSError, ValueError, subprocess.CalledProcessError, dbus.DBusException) as error:
        print(f'mDNS unavailable; direct HTTPS remains available: {error}', file=sys.stderr)
        return
    loop = GLib.MainLoop()
    state = {'id': None, 'collisions': 0}

    def clear():
        if state['id'] is not None:
            group.Reset()
            state['id'] = None

    def collision():
        state['collisions'] += 1
        if state['collisions'] <= 5:
            GLib.timeout_add(random.randint(500, 2000), lambda: (poll(), False)[1])
        else:
            print('mDNS name collision; direct HTTPS remains available.', file=sys.stderr)
            loop.quit()

    def poll():
        connection = (http.client.HTTPConnection(args.ip, args.port, timeout=3) if args.http else
                      http.client.HTTPSConnection(args.ip, args.port, context=context, timeout=3))
        try:
            if str(avahi.GetHostNameFqdn()).rstrip('.').lower() != args.host.rstrip('.').lower():
                raise ValueError('mDNS hostname changed')
            connection.request('GET', '/props', headers={'Authorization': 'Bearer ' + key} if key else {})
            response = connection.getresponse()
            data = response.read(65537)
            if response.status != 200 or len(data) > 65536:
                raise ValueError('endpoint not ready')
            props = json.loads(data)
            server_id = str(uuid.UUID(props['server_id']))
            if not props.get('loaded_model'):
                raise ValueError('model not ready')
            if state['id'] != server_id:
                clear()
                suffix = f"-{state['collisions']}" if state['collisions'] else ''
                txt = dbus.Array([dbus.ByteArray(x.encode()) for x in ('v=1', 'uuid=' + server_id, 'tls=' + ('0' if args.http else '1'))], signature='ay')
                state['id'] = server_id
                group.AddService(interface, 0, 0, 'KITT ' + server_id[:8] + suffix,
                                 '_kitt-inference._tcp', '', '', args.port, txt)
                group.Commit()
        except dbus.DBusException as error:
            try:
                clear()
            except dbus.DBusException:
                pass
            if error.get_dbus_name() == 'org.freedesktop.Avahi.CollisionError':
                collision()
        except (OSError, ValueError, KeyError, TypeError):
            try:
                clear()
            except dbus.DBusException:
                pass
        finally:
            connection.close()
        return True

    def changed(new_state, _error):
        if int(new_state) == 2:
            print(f"KITT {'HTTP' if args.http else 'HTTPS'} advertised on the selected LAN interface.", flush=True)
        elif int(new_state) == 3:
            clear()
            collision()
        elif int(new_state) == 4:
            print('mDNS registration failed; direct HTTPS remains available.', file=sys.stderr)
            loop.quit()

    group.connect_to_signal('StateChanged', changed)
    def stop(*_):
        loop.quit()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    GLib.timeout_add_seconds(3, poll)
    try:
        loop.run()
    finally:
        try:
            group.Free()
        except dbus.DBusException:
            pass


if __name__ == '__main__':
    main()
