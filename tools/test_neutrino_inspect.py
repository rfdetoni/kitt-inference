"""Synthetic wire and Mac fixtures: no restricted weights or proprietary software."""
import hashlib
import io
import json
import struct
import unittest
from unittest.mock import patch
import zlib

import neutrino_inspect as ni


def wire_data(entries=None, *, payload=b"\x01\x02", padding_byte=0):
    header_bytes = 512
    if entries is None:
        entries = [[['L0', 'shape', 'const', '<i8', [2]], 0, None],
                   [['L0', 'sc', 'array', '|u1', [2]], len(payload), hashlib.sha256(payload).hexdigest()]]
    obj = {"format": "fermion_v51_wire_v1", "total_bytes": header_bytes + len(payload),
           "header_bytes": header_bytes, "entries": entries}
    zipped = zlib.compress(json.dumps(obj).encode())
    return (ni.SERVER_MAGIC + struct.pack("<I", len(zipped)) + hashlib.sha256(zipped).digest() + zipped
            + bytes([padding_byte]) * (header_bytes - 44 - len(zipped)) + payload)


def mac_data(entries=None):
    if entries is None:
        entries = [{"name": "foo", "offset": 512, "nbytes": 2, "shape": [1], "dtype": "<f2"}]
    header = json.dumps({"format": "fermion_v51_mac_v1", "entries": entries}).encode()
    assert len(header) < 512 - 16
    return ni.MAC_MAGIC + struct.pack("<Q", len(header)) + header + bytes(512 - 16 - len(header)) + b"\x01\x02"


class InspectorTests(unittest.TestCase):
    def inspect(self, data, **kwargs):
        with patch.dict(ni.PUBLISHED, {data[:8]: (len(data), hashlib.sha256(data).hexdigest())}):
            return ni.inspect(io.BytesIO(data), len(data), **kwargs)

    def test_wire(self):
        result = self.inspect(wire_data(), verify=True)
        self.assertTrue(result["published_sha256_verified"])
        self.assertFalse(result["native_decode_supported"])
        self.assertEqual(result["first_payload_offset"], 512)
        self.assertEqual(result["entry_counts"], {"const": 1, "array": 1})

    def test_mac(self):
        result = self.inspect(mac_data(), verify=True)
        self.assertTrue(result["published_sha256_verified"])
        self.assertEqual(result["entry_counts"], {"array": 1})

    def test_header_prefix(self):
        full = wire_data()
        prefix = full[:512]
        with patch.dict(ni.PUBLISHED, {ni.SERVER_MAGIC: (len(full), hashlib.sha256(full).hexdigest())}):
            result = ni.inspect(io.BytesIO(prefix), len(prefix), header_only=True)
            self.assertFalse(result["complete_file"])
            self.assertFalse(result["published_sha256_verified"])
            with self.assertRaisesRegex(ValueError, "size"):
                ni.inspect(io.BytesIO(prefix), len(prefix))

    def test_wrong_hash(self):
        full = wire_data()
        corrupted = full[:-1] + b"\x03"
        with patch.dict(ni.PUBLISHED, {ni.SERVER_MAGIC: (len(full), hashlib.sha256(full).hexdigest())}):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                ni.inspect(io.BytesIO(corrupted), len(corrupted), verify=True)

    def test_invalid_header_digest(self):
        data = bytearray(wire_data())
        data[12] ^= 1
        with self.assertRaisesRegex(ValueError, "header checksum"):
            self.inspect(bytes(data))

    def test_padding_rejected(self):
        with self.assertRaisesRegex(ValueError, "padding"):
            self.inspect(wire_data(padding_byte=1))

    def test_duplicate_wire_entry(self):
        entry = [['L0', 'same', 'const', '<i8', [2]], 0, None]
        with self.assertRaisesRegex(ValueError, "duplicate wire entry"):
            self.inspect(wire_data([entry, entry]))

    def test_bad_wire_array_length(self):
        with self.assertRaisesRegex(ValueError, "array length"):
            self.inspect(wire_data([[['L0', 'sc', 'array', '|u1', [3]], 2, '0'*64]]))

    def test_mac_overlap(self):
        entries = [{"name": n, "offset": 512, "nbytes": 2, "shape": [1], "dtype": "<f2"} for n in ('a', 'b')]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.inspect(mac_data(entries))

    def test_mac_bad_dtype(self):
        with self.assertRaisesRegex(ValueError, "dtype"):
            self.inspect(mac_data([{"name": "a", "offset": 512, "nbytes": 2, "shape": [1], "dtype": "object"}]))

    def test_oversized_compressed_header(self):
        comp = zlib.compress(b"A" * (ni.MAX_HEADER + 1))
        data = ni.SERVER_MAGIC + struct.pack("<I", len(comp)) + hashlib.sha256(comp).digest() + comp
        with self.assertRaisesRegex(ValueError, "oversized compressed"):
            self.inspect(data)

    def test_duplicate_json_and_nonfinite(self):
        for payload in [b'{"a":1,"a":2}', b'{"a":NaN}']:
            with self.assertRaises(ValueError):
                ni.metadata_json(payload)


if __name__ == '__main__':
    unittest.main()
