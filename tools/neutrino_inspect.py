#!/usr/bin/env python3
"""Inspect published Neutrino-2 weight containers; not an inference backend."""
import argparse
import collections
import hashlib
import json
import math
import os
import re
import struct
import sys
import zlib


SERVER_MAGIC = b"FERMV510"
MAC_MAGIC = b"FV51MAC1"
MAX_HEADER = 4 << 20
MAX_ENTRIES = 8192
DTYPE_BYTES = {"|u1": 1, "|i1": 1, "<f2": 2, "<f4": 4, "<u4": 4}
PUBLISHED = {
    SERVER_MAGIC: (4_795_427_584, "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be"),
    MAC_MAGIC: (4_841_920_896, "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bounded_int(value, maximum, field, minimum=0):
    require(type(value) is int and minimum <= value <= maximum, f"invalid {field}")
    return value


def exact_read(stream, n):
    data = stream.read(n)
    require(len(data) == n, "truncated header")
    return data


def metadata_json(data):
    def distinct_pairs(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    def invalid_constant(_):
        raise ValueError("nonfinite JSON constant")

    obj = json.loads(data, object_pairs_hook=distinct_pairs, parse_constant=invalid_constant)
    require(isinstance(obj, dict), "invalid metadata object")
    return obj


def array_length(shape, itemsize):
    require(isinstance(shape, list) and 1 <= len(shape) <= 8, "invalid array shape")
    elements = math.prod(bounded_int(n, 1 << 40, "shape dimension", 1) for n in shape)
    return elements * itemsize


def entries_of(meta):
    entries = meta.get("entries")
    require(isinstance(entries, list) and 0 < len(entries) <= MAX_ENTRIES, "invalid entry count")
    return entries


def read_server(stream, total):
    length = bounded_int(struct.unpack("<I", exact_read(stream, 4))[0], MAX_HEADER, "compressed header length", 1)
    digest = exact_read(stream, 32)
    comp = exact_read(stream, length)
    require(hashlib.sha256(comp).digest() == digest, "compressed header checksum mismatch")
    inflater = zlib.decompressobj()
    raw = inflater.decompress(comp, MAX_HEADER + 1)
    require(len(raw) <= MAX_HEADER and inflater.eof and not inflater.unused_data and not inflater.unconsumed_tail,
            "invalid or oversized compressed metadata")
    meta = metadata_json(raw)
    require(meta.get("format") == "fermion_v51_wire_v1", "unknown server format")
    require(meta.get("total_bytes") == total, "unexpected declared server size")
    header_end = bounded_int(meta.get("header_bytes"), MAX_HEADER, "header extent", 44 + length)
    require(not any(exact_read(stream, header_end - 44 - length)), "nonzero reserved header padding")
    offset, seen, kinds = header_end, set(), collections.Counter()
    for entry in entries_of(meta):
        require(isinstance(entry, list) and len(entry) == 3, "invalid wire entry")
        desc, nbytes, checksum = entry
        require(isinstance(desc, list) and 4 <= len(desc) <= 5, "invalid wire descriptor")
        group, name, kind = desc[:3]
        require(all(isinstance(v, str) and v for v in (group, name, kind)), "invalid wire entry name")
        key = (group, name)
        require(key not in seen, "duplicate wire entry")
        seen.add(key)
        kinds[kind] += 1
        if kind == "const":
            require(len(desc) == 5 and type(nbytes) is int and nbytes == 0 and checksum is None,
                    "invalid wire constant")
            continue
        nbytes = bounded_int(nbytes, total - offset, "payload extent", 1)
        require(isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum), "invalid payload digest")
        if kind == "array":
            require(len(desc) == 5 and isinstance(desc[3], str) and desc[3] in DTYPE_BYTES,
                    "unsupported wire array dtype")
            require(array_length(desc[4], DTYPE_BYTES[desc[3]]) == nbytes, "wire array length mismatch")
        else:
            # Vocab and side payloads are opaque to this tool, not decoded.
            require(kind in {"side_v51", "vocab"} and len(desc) == 4 and isinstance(desc[3], dict),
                    "unsupported wire payload kind")
        offset += nbytes
    require(offset == total, "wire payloads do not cover the declared size")
    return meta["format"], header_end, dict(kinds), len(raw)


def read_mac(stream, total):
    length = bounded_int(struct.unpack("<Q", exact_read(stream, 8))[0], MAX_HEADER, "JSON header length", 1)
    meta = metadata_json(exact_read(stream, length))
    require(meta.get("format") == "fermion_v51_mac_v1", "unknown Mac format")
    ranges, seen = [], set()
    for entry in entries_of(meta):
        require(isinstance(entry, dict), "invalid Mac descriptor")
        name, dtype = entry.get("name"), entry.get("dtype")
        require(isinstance(name, str) and name and name not in seen, "invalid or duplicate Mac tensor name")
        seen.add(name)
        require(isinstance(dtype, str) and dtype in DTYPE_BYTES, "unsupported Mac array dtype")
        offset = bounded_int(entry.get("offset"), total, "tensor offset", length + 16)
        nbytes = bounded_int(entry.get("nbytes"), total - offset, "tensor extent", 1)
        require(array_length(entry.get("shape"), DTYPE_BYTES[dtype]) == nbytes, "Mac array length mismatch")
        ranges.append((offset, offset + nbytes))
    ranges.sort()
    prev = length + 16
    for start, end in ranges:
        require(start >= prev, "overlapping Mac tensors")
        prev = end
    require(prev == total, "Mac tensor extents do not reach declared size")
    return meta["format"], ranges[0][0], {"array": len(ranges)}, length


def inspect(stream, actual_size, *, header_only=False, verify=False):
    magic = exact_read(stream, 8)
    require(magic in PUBLISHED, "unsupported weight magic (expected FERMV510 or FV51MAC1)")
    total, expected_sha = PUBLISHED[magic]
    require(actual_size == total or header_only and actual_size < total, "weights size does not match published release")
    require(not verify or (actual_size == total and not header_only), "full file required for SHA-256 verification")
    fmt, header_end, kinds, json_bytes = (read_server if magic == SERVER_MAGIC else read_mac)(stream, total)
    verified = False
    if verify:
        stream.seek(0)
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha, "published SHA-256 mismatch")
        verified = True
    return {
        "format": fmt,
        "magic": magic.decode("ascii"),
        "published_bytes": total,
        "file_bytes": actual_size,
        "first_payload_offset": header_end,
        "metadata_json_bytes": json_bytes,
        "entry_counts": kinds,
        "expected_release_sha256": expected_sha,
        "complete_file": actual_size == total,
        "published_sha256_verified": verified,
        "native_decode_supported": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="local Neutrino-2 .weights file (never downloads)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--header-only", action="store_true", help="allow a prefix capture; payload is not validated")
    group.add_argument("--verify", action="store_true", help="verify the complete file against its published SHA-256")
    args = parser.parse_args()
    try:
        with open(args.weights, "rb") as stream:
            result = inspect(stream, os.fstat(stream.fileno()).st_size, header_only=args.header_only, verify=args.verify)
    except (OSError, ValueError, TypeError, OverflowError, RecursionError, zlib.error, struct.error) as exc:
        parser.exit(1, f"Unable to inspect weights: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.exit(main())
