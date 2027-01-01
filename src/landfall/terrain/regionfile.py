"""Region files: everything about a place in one file, which the game plays from.

docs/region-format.md in the game's repository describes every byte, and src/environment/RegionFile.cpp there reads the same.
A change here is a change there.
"""

import os
import struct
import zlib
from pathlib import Path

import numpy as np

SUFFIX = ".region"
SIGNATURE = b"\x89RGN\r\n\x1a\n"
VERSION = 1
SLOTS, SLOT, BEGINNING = 16, struct.Struct("<QQIIII"), 80  # The two pointers to the list of parts
LINE = struct.Struct("<4siiIQIIII")
PLAIN, DEFLATED, NUMBERS = range(3)
MOST_PARTS, MOST_BYTES = 1 << 16, 1 << 28


def pack(data, packing):
    if packing == PLAIN:
        return data
    if packing == NUMBERS:  # What changes little from one to the next, sorted by its bytes, has long runs of the same
        steps = np.diff(np.frombuffer(data, "<u4"), prepend=np.uint32(0))
        data = steps.astype("<u4").view(np.uint8).reshape(-1, 4).T.tobytes()
    return zlib.compress(data, 6)


def unpack(data, size, packing):
    if packing == PLAIN:
        whole = data
    elif packing in (DEFLATED, NUMBERS):
        unpacker = zlib.decompressobj()
        whole = unpacker.decompress(data, size + 1)
        if not unpacker.eof:
            raise ValueError("it can't be unpacked")
    else:
        raise ValueError("nobody knows how it is packed")
    if len(whole) != size or packing == NUMBERS and size % 4:
        raise ValueError("it has the wrong size")
    if packing == NUMBERS:
        steps = np.frombuffer(whole, np.uint8).reshape(4, -1).T.copy().view("<u4")[:, 0]
        whole = np.cumsum(steps, dtype=np.uint32).astype("<u4").tobytes()
    return whole


class Writer:
    """Writes a file that appears under its name only when it is complete, and has been read again to be sure.

    with Writer(path) as region:
        region.add("INFO", data)
    """

    def __init__(self, path):
        self.path = Path(path)
        self.fresh = self.path.with_name(self.path.name + ".new")
        self.lines = {}

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.fresh, "wb")
        self.file.write(SIGNATURE + struct.pack("<II", VERSION, 0) + bytes(BEGINNING - SLOTS))
        return self

    def add(self, kind, data, packing=DEFLATED, row=0, col=0):
        self.add_packed(kind, pack(data, packing), len(data), packing, row, col)

    def add_packed(self, kind, packed, size, packing, row=0, col=0):
        key = kind.encode("ascii"), row, col
        if len(key[0]) != 4 or key in self.lines or size > MOST_BYTES:
            raise ValueError(f"{kind} {row} {col} can't be a part of {self.path}")
        self.lines[key] = packing, self.file.tell(), len(packed), size, zlib.crc32(packed), 0
        self.file.write(packed)

    def __exit__(self, kind, *_):
        try:
            if kind is None:
                self.finish()
        finally:
            self.file.close()
            self.fresh.unlink(missing_ok=True)

    def finish(self):
        if len(self.lines) > MOST_PARTS:
            raise ValueError(f"{self.path} would have too many parts")
        at, lines = self.file.tell(), b"".join(LINE.pack(*key, *line) for key, line in sorted(self.lines.items()))
        self.file.write(lines)
        edition = 1
        slot = SLOT.pack(edition, at, len(self.lines), zlib.crc32(lines), 0, 0)[:-4]
        self.file.seek(SLOTS + edition % 2 * SLOT.size)
        self.file.write(slot + struct.pack("<I", zlib.crc32(slot)))
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        Region(self.fresh).check()
        os.replace(self.fresh, self.path)


class Region:
    """A file that is there. Reads each part only when it is asked for."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as file:
            head = file.read(BEGINNING)
            if len(head) < BEGINNING or head[:8] != SIGNATURE:
                raise ValueError(f"{path} is not a region")
            if (version := struct.unpack_from("<I", head, 8)[0]) != VERSION:
                raise ValueError(f"{path} has version {version}, and Landfall knows version {VERSION}")
            slots = [(SLOT.unpack_from(head, at), head[at:at + SLOT.size - 4]) for at in (SLOTS, SLOTS + SLOT.size)]
            for (edition, at, count, total, _, own), raw in sorted(slots, reverse=True):
                if not edition or own != zlib.crc32(raw) or count > MOST_PARTS:
                    continue
                file.seek(at)
                lines = file.read(count * LINE.size)
                if len(lines) == count * LINE.size and zlib.crc32(lines) == total:
                    self.parts = {(kind.decode("latin-1"), row, col): line for kind, row, col, *line in LINE.iter_unpack(lines)}
                    return
        raise ValueError(f"{path}: the list of its parts is damaged")

    def read(self, kind, row=0, col=0):
        """A part as it was put in, or None if there is none."""
        if (kind, row, col) not in self.parts:
            return None
        packing, at, stored, size, total, _ = self.parts[kind, row, col]
        with open(self.path, "rb") as file:
            file.seek(at)
            packed = file.read(stored) if size <= MOST_BYTES else b""
        try:
            if len(packed) != stored or zlib.crc32(packed) != total:
                raise ValueError("it is damaged")
            return unpack(packed, size, packing)
        except (ValueError, zlib.error) as problem:
            raise ValueError(f"{self.path}, part {kind} {row} {col}: {problem}") from None

    def check(self):
        for key in self.parts:
            self.read(*key)
