"""Verify the isolated PSP diagnostic package and its pinned desktop inputs."""

from pathlib import Path
import struct
import unittest

from tools.check36_reference import FOLDER, ROOT, render, verified

APP = ROOT / "apps/manti-check"


class Check36Tests(unittest.TestCase):
    def test_wrong_digest(self):
        """A changed input must stop reference generation."""
        with self.assertRaises(ValueError):
            verified(Path(__file__), "0" * 64)

    @unittest.skipUnless((APP / "reference.inc").exists() and FOLDER.exists(),
                         "Generate the local Step 36 tables first")
    def test_reference(self):
        """Recheck both original Step 35 model and desktop reference hashes."""
        self.assertEqual((APP / "reference.inc").read_text(), render() + "\n")

    @unittest.skipUnless((APP / "EBOOT.PBP").exists(), "Build apps/manti-check first")
    def test_package(self):
        """Inspect embedded metadata, ELF target and absence of network imports."""
        data = (APP / "EBOOT.PBP").read_bytes()
        self.assertEqual(data[:8], b"\0PBP\0\0\x01\0")
        offsets = struct.unpack_from("<8I", data, 8)
        self.assertEqual(offsets, (40,) + (offsets[6],) * 6 + (len(data),))
        sfo = data[40:offsets[6]]
        magic, version, keys, values, count = struct.unpack_from("<4s4I", sfo)
        self.assertEqual((magic, version), (b"\0PSF", 0x101))
        fields = {}
        for i in range(count):
            key, kind, size, limit, offset = struct.unpack_from("<HHIII", sfo, 20 + 16*i)
            end = sfo.index(0, keys + key, values)
            self.assertLessEqual(size, limit)
            self.assertLessEqual(values + offset + limit, len(sfo))
            fields[sfo[keys+key:end]] = (kind, sfo[values+offset:values+offset+size])
        self.assertEqual(fields[b"TITLE"], (0x204, b"Manti Check 36\0"))
        self.assertEqual(fields[b"CATEGORY"], (0x204, b"MG\0"))
        for key in (b"BOOTABLE", b"MEMSIZE"):
            self.assertEqual(fields[key], (0x404, struct.pack("<I", 1)))
        elf = data[offsets[6]:]
        self.assertEqual(elf[:7], b"\x7fELF\x01\x01\x01")
        self.assertEqual(struct.unpack_from("<HH", elf, 16), (2, 8))
        self.assertNotIn(b"sceNet", elf)
        self.assertIn(b"ms0:/PSP/GAME/Manti36/", elf)
