"""Check the cached PSP diagnostic package and both local 256-position probes."""

import struct
import subprocess
import tempfile
import unittest

from test_model import ROOT, build_runner

APP = ROOT / "apps/manti-cache"
CHECK = ROOT / "apps/manti-check"
ASSETS = ROOT / "models/manti-v0.1"


class Check39Tests(unittest.TestCase):
    @unittest.skipUnless((APP / "EBOOT.PBP").exists(), "Build Manti Check 39 first")
    def test_package(self):
        """The separate package must identify its own directory and request MEMSIZE 1."""
        data = (APP / "EBOOT.PBP").read_bytes()
        self.assertEqual(data[:4], b"\0PBP")
        offsets = struct.unpack_from("<8I", data, 8)
        self.assertEqual(offsets, (40,) + (offsets[6],) * 6 + (len(data),))
        sfo = data[40:offsets[6]]
        keys, values, count = struct.unpack_from("<III", sfo, 8)
        fields = {}
        for i in range(count):
            key, kind, size, limit, offset = struct.unpack_from("<HHIII", sfo, 20 + 16*i)
            end = sfo.index(0, keys + key, values)
            self.assertLessEqual(size, limit)
            fields[sfo[keys+key:end]] = (kind, sfo[values+offset:values+offset+size])
        self.assertEqual(fields[b"TITLE"], (0x204, b"Manti Check 39\0"))
        self.assertEqual(fields[b"MEMSIZE"], (0x404, struct.pack("<I", 1)))
        elf = data[offsets[6]:]
        self.assertEqual(elf[:7], b"\x7fELF\x01\x01\x01")
        self.assertIn(b"ms0:/PSP/GAME/Manti39/", elf)
        self.assertNotIn(b"ms0:/PSP/GAME/Manti36/", elf)
        self.assertNotIn(b"sceNet", elf)

    @unittest.skipUnless((CHECK / "reference.inc").exists() and ASSETS.exists(),
                         "Generate Step 36 tables and local exports first")
    def test_profiles(self):
        """Pin each host sequence fingerprint and all short-prompt checks."""
        with tempfile.TemporaryDirectory() as folder:
            runner = build_runner(folder, "tests/check39_runner.c",
                                  ["-O2", "-DCHECK39", "-Iapps/manti-check",
                                   "apps/manti-check/check.c"])
            for profile, signature in (("int8", "A01A6997"), ("int4", "A6917169")):
                result = subprocess.run([runner, ASSETS / f"manti-{profile}.manti",
                                         ASSETS / "manti.pieces"], check=True,
                                        text=True, capture_output=True)
                self.assertEqual(result.stderr, "")
                self.assertEqual(result.stdout.splitlines()[-1],
                                 f"81920 logits, 256 IDs: {signature}")
