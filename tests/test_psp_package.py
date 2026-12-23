"""Check the local PSP package without running code or accessing a PSP."""

import hashlib
from pathlib import Path
import struct
import unittest

APP = Path(__file__).resolve().parents[1] / 'apps/manti-psp'


@unittest.skipUnless((APP / 'EBOOT.PBP').is_file(), 'Build apps/manti-psp first')
class PackageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Read the package once. The eight section offsets are little-endian."""
        cls.pbp = (APP / 'EBOOT.PBP').read_bytes()
        cls.offsets = struct.unpack_from('<8I', cls.pbp, 8)

    def test_layout(self):
        """Only PARAM.SFO and DATA.PSP have contents in this build."""
        self.assertEqual(self.pbp[:8], b'\0PBP\0\0\x01\0')
        sfo = (APP / 'PARAM.SFO').read_bytes()
        start = 40 + len(sfo)
        self.assertEqual(self.offsets, (40,) + (start,) * 6 + (len(self.pbp),))
        self.assertEqual(self.pbp[40:start], sfo)

    def test_metadata(self):
        """Read the embedded key and value tables, independent of key order."""
        sfo = self.pbp[self.offsets[0]:self.offsets[1]]
        magic, version, keys, values, count = struct.unpack_from('<4s4I', sfo)
        self.assertEqual((magic, version), (b'\0PSF', 0x101))
        self.assertTrue(20 + count * 16 <= keys <= values <= len(sfo))
        fields = {}
        for i in range(count):
            # Names and values use offsets relative to different tables.
            key, kind, size, limit, offset = struct.unpack_from('<HHIII', sfo, 20 + 16*i)
            end = sfo.index(b'\0', keys + key, values)
            name = sfo[keys + key:end].decode('ascii')
            self.assertNotIn(name, fields)
            self.assertLessEqual(size, limit)
            self.assertLessEqual(values + offset + limit, len(sfo))
            fields[name] = (kind, sfo[values + offset:values + offset + size])
        self.assertEqual(fields['TITLE'], (0x204, b'Manti V0.3\0'))
        self.assertEqual(fields['CATEGORY'], (0x204, b'MG\0'))
        for name in ('BOOTABLE', 'MEMSIZE'):
            self.assertEqual(fields[name], (0x404, struct.pack('<I', 1)))

    def test_payload(self):
        """Check ELF class, byte order, executable type and MIPS machine ID."""
        elf = self.pbp[self.offsets[6]:self.offsets[7]]
        self.assertEqual(elf[:7], b'\x7fELF\x01\x01\x01')
        self.assertEqual(struct.unpack_from('<HH', elf, 16), (2, 8))
        # A section table past EOF indicates a truncated executable.
        table = struct.unpack_from('<I', elf, 32)[0]
        size, count = struct.unpack_from('<HH', elf, 46)
        self.assertEqual(size, 40)
        self.assertGreater(count, 0)
        self.assertLessEqual(table + size * count, len(elf))
        for name, data in [('DATA.PSP', elf), ('EBOOT.PBP', self.pbp)]:
            print(name, len(data), hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    unittest.main()
