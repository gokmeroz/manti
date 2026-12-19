# Mantı PSP file check

Step 17 loads the local stories260K model and vocabulary. The application
uses the portable FP32 runtime. Text generation is a later step.

## Build and check the package

Use the pinned local PSPSDK image. Run these commands from the repository
root. Docker mounts the runtime for reading only. The build writes its
output to `apps/manti-psp/`. Save any previous build that you need first.

```sh
IMG=pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945
docker run --rm --pull=never --network none --platform linux/amd64 \
  -v "$PWD/runtime:/source/runtime:ro" \
  -v "$PWD/apps/manti-psp:/source/apps/manti-psp" \
  -w /source/apps/manti-psp "$IMG" sh -ec '
    make -Bs
    psp-nm manti.elf | grep " T manti_"
    psp-nm manti.elf | grep " sceNet" || true
    psp-strip manti.elf -o /tmp/payload.elf
    sha256sum /tmp/payload.elf EBOOT.PBP
    cp EBOOT.PBP /tmp/first.pbp
    make -Bs
    cmp /tmp/first.pbp EBOOT.PBP
    sha256sum EBOOT.PBP'
python3 -B tests/test_psp_package.py -v
MANTI_SANITIZE=1 python3 -B tests/test_psp_files.py -v
python3 -B -m unittest discover -s tests
```

The command builds the package twice. The first copy stays in the
temporary container. A successful `cmp` gives no output. Compare the
`/tmp/payload.elf` hash with the `DATA.PSP` hash from the Python test.
The package tests skip if the local PBP file is absent.

The [Step 17 record](../../benchmarks/results/2026-12-19_psp_files.json)
gives the expected hashes for this source version. The package contains
the menu information and a stripped 32-bit MIPS executable. Keep the
generated files out of Git.

### SDK settings

The firmware target is 6.60. The SDK warns that `PSP_LARGE_MEMORY` is
unnecessary above firmware 3.90. The default build gave `MEMSIZE=2`.
The explicit setting `PSP_LARGE_MEMORY=1` gave `MEMSIZE=1` in the package.
This matches the MantiBench configuration. The setting does not measure
available RAM.

The SDK links four network symbols by default. The application and
portable runtime do not call network functions. The build uses no network
connection.

## Check the local files

Prepare the [desktop inputs](../../docs/desktop-model.md) first. Run the
following commands from the repository root. Compare the hashes with the
Step 17 record before transfer. The inspection command needs the original
model and manifest on the host.

```sh
python3 -B tools/stories260k.py models/stories260K
shasum -a 256 apps/manti-psp/EBOOT.PBP models/stories260K/stories260K.manti models/stories260K/tok512.bin
```

The host tests substitute file calls for PSP system calls. They limit
reads to 53 bytes and simulate file errors. The test with the original
deployment files skips if either file is absent.

## Expected operation on the PSP

Keep MantiBench separate. Use only these three files for a physical test.

```text
ms0:/PSP/GAME/Manti/
    EBOOT.PBP
    stories260K.manti
    tok512.bin
```

Before transfer, verify the mounted volume and back up any existing Mantı
files. Compare the three destination hashes with the host hashes. Eject
the volume safely before disconnecting. The physical test is pending.

The menu title is `Manti v0.0`. The startup check expects token ID 1 for
scores `[-2, 3, 3, 0]`. If the check passes, the application opens each file
for reading. It shows the path before each attempt. Expect these results
for the verified files.

```text
Scalar token selection: PASS
ms0:/PSP/GAME/Manti/stories260K.manti
Loaded 1040192 bytes
ms0:/PSP/GAME/Manti/tok512.bin
Loaded 6227 bytes
File load: PASS
Layers 5, width 64, vocabulary 512
```

The loaders check file sizes, the model format and CRC, and the vocabulary
structure. SHA-256 verification takes place on the host. A load failure
can also indicate insufficient heap space. Photograph the entire screen
if a check fails. Release X and press X again to exit.

The application requests a 2 MiB C heap. This is a configuration value.
Available memory on the device remains unknown. The application releases
the model and vocabulary after the check. It does not write files or
change clocks.
