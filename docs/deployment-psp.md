# Deploying MantiBench v0.2 to the PSP (owner-side)

The agent has no access to the physical PSP. The owner runs these steps. Steps 1–3 only read data.

## 0. Build and verify locally

```bash
cd ~/Projects/manti/apps/mantibench
IMG=pspdev/pspdev@sha256:197b0f4e483ad9d1a24cf43a1656d2bd19ab372666421d181c37d2b5fbb0b945
docker run --rm --platform linux/amd64 -v "$PWD:/source" -w /source "$IMG" sh -c 'make clean && make'
shasum -a 256 EBOOT.PBP   # expected b3f9f61136f0ae138d5b153e22e99b279abb215dff5a89b635e7b3b87d770c96
```

## 1. Connect the PSP in USB mode and confirm the volume name

```bash
ls /Volumes          # adapt PSPVOL below if the volume is not called "PSP"
PSPVOL=/Volumes/PSP
DEST="$PSPVOL/PSP/GAME/MantiBench"
ls -la "$DEST"
```

## 2. Inspect what is on the card (read-only)

```bash
shasum -a 256 "$DEST/EBOOT.PBP"   # expect v0.1: 5fa07384818f5155b9ec5ca395371f6e871ee1304838b84664f6c9a12a513b33
ls -l "$DEST"/readtest.bin "$DEST"/read-test.bin 2>&1
ls -la "$DEST" | grep '\._'       # AppleDouble files, report only
```

## 3. Back up the v0.1 binary on the Mac

A byte-identical copy already exists at `~/Projects/manti/backups/mantibench-v0.1-known-good/`.
If step 2 printed a different hash, keep that copy too:

```bash
cp "$DEST/EBOOT.PBP" ~/Projects/manti/backups/EBOOT.PBP.from-card.$(date +%Y%m%d%H%M%S)
```

## 4. Copy only EBOOT.PBP (and the fixture only if it is missing or the wrong size)

```bash
cp ~/Projects/manti/apps/mantibench/EBOOT.PBP "$DEST/EBOOT.PBP"
shasum -a 256 ~/Projects/manti/apps/mantibench/EBOOT.PBP "$DEST/EBOOT.PBP"
```

Skip this block if `readtest.bin` is already on the card at exactly 67108864 bytes:

```bash
cd ~/Desktop/MantiBench   # existing 64 MiB fixture, sha256 d9c791f6...
stat -f %z readtest.bin   # must print 67108864
cp readtest.bin "$DEST/readtest.bin"
shasum -a 256 readtest.bin "$DEST/readtest.bin"
```

Do not copy source, `.o`, `.elf`, standalone `PARAM.SFO` or `._*` files.

## 5. Eject before unplugging

```bash
sync
diskutil eject "$PSPVOL"
```

Unplug only after the eject command succeeds.

## 6. Run

Open Game → Memory Stick → *MantiBench v0.2*. There are four pages (RAM, Storage, Compute, Microphone); press X to move to the next one.
**Photograph every page.** The microphone page asks for 3 s of silence, then 3 s of speech.
HOME → Exit also works at any point.
