# MantiBench v0.1 (source preview)

Requires PSPDEV/PSPSDK, GNU make, and a PSP that can run homebrew. This source has not been cross-compiled or tested on a PSP in the authoring environment. It makes no firmware changes. It uses a small libc heap, probes user-partition RAM, reads a separate test file, times a hot-cache FP32 dot product and compares a scalar and VFPU implementation, and samples the microphone without saving audio. It does not change CPU clocks. RAM estimates exclude memory already occupied by this application and are rounded down. The dot-product rate is a kernel microbenchmark, not model inference speed. Microphone gain and supported sample rate must be checked on real hardware.

1. Install PSPDEV: https://pspdev.github.io/installation/macos.html
2. Run `make` in this directory. If the large-memory build fails to launch, build `make clean && make PSP_LARGE_MEMORY=0` and record this difference.
3. Create a fresh `PSP/GAME/MantiBench` directory on the Memory Stick and copy the built `EBOOT.PBP` there. Do not overwrite any existing folder without inspecting it.
4. Create a 128 MiB file called `read-test.bin` in the same folder using the Mac command in the chat or `dd if=/dev/urandom of=read-test.bin bs=1m count=128` in the fresh folder. Do not point `of` to a raw disk or any existing file.
5. Eject the PSP, launch MantiBench in Game > Memory Stick. Photograph the output. Follow the prompts for quiet and speech tests. Press X to exit. Delete only the newly created `read-test.bin` if desired.

If the app fails to launch, check current firmware/homebrew support rather than installing new firmware blindly. If any probe fails, report the error code. A first-run storage test is an approximate application-level sequential read measurement; repeat after a restart to reduce caching effects.
