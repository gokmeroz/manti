# Build the PSP executable from the device entry point and portable helpers.
TARGET = mantibench
OBJS = src/main.o src/benchcore.o
INCDIR = src
# Same flags as the known-working v0.1 build.
CFLAGS = -O2 -G0 -Wall -Wextra -fno-fast-math -ffp-contract=off
CXXFLAGS = $(CFLAGS)
ASFLAGS = $(CFLAGS)
# Link the PSP audio and power libraries plus the C math library.
LIBS = -lpspaudio -lpsppower -lm
PSP_FW_VERSION = 660
# Kept for parity with v0.1 (emits MEMSIZE=1 in PARAM.SFO). build.mak warns it
# is unnecessary above FW 3.90; that warning is expected.
PSP_LARGE_MEMORY ?= 1
# Package the executable as an EBOOT.PBP with a title for the PSP menu.
EXTRA_TARGETS = EBOOT.PBP
PSP_EBOOT_TITLE = MantiBench v0.2
# Locate the SDK and use its rules for cross-compiling and packaging.
PSPSDK := $(shell psp-config --pspsdk-path)
include $(PSPSDK)/lib/build.mak
