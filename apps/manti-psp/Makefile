# Link the portable FP32 and INT8 runtime into a separate PSP user application.
TARGET = manti
RUNTIME = ../../runtime
INCDIR = $(RUNTIME)/include
# Find C sources by name but keep all generated objects in this directory.
vpath %.c $(RUNTIME)/src $(RUNTIME)/kernels/scalar
OBJS = main.o files.o ram.o generate.o timing.o parity.o model.o vocab.o decoder.o greedy.o detokenize.o \
       attention.o embedding.o matvec.o residual.o rmsnorm.o rope.o softmax.o swiglu.o

# Match MantiBench floating-point settings and firmware. The SDK warns
# that this flag is redundant, but its default produces MEMSIZE=2.
# Use the MEMSIZE=1 configuration tested on the physical PSP-3006.
CFLAGS = -std=gnu99 -O2 -G0 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
LIBS = -lpsppower -lm
PSP_FW_VERSION = 660
PSP_LARGE_MEMORY = 1
EXTRA_TARGETS = EBOOT.PBP
PSP_EBOOT_TITLE = Manti v0.0
PSPSDK := $(shell psp-config --pspsdk-path)
include $(PSPSDK)/lib/build.mak

# Recompile if an API or build setting changes, even on incremental builds.
main.o parity.o: parity.h
parity.o: reference.inc timing.h ram.h
main.o files.o: files.h
main.o generate.o: generate.h
main.o files.o generate.o timing.o: timing.h
main.o files.o ram.o generate.o timing.o: ram.h
$(OBJS): Makefile $(wildcard $(RUNTIME)/include/manti/*.h)
$(PSP_EBOOT_SFO): Makefile
