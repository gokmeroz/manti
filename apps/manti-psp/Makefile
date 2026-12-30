# Link the portable FP32, INT8 and INT4 runtime into a separate PSP user application.
TARGET = manti
RUNTIME = ../../runtime
INCDIR = $(RUNTIME)/include
# Find C sources by name but keep all generated objects in this directory.
vpath %.c $(RUNTIME)/src $(RUNTIME)/kernels/scalar
OBJS = main.o app.o canvas.o story.o bench.o files.o ram.o generate.o timing.o parity.o model.o pieces.o vocab.o decoder.o greedy.o sampling.o encoder.o detokenize.o \
       attention.o embedding.o matvec.o residual.o rmsnorm.o rope.o softmax.o swiglu.o

# Match MantiBench floating-point settings and firmware. The SDK warns
# that this flag is redundant, but its default produces MEMSIZE=2.
# Use the MEMSIZE=1 configuration tested on the physical PSP-3006.
CFLAGS = -std=gnu99 -O2 -G0 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
LIBS = -lpspgu -lpsppower -lm
PSP_FW_VERSION = 660
PSP_LARGE_MEMORY = 1
EXTRA_TARGETS = EBOOT.PBP
PSP_EBOOT_TITLE = Manti V0.4
PSPSDK := $(shell psp-config --pspsdk-path)
include $(PSPSDK)/lib/build.mak

# Recompile if an API or build setting changes, even on incremental builds.
main.o app.o: app.h canvas.h story.h files.h timing.h ram.h
main.o bench.o: bench.h
canvas.o: canvas.h font.inc
story.o: story.h starters.inc
bench.o parity.o: parity.h
parity.o: reference.inc timing.h ram.h
bench.o files.o: files.h
bench.o generate.o: generate.h
bench.o files.o generate.o timing.o: timing.h
bench.o files.o ram.o generate.o timing.o: ram.h
$(OBJS): Makefile $(wildcard $(RUNTIME)/include/manti/*.h $(RUNTIME)/src/*.h)
$(PSP_EBOOT_SFO): Makefile
