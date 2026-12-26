# Build the standalone Step 36 diagnostic with the generated desktop references.
TARGET = check36
RUNTIME = ../../runtime
INCDIR = $(RUNTIME)/include
vpath %.c $(RUNTIME)/src $(RUNTIME)/kernels/scalar
OBJS = main.o offline.o check.o model.o pieces.o decoder.o greedy.o attention.o embedding.o matvec.o residual.o rmsnorm.o rope.o softmax.o swiglu.o
CFLAGS = -std=gnu99 -O2 -G0 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
LDFLAGS = -Wl,--wrap=__socket_close,--wrap=recv,--wrap=send
LIBS = -lpsppower -lm
PSP_FW_VERSION = 660
PSP_LARGE_MEMORY = 1
EXTRA_TARGETS = EBOOT.PBP
PSP_EBOOT_TITLE = Manti Check 36
PSPSDK := $(shell psp-config --pspsdk-path)
include $(PSPSDK)/lib/build.mak

# Regenerate reference.inc on the host before invoking the cross-compiler.
check.o: reference.inc
main.o check.o: check.h
$(OBJS): Makefile $(wildcard $(RUNTIME)/include/manti/*.h $(RUNTIME)/src/*.h)
$(PSP_EBOOT_SFO): Makefile
