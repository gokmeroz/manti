# Build the cached diagnostic separately so Step 36 outputs stay intact.
TARGET = check39
RUNTIME = ../../runtime
CHECK = ../manti-check
INCDIR = $(RUNTIME)/include $(CHECK)
vpath %.c $(CHECK) $(RUNTIME)/src $(RUNTIME)/kernels/scalar
OBJS = main.o offline.o check.o model.o pieces.o decoder.o greedy.o attention.o embedding.o matvec.o residual.o rmsnorm.o rope.o softmax.o swiglu.o
CFLAGS = -DCHECK39 -std=gnu99 -O2 -G0 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
LDFLAGS = -Wl,--wrap=__socket_close,--wrap=recv,--wrap=send
LIBS = -lpsppower -lm
PSP_FW_VERSION = 660
PSP_LARGE_MEMORY = 1
EXTRA_TARGETS = EBOOT.PBP
PSP_EBOOT_TITLE = Manti Check 39
PSPSDK := $(shell psp-config --pspsdk-path)
include $(PSPSDK)/lib/build.mak

# Reuse the hash-verified Step 35 reference tables from the original check.
check.o: $(CHECK)/reference.inc
main.o check.o: $(CHECK)/check.h
$(OBJS): Makefile $(wildcard $(RUNTIME)/include/manti/*.h $(RUNTIME)/src/*.h)
