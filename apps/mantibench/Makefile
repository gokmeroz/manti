TARGET = mantibench
OBJS = main.o
CFLAGS = -O2 -G0 -Wall -Wextra -fno-fast-math -ffp-contract=off
CXXFLAGS = $(CFLAGS)
ASFLAGS = $(CFLAGS)
LIBS = -lpspaudio -lpsppower -lm
PSP_FW_VERSION = 660
PSP_LARGE_MEMORY ?= 1
EXTRA_TARGETS = EBOOT.PBP
PSP_EBOOT_TITLE = MantiBench v0.1
PSPSDK := $(shell psp-config --pspsdk-path)
include $(PSPSDK)/lib/build.mak
