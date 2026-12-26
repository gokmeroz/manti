# Build the offline host application with the scalar runtime from this checkout.
CC ?= cc
RUNTIME = ../../runtime
SOURCES = main.c $(wildcard $(RUNTIME)/src/*.c $(RUNTIME)/kernels/scalar/*.c)
HEADERS = $(wildcard $(RUNTIME)/include/manti/*.h $(RUNTIME)/src/*.h)

# Keep the reference compiler settings in sync with tests/test_model.py.
manti-run: $(SOURCES) $(HEADERS) Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c99 -Wall -Wextra -Werror -pedantic -ffp-contract=off -I$(RUNTIME)/include $(SOURCES) $(LDFLAGS) -lm -o $@
