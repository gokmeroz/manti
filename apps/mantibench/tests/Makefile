# Use the host C compiler and enable address and undefined-behavior checks.
CC ?= cc
CFLAGS = -std=c99 -O1 -g -Wall -Wextra -Werror -pedantic -ffp-contract=off \
         -fsanitize=address,undefined -fno-sanitize-recover=all -I../src

# Build the test runner with the same portable helpers used by the PSP app.
test_benchcore: test_benchcore.c ../src/benchcore.c ../src/benchcore.h
	$(CC) $(CFLAGS) -o $@ test_benchcore.c ../src/benchcore.c -lm

# Run the test runner and propagate a failing exit status to make.
check: test_benchcore
	./test_benchcore

clean:
	rm -f test_benchcore

# These command targets run even if a file with the same name exists.
.PHONY: check clean
