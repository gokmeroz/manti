CC ?= cc
CFLAGS = -std=c99 -O1 -g -Wall -Wextra -Werror -pedantic -ffp-contract=off \
         -fsanitize=address,undefined -fno-sanitize-recover=all -I../src

test_benchcore: test_benchcore.c ../src/benchcore.c ../src/benchcore.h
	$(CC) $(CFLAGS) -o $@ test_benchcore.c ../src/benchcore.c -lm

check: test_benchcore
	./test_benchcore

clean:
	rm -f test_benchcore

.PHONY: check clean
