.PHONY: check clean
geometry.so: geometry.c
	$(CC) $(CFLAGS) -std=c11 -O3 -Wall -Wextra -fno-fast-math -ffp-contract=off -fPIC -shared $< -o $@ -lm

check: geometry.so
	python3 -m unittest -v test_propka_fast

clean:
	rm -f geometry.so
