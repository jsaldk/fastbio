.PHONY: all check audit bench clean
all: nearest full measure tree
tree: tree.s
	as --64 -o $@.o $<
	ld -static -z noexecstack -o $@ $@.o
measure: measure.s
	as --64 -o $@.o $<
	ld -static -z noexecstack -o $@ $@.o
nearest: nearest.s
	as --64 -o $@.o $<
	ld -static -z noexecstack -o $@ $@.o
full: nearest.s
	as --64 --defsym UNCACHED=1 -o $@.o $<
	ld -static -z noexecstack -o $@ $@.o
audit: all
	@set -e; for bin in nearest full measure tree; do \
		readelf -h $$bin | grep -q 'EXEC'; \
		! readelf -l $$bin | grep -Eq 'INTERP|DYNAMIC' || exit 1; \
		test -z "$$(nm -u $$bin)"; \
	done
check: audit
	python3 verify.py
	python3 verify_tree.py
bench: check
	python3 verify.py --bench
clean:
	rm -f nearest full nearest.o full.o measure measure.o tree tree.o
