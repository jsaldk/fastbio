.PHONY: all check audit bench clean

MAFFT_SRCS := tables.s sys.s fasta.s kmer.s upgma.s dp.s fft.s msadist.s prog.s main.s
MAFFT_OBJS_PGO := $(MAFFT_SRCS:%.s=%.pgo.o)
MAFFT_OBJS_CMP := $(MAFFT_SRCS:%.s=%.cmp.o)
TREE16_OBJS := tables.pgo.o sys.pgo.o upgma.pgo.o tree_top16_main.pgo.o

all: nearest full measure tree tree_top16 mafft_asm mafft_asm_compact

# ---- PR #101 targets (preserved intact) ----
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

# ---- Lane 3A pure x86-64 ASM MAFFT FFT-NS-2 & top-16 UPGMA targets ----
%.pgo.o: %.s defs.inc
	as --64 --defsym PGO_LAYOUT=1 -o $@ $<

%.cmp.o: %.s defs.inc
	as --64 -o $@ $<

tree_top16: $(TREE16_OBJS) hot.ld
	ld -static -z noexecstack -T hot.ld -o $@ $(TREE16_OBJS)

mafft_asm: $(MAFFT_OBJS_PGO) hot.ld
	ld -static -z noexecstack -T hot.ld -o $@ $(MAFFT_OBJS_PGO)

mafft_asm_compact: $(MAFFT_OBJS_CMP)
	ld -static -z noexecstack -o $@ $(MAFFT_OBJS_CMP)

audit: all
	@set -e; for bin in nearest full measure tree tree_top16 mafft_asm mafft_asm_compact; do \
		readelf -h $$bin | grep -q 'EXEC'; \
		! readelf -l $$bin | grep -Eq 'INTERP|DYNAMIC' || exit 1; \
		test -z "$$(nm -u $$bin)"; \
		! objdump -d $$bin | grep -Eq 'vfmadd|vfmsub|vfnmadd|vfnmsub' || { echo "FMA FOUND in $$bin"; exit 1; }; \
	done
	@echo "AUDIT PASS: all 7 static binaries pure (zero dynamic libs, zero undef syms, zero FMA)"

check: audit
	python3 verify.py
	python3 verify_tree.py

bench: check
	python3 verify.py --bench

clean:
	rm -f nearest full nearest.o full.o measure measure.o tree tree.o \
		tree_top16 mafft_asm mafft_asm_compact *.pgo.o *.cmp.o
