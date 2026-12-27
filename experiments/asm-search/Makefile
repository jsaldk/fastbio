# Build standalone binaries using just GNU binutils. No Cargo dependency.
HERE := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(HERE)/../..)
OUT ?= $(HERE)/build
SCORE := $(ROOT)/tools/foldseek-fast/asm/ungapped.S
.PHONY: all check audit oracles
all: $(OUT)/mmseqs-ungapped $(OUT)/foldseek-ungapped

$(OUT):
	mkdir -p $@

$(OUT)/score.o: $(SCORE) | $(OUT)
	$(AS) --64 --fatal-warnings -o $@ $<

$(OUT)/aa.o: $(HERE)/search.s $(HERE)/matrices.inc | $(OUT)
	$(AS) --64 --fatal-warnings -I $(HERE) -o $@ $<

$(OUT)/ss.o: $(HERE)/search.s $(HERE)/matrices.inc | $(OUT)
	$(AS) --64 --fatal-warnings --defsym THREE_DI=1 -I $(HERE) -o $@ $<

$(OUT)/mmseqs-ungapped: $(OUT)/aa.o $(OUT)/score.o
	$(LD) -static -z noexecstack -o $@ $^

$(OUT)/foldseek-ungapped: $(OUT)/ss.o $(OUT)/score.o
	$(LD) -static -z noexecstack -o $@ $^

audit: all
	@set -e; for exe in $(OUT)/mmseqs-ungapped $(OUT)/foldseek-ungapped; do \
	  readelf -lW "$$exe" > "$$exe.headers"; \
	  if grep -Eq 'INTERP|DYNAMIC' "$$exe.headers"; then exit 1; fi; \
	  nm -u "$$exe" > "$$exe.undefined"; test ! -s "$$exe.undefined"; \
	  sha256sum "$$exe"; \
	done

# Test-only binaries. Never linked into or called from either search program.
oracles: | $(OUT)
	cd $(ROOT)/tools/mmseqs-fast && cargo build --locked --offline --release --lib --target-dir $(abspath $(OUT))/mm
	rustc --edition 2021 -O -C panic=abort --extern mmseqs_fast=$(OUT)/mm/release/libmmseqs_fast.rlib -L dependency=$(OUT)/mm/release/deps $(HERE)/oracle.rs -o $(OUT)/ref-aa
	cd $(ROOT)/tools/foldseek-fast && cargo build --locked --offline --release --lib --target-dir $(abspath $(OUT))/fs
	rustc --edition 2021 -O -C panic=abort --cfg fold --extern foldseek_fast=$(OUT)/fs/release/libfoldseek_fast.rlib -L dependency=$(OUT)/fs/release/deps $(HERE)/oracle.rs -o $(OUT)/ref-ss

check: audit oracles
	python3 -B $(HERE)/verify.py $(OUT)
