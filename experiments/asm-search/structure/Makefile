HERE := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
ROOT := $(abspath $(HERE)/../../..)
OUT ?= $(HERE)/build
.PHONY: all audit check reference
all: $(OUT)/pdb3di

$(OUT):
	mkdir -p $@

$(OUT)/pdb3di.o: $(HERE)/pdb3di.s $(HERE)/weights.inc $(HERE)/encode.inc | $(OUT)
	$(AS) --64 --fatal-warnings -I $(HERE) -o $@ $<

$(OUT)/pdb3di: $(OUT)/pdb3di.o
	$(LD) -static -z noexecstack -o $@ $<

audit: all
	readelf -lW $(OUT)/pdb3di > $(OUT)/program-headers.txt
	! grep -Eq 'INTERP|DYNAMIC' $(OUT)/program-headers.txt
	nm -u $(OUT)/pdb3di > $(OUT)/undefined.txt
	test ! -s $(OUT)/undefined.txt
	sha256sum $(OUT)/pdb3di

# Independent test oracle. This target does not participate in the ASM build.
reference: | $(OUT)
	cd $(ROOT)/tools/foldseek-fast && cargo build --release --lib --locked --offline --target-dir $(abspath $(OUT))/reference
	rustc --edition 2021 -C panic=abort -O --extern foldseek_fast=$(OUT)/reference/release/libfoldseek_fast.rlib -L dependency=$(OUT)/reference/release/deps $(HERE)/reference.rs -o $(OUT)/ref-pdb3di

check: audit reference
	python3 -B $(HERE)/check.py $(OUT)
