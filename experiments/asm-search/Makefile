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

# Force boundary conditions in isolation. Keep the #78 binaries as controls.
.PHONY: window-check windows
windows: all
	@set -e; for kind in aa ss; do \
	  opt=""; exe=mmseqs-ungapped; \
	  if [ "$$kind" = ss ]; then opt="--defsym THREE_DI=1"; exe=foldseek-ungapped; fi; \
	  for mode in tiny normal; do \
	    dir="$(OUT)/$$mode"; mkdir -p "$$dir"; \
	    sizes=""; if [ "$$mode" = tiny ]; then sizes="--defsym READ_SIZE=37 --defsym WINDOW=1024 --defsym BATCH=3"; fi; \
	    $(AS) --fatal-warnings --64 -I $(HERE) --defsym STREAM=1 $$sizes $$opt -o "$$dir/$$kind.o" $(HERE)/search.s; \
	    $(LD) -static -z noexecstack -o "$$dir/$$exe" "$$dir/$$kind.o" $(OUT)/score.o; \
	  done; \
	done

window-check: windows
	@set -e; for mode in tiny normal; do \
	  ln -sfn ../mmseqs-ungapped $(OUT)/$$mode/ref-aa; \
	  ln -sfn ../foldseek-ungapped $(OUT)/$$mode/ref-ss; \
	  python3 -B $(HERE)/verify.py $(OUT)/$$mode; \
	done
