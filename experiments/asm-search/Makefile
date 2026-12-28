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

# Standalone aligners. The structure frontend runs two sibling assembly
# programs and passes sealed memfds to the dual alphabet aligner.
.PHONY: align align-check
ALIGN_KNOB ?= 4
ALIGN_FLAGS ?=
STRIPE_FLAGS ?=
align: | $(OUT)
	@set -e; for src in trace stats many longmany; do \
	  case "$$src" in many|longmany) flags="$(STRIPE_FLAGS)" ;; *) flags="" ;; esac; \
	  $(AS) --64 --fatal-warnings --defsym VECTOR_TRACE=1 $$flags -I $(HERE) -o $(OUT)/$$src.o $(HERE)/$$src.s; \
	done
	$(AS) --64 --fatal-warnings --defsym KNOB=$(ALIGN_KNOB) -o $(OUT)/gscore.o $(HERE)/fastscore.s
	@set -e; for exe in mmseqs-align foldseek-align; do \
	  opt=""; if [ "$$exe" = foldseek-align ]; then opt="--defsym THREE_DI=1 --defsym DUAL=1"; fi; \
	  $(AS) --64 --fatal-warnings -I $(HERE) --defsym STREAM=1 --defsym GAPPED=1 --defsym MANY=1 --defsym LONG_MANY=1 --defsym SPLITS=4 $(ALIGN_FLAGS) $$opt -o $(OUT)/$$exe.o $(HERE)/search.s; \
	  $(LD) -static -z noexecstack -o $(OUT)/$$exe $(OUT)/$$exe.o $(OUT)/gscore.o $(OUT)/many.o $(OUT)/longmany.o $(OUT)/trace.o $(OUT)/stats.o; \
	  readelf -lW $(OUT)/$$exe > $(OUT)/$$exe.headers; \
	  if grep -Eq 'INTERP|DYNAMIC' $(OUT)/$$exe.headers; then exit 1; fi; \
	  nm -u $(OUT)/$$exe > $(OUT)/$$exe.undefined; test ! -s $(OUT)/$$exe.undefined; \
	  sha256sum $(OUT)/$$exe; \
	done
	$(MAKE) -C $(HERE)/structure OUT=$(abspath $(OUT)) audit

align-check: align
	python3 -B $(HERE)/test_trace.py
	python3 -B $(HERE)/test_stats.py
	$(MAKE) -C $(HERE)/structure OUT=$(abspath $(OUT)) check
	python3 -B $(HERE)/structure/pipeline.py $(OUT) $(OUT)/foldseek-align

# Supply the original evalue_nn.kerasify from the pinned Foldseek tree.
STOCK_OUT ?= $(OUT)/stock-asm
.PHONY: stock-align
stock-align: | $(OUT)
	@test "$$(git hash-object "$(STOCK_OUT)/data/evalue_nn.kerasify")" = 8463f6d19d9cb4ed6e11dcd69e3950129abec369
	$(MAKE) align OUT=$(abspath $(STOCK_OUT)) AS='$(AS) --defsym STOCK_MM=1'
	cd "$(STOCK_OUT)" && $(AS) --64 --fatal-warnings $(EVAL_FLAGS) -o stock_eval.o "$(abspath $(HERE))/stock_eval.s"
	$(AS) --64 --fatal-warnings -I $(HERE) --defsym STREAM=1 --defsym GAPPED=1 --defsym MANY=1 --defsym LONG_MANY=1 --defsym SPLITS=4 --defsym DUAL=1 --defsym THREE_DI=1 --defsym STOCK_FOLD=1 $(ALIGN_FLAGS) -o $(STOCK_OUT)/stock-fold.o $(HERE)/search.s
	$(LD) -static -z noexecstack -o $(STOCK_OUT)/foldseek-align $(STOCK_OUT)/stock-fold.o $(STOCK_OUT)/gscore.o $(STOCK_OUT)/many.o $(STOCK_OUT)/longmany.o $(STOCK_OUT)/trace.o $(STOCK_OUT)/stats.o $(STOCK_OUT)/stock_eval.o
	@readelf -lW $(STOCK_OUT)/foldseek-align > $(STOCK_OUT)/foldseek-align.headers
	@! grep -Eq 'INTERP|DYNAMIC' $(STOCK_OUT)/foldseek-align.headers
	@nm -u $(STOCK_OUT)/foldseek-align > $(STOCK_OUT)/foldseek-align.undefined
	@test ! -s $(STOCK_OUT)/foldseek-align.undefined
	sha256sum $(STOCK_OUT)/foldseek-align
