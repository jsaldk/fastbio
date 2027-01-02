BLOOD ?= blood

.PHONY: all test clean
all:
	@test "$$(uname -sm)" = "Linux x86_64" || { echo "Requires Linux x86-64"; exit 1; }
	$(BLOOD) check
	$(BLOOD) lint
	$(BLOOD) build transfer.cp.main -o cp-blood
	$(BLOOD) build transfer.mv.main -o mv-blood

test: all
	python3 -B test_blood.py -v

clean:
	rm -f cp-blood mv-blood cp-rust mv-rust cp-backport mv-backport

RUSTC ?= rustc
RUSTFLAGS ?= -O --edition=2021
.PHONY: rust check-three
rust:
	@test "$$(uname -sm)" = "Linux x86_64"
	$(RUSTC) $(RUSTFLAGS) transfer.rs -o cp-rust
	$(RUSTC) $(RUSTFLAGS) --cfg move_file transfer.rs -o mv-rust
	$(RUSTC) $(RUSTFLAGS) --cfg blood_backport transfer.rs -o cp-backport
	$(RUSTC) $(RUSTFLAGS) --cfg blood_backport --cfg move_file transfer.rs -o mv-backport

check-three: test rust
	CPFAST_ARM=rust python3 -B test_blood.py -v
	CPFAST_ARM=backport python3 -B test_blood.py -v
