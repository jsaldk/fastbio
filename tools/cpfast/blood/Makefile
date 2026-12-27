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
	rm -f cp-blood mv-blood
