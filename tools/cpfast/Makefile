CXX ?= g++
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin
LDLIBS ?= -l:libcrypto.a -ldl

.PHONY: all install test clean
all: cpfast mvfast

cpfast: main.cpp io.hpp tree.hpp transfer.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -D_FILE_OFFSET_BITS=64 -pthread \
		-static-libstdc++ -static-libgcc main.cpp -o $@ $(LDFLAGS) $(LDLIBS)

mvfast: cpfast
	ln -sf cpfast $@

install: all
	install -Dm755 cpfast "$(DESTDIR)$(BINDIR)/cpfast"
	ln -sfnT cpfast "$(DESTDIR)$(BINDIR)/mvfast"

test: all
	python3 -B test_transfer.py -v

clean:
	rm -f cpfast mvfast
