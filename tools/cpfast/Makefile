CXX ?= g++
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin
LDLIBS ?= -l:libcrypto.a -ldl

.PHONY: all install test clean
all: cpfast mvfast scpfast

cpfast: main.cpp io.hpp tree.hpp transfer.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -D_FILE_OFFSET_BITS=64 -pthread \
		-static-libstdc++ -static-libgcc main.cpp -o $@ $(LDFLAGS) $(LDLIBS)

mvfast scpfast: cpfast
	ln -sf cpfast $@

install: all
	install -Dm755 cpfast "$(DESTDIR)$(BINDIR)/cpfast"
	ln -sfnT cpfast "$(DESTDIR)$(BINDIR)/mvfast"
	ln -sfnT cpfast "$(DESTDIR)$(BINDIR)/scpfast"

test: all
	python3 -B test_transfer.py -v
	python3 -B test_qualify.py -v

clean:
	rm -f cpfast mvfast scpfast
