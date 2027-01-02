// Linux I/O and a length-prefixed binary stream over the user's OpenSSH.
#pragma once

#include <endian.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using Path = fs::path;
using std::string;
using std::vector;
using u64 = uint64_t;

void require(bool ok, const string &what) {
    if (!ok) throw std::runtime_error(what);
}

void check(int result, const Path &what) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), what.string());
}

struct File {
    int fd = -1;
    File() = default;
    File(const File &) = delete;
    ~File() { if (fd >= 0) close(fd); }

    void open_at(const Path &path, int flags) {
        fd = open(path.c_str(), flags | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        check(fd, path);
    }
    void finish(const Path &path) {
        int n = fd;
        fd = -1;
        check(close(n), path);
    }
    void io(bool write, unsigned char *p, size_t n, off_t off, const Path &path) {
        while (n) {
            ssize_t k = write ? pwrite(fd, p, n, off) : pread(fd, p, n, off);
            if (k < 0 && errno == EINTR) continue;
            if (k < 0) check(-1, path);
            if (!k) throw std::runtime_error("short file I/O: " + path.string());
            p += k;
            n -= k;
            off += k;
        }
    }
};

// One reader and one writer per channel. A flush marks every change of
// direction. Names never enter argv or the remote shell.
struct Wire {
    FILE *in, *out;
    static constexpr u64 protocol = 0x4350464153540001ULL;
    void put(const void *p, size_t n) {
        if (fwrite(p, 1, n, out) != n) throw std::runtime_error("SSH write failed");
    }
    void get(void *p, size_t n) {
        if (fread(p, 1, n, in) != n) throw std::runtime_error("incomplete SSH transfer");
    }
    void flush() { check(fflush(out), "SSH flush"); }
    void number(u64 n) { n = htole64(n); put(&n, sizeof(n)); }
    u64 number() { u64 n; get(&n, sizeof(n)); return le64toh(n); }
    void text(const string &s) { number(s.size()); put(s.data(), s.size()); }
    string text() {
        u64 n = number();
        require(n < 4096, "path too long");
        string s(n, '\0');
        get(s.data(), n);
        require(s.find('\0') == string::npos, "NUL in path");
        return s;
    }
    void send(u64 token) { number(token); flush(); }
    void expect(u64 token) { require(number() == token, "unexpected scpfast protocol message"); }
};

class Remote {
    pid_t pid = -1;
    void disconnect() {
        if (wire.out) fclose(wire.out);
        if (wire.in) fclose(wire.in);
        wire = {};
    }
    int reap() {
        int status = -1;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        pid = -1;
        return status;
    }
public:
    Wire wire{};
    Remote(const Remote &) = delete;
    explicit Remote(const string &host) {
        // CLOEXEC prevents concurrent spawns from keeping other streams alive.
        File local, peer;
        int pair[2];
        check(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair), "socketpair");
        local.fd = pair[0];
        peer.fd = pair[1];
        require(local.fd > 2 && peer.fd > 2, "standard descriptors must be open");
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (rc) throw std::system_error(rc, std::generic_category(), "spawn init");
        rc = posix_spawn_file_actions_adddup2(&actions, peer.fd, STDIN_FILENO);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, peer.fd, STDOUT_FILENO);
        const char *args[] = {"ssh", "-T", "-oBatchMode=yes", "-oControlPath=none",
            "-oClearAllForwardings=yes", "-oForwardAgent=no", "-oConnectTimeout=20",
            "-oServerAliveInterval=15", "-oServerAliveCountMax=3", "--",
            host.c_str(), "scpfast", "--serve", nullptr};
        if (!rc) rc = posix_spawnp(&pid, "ssh", &actions, nullptr,
                                   const_cast<char **>(args), environ);
        posix_spawn_file_actions_destroy(&actions);
        if (rc) throw std::system_error(rc, std::generic_category(), "start ssh");
        wire.out = fdopen(fcntl(local.fd, F_DUPFD_CLOEXEC, 3), "w");
        wire.in = fdopen(local.fd, "r");
        if (wire.in) local.fd = -1;
        if (!wire.in || !wire.out) {
            disconnect();
            kill(pid, SIGTERM);
            reap();
            throw std::runtime_error("cannot open SSH streams");
        }
    }
    void finish() {
        disconnect();
        require(reap() == 0, "ssh exited unsuccessfully");
    }
    ~Remote() {
        disconnect();
        if (pid != -1) reap();
    }
};
