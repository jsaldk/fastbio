#pragma once
#include "tree.hpp"

#define OPENSSL_SUPPRESS_DEPRECATED
#include <openssl/sha.h>
#include <algorithm>
#include <future>
#include <atomic>
#include <fstream>

struct Part {
    string name;
    u64 offset, size;
    u64 dev, ino, total, mode;
    timespec modified;
    bool striped() const { return size < total; }
};
using Lane = vector<Part>;

vector<Lane> split(const Tree &tree, size_t jobs) {
    vector<Lane> lanes(jobs);
    vector<u64> load(jobs);
    for (const auto &e : tree) {
        if (!e.file()) continue;
        u64 size = e.st.st_size;
        for (u64 off = 0;; off += stripe) {
            u64 n = std::min(stripe, size - off);
            auto min = std::min_element(load.begin(), load.end());
            lanes[min - load.begin()].push_back({e.name, off, n, e.st.st_dev, e.st.st_ino,
                                                  size, e.st.st_mode, e.st.st_mtim});
            *min += n + 4096; // Balance empty files and per-file metadata too.
            if (off + n == size) break;
        }
    }
    while (lanes.size() > 1 && lanes.back().empty()) lanes.pop_back();
    return lanes;
}

// Mounted paths use dynamic range claiming. Keep the plan proportional to
// the number of files, even for a single multi-terabyte image. SSH uses its
// separate static wire plan because the peer needs it before streaming.
class LocalWork {
    struct Span { u64 first; const Entry *entry; };
    vector<Span> spans;
    u64 count = 0, extent;
    std::atomic<u64> cursor{0};
public:
    std::atomic<bool> failed{false};
    LocalWork(const Tree &tree, u64 chunk) : extent(chunk) {
        for (const auto &e : tree) {
            if (!e.file()) continue;
            u64 n = e.st.st_size ? 1 + (u64(e.st.st_size) - 1) / extent : 1;
            require(n < UINT64_MAX - count - 64, "range count too large");
            spans.push_back({count, &e});
            count += n;
        }
    }
    size_t workers(size_t jobs) const { return std::min<u64>(jobs, count); }
    bool take(Part &p) {
        if (failed.load(std::memory_order_relaxed)) return false;
        u64 index = cursor.fetch_add(1, std::memory_order_relaxed);
        if (index >= count) return false;
        auto it = std::upper_bound(spans.begin(), spans.end(), index,
            [](u64 item, const Span &s) { return item < s.first; });
        const Span &span = *--it;
        const Entry &e = *span.entry;
        u64 off = (index - span.first) * extent;
        u64 total = e.st.st_size;
        p = {e.name, off, std::min(extent, total - off), e.st.st_dev, e.st.st_ino,
             total, e.st.st_mode, e.st.st_mtim};
        return true;
    }
};

void write_lane(Wire &w, const Lane &lane) {
    w.number(lane.size());
    for (const auto &p : lane) {
        w.text(p.name);
        w.number(p.offset);
        w.number(p.size);
        w.number(p.dev);
        w.number(p.ino);
        w.number(p.total);
        w.number(p.mode);
        w.number(p.modified.tv_sec);
        w.number(p.modified.tv_nsec);
    }
    w.flush();
}

Lane read_lane(Wire &w) {
    Lane lane;
    for (auto count = w.number(); count; --count) {
        Part p{w.text(), w.number(), w.number(), w.number(), w.number(), w.number(),
               w.number(), {time_t(w.number()), long(w.number())}};
        relative_name(p.name);
        require(p.total <= INT64_MAX && p.offset <= p.total && p.offset % stripe == 0 &&
                p.size == std::min(stripe, p.total - p.offset), "invalid range");
        lane.push_back(std::move(p));
    }
    return lane;
}

using Digest = std::array<unsigned char, SHA256_DIGEST_LENGTH>;
Digest digest(const unsigned char *data, size_t n) {
    Digest d;
    SHA256_CTX ctx;
    require(SHA256_Init(&ctx) && SHA256_Update(&ctx, data, n) &&
            SHA256_Final(d.data(), &ctx), "SHA-256 unavailable");
    return d;
}

// Source and destination are either local files or a single ordered SSH
// stream. Each lane sends its complete plan before any bytes, with no round
// trip per file. One fixed-size buffer per worker, even for large checkpoints.
void transfer(const Lane &lane, const Path &src, const Path &dst, unsigned flags,
              Wire *input = nullptr, Wire *output = nullptr, LocalWork *work = nullptr) {
    constexpr size_t block = 1 << 20;
    std::unique_ptr<unsigned char[]> buffer;
    bool kernel = !input && !output && !(flags & (Verify | Buffered));
    File reader, writer;
    size_t i = 0;
    auto next = [&](Part &p) {
        if (work) return work->take(p);
        if (i == lane.size()) return false;
        p = lane[i++];
        return true;
    };
    Part part;
    bool more = next(part);
    while (more) {
        Path from = part.name.empty() ? src : src / part.name;
        Path to = part.name.empty() ? dst : dst / part.name;
        if (!input && reader.fd < 0) {
            reader.open_at(from, O_RDONLY);
            struct stat st{};
            check(fstat(reader.fd, &st), from);
            require(S_ISREG(st.st_mode) && st.st_dev == part.dev && st.st_ino == part.ino &&
                    u64(st.st_size) == part.total && st.st_mtim.tv_sec == part.modified.tv_sec &&
                    st.st_mtim.tv_nsec == part.modified.tv_nsec,
                    "source identity mismatch: " + from.string());
        }
        if (!output && writer.fd < 0)
            writer.open_at(to, O_RDWR | (part.striped() ? 0 : O_CREAT | O_EXCL));
        off_t off = part.offset;
        u64 left = part.size;
        while (left) {
            if (kernel) {
                off_t r = off, w = off;
                ssize_t k = copy_file_range(reader.fd, &r, writer.fd, &w, left, 0);
                if (k > 0) { left -= k; off += k; continue; }
                if (k < 0 && errno == EINTR) continue;
                if (k < 0 && errno != EXDEV && errno != EOPNOTSUPP &&
                    errno != ENOSYS && errno != EINVAL && errno != EPERM) check(-1, to);
                kernel = false; // Also fall back on zero progress.
            }
            size_t n = std::min<u64>(left, block);
            if (!buffer) buffer.reset(new unsigned char[block]);
            auto p = buffer.get();
            if (input) input->get(p, n);
            else reader.io(false, p, n, off, from);
            if (output) output->put(p, n);
            else writer.io(true, p, n, off, to);
            if (flags & Verify) {
                Digest expected;
                if (input) input->get(expected.data(), expected.size());
                else expected = digest(p, n);
                if (output) output->put(expected.data(), expected.size());
                else {
                    writer.io(false, p, n, off, to);
                    require(expected == digest(p, n), "SHA-256 mismatch: " + to.string());
                }
            }
            off += n;
            left -= n;
        }
        Part following;
        more = next(following);
        if (more && following.name == part.name) {
            part = std::move(following);
            continue;
        }
        if (!input) reader.finish(from);
        if (!output) {
            // Sync the descriptor that did the writing, so writeback errors
            // cannot be lost between close and reopen. Metadata for shared
            // striped files is applied by the coordinator after all writes.
            if (!part.striped()) attributes(writer, to, part.modified, part.mode);
            if (flags & Sync) check(fsync(writer.fd), to);
            writer.finish(to);
        }
        if (more) part = std::move(following);
    }
}

size_t run_local(const Tree &tree, const Path &src, const Path &dst,
                 unsigned flags, unsigned jobs, u64 extent) {
    LocalWork work(tree, extent);
    size_t count = work.workers(jobs);
    if (!count) return 0;
    auto run = [&] {
        try {
            transfer({}, src, dst, flags, nullptr, nullptr, &work);
        } catch (...) {
            work.failed.store(true, std::memory_order_relaxed);
            throw;
        }
    };
    vector<std::future<void>> workers;
    for (size_t i = 1; i < count; ++i)
        workers.push_back(std::async(std::launch::async, run));
    run();
    for (auto &worker : workers) worker.get();
    return count;
}

enum Message : u64 {
    Source = 1, Destination, ReadLane, WriteLane, EndData, Done, Validate, Commit, Remove
};

// SSH aliases may be load balanced. Bind every extra stream to the same
// Linux boot as the control session, then check the opened source inode.
string node_id() {
    std::ifstream file("/proc/sys/kernel/random/boot_id");
    string id;
    file >> id;
    return id;
}

void start(Wire &w, Message op, unsigned flags, const Path &path, const string &node = {}) {
    w.number(Wire::protocol);
    w.number(op);
    w.number(flags);
    w.text(path.native());
    if (op == ReadLane || op == WriteLane) w.text(node);
    w.flush();
}

void serve_lane(Wire &w, const Path &root, bool reading, unsigned flags) {
    Lane lane = read_lane(w);
    if (reading) {
        transfer(lane, root, {}, flags, nullptr, &w);
        w.send(EndData);
    } else {
        transfer(lane, {}, root, flags, &w);
        w.expect(EndData);
        w.send(Done);
    }
}

// One SSH session owns the source snapshot or private staging directory.
// The remaining sessions only move disjoint ranges. They cannot request a
// commit or source removal by closing a stream.
void serve() {
    Wire w{stdin, stdout};
    w.expect(Wire::protocol);
    auto op = w.number();
    unsigned flags = w.number();
    require(!(flags & ReserveDir), "directory reservation is local only");
    require(!(flags & Move) || ((flags & Verify) && (flags & Sync)), "unsafe move flags");
    Path path = w.text();
    if (op == ReadLane || op == WriteLane) {
        string expected = w.text();
        require(!expected.empty() && expected == node_id(),
                "SSH sessions reached different nodes or boot ID unavailable (try -j 1)");
        serve_lane(w, path, op == ReadLane, flags);
    } else if (op == Source) {
        auto tree = scan(path, flags);
        w.text(node_id());
        write_tree(w, tree);
        serve_lane(w, path, true, flags);
        w.expect(Validate);
        validate(tree, path);
        w.send(Done);
        if (flags & Move) {
            w.expect(Remove);
            retire(tree, path);
            w.send(Done);
        }
    } else if (op == Destination) {
        Path dst = destination(path, w.text());
        auto tree = read_tree(w, flags);
        Stage target(tree, flags, dst);
        target.prepare();
        w.text(node_id());
        w.text(target.root.native());
        w.flush();
        serve_lane(w, target.root, false, flags);
        w.expect(Commit);
        target.commit();
        w.send(Done);
    } else throw std::runtime_error("unknown SSH operation");
}

struct Endpoint {
    string host;
    Path path;
};

void run_lanes(const vector<Lane> &lanes, const Endpoint &src, const Endpoint &dst,
               unsigned flags, Remote *control, const string &node) {
    auto run = [&](size_t i) {
        bool pull = !src.host.empty();
        const auto &peer = pull ? src : dst;
        std::unique_ptr<Remote> extra;
        if (i) {
            extra = std::make_unique<Remote>(peer.host);
            start(extra->wire, pull ? ReadLane : WriteLane, flags, peer.path, node);
        }
        Wire &w = (i ? extra.get() : control)->wire;
        write_lane(w, lanes[i]);
        if (pull) {
            transfer(lanes[i], {}, dst.path, flags, &w);
            w.expect(EndData);
        } else {
            transfer(lanes[i], src.path, {}, flags, nullptr, &w);
            w.send(EndData);
            w.expect(Done);
        }
        if (extra) extra->finish();
    };
    vector<std::future<void>> workers;
    for (size_t i = 1; i < lanes.size(); ++i)
        workers.push_back(std::async(std::launch::async, run, i));
    run(0);
    for (auto &worker : workers) worker.get();
}
