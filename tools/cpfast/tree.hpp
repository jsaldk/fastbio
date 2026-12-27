#pragma once
#include "io.hpp"

#include <sys/xattr.h>
#include <unordered_set>

constexpr u64 stripe = 8ULL << 20;
enum Flag : unsigned { Recursive = 1, Move = 2, Force = 4, Verify = 8, Sync = 16, Buffered = 32,
                       ReserveDir = 64 };

struct Entry {
    string name; // Empty for the root. Children follow their parents.
    struct stat st{};
    string link;

    bool dir() const { return S_ISDIR(st.st_mode); }
    bool file() const { return S_ISREG(st.st_mode); }
    bool symlink() const { return S_ISLNK(st.st_mode); }
    bool same(const struct stat &s) const { return s.st_dev == st.st_dev && s.st_ino == st.st_ino; }
    Path at(const Path &root) const { return name.empty() ? root : root / name; }

    void validate(const Path &root, bool removing_dir = false) const {
        auto p = at(root);
        struct stat now{};
        check(lstat(p.c_str(), &now), p);
        auto equal = [](timespec x, timespec y) {
            return x.tv_sec == y.tv_sec && x.tv_nsec == y.tv_nsec;
        };
        bool stable = now.st_size == st.st_size && equal(now.st_mtim, st.st_mtim)
                   && equal(now.st_ctim, st.st_ctim);
        require(same(now) && now.st_mode == st.st_mode && (stable || removing_dir),
                "source changed: " + p.string());
    }
};

using Tree = vector<Entry>;

Tree scan(const Path &src, unsigned flags) {
    Tree tree;
    auto visit = [&](const Path &p, const string &name) {
        Entry e;
        e.name = name;
        check(lstat(p.c_str(), &e.st), p);
        require(e.dir() || e.file() || e.symlink(), "unsupported file: " + p.string());
        if (e.dir()) require(flags & (Move | Recursive), "directory requires -r");
        if (e.symlink()) e.link = fs::read_symlink(p).native();
        if (flags & Move) {
            // Cross-device moves cannot silently discard linked data or ACLs.
            require(tree.empty() || e.st.st_dev == tree.front().st.st_dev,
                    "cannot move across nested mounts: " + p.string());
            auto n = llistxattr(p.c_str(), nullptr, 0);
            if (n < 0 && errno != ENOTSUP) check(-1, p);
            require(n <= 0 && (e.dir() || e.st.st_nlink == 1) && !(e.st.st_mode & 07000),
                    "cannot preserve extended attributes, hard links or special bits: " + p.string());
        }
        tree.push_back(std::move(e));
    };
    visit(src, "");
    if (tree.front().dir()) {
        for (const auto &item : fs::recursive_directory_iterator(src))
            visit(item.path(), item.path().lexically_relative(src).native());
    }
    return tree;
}

void validate(const Tree &tree, const Path &src) {
    for (const auto &e : tree) e.validate(src);
}

// Never recursively remove a source by name. Recheck the whole snapshot and
// then each object immediately before unlink. rmdir refuses new children.
void retire(const Tree &tree, const Path &src) {
    validate(tree, src);
    for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
        it->validate(src, it->dir());
        auto p = it->at(src);
        check(it->dir() ? rmdir(p.c_str()) : unlink(p.c_str()), p);
    }
}

void write_tree(Wire &w, const Tree &tree) {
    w.number(tree.size());
    for (const auto &e : tree) {
        w.text(e.name);
        w.number(e.st.st_mode);
        w.number(e.st.st_size);
        w.number(e.st.st_mtim.tv_sec);
        w.number(e.st.st_mtim.tv_nsec);
        w.number(e.st.st_dev);
        w.number(e.st.st_ino);
        if (e.symlink()) w.text(e.link);
    }
    w.flush();
}

void relative_name(const string &name) {
    Path p(name);
    require(!p.is_absolute() && p.lexically_normal().native() == name,
            "invalid relative path");
    for (const auto &part : p)
        require(!part.empty() && part != "." && part != "..", "invalid path component");
}

Tree read_tree(Wire &w, unsigned flags) {
    Tree tree;
    std::unordered_set<string> dirs;
    auto count = w.number();
    require(count > 0, "missing source");
    for (u64 i = 0; i < count; ++i) {
        Entry e;
        e.name = w.text();
        relative_name(e.name);
        require((i == 0) == e.name.empty(), "invalid root");
        if (i) require(dirs.count(Path(e.name).parent_path().native()), "invalid parent");
        e.st.st_mode = w.number();
        e.st.st_size = w.number();
        e.st.st_mtim.tv_sec = w.number();
        e.st.st_mtim.tv_nsec = w.number();
        e.st.st_dev = w.number();
        e.st.st_ino = w.number();
        require((e.file() || e.dir() || e.symlink()) && e.st.st_size >= 0, "invalid file");
        if (e.dir()) {
            require(flags & (Recursive | Move), "directory requires -r");
            dirs.insert(e.name);
        }
        if (e.symlink()) e.link = w.text();
        tree.push_back(std::move(e));
    }
    return tree;
}

Path destination(const Path &dst, const Path &basename) {
    require(!basename.empty() && basename == basename.filename() &&
            basename != "." && basename != "..", "invalid source basename");
    struct stat st{};
    if (lstat(dst.c_str(), &st) == 0) {
        if (S_ISDIR(st.st_mode)) return dst / basename;
    } else if (errno != ENOENT) check(-1, dst);
    require(!dst.filename().empty(), "destination directory does not exist");
    return dst;
}

void check_destination(const Entry &src, const Path &dst, unsigned flags) {
    struct stat st{};
    if (lstat(dst.c_str(), &st) == 0) {
        require(!src.same(st), "source and destination are the same file");
        require((flags & Force) && src.file() && S_ISREG(st.st_mode),
                "destination exists: " + dst.string());
    } else if (errno != ENOENT) check(-1, dst);
}

// The caller of --reserve-dir guarantees exclusive control of this parent.
// Keep both parent and reservation pinned. Never clean up a changed name or
// recurse into a reservation. There is no POSIX conditional directory replace.
int publish_reserved(const Path &from, const Path &to) {
    File parent, slot;
    auto dir = to.has_parent_path() ? to.parent_path() : Path(".");
    auto name = to.filename();
    parent.open_at(dir, O_PATH | O_DIRECTORY);
    check(mkdirat(parent.fd, name.c_str(), 0700), to);
    // If the slot cannot be identified, leave it for inspection.
    slot.fd = openat(parent.fd, name.c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    check(slot.fd, to);
    struct stat saved{};
    check(fstat(slot.fd, &saved), to);
    auto ours = [&] {
        struct stat now{};
        return fstatat(parent.fd, name.c_str(), &now, AT_SYMLINK_NOFOLLOW) == 0 &&
               S_ISDIR(now.st_mode) && now.st_dev == saved.st_dev && now.st_ino == saved.st_ino;
    };
    require(saved.st_uid == geteuid() && ours(), "directory reservation changed: " + to.string());
    if (renameat(AT_FDCWD, from.c_str(), parent.fd, name.c_str()) == 0) return 0;
    int error = errno;
    require(ours(), "directory reservation changed: " + to.string());
    check(unlinkat(parent.fd, name.c_str(), AT_REMOVEDIR), to);
    errno = error;
    return -1;
}

// A false return requests a verified, synced move via a private stage.
// Never fall back on ambiguous I/O errors or an existing destination.
bool publish(const Path &from, const Path &to, const Entry &root, unsigned flags,
             bool staged) {
    bool replace = (flags & Force) && root.file();
    int rc = replace ? rename(from.c_str(), to.c_str())
                     : renameat2(AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE);
    if (rc == 0) return true;
    if (!staged && errno == EXDEV) return false;
    if (replace || (errno != EINVAL && errno != EOPNOTSUPP && errno != ENOSYS))
        check(-1, to);

    if (root.dir()) {
        require(flags & ReserveDir, "no-replace rename unsupported for " + to.string() +
                " (use --reserve-dir only with exclusive control of the destination parent)");
        if (publish_reserved(from, to) == 0) return true;
        if (!staged && errno == EXDEV) return false;
        check(-1, to);
    }
    require(root.file(), "no-replace rename unsupported for " + to.string());
    if (!staged) return false;
    // linkat is atomic and refuses *any* existing name. Only the private
    // staging link is removed here. Source retirement follows destination sync.
    check(linkat(AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), 0), to);
    check(unlink(from.c_str()), from);
    return true;
}

void sync_directory(const Path &p) {
    File f;
    f.open_at(p, O_DIRECTORY | O_RDONLY);
    check(fsync(f.fd), p);
}

void attributes(File &f, const Path &p, timespec modified, mode_t mode) {
    timespec times[2] = {{0, UTIME_OMIT}, modified};
    check(futimens(f.fd, times), p);
    check(fchmod(f.fd, mode & 0777), p);
}

struct Stage {
    const Tree &tree;
    unsigned flags;
    Path dest, parent, temp, root;
    u64 extent;
    Stage(const Tree &entries, unsigned options, Path dst, u64 chunk = stripe)
        : tree(entries), flags(options), dest(std::move(dst)),
          parent(fs::canonical(dest.has_parent_path() ? dest.parent_path() : ".")), extent(chunk) {
        dest = parent / dest.filename();
        check_destination(tree.front(), dest, flags);
        string pattern = parent / ".cpfast-XXXXXX";
        if (!mkdtemp(pattern.data())) check(-1, parent);
        temp = pattern;
        root = temp / "data";
    }
    Stage(const Stage &) = delete;
    ~Stage() {
        std::error_code ec;
        fs::remove_all(temp, ec);
        if (ec) {
            // A publication race can leave read-only staged directories.
            // Restore owner access parent-first, never following symlinks.
            for (const auto &e : tree) {
                if (!e.dir()) continue;
                auto p = e.at(root);
                struct stat st{};
                if (!lstat(p.c_str(), &st) && S_ISDIR(st.st_mode)) chmod(p.c_str(), 0700);
            }
            fs::remove_all(temp, ec);
        }
        if (ec) fprintf(stderr, "check staging directory %s\n", temp.c_str());
    }
    void prepare() {
        for (const auto &e : tree) {
            auto p = e.at(root);
            if (e.dir()) check(mkdir(p.c_str(), 0700), p);
            // Workers create small files exclusively. Only striped files
            // need to exist before other workers can write at an offset.
            if (e.file() && u64(e.st.st_size) > extent) {
                File f;
                f.open_at(p, O_RDWR | O_CREAT | O_EXCL);
                f.finish(p);
            }
        }
    }
    void commit() {
        // Links are installed only after data writes. Never descend through one.
        for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
            auto p = it->at(root);
            timespec times[2] = {{0, UTIME_OMIT}, it->st.st_mtim};
            if (it->symlink()) {
                check(symlink(it->link.c_str(), p.c_str()), p);
                check(utimensat(AT_FDCWD, p.c_str(), times, AT_SYMLINK_NOFOLLOW), p);
                continue;
            }
            if (it->file()) {
                struct stat st{};
                check(lstat(p.c_str(), &st), p);
                require(S_ISREG(st.st_mode) && st.st_size == it->st.st_size,
                        "incomplete file: " + p.string());
                if (u64(st.st_size) <= extent) continue;
            }
            File f;
            f.open_at(p, it->dir() ? O_RDONLY | O_DIRECTORY : O_RDONLY);
            attributes(f, p, it->st.st_mtim, it->st.st_mode);
            if (flags & Sync) check(fsync(f.fd), p);
            f.finish(p);
        }
        check_destination(tree.front(), dest, flags);
        publish(root, dest, tree.front(), flags, true);
        if (flags & Sync) sync_directory(parent);
    }
};
