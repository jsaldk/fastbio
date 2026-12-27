// cpfast and mvfast share one Linux executable. Only the name mvfast
// selects source removal. Remote helpers always run as cpfast.
#include "transfer.hpp"

#include <charconv>
#include <chrono>
#include <csignal>
#include <thread>

Endpoint parse(const string &arg) {
    auto split = arg.find(':');
    if (split == string::npos || split > arg.find('/')) {
        require(!arg.empty(), "empty path");
        return {"", arg};
    }
    string host = arg.substr(0, split);
    require(!host.empty() && host.front() != '-' && host.front() != '@' &&
            host.back() != '@' && host.find('@') == host.rfind('@') &&
            host.find("@-") == string::npos &&
            host.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                   "0123456789-_.@") == string::npos, "use [user@]SSH-alias:path");
    return {host, arg.size() == split + 1 ? "." : arg.substr(split + 1)};
}

void run(Endpoint src, Endpoint dst, unsigned flags, unsigned jobs, bool stats) {
    auto begin = std::chrono::steady_clock::now();
    bool pull = !src.host.empty(), push = !dst.host.empty();
    require(!pull || !push, "one endpoint must be local");
    while (src.path.has_relative_path() && src.path.filename().empty())
        src.path = src.path.parent_path();
    Path base = src.path.filename();
    require(!base.empty() && base != "." && base != "..", "specify a named file or directory");

    if (!push) dst.path = destination(dst.path, base);
    if (!pull && !push) {
        Entry root;
        check(lstat(src.path.c_str(), &root.st), src.path);
        check_destination(root, dst.path, flags);
        if (root.dir()) {
            auto from = fs::canonical(src.path);
            auto to = fs::weakly_canonical(fs::absolute(dst.path));
            auto rel = to.lexically_relative(from);
            require(!rel.empty() && *rel.begin() == "..", "destination inside source");
        }
        if (flags & Move) {
            if (publish(src.path, dst.path, flags) == 0) {
                if (stats) fprintf(stderr, "same-filesystem rename\n");
                return;
            }
            if (errno != EXDEV) check(-1, dst.path);
        }
    }

    std::unique_ptr<Remote> peer;
    Tree tree;
    string node;
    if (pull) {
        peer = std::make_unique<Remote>(src.host);
        start(peer->wire, Source, flags, src.path);
        node = peer->wire.text();
        tree = read_tree(peer->wire, flags);
    } else tree = scan(src.path, flags);

    std::unique_ptr<Stage> local;
    if (push) {
        peer = std::make_unique<Remote>(dst.host);
        start(peer->wire, Destination, flags, dst.path);
        peer->wire.text(base.native());
        write_tree(peer->wire, tree);
        node = peer->wire.text();
        dst.path = peer->wire.text();
    } else {
        local = std::make_unique<Stage>(tree, flags, dst.path);
        local->prepare();
        dst.path = local->root;
    }
    if (!jobs) {
        jobs = std::clamp(std::thread::hardware_concurrency(), 1u, 4u);
        u64 bytes = 0;
        for (const auto &e : tree) if (e.file()) bytes += e.st.st_size;
        // Avoid extra handshakes for small copies. With many synchronous
        // writes, independent workers can overlap file syncs even on small trees.
        bool many_syncs = (flags & Sync) && tree.size() >= 128;
        if (peer && (node.empty() || (bytes < 32 * 1024 * 1024 && !many_syncs))) jobs = 1;
    }
    auto lanes = split(tree, jobs);
    run_lanes(lanes, src, dst, flags, peer.get(), node);
    if (pull) {
        peer->wire.send(Validate);
        peer->wire.expect(Done);
    } else validate(tree, src.path);

    if (push) {
        peer->wire.send(Commit);
        peer->wire.expect(Done);
        peer->finish();
    } else {
        if (pull && !(flags & Move)) peer->finish();
        local->commit();
    }
    // A disconnect before commit confirmation must leave the source intact.
    if (flags & Move) {
        if (pull) {
            peer->wire.send(Remove);
            peer->wire.expect(Done);
            peer->finish();
        } else retire(tree, src.path);
    }
    if (stats) {
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        double mib = 0;
        for (auto &e : tree) if (e.file()) mib += e.st.st_size / 1048576.0;
        const char *worker = peer ? "SSH stream" : "thread";
        fprintf(stderr, "%zu %s, %zu %s%s, %.3f s, %.1f MiB/s%s\n",
                tree.size(), tree.size() == 1 ? "entry" : "entries",
                lanes.size(), worker, lanes.size() == 1 ? "" : "s", seconds, mib / seconds,
                flags & Verify ? ", SHA-256 verified" : "");
    }
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    string name = Path(argv[0]).filename();
    try {
        if (argc == 2 && string(argv[1]) == "--serve") { serve(); return 0; }
        unsigned flags = name == "mvfast" ? Move | Verify | Sync : 0;
        unsigned jobs = 0;
        bool stats = false, options = true;
        vector<string> args;
        for (int i = 1; i < argc; ++i) {
            string arg = argv[i];
            if (!options || arg.empty() || arg[0] != '-') args.push_back(arg);
            else if (arg == "--") options = false;
            else if (arg == "-h" || arg == "--help") {
                printf("Usage: %s [OPTIONS] SOURCE DEST\n"
                       "One endpoint may be [user@]host:path. Requires cpfast on both nodes.\n"
                       "  -r, -R, --recursive   copy a directory (implicit for mvfast)\n"
                       "  -j, --jobs N          threads or SSH streams (1-64, default up to 4)\n"
                       "  -f, --force           replace a regular file (default no clobber)\n"
                       "      --verify          SHA-256 readback of staged data\n"
                       "      --sync            sync staged data and destination directory\n"
                       "      --stats           report elapsed time and throughput\n"
                       "mvfast uses rename locally, otherwise --verify and --sync are mandatory.\n",
                       name.c_str());
                return 0;
            } else if (arg == "-r" || arg == "-R" || arg == "--recursive") flags |= Recursive;
            else if (arg == "-f" || arg == "--force") flags |= Force;
            else if (arg == "--verify") flags |= Verify;
            else if (arg == "--sync") flags |= Sync;
            else if (arg == "--stats") stats = true;
            else if (arg.rfind("-j", 0) == 0 || arg == "--jobs" || arg == "--threads") {
                string v;
                if (arg.rfind("-j", 0) == 0 && arg.size() > 2) v = arg.substr(2);
                else {
                    require(++i < argc, "missing job count");
                    v = argv[i];
                }
                auto end = v.data() + v.size();
                auto result = std::from_chars(v.data(), end, jobs);
                require(result.ec == std::errc() && result.ptr == end && jobs >= 1 && jobs <= 64,
                        "jobs must be 1-64");
            } else throw std::runtime_error("unknown option: " + arg);
        }
        require(args.size() == 2, "expected SOURCE DEST (see --help)");
        run(parse(args[0]), parse(args[1]), flags, jobs, stats);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "%s: %s\n", name.c_str(), e.what());
        return 1;
    }
}
