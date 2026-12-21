/* Exact unrooted Robinson-Foulds comparison for FastTree Newick files.
 * Companion to compare_trees.py. No split hashes or recursive tree walks.
 * cc -O3 -std=c11 compare_trees.c -lm -o compare-trees
 */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *name; size_t rank; } Leaf;
typedef struct { size_t lo, hi; } Range; /* half open */
typedef struct { Range r; size_t order; double len, support; } Edge;
typedef struct { Leaf *leaf; Edge *edge; size_t n, count, internal; } Tree;

static void fail(const char *msg) {
    fprintf(stderr, "compare-trees: %s\n", msg);
    exit(2);
}

static void *resize(void *data, size_t count, size_t width) {
    if (count > SIZE_MAX / width) fail("input too large");
    void *p = realloc(data, count * width);
    if (!p) fail("out of memory");
    return p;
}

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    size_t n = 0, cap = 8192;
    char *buf = resize(NULL, cap, 1);
    for (;;) {
        size_t got = fread(buf + n, 1, cap - n, f);
        n += got;
        if (n < cap) break;
        if (cap > SIZE_MAX/2) fail("input too large");
        buf = resize(buf, cap *= 2, 1);
    }
    if (ferror(f)) fail("read failed");
    fclose(f);
    if (memchr(buf, 0, n)) fail("invalid NUL byte");
    /* Match universal newlines in the Python comparator. */
    size_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        char c = buf[i];
        buf[w++] = c == '\r' ? '\n' : c;
        if (c == '\r' && i+1 < n && buf[i+1] == '\n') ++i;
    }
    buf[w] = 0;
    return buf;
}

static int by_name(const void *a, const void *b) {
    return strcmp(((const Leaf *)a)->name, ((const Leaf *)b)->name);
}

static int by_range(const void *a, const void *b) {
    const Range *x = a, *y = b;
    if (x->lo != y->lo) return x->lo < y->lo ? -1 : 1;
    return (x->hi > y->hi) - (x->hi < y->hi);
}

static int by_edge(const void *a, const void *b) {
    int diff = by_range(a, b); /* Range is the first member */
    if (diff) return diff;
    size_t x = ((const Edge *)a)->order, y = ((const Edge *)b)->order;
    return (x > y) - (x < y);
}

/* Rotate the DFS order to start at the least label. The side of any edge
 * excluding this anchor is then one contiguous interval, even if it is the
 * complement of the node's subtree. Preserve the last postorder annotation
 * for duplicate splits (binary root or unary nodes), as in compare_trees.py.
 */
static void index_tree(Tree *t) {
    size_t n = t->n;
    qsort(t->leaf, n, sizeof(Leaf), by_name);
    size_t anchor = t->leaf[0].rank;
    for (size_t i = 0; i < n; ++i) {
        if (i && !by_name(t->leaf+i-1, t->leaf+i)) fail("duplicate leaf label");
        t->leaf[i].rank = (t->leaf[i].rank + n - anchor) % n;
    }
    size_t used = 0;
    for (size_t k = 0; k < t->count; ++k) {
        Edge e = t->edge[k];
        size_t start = e.r.lo, size = e.r.hi - start;
        if (start <= anchor && anchor < e.r.hi) {
            start = e.r.hi;
            size = n - size;
        }
        if (!size || (size > 1 && size == n - 1)) continue;
        if (size == 1) e.support = NAN;
        e.r.lo = (start + n - anchor) % n;
        e.r.hi = e.r.lo + size;
        t->edge[used++] = e;
    }
    qsort(t->edge, used, sizeof(Edge), by_edge);
    t->count = 0;
    for (size_t k = 0; k < used; ++k) {
        Edge e = t->edge[k];
        if (k+1 < used && !by_range(&e.r, &t->edge[k+1].r)) continue;
        t->internal += e.r.hi - e.r.lo > 1;
        t->edge[t->count++] = e;
    }
}

/* A stack of first-leaf offsets suffices to parse even a ladder tree. */
static Tree parse(char *p) {
    Tree t = {0};
    size_t cap = 128, depth = 0;
    size_t *stack = resize(NULL, cap, sizeof(size_t));
    t.leaf = resize(NULL, cap, sizeof(Leaf));
    t.edge = resize(NULL, cap, sizeof(Edge));
    while (isspace((unsigned char)*p)) ++p;
    char *end = p + strlen(p);
    while (end > p && isspace((unsigned char)end[-1])) *--end = 0;
    int leaf = 1;
    for (;;) {
        if (t.count + depth == cap) {
            cap *= 2;
            stack = resize(stack, cap, sizeof(size_t));
            t.leaf = resize(t.leaf, cap, sizeof(Leaf));
            t.edge = resize(t.edge, cap, sizeof(Edge));
        }
        if (leaf && *p == '(') {
            stack[depth++] = t.n;
            ++p;
            continue;
        }
        size_t start = leaf ? t.n : stack[--depth];
        char *label = p;
        int quoted = *p == '\'';
        if (quoted) {
            label = ++p;
            p = strchr(p, '\'');
            if (!p) fail("unterminated quoted label");
            *p++ = 0;
        } else {
            p += strcspn(p, "(),:;[]'\r\n");
        }
        char delim = *p;
        if (!quoted) *p = 0;
        double len = NAN, support = NAN;
        if (leaf) {
            if (!*label) fail("empty leaf");
            t.leaf[t.n] = (Leaf){label, t.n};
            ++t.n;
        } else if (*label && !quoted) {
            char *tail;
            double v = strtod(label, &tail);
            if (!*tail && isfinite(v)) support = v;
        }
        if (delim == ':') {
            char *num = ++p;
            size_t digits = strspn(num, "-+0123456789.eE");
            len = strtod(num, &p);
            if (num == p || p != num + digits || !isfinite(len)) fail("invalid branch length");
            delim = *p;
        }
        t.edge[t.count] = (Edge){{start, t.n}, t.count, len, support};
        ++t.count;
        if (!depth) {
            if (delim && (delim != ';' || p[1])) fail("expected one tree");
            break;
        }
        if (delim != ',' && delim != ')') fail("expected comma or closing parenthesis");
        leaf = delim == ',';
        ++p;
    }
    free(stack);
    index_tree(&t);
    return t;
}

static Range combine(Range x, Range y) {
    return (Range){x.lo < y.lo ? x.lo : y.lo, x.hi > y.hi ? x.hi : y.hi};
}

/* Segment tree over B's DFS order, containing A's ranks. */
static Range *rank_map(const Tree *a, const Tree *b) {
    size_t n = a->n;
    if (n != b->n) fail("leaf sets differ");
    Range *map = resize(NULL, 2*n, sizeof(Range));
    for (size_t i = 0; i < n; ++i) {
        if (by_name(a->leaf+i, b->leaf+i)) fail("leaf sets differ");
        size_t rank = a->leaf[i].rank;
        map[n + b->leaf[i].rank] = (Range){rank, rank+1};
    }
    for (size_t i = n-1; i; --i) map[i] = combine(map[2*i], map[2*i+1]);
    return map;
}

static Range bounds(const Range *map, size_t n, Range r) {
    Range span = {n, 0};
    for (size_t i = r.lo+n, j = r.hi+n; i < j; i /= 2, j /= 2) {
        if (i & 1) span = combine(span, map[i++]);
        if (j & 1) span = combine(span, map[--j]);
    }
    return span;
}

int main(int argc, char **argv) {
    if (argc != 3) fail("usage: compare-trees a.nwk b.nwk");
    char *x = read_text(argv[1]), *y = read_text(argv[2]);
    if (!strcmp(x, y)) { /* Same unparsed fast path as the reference. */
        puts("IDENTICAL");
        free(x); free(y);
        return 0;
    }
    Tree a = parse(x), b = parse(y);
    Range *map = rank_map(&a, &b);
    size_t total = a.internal + b.internal, rf = total;
    double dl = 0, ds = 0;
    for (size_t i = 0; i < b.count; ++i) {
        Edge e = b.edge[i];
        Range r = bounds(map, a.n, e.r);
        /* Unique labels guarantee contiguity iff span equals cardinality. */
        if (r.hi - r.lo != e.r.hi - e.r.lo) continue;
        const Edge *other = bsearch(&r, a.edge, a.count, sizeof(Edge), by_range);
        if (!other) continue;
        if (r.hi - r.lo > 1) rf -= 2;
        if (!isnan(e.len) && !isnan(other->len)) dl = fmax(dl, fabs(e.len - other->len));
        if (!isnan(e.support) && !isnan(other->support)) ds = fmax(ds, fabs(e.support - other->support));
    }
    printf("DIFFERENT rf=%zu (of %zu internal splits, normalized %.4f) max_dlen=%.3g max_dsupport=%.3g\n",
                rf, total, (double)rf / (total ? total : 1), dl, ds);
    free(map);
    free(a.leaf); free(a.edge); free(x);
    free(b.leaf); free(b.edge); free(y);
    return 0;
}
