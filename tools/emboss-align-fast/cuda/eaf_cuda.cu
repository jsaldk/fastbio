// emboss-align-fast CUDA backend (loaded with dlopen by the Rust CLI).
//
// One warp per (a, b) pair. Rows are processed in stripes of 32 (one row
// per lane) as an anti-diagonal wavefront: lane t handles row y = 1 + 32*s + t
// and column x = k - t + 1 at step k, receiving the cell above from lane t-1
// through __shfl_up_sync. Arithmetic is the same exact scaled int32 replay
// as the CPU kernels (src/kernels.rs) and produces the same decision bits,
// written in a stripe-major layout so every warp store is 32 contiguous bytes.
// Tracebacks run on the GPU too (one thread per pair) so only the alignment
// operations travel back over PCIe.
//
// GPL-2.0-or-later (semantics from EMBOSS 6.6.0 embaln.c).

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define N_L 1
#define N_D 2
#define N_G 4
#define N_EX 8
#define N_EY 16
#define N_XY 32

#define W_LEFT 1
#define W_DOWN 2
#define W_EO 4
#define W_EE 8
#define W_FO 16
#define W_FE 32
#define W_HPOS 64

#define OP_MATCH 0
#define OP_GAPA 1
#define OP_GAPB 2

#define NEG_INF ((int32_t)0x80000000)

struct Params {
    int32_t go, ge, ego, ege, thr;
    int32_t lena, msize;
};

struct PairDesc {
    int64_t boff;   // offset of b codes in bcat
    int64_t toff;   // offset of trace region
    int64_t soff;   // offset (int32 units) of scratch region
    int64_t ooff;   // offset of ops output
    int32_t lenb;
    int32_t pad;
};

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ int64_t stripe_index(int32_t y, int32_t x, int32_t lenb) {
    // inner cell (y>=1, x>=1)
    int32_t r = y - 1;
    int32_t s = r >> 5, t = r & 31;
    int32_t k = x - 1 + t;
    return ((int64_t)s * (lenb + 31) + k) * 32 + t;
}

__device__ __forceinline__ int64_t inner_trace_bytes(int32_t lena, int32_t lenb) {
    int32_t ns = (lena - 1 + 31) / 32;
    return (int64_t)ns * (lenb + 31) * 32;
}

__device__ __forceinline__ uint8_t needle_bits(int32_t m, int32_t ix, int32_t iy, int32_t thr) {
    uint8_t t = 0;
    if (m >= ix && m >= iy) t |= N_G;
    if (m == ix && ix > -thr && ix < thr) t |= N_EX;
    if (m == iy && iy > -thr && iy < thr) t |= N_EY;
    if (ix >= iy) t |= N_XY;
    return t;
}

// ---------------------------------------------------------------- needle

// scratch layout (int32): col0[lena*3] | rowbuf[lenb*3]
// trace layout (bytes): rowtr[lenb] | coltr[lena] | inner stripes
__global__ void needle_fwd(const uint8_t *__restrict__ arow, const int32_t *__restrict__ rows,
                           const uint8_t *__restrict__ bcat, const PairDesc *__restrict__ pd,
                           int npairs, Params P, uint8_t *__restrict__ trace,
                           int32_t *__restrict__ scratch, int32_t *__restrict__ score)
{
    const int lane = threadIdx.x & 31;
    const int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (p >= npairs) return;
    const PairDesc d = pd[p];
    const int32_t lena = P.lena, lenb = d.lenb, msize = P.msize;
    const uint8_t *b = bcat + d.boff;
    uint8_t *tr = trace + d.toff;
    uint8_t *rowtr = tr, *coltr = tr + lenb, *inner = tr + lenb + lena;
    int32_t *col0 = scratch + d.soff;
    int32_t *rowbuf = col0 + (int64_t)lena * 3;
    const int32_t go = P.go, ge = P.ge, ego = P.ego, ege = P.ege, thr = P.thr;
#define SUB(y, c) rows[(int64_t)arow[(y)] * msize + (c)]

    if (lane == 0) {
        // column 0
        int32_t pm = SUB(0, b[0]), px = -ego - go, py = -ego - go;
        col0[0] = pm; col0[1] = px; col0[2] = py;
        for (int y = 1; y < lena; y++) {
            int32_t ny = max(pm - go, py - ge);
            int32_t nm = SUB(y, b[0]) - (ego + (y - 1) * ege);
            int32_t nx = -ego - y * ege - go;
            col0[y * 3] = nm; col0[y * 3 + 1] = nx; col0[y * 3 + 2] = ny;
            pm = nm; py = ny;
        }
        col0[(lena - 1) * 3 + 1] += go - ego;
        // row 0
        int32_t rm = col0[0], rx = col0[1];
        rowbuf[0] = rm; rowbuf[1] = rx; rowbuf[2] = col0[2];
        for (int x = 1; x < lenb; x++) {
            int32_t nx = max(rm - go, rx - ge);
            int32_t nm = SUB(0, b[x]) - (ego + (x - 1) * ege);
            int32_t ny = -ego - x * ege - go;
            rowbuf[x * 3] = nm; rowbuf[x * 3 + 1] = nx; rowbuf[x * 3 + 2] = ny;
            rm = nm; rx = nx;
        }
        rowbuf[(lenb - 1) * 3 + 2] += go - ego;
        col0[2] = rowbuf[2];
        // border trace bits
        for (int x = 0; x < lenb; x++) {
            uint8_t t = needle_bits(rowbuf[x * 3], rowbuf[x * 3 + 1], rowbuf[x * 3 + 2], thr);
            if (x >= 1 && rowbuf[(x - 1) * 3 + 1] - rowbuf[x * 3 + 1] == ege) t |= N_L;
            rowtr[x] = t;
        }
        coltr[0] = rowtr[0];
        for (int y = 1; y < lena; y++) {
            uint8_t t = needle_bits(col0[y * 3], col0[y * 3 + 1], col0[y * 3 + 2], thr);
            if (col0[(y - 1) * 3 + 2] - col0[y * 3 + 2] == ege) t |= N_D;
            coltr[y] = t;
        }
        if (lena == 1) {
            int x = lenb - 1;
            int32_t m = rowbuf[x * 3], ix = rowbuf[x * 3 + 1], iy = rowbuf[x * 3 + 2];
            score[p] = (m > ix && m > iy) ? m : (ix > iy ? ix : iy);
        } else if (lenb == 1) {
            int y = lena - 1;
            int32_t m = col0[y * 3], ix = col0[y * 3 + 1], iy = col0[y * 3 + 2];
            score[p] = (m > ix && m > iy) ? m : (ix > iy ? ix : iy);
        }
    }
    __syncwarp();
    if (lena == 1 || lenb == 1) return;

    const int nstripes = (lena - 1 + 31) / 32;
    for (int s = 0; s < nstripes; s++) {
        const int32_t y = 1 + s * 32 + lane;
        const bool rowok = y < lena;
        const bool lastrow = (y == lena - 1);
        const int32_t gerow = lastrow ? ege : ge;
        const int32_t yc = rowok ? y : lena - 1;
        const int32_t arw = arow[yc];
        // left = column 0 of my row; diag for x=1 = column 0 of row y-1
        int32_t lm = col0[yc * 3], lx = col0[yc * 3 + 1], ly = col0[yc * 3 + 2];
        int32_t dm = col0[(yc - 1) * 3], dx = col0[(yc - 1) * 3 + 1], dy = col0[(yc - 1) * 3 + 2];
        if (!rowok) { dm = dx = dy = 0; }
        // my last computed values (shared with lane+1 through shuffles)
        int32_t om = 0, ox = 0, oy = 0;
        const int K = lenb - 1 + 31;
        uint8_t *srow = inner + (int64_t)s * (lenb + 31) * 32;
        for (int k = 0; k < K; k++) {
            int32_t um = __shfl_up_sync(0xffffffffu, om, 1);
            int32_t ux = __shfl_up_sync(0xffffffffu, ox, 1);
            int32_t uy = __shfl_up_sync(0xffffffffu, oy, 1);
            const int32_t x = k - lane + 1;
            const bool act = rowok && x >= 1 && x < lenb;
            if (lane == 0 && act) {
                um = rowbuf[x * 3]; ux = rowbuf[x * 3 + 1]; uy = rowbuf[x * 3 + 2];
            }
            if (act) {
                int32_t m = max(max(dm, dx), dy) + rows[(int64_t)arw * msize + b[x]];
                const bool lc = (x == lenb - 1);
                int32_t og = lc ? (um - ego) : (max(um, ux) - go);
                int32_t gcol = lc ? ege : ge;
                int32_t iy = max(og, uy - gcol);
                int32_t ix = lastrow ? max(lm - ego, lx - ege) : max(max(lm, ly) - go, lx - ge);
                uint8_t t = needle_bits(m, ix, iy, thr);
                if (lx - ix == gerow) t |= N_L;
                if (uy - iy == gcol) t |= N_D;
                srow[(int64_t)k * 32 + lane] = t;
                if (lane == 31) {
                    rowbuf[x * 3] = m; rowbuf[x * 3 + 1] = ix; rowbuf[x * 3 + 2] = iy;
                }
                if (lastrow && lc) {
                    score[p] = (m > ix && m > iy) ? m : (ix > iy ? ix : iy);
                }
                lm = m; lx = ix; ly = iy;
                om = m; ox = ix; oy = iy;
                dm = um; dx = ux; dy = uy;
            }
        }
        __syncwarp();
    }
#undef SUB
}

__device__ __forceinline__ uint8_t ntr(const uint8_t *tr, int32_t lena, int32_t lenb, int32_t y, int32_t x) {
    if (y == 0) return tr[x];
    if (x == 0) return tr[lenb + y];
    return tr[lenb + lena + stripe_index(y, x, lenb)];
}

__global__ void needle_tb(const PairDesc *__restrict__ pd, int npairs, Params P,
                          const uint8_t *__restrict__ trace, uint8_t *__restrict__ ops,
                          int32_t *__restrict__ nops)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs) return;
    const PairDesc d = pd[p];
    const int32_t lena = P.lena, lenb = d.lenb;
    const uint8_t *tr = trace + d.toff;
    uint8_t *o = ops + d.ooff;
    int32_t n = 0;
    int32_t x = lenb - 1, y = lena - 1;
    int prev = -1;
    while (x >= 0 && y >= 0) {
        uint8_t t = ntr(tr, lena, lenb, y, x);
        int dir;
        if (prev == OP_GAPA && (ntr(tr, lena, lenb, y, x + 1) & N_L)) dir = OP_GAPA;
        else if (prev == OP_GAPB && (ntr(tr, lena, lenb, y + 1, x) & N_D)) dir = OP_GAPB;
        else if (t & N_G) {
            if (prev == OP_GAPA && (t & N_EX)) dir = OP_GAPA;
            else if (prev == OP_GAPB && (t & N_EY)) dir = OP_GAPB;
            else dir = OP_MATCH;
        } else if (t & N_XY) dir = OP_GAPA;
        else dir = OP_GAPB;
        if (dir == OP_MATCH) { x--; y--; }
        else if (dir == OP_GAPA) x--;
        else y--;
        o[n++] = (uint8_t)dir;
        prev = dir;
    }
    while (x >= 0) { o[n++] = OP_GAPA; x--; }
    while (y >= 0) { o[n++] = OP_GAPB; y--; }
    nops[p] = n;  // reversed order; host flips
}

// ---------------------------------------------------------------- water

// scratch layout (int32): colh[lena] | colc[lena] | maxa0[lena] | rowh[lenb] | rowc[lenb]
//                         | hbuf[lenb] | fbuf[lenb] | best(4 x 32 lanes)
__global__ void water_fwd(const uint8_t *__restrict__ arow, const int32_t *__restrict__ rows,
                          const uint8_t *__restrict__ bcat, const PairDesc *__restrict__ pd,
                          int npairs, Params P, uint8_t *__restrict__ trace,
                          int32_t *__restrict__ scratch, int32_t *__restrict__ res /* [p][4]: ret,best,by,bx */)
{
    const int lane = threadIdx.x & 31;
    const int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (p >= npairs) return;
    const PairDesc d = pd[p];
    const int32_t lena = P.lena, lenb = d.lenb, msize = P.msize;
    const uint8_t *b = bcat + d.boff;
    uint8_t *inner = trace + d.toff;
    int32_t *colh = scratch + d.soff;
    int32_t *colc = colh + lena;
    int32_t *maxa0 = colc + lena;
    int32_t *rowh = maxa0 + lena;
    int32_t *rowc = rowh + lenb;
    int32_t *hbuf = rowc + lenb;
    int32_t *fbuf = hbuf + lenb;
    const int32_t go = P.go, ge = P.ge;
#define SUB(y, c) rows[(int64_t)arow[(y)] * msize + (c)]

    int32_t bbest = NEG_INF, bby = 0, bbx = 0;  // per-lane best (row-major first)
    int32_t bret = NEG_INF;
    if (lane == 0) {
        for (int i = 0; i < lena; i++) {
            int32_t result = SUB(i, b[0]);
            int32_t fnew = i == 0 ? 0 : colh[i - 1] - (colc[i - 1] == W_DOWN ? ge : go);
            int32_t h, c;
            if (result > fnew && result > 0) { h = result; c = 0; }
            else if (fnew > 0) { h = fnew; c = W_DOWN; }
            else { h = 0; c = 0; }
            colh[i] = h; colc[i] = c;
            maxa0[i] = i == 0 ? h - go : h - (colc[i - 1] == W_DOWN ? ge : go);
        }
        for (int j = 0; j < lenb; j++) {
            int32_t result = SUB(0, b[j]);
            int32_t fnew = j == 0 ? 0 : rowh[j - 1] - (rowc[j - 1] == W_LEFT ? ge : go);
            int32_t h, c;
            if (result > fnew && result > 0) { h = result; c = 0; }
            else if (fnew > 0) { h = fnew; c = W_LEFT; }
            else { h = 0; c = 0; }
            rowh[j] = h; rowc[j] = c;
            hbuf[j] = h;
            fbuf[j] = h - go - ge;
        }
        colh[0] = rowh[0]; colc[0] = rowc[0];
        // borders: row 0 first, then column 0 (row-major order of the walk)
        for (int j = 0; j < lenb; j++)
            if (rowh[j] > bbest) { bbest = rowh[j]; bby = 0; bbx = j; }
        for (int i = 1; i < lena; i++)
            if (colh[i] > bbest) { bbest = colh[i]; bby = i; bbx = 0; }
    }
    __syncwarp();

    if (lena > 1 && lenb > 1) {
        const int nstripes = (lena - 1 + 31) / 32;
        for (int s = 0; s < nstripes; s++) {
            const int32_t y = 1 + s * 32 + lane;
            const bool rowok = y < lena;
            const int32_t yc = rowok ? y : lena - 1;
            const int32_t arw = arow[yc];
            int32_t left = colh[yc];
            int32_t e = maxa0[yc];
            int32_t diag = colh[yc - 1];
            int32_t oh = 0, of = 0;
            const int K = lenb - 1 + 31;
            uint8_t *srow = inner + (int64_t)s * (lenb + 31) * 32;
            for (int k = 0; k < K; k++) {
                int32_t hup = __shfl_up_sync(0xffffffffu, oh, 1);
                int32_t fup = __shfl_up_sync(0xffffffffu, of, 1);
                const int32_t x = k - lane + 1;
                const bool act = rowok && x >= 1 && x < lenb;
                if (lane == 0 && act) { hup = hbuf[x]; fup = fbuf[x]; }
                if (act) {
                    int32_t ms = diag + rows[(int64_t)arw * msize + b[x]];
                    int32_t eb = e - ge, fn = left - go;
                    e = max(eb, fn);
                    uint8_t t = 0;
                    if (e == fn) t |= W_EO;
                    if (e == eb) t |= W_EE;
                    uint8_t c = 0;
                    if (e > ms) { ms = e; c = W_LEFT; }
                    int32_t fb = fup - ge, fn2 = hup - go;
                    int32_t fv = max(fb, fn2);
                    if (fv == fn2) t |= W_FO;
                    if (fv == fb) t |= W_FE;
                    if (fv > ms) { ms = fv; c = W_DOWN; }
                    if (ms > bret) bret = ms;
                    int32_t h = max(ms, 0);
                    if (h > 0) t |= W_HPOS;
                    // lane-local candidates arrive row-major except the
                    // column-0 border pre-scan, so break ties on y.
                    if (h > bbest || (h == bbest && y < bby)) { bbest = h; bby = y; bbx = x; }
                    srow[(int64_t)k * 32 + lane] = t | c;
                    if (lane == 31) { hbuf[x] = h; fbuf[x] = fv; }
                    left = h;
                    diag = hup;
                    oh = h; of = fv;
                }
            }
            __syncwarp();
        }
    }
    // warp reduction: max ret; best value with min (y, x) on ties
    for (int off = 16; off > 0; off >>= 1) {
        int32_t r2 = __shfl_down_sync(0xffffffffu, bret, off);
        int32_t b2 = __shfl_down_sync(0xffffffffu, bbest, off);
        int32_t y2 = __shfl_down_sync(0xffffffffu, bby, off);
        int32_t x2 = __shfl_down_sync(0xffffffffu, bbx, off);
        if (r2 > bret) bret = r2;
        if (b2 > bbest || (b2 == bbest && (y2 < bby || (y2 == bby && x2 < bbx)))) {
            bbest = b2; bby = y2; bbx = x2;
        }
    }
    if (lane == 0) {
        res[p * 4 + 0] = bret;
        res[p * 4 + 1] = bbest;
        res[p * 4 + 2] = bby;
        res[p * 4 + 3] = bbx;
    }
#undef SUB
}

__global__ void water_tb(const PairDesc *__restrict__ pd, int npairs, Params P,
                         const uint8_t *__restrict__ trace, const int32_t *__restrict__ scratch,
                         const int32_t *__restrict__ res, uint8_t *__restrict__ ops,
                         int32_t *__restrict__ nops, int32_t *__restrict__ starts)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs) return;
    const PairDesc d = pd[p];
    const int32_t lena = P.lena, lenb = d.lenb;
    const uint8_t *inner = trace + d.toff;
    const int32_t *colh = scratch + d.soff;
    const int32_t *colc = colh + lena;
    const int32_t *rowh = colc + lena + lena;
    const int32_t *rowc = rowh + lenb;
    const int32_t go = P.go, ge = P.ge;
    uint8_t *o = ops + d.ooff;
    int32_t n = 0;
    int32_t y = res[p * 4 + 2], x = res[p * 4 + 3];
#define TR(yy, xx) inner[stripe_index((yy), (xx), lenb)]
    while (x >= 0 && y >= 0) {
        int c;
        if (y == 0) c = rowc[x];
        else if (x == 0) c = colc[y];
        else c = TR(y, x) & 3;
        if (c == 0) {
            o[n++] = OP_MATCH;
            y--; x--;
            if (y >= 0 && x >= 0) {
                bool hp;
                if (y == 0) hp = rowh[x] > 0;
                else if (x == 0) hp = colh[y] > 0;
                else hp = (TR(y, x) & W_HPOS) != 0;
                if (!hp) break;
            }
            continue;
        }
        int32_t origin;
        bool pos;
        if (c == W_LEFT) {
            if (y == 0) {
                int32_t score = rowh[x], ix = x - 1, gapcnt = 0, bimble;
                for (;;) {
                    bimble = rowh[ix] - go - gapcnt * ge;
                    if (ix == 0 || bimble == score) break;
                    ix--; gapcnt++;
                }
                origin = ix; pos = bimble > 0;
            } else {
                int32_t pp = x;
                int found = -1;
                for (;;) {
                    uint8_t t = TR(y, pp);
                    if (t & W_EO) { found = pp - 1; break; }
                    if (pp == 1 || !(t & W_EE)) break;
                    pp--;
                }
                if (found >= 0) { origin = found; pos = true; }
                else { origin = 0; pos = (colh[y] - go - (x - 1) * ge) > 0; }
            }
            if (!pos) break;
            for (int32_t q = origin; q < x; q++) o[n++] = OP_GAPA;
            x = origin;
        } else {
            if (x == 0) {
                int32_t score = colh[y], iy = y - 1, gapcnt = 0, bimble;
                for (;;) {
                    bimble = colh[iy] - go - gapcnt * ge;
                    if (iy == 0 || bimble == score) break;
                    iy--; gapcnt++;
                }
                origin = iy; pos = bimble > 0;
            } else {
                int32_t pp = y;
                int found = -1;
                for (;;) {
                    uint8_t t = TR(pp, x);
                    if (t & W_FO) { found = pp - 1; break; }
                    if (pp == 1 || !(t & W_FE)) break;
                    pp--;
                }
                if (found >= 0) { origin = found; pos = true; }
                else { origin = 0; pos = (rowh[x] - go - (y - 1) * ge) > 0; }
            }
            if (!pos) break;
            for (int32_t q = origin; q < y; q++) o[n++] = OP_GAPB;
            y = origin;
        }
    }
#undef TR
    nops[p] = n;
    starts[p * 2] = y + 1;
    starts[p * 2 + 1] = x + 1;
}

// ---------------------------------------------------------------- host API

#define EAF_API __attribute__((visibility("default")))

static char g_err[512];

#define CK(call)                                                                     \
    do {                                                                             \
        cudaError_t e_ = (call);                                                     \
        if (e_ != cudaSuccess) {                                                     \
            snprintf(g_err, sizeof g_err, "%s: %s", #call, cudaGetErrorString(e_));  \
            goto fail;                                                               \
        }                                                                            \
    } while (0)

extern "C" {

EAF_API const char *eaf_cuda_last_error(void) { return g_err; }

EAF_API int eaf_cuda_abi_version(void) { return 1; }

// Writes a one-line device description; returns number of devices (<=0 on failure).
EAF_API int eaf_cuda_info(char *buf, int len) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) {
        snprintf(buf, len, "no CUDA device (%s)", cudaGetErrorString(e));
        return 0;
    }
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    snprintf(buf, len, "%s sm_%d%d, %.1f GiB, runtime %d, driver %d, %d device(s)", pr.name, pr.major, pr.minor,
             pr.totalGlobalMem / 1073741824.0, rt, drv, n);
    return n;
}

// program: 0 needle, 1 water.
// bcat holds every b back to back starting at boff[p] (boff[p+1] = boff[p] + blen[p]).
// ooff has npairs+1 entries; pair p owns ops[ooff[p] .. ooff[p+1]) which must hold
// at least lena + blen[p] ops. Outputs per pair: score (needle final / water ret),
// starts[2] (water), ops (reversed) and nops. Returns 0 on success.
EAF_API int eaf_cuda_align(int program, int lena, const uint8_t *arow, int nrows, int msize, const int32_t *rows,
                   int npairs, const uint8_t *bcat, const int64_t *boff, const int32_t *blen,
                   int32_t go, int32_t ge, int32_t ego, int32_t ege, int32_t thr,
                   int32_t *score, int32_t *starts, uint8_t *ops, const int64_t *ooff, int32_t *nops,
                   int64_t mem_budget)
{
    uint8_t *d_arow = NULL, *d_b = NULL, *d_trace = NULL, *d_ops = NULL;
    int32_t *d_rows = NULL, *d_scratch = NULL, *d_score = NULL, *d_res = NULL, *d_nops = NULL, *d_starts = NULL;
    PairDesc *d_pd = NULL;
    PairDesc *pd = NULL;
    int32_t *res = NULL;
    int rc = -1;
    Params P;
    P.go = go; P.ge = ge; P.ego = ego; P.ege = ege; P.thr = thr; P.lena = lena; P.msize = msize;
    g_err[0] = 0;

    size_t freeb = 0, totb = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&freeb, &totb));
    {
        // Default: at most 4 GiB (cards are shared through Slurm shards);
        // EAF_GPU_MEM_MB overrides through mem_budget.
        int64_t budget = (int64_t)(freeb * 0.7);
        int64_t cap = mem_budget > 0 ? mem_budget : (4LL << 30);
        if (cap < budget) budget = cap;
        const int prof = getenv("EAF_PROFILE") != NULL;
        cudaEvent_t ev0, ev1, ev2, ev3;
        if (prof) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev3); }
        double t_fwd = 0, t_tb = 0, t_io = 0;
        int64_t peak = 0, cells = 0;
        int nbatches = 0;
        if (budget < (64 << 20)) budget = 64 << 20;

        CK(cudaMalloc(&d_arow, lena));
        CK(cudaMemcpy(d_arow, arow, lena, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_rows, (size_t)nrows * msize * 4));
        CK(cudaMemcpy(d_rows, rows, (size_t)nrows * msize * 4, cudaMemcpyHostToDevice));

        pd = (PairDesc *)malloc(sizeof(PairDesc) * (size_t)npairs);
        int start = 0;
        while (start < npairs) {
            // grow the batch until the budget is reached
            int64_t tb = 0, sb = 0, bb = 0, ob = 0;
            int end = start;
            while (end < npairs) {
                int32_t lb = blen[end];
                int64_t ns = (lena - 1 + 31) / 32;
                int64_t t = (program == 0 ? (int64_t)lb + lena : 0) + ns * (lb + 31) * 32;
                int64_t sc = program == 0 ? (int64_t)lena * 3 + (int64_t)lb * 3 : (int64_t)lena * 3 + (int64_t)lb * 4;
                int64_t o = ooff[end + 1] - ooff[end];
                if (o < (int64_t)lena + lb) {
                    snprintf(g_err, sizeof g_err, "ops capacity %lld < %d for pair %d", (long long)o, lena + lb, end);
                    goto fail;
                }
                int64_t need = tb + t + (sb + sc) * 4 + bb + lb + ob + o;
                if (end > start && need > budget) break;
                PairDesc &q = pd[end];
                q.boff = boff[end] - boff[start]; q.toff = tb; q.soff = sb; q.ooff = ooff[end] - ooff[start];
                q.lenb = lb; q.pad = 0;
                tb += (t + 15) & ~15LL; sb += sc;
                bb = boff[end] + lb - boff[start];
                ob = ooff[end] + o - ooff[start];
                end++;
            }
            int n = end - start;
            {
                int64_t used = tb + sb * 4 + bb + ob + (int64_t)n * (sizeof(PairDesc) + 4 * 8);
                if (used > peak) peak = used;
                for (int i = start; i < end; i++) cells += (int64_t)lena * blen[i];
                nbatches++;
            }
            if (prof) cudaEventRecord(ev0);
            CK(cudaMalloc(&d_pd, sizeof(PairDesc) * n));
            CK(cudaMemcpy(d_pd, pd + start, sizeof(PairDesc) * n, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_b, bb > 0 ? bb : 1));
            CK(cudaMemcpy(d_b, bcat + boff[start], bb, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_trace, tb > 0 ? tb : 16));
            CK(cudaMalloc(&d_scratch, (sb > 0 ? sb : 1) * 4));
            CK(cudaMalloc(&d_ops, ob));
            CK(cudaMalloc(&d_nops, 4 * n));
            CK(cudaMalloc(&d_score, 4 * n));
            CK(cudaMalloc(&d_res, 16 * n));
            CK(cudaMalloc(&d_starts, 8 * n));
            {
                const int threads = 128;
                const int warps_per_block = threads / 32;
                int blocks = (n + warps_per_block - 1) / warps_per_block;
                int tbblocks = (n + 127) / 128;
                if (prof) cudaEventRecord(ev1);
                if (program == 0) {
                    needle_fwd<<<blocks, threads>>>(d_arow, d_rows, d_b, d_pd, n, P, d_trace, d_scratch, d_score);
                    CK(cudaGetLastError());
                    if (prof) cudaEventRecord(ev2);
                    needle_tb<<<tbblocks, 128>>>(d_pd, n, P, d_trace, d_ops, d_nops);
                    CK(cudaGetLastError());
                    CK(cudaMemcpy(score + start, d_score, 4 * n, cudaMemcpyDeviceToHost));
                } else {
                    water_fwd<<<blocks, threads>>>(d_arow, d_rows, d_b, d_pd, n, P, d_trace, d_scratch, d_res);
                    CK(cudaGetLastError());
                    if (prof) cudaEventRecord(ev2);
                    water_tb<<<tbblocks, 128>>>(d_pd, n, P, d_trace, d_scratch, d_res, d_ops, d_nops, d_starts);
                    CK(cudaGetLastError());
                    res = (int32_t *)realloc(res, 16 * (size_t)n);
                    CK(cudaMemcpy(res, d_res, 16 * n, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < n; i++) score[start + i] = res[i * 4];
                    CK(cudaMemcpy(starts + 2 * (size_t)start, d_starts, 8 * n, cudaMemcpyDeviceToHost));
                }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(nops + start, d_nops, 4 * n, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ops + ooff[start], d_ops, ob, cudaMemcpyDeviceToHost));
                if (prof) {
                    cudaEventRecord(ev3);
                    cudaEventSynchronize(ev3);
                    float a = 0, b2 = 0, c = 0;
                    cudaEventElapsedTime(&a, ev0, ev1);
                    cudaEventElapsedTime(&b2, ev1, ev2);
                    cudaEventElapsedTime(&c, ev2, ev3);
                    t_io += a; t_fwd += b2; t_tb += c;
                }
            }
            cudaFree(d_pd); d_pd = NULL;
            cudaFree(d_b); d_b = NULL;
            cudaFree(d_trace); d_trace = NULL;
            cudaFree(d_scratch); d_scratch = NULL;
            cudaFree(d_ops); d_ops = NULL;
            cudaFree(d_nops); d_nops = NULL;
            cudaFree(d_score); d_score = NULL;
            cudaFree(d_res); d_res = NULL;
            cudaFree(d_starts); d_starts = NULL;
            start = end;
        }
        rc = 0;
        if (prof)
            fprintf(stderr,
                    "cuda profile: %d batch(es), %.3f Gcells, fwd %.1f ms (%.1f GCUPS), traceback+d2h %.1f ms, "
                    "alloc+h2d %.1f ms, peak batch VRAM %.1f MiB (budget %.0f MiB, free %.0f MiB)\n",
                    nbatches, cells / 1e9, t_fwd, t_fwd > 0 ? cells / (t_fwd * 1e6) : 0.0, t_tb, t_io,
                    peak / 1048576.0, budget / 1048576.0, freeb / 1048576.0);
    }
fail:
    free(pd);
    free(res);
    cudaFree(d_arow); cudaFree(d_rows); cudaFree(d_pd); cudaFree(d_b); cudaFree(d_trace);
    cudaFree(d_scratch); cudaFree(d_ops); cudaFree(d_nops); cudaFree(d_score); cudaFree(d_res);
    cudaFree(d_starts);
    return rc;
}

}  // extern "C"
