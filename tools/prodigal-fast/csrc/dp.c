/* Portable C11 fast screening + DP kernels for metagenomic gene calling.
 * Compiled with -O3 -ffp-contract=off (strict IEEE-754 bit-exact parity with
 * upstream Prodigal v2.6.3; no FMA contraction, no platform-specific ISA). */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define F_FWD     1u
#define F_STOP    2u
#define F_EDGE    4u
#define F_NOTSTOP 8u
#define F_SIB0    16u
#define F_SIB1    32u
#define F_BOUND   64u

#define KIND_FS 0u
#define KIND_FT 1u
#define KIND_RS 2u
#define KIND_RT 3u

#define MAX_OPP_OVLP 200
#define OPER_DIST    60
#define EDGE_BONUS   0.74
#define EDGE_UPS     (-1.00)
#define META_PEN     7.5

typedef struct {
  int32_t ndx;
  int32_t stop_val;
  uint8_t flags;
  uint8_t ntype;
  uint8_t _pad[2];
} PfLite;

typedef struct {
  uint32_t node;
  uint16_t gsize;
  uint16_t _pad;
} PfFrameItem;

typedef struct {
  uint32_t j;
  uint8_t flags;
  uint8_t dist_bonus;
  uint16_t _pad;
} PfOvlpCand;

typedef struct {
  uint32_t stop;
  uint32_t off;
  uint32_t end;
} PfOvlpStop;

typedef struct {
  double v;
  uint32_t j;
  int32_t pos;
} PfDqEntry;

typedef struct {
  uint32_t k;
  uint32_t am;
  uint32_t bm;
} PfMaskSlow;

typedef struct {
  uint8_t cid;
  uint8_t slot;
} PfMotEntry;

static inline double pf_dmax(double a, double b) { return a > b ? a : b; }
static inline double pf_dmin(double a, double b) { return a < b ? a : b; }

static inline double pf_lfac_slow(int32_t ndx, int32_t stop_val, double big, double no_stop, double base80) {
  int32_t diff = stop_val - ndx;
  if (diff < 0) diff = -diff;
  double gsize = (double)((float)((double)diff + 3.0)) / 3.0;
  if (gsize > 1000.0) {
    double l = big;
    l *= (gsize - 80.0) / 920.0;
    return l;
  }
  double pg = pow(no_stop, gsize);
  double l = log((1.0 - pg) / pg);
  l -= base80;
  return l;
}

void pf_finish_coding_lite(
    const PfLite *lite,
    const PfFrameItem *const fwd[3],
    const size_t fwd_len[3],
    const PfFrameItem *const rev[3],
    const size_t rev_len[3],
    double *cs,
    const double *lf_tab,
    double lf_big,
    double lf_no_stop,
    double lf_base80) {
  for (int f = 0; f < 3; f++) {
    const PfFrameItem *fl_f = fwd[f];
    const size_t nf = fwd_len[f];
    const PfFrameItem *fl_r = rev[f];
    const size_t nr = rev_len[f];
    double score = -10000.0;
    for (size_t k = 0; k < nf; k++) {
      uint16_t gs = fl_f[k].gsize;
      if (gs == 0xFFFEu) {
        score = -10000.0;
      } else {
        uint32_t i = fl_f[k].node;
        double c = cs[i];
        if (c > score) {
          score = c;
        } else {
          cs[i] = c - (score - c);
        }
      }
    }
    score = -10000.0;
    for (size_t k = 0; k < nr; k++) {
      uint16_t gs = fl_r[k].gsize;
      if (gs == 0xFFFEu) {
        score = -10000.0;
      } else {
        uint32_t i = fl_r[k].node;
        double c = cs[i];
        if (c > score) {
          score = c;
        } else {
          cs[i] = c - (score - c);
        }
      }
    }
    for (int pass = 0; pass < 2; pass++) {
      const PfFrameItem *list = pass == 0 ? fl_f : fl_r;
      const size_t n = pass == 0 ? nf : nr;
      for (size_t k = 0; k < n; k++) {
        uint16_t gs = list[k].gsize;
        if (gs == 0xFFFEu) {
          score = -10000.0;
          continue;
        }
        uint32_t i = list[k].node;
        double lfac = gs <= 1000u
                          ? lf_tab[gs]
                          : pf_lfac_slow(lite[i].ndx, lite[i].stop_val, lf_big, lf_no_stop, lf_base80);
        if (lfac > score) {
          score = lfac;
        } else {
          lfac -= pf_dmax(pf_dmin(score - lfac, lfac), 0.0);
        }
        double c = cs[i];
        if (lfac > 3.0 && c < 0.5 * lfac) {
          c = 0.5 * lfac;
        }
        cs[i] = c + lfac;
      }
    }
  }
}

static inline int32_t pf_rbs_pick(uint32_t mask, const uint8_t *rank) {
  int32_t best = 0;
  uint8_t br = rank[0];
  mask &= ~1u;
  while (mask != 0u) {
    int v = __builtin_ctz(mask);
    mask &= mask - 1u;
    if (rank[v] > br) {
      br = rank[v];
      best = v;
    }
  }
  return best;
}

/* Fused screening start-scorer: computes RBS/motif inline + reads ups from
 * streaming cursors (zero ups scatter, zero rbs/mot/sscore/tscore/edge writes)
 * and outputs only cs_ss[k], rscore[k], uscore[k] needed by pf_dprog_lite_score. */
void pf_score_starts_screen(
    const PfLite *lite,
    size_t nn,
    int conv,
    int closed,
    int32_t slen,
    double st_wt,
    int uses_sd,
    double no_mot,
    const double type_wt[3],
    const double rbs_wt[28],
    const uint8_t rank[28],
    const uint8_t *ex_lut,
    const uint8_t *mm_lut,
    const uint32_t *mask_off,
    const uint16_t *mask_lut,
    const PfMaskSlow *mask_slow,
    size_t n_mask_slow,
    const uint32_t *mot_off,
    const PfMotEntry *mot,
    const double *mot_tab,
    size_t mot_tab_len,
    const uint32_t *ups_ids,
    size_t n_ups_ids,
    const double *ups_blk,
    const uint32_t *ups_part_ids,
    const double *ups_part_vals,
    size_t n_ups_part,
    const double *scale_neg,
    const double *scale_pos,
    const double *cscore,
    double *cs_ss,
    double *rscore,
    double *uscore) {
  const double tw0 = type_wt[0] * st_wt;
  const double tw1 = type_wt[1] * st_wt;
  const double tw2 = type_wt[2] * st_wt;
  const double tw[3] = {tw0, tw1, tw2};
  const double edge_bonus_1 = EDGE_BONUS * st_wt / 1.0;
  const double edge_bonus_2 = EDGE_BONUS * st_wt / 2.0;
  const double edge_ups_wt = EDGE_UPS * st_wt;
  const double half_edge_bonus = 0.5 * EDGE_BONUS * st_wt;
  const uint8_t sib_flag = conv ? F_SIB1 : F_SIB0;
  const int short_contig = slen < 3000;
  const double meta_pen_val = short_contig ? META_PEN * pf_dmax(0.0, (double)(3000 - slen) / 2700.0) : 0.0;
  const double min_meta_len = short_contig ? sqrt((double)slen) * 5.0 : 0.0;
  const double neg_edge_pen = slen > 1500 ? st_wt : (10.31 - 0.004 * (double)slen);
  const int no_mot_gt = no_mot > -0.5;
  const double rbs0_sd = rbs_wt[0] * st_wt;
  const double mot_thresh = no_mot + 0.69;

  size_t r_full = 0;
  size_t r_part = 0;
  size_t r_slow = 0;

  for (size_t k = 0; k < nn; k++) {
    const uint8_t flags = lite[k].flags;
    if (flags & F_STOP) {
      cs_ss[k] = 0.0;
      rscore[k] = 0.0;
      uscore[k] = 0.0;
      continue;
    }
    const int bound = (flags & F_BOUND) != 0;
    int edge = ((flags & F_EDGE) != 0) || (conv && bound && !closed);
    double uval = 0.0;
    if (r_full < n_ups_ids && ups_ids[r_full] == (uint32_t)k) {
      uval = ups_blk[r_full++];
    } else if (r_part < n_ups_part && ups_part_ids[r_part] == (uint32_t)k) {
      uval = ups_part_vals[r_part++];
    }
    uint8_t edge_gene = (uint8_t)(edge + ((flags & F_NOTSTOP) != 0));
    double ts, rs, us;
    if (edge) {
      ts = edge_gene == 2 ? edge_bonus_2 : edge_bonus_1;
      us = 0.0;
      rs = 0.0;
      while (r_slow < n_mask_slow && mask_slow[r_slow].k == (uint32_t)k) r_slow++;
    } else {
      ts = tw[lite[k].ntype];
      if (uses_sd) {
        uint32_t s = mask_off[k];
        uint32_t e = mask_off[k + 1];
        uint8_t r0 = 0, r1 = 0;
        for (uint32_t p = s; p < e; p++) {
          uint16_t idx = mask_lut[p];
          uint8_t ex = ex_lut[idx];
          uint8_t mv = mm_lut[idx];
          if (ex > r0) r0 = ex;
          if (mv > r1) r1 = mv;
        }
        int32_t ri0 = r0, ri1 = r1;
        while (r_slow < n_mask_slow && mask_slow[r_slow].k == (uint32_t)k) {
          uint32_t am = mask_slow[r_slow].am;
          uint32_t bm = mask_slow[r_slow].bm;
          if (am & ~1u) {
            int32_t x = pf_rbs_pick(am, rank);
            if (x > ri0) ri0 = x;
          }
          if (bm & ~1u) {
            int32_t y = pf_rbs_pick(bm, rank);
            if (y > ri1) ri1 = y;
          }
          r_slow++;
        }
        rs = pf_dmax(rbs_wt[ri0], rbs_wt[ri1]) * st_wt;
      } else {
        double msc = no_mot;
        if (mot_tab_len > 0) {
          uint32_t s = mot_off[k];
          uint32_t e = mot_off[k + 1];
          if (s < e) {
            double max_sc = -100.0;
            for (uint32_t p = s; p < e; p++) {
              double sc = mot_tab[mot[p].cid];
              if (sc > max_sc) max_sc = sc;
            }
            if (max_sc != -4.0 && max_sc >= mot_thresh) {
              msc = max_sc;
            }
          }
        }
        rs = st_wt * msc;
        if (rs < rbs0_sd && no_mot_gt) {
          rs = rbs0_sd;
        }
      }
      us = uval;
      if ((!closed && bound) || (flags & sib_flag)) {
        us += edge_ups_wt;
      }
    }
    if (bound && !edge && !closed) {
      edge_gene += 1;
      edge = 1;
      ts = 0.0;
      us = edge_gene == 2 ? edge_bonus_2 : edge_bonus_1;
      rs = 0.0;
    }
    if (!edge && edge_gene == 1) {
      us -= half_edge_bonus;
    }
    int32_t alen = lite[k].ndx - lite[k].stop_val;
    if (alen < 0) alen = -alen;
    if (edge_gene == 0 && alen < 250) {
      double negf = scale_neg[alen];
      double posf = scale_pos[alen];
      if (rs < 0.0) rs *= negf; else if (rs > 0.0) rs *= posf;
      if (us < 0.0) us *= negf; else if (us > 0.0) us *= posf;
      if (ts < 0.0) ts *= negf; else if (ts > 0.0) ts *= posf;
    }
    double cs = cscore[k];
    if (short_contig && edge_gene == 0 && (cs < 5.0 || alen < 120)) {
      cs -= meta_pen_val;
    }
    double ss = ts + rs + us;
    if (cs < 0.0) {
      if (edge_gene > 0 && !edge) {
        ss -= neg_edge_pen;
      } else if (short_contig && edge) {
        if ((double)alen >= min_meta_len) {
          ss = 0.0;
          us = 0.0;
        }
      } else {
        ss -= 0.5;
      }
    } else if (cs < 5.0 && alen < 120 && ss < 0.0) {
      ss -= st_wt;
    }
    cs_ss[k] = cs + ss;
    rscore[k] = rs;
    uscore[k] = us;
  }
}

static inline double pf_igm_lite(
    const PfLite *l1,
    const PfLite *l2,
    const double *rscore,
    const double *uscore,
    uint32_t p1,
    uint32_t p2,
    double st_wt) {
  int f1 = (l1->flags & F_FWD) != 0;
  int f2 = (l2->flags & F_FWD) != 0;
  double rval = 0.0;
  int ovlp = 0;
  if (f1 == f2 && (l1->ndx + 2 == l2->ndx || l1->ndx - 1 == l2->ndx)) {
    uint32_t idx = f1 ? p2 : p1;
    if (rscore[idx] < 0.0) rval -= rscore[idx];
    if (uscore[idx] < 0.0) rval -= uscore[idx];
  }
  int32_t dist = l1->ndx - l2->ndx;
  if (dist < 0) dist = -dist;
  if (f1 && f2 && l1->ndx + 2 >= l2->ndx) {
    ovlp = 1;
  } else if (!f1 && !f2 && l1->ndx >= l2->ndx + 2) {
    ovlp = 1;
  }
  if (dist > 3 * OPER_DIST || f1 != f2) {
    rval -= 0.15 * st_wt;
  } else if ((dist <= OPER_DIST && !ovlp) || (double)dist < 0.25 * (double)OPER_DIST) {
    rval += (2.0 - (double)dist / (double)OPER_DIST) * 0.15 * st_wt;
  }
  return rval;
}

typedef struct {
  PfDqEntry *buf;
  size_t head;
  size_t tail;
} PfDq;

static inline void dq_compact(PfDq *q) {
  size_t h = q->head;
  size_t t = q->tail;
  if (h == t) {
    q->head = 0;
    q->tail = 0;
  } else if (h >= 128 && (t - h) <= 32) {
    size_t n = t - h;
    memmove(q->buf, q->buf + h, n * sizeof(PfDqEntry));
    q->head = 0;
    q->tail = n;
  }
}

static inline void dq_push(PfDq *q, double v, uint32_t j, int32_t pos) {
  if (v != v) return;
  size_t h = q->head;
  size_t t = q->tail;
  PfDqEntry *b = q->buf;
  while (t > h && b[t - 1].v <= v) t--;
  if (t == h) {
    h = 0;
    t = 0;
    q->head = 0;
  }
  b[t].v = v;
  b[t].j = j;
  b[t].pos = pos;
  q->tail = t + 1;
}

static inline void dq_evict_j(PfDq *q, uint32_t min_j) {
  size_t h = q->head;
  size_t t = q->tail;
  PfDqEntry *b = q->buf;
  while (h < t && b[h].j < min_j) h++;
  q->head = h;
  if (h == t || h >= 128) dq_compact(q);
}

static inline void dq_evict_j_pos(PfDq *q, uint32_t min_j, int32_t min_pos) {
  size_t h = q->head;
  size_t t = q->tail;
  PfDqEntry *b = q->buf;
  while (h < t && (b[h].j < min_j || b[h].pos < min_pos)) h++;
  q->head = h;
  if (h == t || h >= 128) dq_compact(q);
}

static inline void dq_evict_pos_le(PfDq *q, int32_t cutoff) {
  size_t h = q->head;
  size_t t = q->tail;
  PfDqEntry *b = q->buf;
  while (h < t && b[h].pos <= cutoff) h++;
  q->head = h;
  if (h == t || h >= 128) dq_compact(q);
}

static inline int dq_query_off(const PfDq *q, double c, double *out_v, uint32_t *out_j) {
  size_t h = q->head;
  size_t t = q->tail;
  if (h >= t) return 0;
  const PfDqEntry *b = q->buf;
  double v = b[h].v + c;
  size_t k = h;
  while (k + 1 < t && b[k + 1].v + c == v) k++;
  *out_v = v;
  *out_j = b[k].j;
  return 1;
}

double pf_dprog_lite_score(
    const PfLite *lite,
    size_t nn,
    const double *cs_ss,
    const double *rscore,
    const double *uscore,
    double st,
    const uint8_t *kind,
    const uint32_t *min_arr,
    const uint32_t *ft,
    const int32_t *ft_ndx,
    size_t nft,
    const uint32_t *rs,
    const int32_t *rs_ndx,
    const uint32_t *rs_ft, /* pairs [lo, hi] */
    size_t nrs,
    const PfOvlpStop *ovlp_stops,
    size_t n_ovlp_stops,
    const PfOvlpCand *ovlp_cands,
    double *dp_score,
    int32_t *dp_tb,
    int32_t (*star_ptr)[3],
    double *ft_sc,
    int32_t *ft_bnd,
    double *rs_sc,
    PfDqEntry *dq_mem) {
  if (nn == 0) return 0.0;

  double tab[61];
  for (int d = 0; d <= 60; d++) {
    tab[d] = (2.0 - (double)d / (double)OPER_DIST) * 0.15 * st;
  }
  double far = 0.0;
  far -= 0.15 * st;

  /* CSR overlapping starts: only stops with >= 1 candidate */
  for (size_t s = 0; s < n_ovlp_stops; s++) {
    uint32_t stop = ovlp_stops[s].stop;
    uint32_t off = ovlp_stops[s].off;
    uint32_t end = ovlp_stops[s].end;
    double max_sc = -100.0;
    int32_t sp0 = -1, sp1 = -1, sp2 = -1;
    for (uint32_t c = off; c < end; c++) {
      uint32_t ju = ovlp_cands[c].j;
      uint8_t fl = ovlp_cands[c].flags;
      uint8_t db = ovlp_cands[c].dist_bonus;
      double rval = 0.0;
      if (fl & 4u) {
        if (rscore[ju] < 0.0) rval -= rscore[ju];
        if (uscore[ju] < 0.0) rval -= uscore[ju];
      }
      if (db != 255u) rval += tab[db];
      double v = cs_ss[ju] + rval;
      if (v > max_sc) {
        uint8_t fr = fl & 3u;
        if (fr == 0) sp0 = (int32_t)ju;
        else if (fr == 1) sp1 = (int32_t)ju;
        else sp2 = (int32_t)ju;
        max_sc = v;
      }
    }
    star_ptr[stop][0] = sp0;
    star_ptr[stop][1] = sp1;
    star_ptr[stop][2] = sp2;
  }

  /* Slice pre-allocated deque arena: 6*nft + 3*nrs entries total */
  PfDq d_fs_ft_far = {dq_mem, 0, 0};
  PfDq d_fs_ft_mid = {dq_mem + nft, 0, 0};
  PfDq d_rt_ft     = {dq_mem + 2 * nft, 0, 0};
  PfDq d_ft_ft[3]  = {
    {dq_mem + 3 * nft, 0, 0},
    {dq_mem + 4 * nft, 0, 0},
    {dq_mem + 5 * nft, 0, 0},
  };
  PfDqEntry *rs_mem = dq_mem + 6 * nft;
  PfDq d_fs_rs     = {rs_mem, 0, 0};
  PfDq d_rt_rs_far = {rs_mem + nrs, 0, 0};
  PfDq d_rt_rs_mid = {rs_mem + 2 * nrs, 0, 0};

  size_t p_fs_ft_far = 0, p_fs_ft_mid = 0, p_fs_rs = 0;
  size_t p_rt_ft = 0, p_rt_min_ft = 0, p_rt_rs_far = 0, p_rt_rs_mid = 0;
  size_t cur_ft = 0, cur_rs = 0;

  int32_t last_rt_j[3] = {-1, -1, -1};
  int32_t last_rt_sv[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
  int32_t best_fs_sv[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
  double best_fs_v[3] = {-INFINITY, -INFINITY, -INFINITY};
  int64_t best_fs_j[3] = {-1, -1, -1};

  for (size_t i = 0; i < nn; i++) {
    const uint32_t min_j = min_arr[i];
    const uint8_t ki = kind[i];
    const int32_t ndx_i = lite[i].ndx;
    double best_v = 0.0;
    int64_t best_j = -1;

    if (ki == KIND_FS) {
      /* Far FT: d > 180 (ft_ndx < ndx_i - 180), offset = far */
      const int32_t cut_far = ndx_i - 180;
      const int32_t cut_mid = ndx_i - 60;
      while (p_fs_ft_far < cur_ft && ft_ndx[p_fs_ft_far] < cut_far) {
        double s = ft_sc[p_fs_ft_far];
        if (s > -INFINITY) dq_push(&d_fs_ft_far, s, ft[p_fs_ft_far], 0);
        p_fs_ft_far++;
      }
      dq_evict_j(&d_fs_ft_far, min_j);
      double qv; uint32_t qj;
      if (dq_query_off(&d_fs_ft_far, far, &qv, &qj)) {
        int64_t jj = (int64_t)qj;
        if (qv > best_v || (qv == best_v && jj > best_j)) { best_v = qv; best_j = jj; }
      }
      /* Mid FT: 61 <= d <= 180 (cut_far <= ft_ndx < cut_mid), offset = 0.0 */
      while (p_fs_ft_mid < cur_ft && ft_ndx[p_fs_ft_mid] < cut_mid) {
        int32_t nj = ft_ndx[p_fs_ft_mid];
        if (nj >= cut_far && ft[p_fs_ft_mid] >= min_j) {
          double s = ft_sc[p_fs_ft_mid];
          if (s > -INFINITY) dq_push(&d_fs_ft_mid, s, ft[p_fs_ft_mid], nj);
        }
        p_fs_ft_mid++;
      }
      dq_evict_j_pos(&d_fs_ft_mid, min_j, cut_far);
      if (d_fs_ft_mid.head < d_fs_ft_mid.tail) {
        PfDqEntry e = d_fs_ft_mid.buf[d_fs_ft_mid.head];
        int64_t jj = (int64_t)e.j;
        if (e.v > best_v || (e.v == best_v && jj > best_j)) { best_v = e.v; best_j = jj; }
      }
      /* Near FT: d <= 60 (ft_ndx >= cut_mid) */
      for (size_t p = p_fs_ft_mid; p < cur_ft; p++) {
        if (ft[p] < min_j) continue;
        int32_t nj = ft_ndx[p];
        if (nj + 2 >= ndx_i) continue;
        double s = ft_sc[p];
        if (s == -INFINITY) continue;
        double v = s + tab[ndx_i - nj];
        int64_t jj = (int64_t)ft[p];
        if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
      }
      /* RS -> FS: all finalized RS with rs_ndx < ndx_i, offset = far */
      while (p_fs_rs < cur_rs) {
        double s = rs_sc[p_fs_rs];
        if (s > -INFINITY && rs_ndx[p_fs_rs] < ndx_i) {
          dq_push(&d_fs_rs, s, rs[p_fs_rs], 0);
        }
        p_fs_rs++;
      }
      dq_evict_j(&d_fs_rs, min_j);
      if (dq_query_off(&d_fs_rs, far, &qv, &qj)) {
        int64_t jj = (int64_t)qj;
        if (qv > best_v || (qv == best_v && jj > best_j)) { best_v = qv; best_j = jj; }
      }
      if (best_j >= 0) {
        dp_score[i] = best_v;
        dp_tb[i] = (int32_t)best_j;
      } else {
        dp_score[i] = 0.0;
        dp_tb[i] = -1;
      }
      int fr = ndx_i % 3;
      int32_t sv = lite[i].stop_val;
      double v = dp_score[i] + cs_ss[i];
      if (sv != best_fs_sv[fr]) {
        best_fs_sv[fr] = sv;
        best_fs_v[fr] = v;
        best_fs_j[fr] = (int64_t)i;
      } else if (v >= best_fs_v[fr]) {
        best_fs_v[fr] = v;
        best_fs_j[fr] = (int64_t)i;
      }
    } else if (ki == KIND_RT) {
      const int32_t right = ndx_i - 2;
      const int32_t sp0 = star_ptr[i][0];
      const int32_t sp1 = star_ptr[i][1];
      const int32_t sp2 = star_ptr[i][2];
      const int has_star = (sp0 != -1) | (sp1 != -1) | (sp2 != -1);

      while (p_rt_ft < cur_ft && ft_ndx[p_rt_ft] + 2 < right) {
        double s = ft_sc[p_rt_ft];
        if (s > -INFINITY) dq_push(&d_rt_ft, s, ft[p_rt_ft], 0);
        p_rt_ft++;
      }
      dq_evict_j(&d_rt_ft, min_j);
      while (p_rt_min_ft < cur_ft && ft[p_rt_min_ft] < min_j) p_rt_min_ft++;

      double qv; uint32_t qj;
      if (!has_star) {
        if (dq_query_off(&d_rt_ft, far, &qv, &qj)) {
          int64_t jj = (int64_t)qj;
          if (qv > best_v || (qv == best_v && jj > best_j)) { best_v = qv; best_j = jj; }
        }
      } else {
        int32_t svs[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
        int32_t n3_ndx[3] = {0, 0, 0};
        double c3[3] = {0.0, 0.0, 0.0};
        const int32_t sp[3] = {sp0, sp1, sp2};
        for (int k = 0; k < 3; k++) {
          if (sp[k] != -1) {
            uint32_t p3 = (uint32_t)sp[k];
            svs[k] = lite[p3].stop_val;
            n3_ndx[k] = lite[p3].ndx;
            c3[k] = cs_ss[p3] + pf_igm_lite(&lite[p3], &lite[i], rscore, uscore, p3, (uint32_t)i, st);
          }
        }
        int fallback = 0;
        if (dq_query_off(&d_rt_ft, far, &qv, &qj)) {
          int32_t left = lite[qj].ndx + 2;
          int near = 0;
          for (int k = 0; k < 3; k++) {
            if (svs[k] != INT32_MIN) {
              int32_t ov = left - svs[k] + 3;
              if (ov > 0 && ov < MAX_OPP_OVLP) { near = 1; break; }
            }
          }
          if (near) {
            fallback = 1;
          } else {
            int64_t jj = (int64_t)qj;
            if (qv > best_v || (qv == best_v && jj > best_j)) { best_v = qv; best_j = jj; }
          }
        }
        size_t a = p_rt_min_ft, b = cur_ft;
        if (fallback) {
          for (size_t p = a; p < b; p++) {
            double s = ft_sc[p];
            if (s == -INFINITY) continue;
            int32_t nj = ft_ndx[p];
            if (nj + 2 >= right) continue;
            int32_t left = nj + 2;
            int near = 0;
            for (int k = 0; k < 3; k++) {
              if (svs[k] != INT32_MIN) {
                int32_t ov = left - svs[k] + 3;
                if (ov > 0 && ov < MAX_OPP_OVLP) { near = 1; break; }
              }
            }
            double c = far;
            if (near) {
              int32_t bnd = ft_bnd[p];
              double maxval = 0.0;
              for (int k = 0; k < 3; k++) {
                int32_t sv = svs[k];
                if (sv == INT32_MIN) continue;
                int32_t ovlp = left - sv + 3;
                if (ovlp <= 0 || ovlp >= MAX_OPP_OVLP || ovlp >= n3_ndx[k] - left || ovlp >= sv - bnd - 2) continue;
                if (c3[k] > maxval) { maxval = c3[k]; c = c3[k]; }
              }
            }
            double v = s + c;
            int64_t jj = (int64_t)ft[p];
            if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
          }
        } else {
          int small = (b - a) <= 32;
          for (int idx_sv = 0; idx_sv < 3; idx_sv++) {
            int32_t sv = svs[idx_sv];
            if (sv == INT32_MIN) continue;
            int32_t lo_ndx = sv - 4;
            int32_t hi_ndx = sv + 195;
            size_t pa = a, pb = b;
            if (!small) {
              size_t lo = a, hi = b;
              while (lo < hi) { size_t mid = (lo + hi) >> 1; if (ft_ndx[mid] < lo_ndx) lo = mid + 1; else hi = mid; }
              pa = lo;
              hi = b;
              while (lo < hi) { size_t mid = (lo + hi) >> 1; if (ft_ndx[mid] < hi_ndx) lo = mid + 1; else hi = mid; }
              pb = lo;
            }
            for (size_t p = pa; p < pb; p++) {
              int32_t nj = ft_ndx[p];
              if (nj < lo_ndx || nj >= hi_ndx || nj + 2 >= right) continue;
              double s = ft_sc[p];
              if (s == -INFINITY) continue;
              int dup = 0;
              for (int m = 0; m < idx_sv; m++) {
                if (svs[m] != INT32_MIN) {
                  int32_t ov = nj + 2 - svs[m] + 3;
                  if (ov > 0 && ov < MAX_OPP_OVLP) { dup = 1; break; }
                }
              }
              if (dup) continue;
              int32_t left = nj + 2;
              int32_t bnd = ft_bnd[p];
              double maxval = 0.0;
              double c = far;
              for (int k = 0; k < 3; k++) {
                int32_t svk = svs[k];
                if (svk == INT32_MIN) continue;
                int32_t ovlp = left - svk + 3;
                if (ovlp <= 0 || ovlp >= MAX_OPP_OVLP || ovlp >= n3_ndx[k] - left || ovlp >= svk - bnd - 2) continue;
                if (c3[k] > maxval) { maxval = c3[k]; c = c3[k]; }
              }
              double v = s + c;
              int64_t jj = (int64_t)ft[p];
              if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
            }
          }
        }
        /* O(1) RT <- RT operons */
        for (int fr_j = 0; fr_j < 3; fr_j++) {
          int32_t ji = last_rt_j[fr_j];
          if (ji < (int32_t)min_j || last_rt_sv[fr_j] <= ndx_i || sp[fr_j] == -1) continue;
          double v = dp_score[ji] + c3[fr_j];
          int64_t jj = (int64_t)ji;
          if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
        }
      }

      /* RS -> RT: far (d > 180), mid (61 <= d <= 180, offset = 0), near (d <= 60) */
      const int32_t cut_far = ndx_i - 180;
      const int32_t cut_mid = ndx_i - 60;
      while (p_rt_rs_far < cur_rs && rs_ndx[p_rt_rs_far] < cut_far) {
        double s = rs_sc[p_rt_rs_far];
        if (s > -INFINITY) dq_push(&d_rt_rs_far, s, rs[p_rt_rs_far], 0);
        p_rt_rs_far++;
      }
      dq_evict_j(&d_rt_rs_far, min_j);
      if (dq_query_off(&d_rt_rs_far, far, &qv, &qj)) {
        int64_t jj = (int64_t)qj;
        if (qv > best_v || (qv == best_v && jj > best_j)) { best_v = qv; best_j = jj; }
      }
      while (p_rt_rs_mid < cur_rs && rs_ndx[p_rt_rs_mid] < cut_mid) {
        int32_t nj = rs_ndx[p_rt_rs_mid];
        if (nj >= cut_far && rs[p_rt_rs_mid] >= min_j) {
          double s = rs_sc[p_rt_rs_mid];
          if (s > -INFINITY) dq_push(&d_rt_rs_mid, s, rs[p_rt_rs_mid], nj);
        }
        p_rt_rs_mid++;
      }
      dq_evict_j_pos(&d_rt_rs_mid, min_j, cut_far);
      if (d_rt_rs_mid.head < d_rt_rs_mid.tail) {
        PfDqEntry e = d_rt_rs_mid.buf[d_rt_rs_mid.head];
        int64_t jj = (int64_t)e.j;
        if (e.v > best_v || (e.v == best_v && jj > best_j)) { best_v = e.v; best_j = jj; }
      }
      for (size_t p = p_rt_rs_mid; p < cur_rs; p++) {
        if (rs[p] < min_j) continue;
        int32_t nj = rs_ndx[p];
        if (nj >= right) continue;
        double s = rs_sc[p];
        if (s == -INFINITY) continue;
        double v = s + tab[ndx_i - nj];
        int64_t jj = (int64_t)rs[p];
        if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
      }
      if (best_j >= 0) {
        dp_score[i] = best_v;
        dp_tb[i] = (int32_t)best_j;
      } else {
        dp_score[i] = 0.0;
        dp_tb[i] = -1;
      }
      int fr = ndx_i % 3;
      last_rt_j[fr] = (int32_t)i;
      last_rt_sv[fr] = lite[i].stop_val;
    } else if (ki == KIND_FT) {
      int fr_i = ndx_i % 3;
      if (best_fs_sv[fr_i] == ndx_i) {
        double v = best_fs_v[fr_i];
        int64_t jj = best_fs_j[fr_i];
        if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
      }
      dq_evict_pos_le(&d_ft_ft[fr_i], lite[i].stop_val);
      if (d_ft_ft[fr_i].head < d_ft_ft[fr_i].tail) {
        PfDqEntry e = d_ft_ft[fr_i].buf[d_ft_ft[fr_i].head];
        int64_t jj = (int64_t)e.j;
        if (e.v > best_v || (e.v == best_v && jj > best_j)) { best_v = e.v; best_j = jj; }
      }
      if (best_j >= 0) {
        dp_score[i] = best_v;
        dp_tb[i] = (int32_t)best_j;
        ft_sc[cur_ft] = best_v;
        ft_bnd[cur_ft] = lite[best_j].ndx;
        for (int fr = 0; fr < 3; fr++) {
          int32_t p3i = star_ptr[i][fr];
          if (p3i != -1) {
            uint32_t p3 = (uint32_t)p3i;
            double v = best_v + (cs_ss[p3] + pf_igm_lite(&lite[i], &lite[p3], rscore, uscore, (uint32_t)i, p3, st));
            dq_push(&d_ft_ft[fr], v, (uint32_t)i, ndx_i);
          }
        }
      } else {
        dp_score[i] = 0.0;
        dp_tb[i] = -1;
        ft_sc[cur_ft] = -INFINITY;
        ft_bnd[cur_ft] = 0;
      }
      cur_ft++;
    } else {
      /* KIND_RS */
      const int32_t sv_i = lite[i].stop_val;
      const int fr_i = ndx_i % 3;
      const double c_i = cs_ss[i];
      const int32_t ji = last_rt_j[fr_i];
      if (ji >= (int32_t)min_j && last_rt_sv[fr_i] > ndx_i && lite[ji].ndx >= sv_i - 3) {
        double v = dp_score[ji] + c_i;
        int64_t jj = (int64_t)ji;
        if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
      }
      uint32_t a = rs_ft[2 * cur_rs];
      uint32_t b = rs_ft[2 * cur_rs + 1];
      if (a < b) {
        double c_ft = c_i - 0.15 * st;
        int64_t lim_base = 2 * (int64_t)sv_i - 4; /* nj <= sv_i - 3 - bnd + sv_i - 1 = 2*sv_i - 4 - bnd */
        for (uint32_t p = a; p < b; p++) {
          double s = ft_sc[p];
          if (s == -INFINITY) continue;
          int32_t nj = ft_ndx[p];
          if ((int64_t)nj > lim_base - (int64_t)ft_bnd[p]) continue;
          double v = s + c_ft;
          int64_t jj = (int64_t)ft[p];
          if (v > best_v || (v == best_v && jj > best_j)) { best_v = v; best_j = jj; }
        }
      }
      if (best_j >= 0) {
        dp_score[i] = best_v;
        dp_tb[i] = (int32_t)best_j;
        rs_sc[cur_rs] = best_v;
      } else {
        dp_score[i] = 0.0;
        dp_tb[i] = -1;
        rs_sc[cur_rs] = -INFINITY;
      }
      cur_rs++;
    }
  }

  double max_sc = -1.0;
  int32_t max_ndx = -1;
  for (size_t i = nn; i-- > 0;) {
    uint8_t k = kind[i];
    if (k == KIND_FS || k == KIND_RT) continue;
    if (dp_score[i] > max_sc) {
      max_sc = dp_score[i];
      max_ndx = (int32_t)i;
    }
  }
  if (max_ndx >= 0 && dp_tb[max_ndx] != -1) {
    return dp_score[max_ndx];
  }
  return 0.0;
}
