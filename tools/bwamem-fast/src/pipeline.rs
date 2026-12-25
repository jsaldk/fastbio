//! Batch driver (mem_process_seqs + the 3-step read/process/write pipeline).

use crate::mem::*;
use crate::opt::*;
use crate::pair::{self, PeStat};
use crate::util::{cputime, realtime};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn at(&self, i: usize) -> &mut T {
        &mut *self.0.add(i)
    }
}

/// Run `f(i, aux)` for i in 0..n over `auxs.len()` threads (dynamic scheduling).
pub fn par_for<F>(auxs: &mut [Aux], n: usize, grain: usize, f: F)
where
    F: Fn(usize, &mut Aux) + Sync,
{
    let nt = auxs.len().min(n.div_ceil(grain).max(1));
    if nt <= 1 {
        let a = &mut auxs[0];
        for i in 0..n {
            f(i, a);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for a in auxs[..nt].iter_mut() {
            let next = &next;
            let f = &f;
            sc.spawn(move || loop {
                let s = next.fetch_add(grain, Ordering::Relaxed);
                if s >= n {
                    break;
                }
                for i in s..(s + grain).min(n) {
                    f(i, a);
                }
            });
        }
    });
}

/// Reads per interleaved SMEM group (BWAMEM_FAST_ILV, default 16).
fn smem_group() -> usize {
    static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("BWAMEM_FAST_ILV").ok().and_then(|v| v.parse().ok()).filter(|&g: &usize| g >= 1).unwrap_or(16))
}

/// Reads per GPU seeding call (BWAMEM_FAST_GPU_SUB, default 131072).
fn gpu_sub_batch() -> usize {
    static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("BWAMEM_FAST_GPU_SUB").ok().and_then(|v| v.parse().ok()).filter(|&g: &usize| g >= 1).unwrap_or(131072))
}

pub struct Engine<'a> {
    pub ctx: Ctx<'a>,
    pub auxs: Vec<Aux>,
    pub verbose: i32,
    pub gpu: Option<&'a crate::gpu::Gpu>,
}

impl<'a> Engine<'a> {
    /// mem_process_seqs: fills `seqs[i].sam`.
    pub fn process_seqs(&mut self, opt: &MemOpt, n_processed: i64, seqs: &mut [Read], pes0: Option<&[PeStat; 4]>) {
        let ctime = cputime();
        let rtime = realtime();
        let n = seqs.len();
        let is_pe = opt.flag & MEM_F_PE != 0;
        let ctx = Ctx { opt, bwt: self.ctx.bwt, bns: self.ctx.bns, pac: self.ctx.pac, rg_id: self.ctx.rg_id };
        let mut regs: Vec<Vec<AlnReg>> = vec![Vec::new(); n];
        {
            let sp = SyncPtr(seqs.as_mut_ptr());
            let rp = SyncPtr(regs.as_mut_ptr());
            let ctx = &ctx;
            if let Some(g) = self.gpu {
                par_for(&mut self.auxs, n, 256, |i, _| unsafe { encode_read(&mut sp.at(i).seq) });
                // GPU seeds sub-batch j+1 while the CPU threads align sub-batch j
                let sub = gpu_sub_batch();
                let nsub = n.div_ceil(sub);
                let auxs = &mut self.auxs;
                let seed_sub = |j: usize| -> crate::gpu::SeedView {
                    let lo = j * sub;
                    let hi = (lo + sub).min(n);
                    let seqv: Vec<&[u8]> = (lo..hi).map(|i| unsafe { &sp.at(i).seq[..] }).collect();
                    let t = crate::prof::Timer::new(0);
                    let r = g.seed(opt, &seqv);
                    drop(t);
                    r.unwrap_or_else(|e| {
                        eprintln!("[E::gpu] CUDA seeding failed: {}", e);
                        std::process::exit(1);
                    })
                };
                std::thread::scope(|sc| {
                    let mut next = Some(sc.spawn(move || seed_sub(0)));
                    for j in 0..nsub {
                        let view = next.take().unwrap().join().unwrap();
                        if j + 1 < nsub {
                            next = Some(sc.spawn(move || seed_sub(j + 1)));
                        }
                        let lo = j * sub;
                        let hi = (lo + sub).min(n);
                        let view = &view;
                        par_for(auxs, hi - lo, 8, |k, aux| unsafe {
                            let i = lo + k;
                            let s = &sp.at(i).seq[..];
                            *rp.at(i) = match view.read(k) {
                                Some((iv, base)) => align_read_seeded(ctx, s, iv, base, view, aux),
                                None => align_reads(ctx, &[s], aux).pop().unwrap(),
                            };
                        });
                    }
                });
            } else {
                // groups of reads whose SMEM searches are interleaved
                let g = smem_group();
                par_for(&mut self.auxs, n.div_ceil(g), 1, |c, aux| unsafe {
                    let lo = c * g;
                    let hi = (lo + g).min(n);
                    for i in lo..hi {
                        encode_read(&mut sp.at(i).seq);
                    }
                    let seqs: Vec<&[u8]> = (lo..hi).map(|i| &sp.at(i).seq[..]).collect();
                    for (k, r) in align_reads(ctx, &seqs, aux).into_iter().enumerate() {
                        *rp.at(lo + k) = r;
                    }
                });
            }
        }
        let pes = if is_pe {
            match pes0 {
                Some(p) => *p,
                None => pair::pestat(opt, ctx.bns.l_pac, &regs, self.verbose),
            }
        } else {
            [PeStat::default(); 4]
        };
        {
            let sp = SyncPtr(seqs.as_mut_ptr());
            let rp = SyncPtr(regs.as_mut_ptr());
            let ctx = &ctx;
            let pes = &pes;
            if !is_pe {
                par_for(&mut self.auxs, n, 8, |i, aux| unsafe {
                    let _t = crate::prof::Timer::new(8);
                    let r = rp.at(i);
                    mark_primary_se(opt, r, n_processed + i as i64);
                    if opt.flag & MEM_F_PRIMARY5 != 0 {
                        reorder_primary5(opt.t, r);
                    }
                    let s = sp.at(i);
                    let mut out = Vec::with_capacity(s.seq.len() * 3 + 128);
                    reg2sam(ctx, s, r, 0, None, &mut out, aux);
                    s.sam = out;
                    *r = Vec::new();
                });
            } else {
                // chunks of pairs so mate rescue can be batched across pairs
                const CH: usize = 128;
                let np = n >> 1;
                par_for(&mut self.auxs, np.div_ceil(CH), 1, |c, aux| unsafe {
                    let _t = crate::prof::Timer::new(8);
                    let lo = c * CH;
                    let hi = (lo + CH).min(np);
                    let mut pairs: Vec<pair::PairTask<'_>> = (lo..hi)
                        .map(|i| {
                            let s0 = &*sp.at(i << 1);
                            let s1 = &*sp.at(i << 1 | 1);
                            (
                                ((n_processed >> 1) + i as i64) as u64,
                                [s0, s1],
                                [std::mem::take(rp.at(i << 1)), std::mem::take(rp.at(i << 1 | 1))],
                                [Vec::with_capacity(s0.seq.len() * 3 + 128), Vec::with_capacity(s1.seq.len() * 3 + 128)],
                            )
                        })
                        .collect();
                    pair::sam_pe_chunk(ctx, pes, &mut pairs, aux);
                    let outs: Vec<[Vec<u8>; 2]> = pairs.into_iter().map(|p| p.3).collect();
                    for (k, [o0, o1]) in outs.into_iter().enumerate() {
                        let i = lo + k;
                        sp.at(i << 1).sam = o0;
                        sp.at(i << 1 | 1).sam = o1;
                    }
                });
            }
        }
        if self.verbose >= 3 {
            eprintln!(
                "[M::mem_process_seqs] Processed {} reads in {:.3} CPU sec, {:.3} real sec",
                n,
                cputime() - ctime,
                realtime() - rtime
            );
        }
    }

    /// step 1 of the pipeline (handles smart pairing).
    pub fn process_batch(&mut self, opt: &MemOpt, n_processed: i64, seqs: &mut [Read], pes0: Option<&[PeStat; 4]>) {
        if opt.flag & MEM_F_SMARTPE != 0 {
            // bseq_classify
            let n = seqs.len();
            let mut se: Vec<usize> = Vec::new();
            let mut pe: Vec<usize> = Vec::new();
            let mut has_last = true;
            let mut i = 1;
            while i < n {
                if has_last {
                    if seqs[i].name == seqs[i - 1].name {
                        pe.push(i - 1);
                        pe.push(i);
                        has_last = false;
                    } else {
                        se.push(i - 1);
                    }
                } else {
                    has_last = true;
                }
                i += 1;
            }
            if has_last && n > 0 {
                se.push(i - 1);
            }
            if self.verbose >= 3 {
                eprintln!("[M::process] {} single-end sequences; {} paired-end sequences", se.len(), pe.len());
            }
            let mut tmp_opt = opt.clone();
            if !se.is_empty() {
                tmp_opt.flag &= !MEM_F_PE;
                let mut sub: Vec<Read> = se.iter().map(|&k| std::mem::take(&mut seqs[k])).collect();
                self.process_seqs(&tmp_opt, n_processed, &mut sub, None);
                for (j, &k) in se.iter().enumerate() {
                    seqs[k] = std::mem::take(&mut sub[j]);
                }
            }
            if !pe.is_empty() {
                tmp_opt.flag |= MEM_F_PE;
                let mut sub: Vec<Read> = pe.iter().map(|&k| std::mem::take(&mut seqs[k])).collect();
                self.process_seqs(&tmp_opt, n_processed + se.len() as i64, &mut sub, pes0);
                for (j, &k) in pe.iter().enumerate() {
                    seqs[k] = std::mem::take(&mut sub[j]);
                }
            }
        } else {
            self.process_seqs(opt, n_processed, seqs, pes0);
        }
    }
}
