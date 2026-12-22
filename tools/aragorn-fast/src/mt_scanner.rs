use std::ffi::c_void;
use std::os::raw::c_int;

use crate::scanner::WindowCandidate;
use crate::types::{Config, Gene, GeneType, TERM_I8};

#[repr(C)]
struct AfMtCfg {
    loffset: c_int,
    roffset: c_int,
    discrim: c_int,
    extastem: c_int,
    cloop7: c_int,
    mtxdetect: c_int,
    tvloop: c_int,
    aataildiv: c_int,
    mttarmthresh: f64,
    mttthresh: f64,
    mtdthresh: f64,
    mtdtthresh: f64,
}

#[repr(C)]
struct AfMtGene {
    ps: *const u8,
    start: i64,
    nbase: c_int,
    nbasefext: c_int,
    astem1: c_int,
    astem2: c_int,
    aatail: c_int,
    spacer1: c_int,
    spacer2: c_int,
    dstem: c_int,
    dloop: c_int,
    cstem: c_int,
    cloop: c_int,
    intron: c_int,
    nintron: c_int,
    anticodon: c_int,
    var: c_int,
    varbp: c_int,
    tstem: c_int,
    tloop: c_int,
    energy: f64,
}

type AfMtEmitFn = unsafe extern "C" fn(g: *const AfMtGene, ctx: *mut c_void);

extern "C" {
    fn af_find_mt_trna(
        seq: *const u8,
        lseq: usize,
        sw: *const AfMtCfg,
        emit: AfMtEmitFn,
        ctx: *mut c_void,
    );
}

struct EmitCtx<'a> {
    out: &'a mut Vec<WindowCandidate>,
    window_start: i64,
    comp: bool,
}

unsafe extern "C" fn on_mt_gene(g: *const AfMtGene, ctx: *mut c_void) {
    let g = &*g;
    let ctx = &mut *(ctx as *mut EmitCtx<'_>);
    let len = g.nbasefext.max(0) as usize;
    let mut seq = Vec::with_capacity(len + 1);
    let mut eseq = Vec::with_capacity(len + 1);
    for i in 0..len {
        let b = *g.ps.add(i) as i8;
        seq.push(b);
        eseq.push(b);
    }
    seq.push(TERM_I8);
    eseq.push(TERM_I8);

    let gene = Gene {
        name: String::new(),
        seq,
        eseq,
        nbase: g.nbase.max(0) as usize,
        comp: ctx.comp,
        start: g.start,
        stop: 0,
        astem1: g.astem1,
        astem2: g.astem2,
        aatail: g.aatail,
        spacer1: g.spacer1,
        spacer2: g.spacer2,
        dstem: g.dstem,
        dloop: g.dloop,
        cstem: g.cstem,
        cloop: g.cloop,
        intron: g.intron,
        nintron: g.nintron,
        anticodon: g.anticodon,
        var: g.var,
        varbp: g.varbp,
        tstem: g.tstem,
        tloop: g.tloop,
        genetype: GeneType::TRna,
        energy: g.energy,
        asst: 0,
        tps: 0,
        tpe: 0,
    };

    ctx.out.push(WindowCandidate {
        gene,
        window_start: ctx.window_start,
        comp: ctx.comp,
    });
}

pub fn find_mt_trna(
    seq: &[u8],
    lseq: usize,
    loffset: usize,
    roffset: usize,
    window_start: i64,
    comp: bool,
    cfg: &Config,
    out: &mut Vec<WindowCandidate>,
) {
    let c_cfg = AfMtCfg {
        loffset: loffset as c_int,
        roffset: roffset as c_int,
        discrim: cfg.discrim as c_int,
        extastem: i32::from(cfg.extastem),
        cloop7: i32::from(cfg.cloop7),
        mtxdetect: i32::from(cfg.mtxdetect),
        tvloop: i32::from(cfg.tvloop),
        aataildiv: i32::from(cfg.aataildiv),
        mttarmthresh: cfg.mttarmthresh,
        mttthresh: cfg.mttthresh,
        mtdthresh: cfg.mtdthresh,
        mtdtthresh: cfg.mtdtthresh,
    };
    let mut ctx = EmitCtx {
        out,
        window_start,
        comp,
    };
    unsafe {
        af_find_mt_trna(
            seq.as_ptr(),
            lseq,
            &c_cfg,
            on_mt_gene,
            &mut ctx as *mut EmitCtx<'_> as *mut c_void,
        );
    }
}
