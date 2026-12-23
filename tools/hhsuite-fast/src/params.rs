//! `Parameters` with the exact HH-suite 3.3.0 defaults (hhdecl.cpp).
//!
//! Field types follow the C++ declarations: C `float` -> `f32`, C `double` -> `f64`.
//! Note that some double fields are initialised from float literals upstream
//! (`e = 1e-3f`, `mact = 0.3501f`); we reproduce that rounding.

pub const NAA: usize = 20;
pub const NTRANS: usize = 7;
pub const ANY: u8 = 20;
pub const GAP: u8 = 21;
pub const ENDGAP: u8 = 22;
pub const HMMSCALE: i32 = 1000;
pub const MAXSEQDIS: usize = 10238;
pub const NCOLMIN: usize = 10;
pub const SELFEXCL: i32 = 3;
pub const MINCOLS_REALIGN: i32 = 6;
pub const VITERBI_PATH_WIDTH: i32 = 40;
pub const FWD_BKW_PATHWITDH: i32 = 40;
pub const LOG1000: f64 = 6.907_755_278_982_137; // log(1000.0)

/// Transition indices: M2M, M2I, M2D, I2M, I2I, D2M, D2D.
pub const M2M: usize = 0;
pub const M2I: usize = 1;
pub const M2D: usize = 2;
pub const I2M: usize = 3;
pub const I2I: usize = 4;
pub const D2M: usize = 5;
pub const D2D: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmixMode {
    Constant = 1,
    HHsearch = 2,
    CSBlast = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct PcParams {
    pub admix: AdmixMode,
    pub pca: f64,
    pub pcb: f64,
    pub pcc: f64,
    pub target_neff: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    HHsearch,
    HHblits,
    HHmake,
}

#[derive(Clone, Debug)]
pub struct Parameters {
    pub mode: Mode,
    pub argv: Vec<String>,
    pub v: i32,
    pub infile: String,
    pub outfile: String,
    pub alnfile: String,   // -oa3m
    pub hhmfile: String,   // -ohhm
    pub psifile: String,   // -opsi
    pub scorefile: String, // -scores
    pub m8file: String,    // -blasttab
    pub alitabfile: String,
    pub pairwisealisfile: String,
    pub outformat: i32,
    pub db_bases: Vec<String>,
    pub aliwidth: i32,
    pub p: f32,
    pub big_e: f64, // -E
    pub e: f64,     // -e
    pub big_z: i32, // -Z
    pub z: i32,     // -z
    pub big_b: i32, // -B
    pub b: i32,     // -b
    pub showcons: bool,
    pub showdssp: bool,
    pub showpred: bool,
    pub showconf: bool,
    pub cons: bool,
    pub nseqdis: i32,
    pub mark: bool,
    pub max_seqid: i32,
    pub qid: i32,
    pub qsc: f32,
    pub coverage: i32,
    pub ndiff: i32,
    pub allseqs: bool,
    pub neff: f32,
    pub m: i32,
    pub m_template: i32,
    pub mgaps: i32,
    pub wg: bool,
    pub matrix: i32,
    pub pc_hhm_context_engine: PcParams,
    pub pc_prefilter_context_engine: PcParams,
    pub pc_hhm_nocontext_mode: i32,
    pub pc_hhm_nocontext_a: f32,
    pub pc_hhm_nocontext_b: f32,
    pub pc_hhm_nocontext_c: f32,
    pub pc_prefilter_nocontext_mode: i32,
    pub pc_prefilter_nocontext_a: f32,
    pub pc_prefilter_nocontext_b: f32,
    pub pc_prefilter_nocontext_c: f32,
    pub gapb: f32,
    pub gapd: f32,
    pub gape: f32,
    pub gapf: f32,
    pub gapg: f32,
    pub gaph: f32,
    pub gapi: f32,
    pub egq: f32,
    pub egt: f32,
    pub ssm: i32,
    pub ssw: f32,
    pub ssw_realign: f32,
    pub ssa: f32,
    pub shift: f32,
    pub mact: f64,
    pub corr: f32,
    pub loc: bool,
    pub altali: i32,
    pub smin: f32,
    pub realign: bool,
    pub premerge: i32,
    pub columnscore: i32,
    pub half_window_size_local_aa_bg_freqs: i32,
    pub min_overlap: i32,
    pub maxdbstrlen: u32,
    pub notags: bool,
    pub realign_max: i32,
    pub maxmem: f32,
    pub maxcol: i32,
    pub maxres: i32,
    pub maxseq: i32,
    pub maxnumdb: i32,
    pub csb: f32,
    pub csw: f32,
    pub clusterfile: String,
    pub nocontxt: bool,
    pub dbsize: i32,
    pub alphaa: f32,
    pub alphab: f32,
    pub alphac: f32,
    pub max_seqid_db: i32,
    pub qid_db: i32,
    pub qsc_db: f32,
    pub coverage_db: i32,
    pub ndiff_db: i32,
    pub prefilter: bool,
    pub early_stopping_filter: bool,
    pub filter_thresh: f64,
    pub prefilter_gap_open: i16,
    pub prefilter_gap_extend: i16,
    pub prefilter_score_offset: i32,
    pub prefilter_bit_factor: i32,
    pub prefilter_evalue_thresh: f64,
    pub prefilter_evalue_coarse_thresh: f64,
    pub preprefilter_smax_thresh: i32,
    pub min_prefilter_hits: i32,
    pub num_rounds: i32,
    pub already_seen_filter: bool,
    pub realign_old_hits: bool,
    pub neffmax: f32,
    pub threads: i32,
    pub interim_filter_full: bool,
    // hhsuite-fast extensions
    pub device: String,
}

impl Default for Parameters {
    fn default() -> Self {
        Parameters {
            mode: Mode::HHsearch,
            argv: Vec::new(),
            v: 2,
            infile: String::new(),
            outfile: String::new(),
            alnfile: String::new(),
            hhmfile: String::new(),
            psifile: String::new(),
            scorefile: String::new(),
            m8file: String::new(),
            alitabfile: String::new(),
            pairwisealisfile: String::new(),
            outformat: 0,
            db_bases: Vec::new(),
            aliwidth: 80,
            p: 20.0,
            big_e: 1e6f32 as f64,
            e: 1e-3f32 as f64,
            big_z: 500,
            z: 10,
            big_b: 500,
            b: 10,
            showcons: true,
            showdssp: true,
            showpred: true,
            showconf: false,
            cons: false,
            nseqdis: 1,
            mark: false,
            max_seqid: 90,
            qid: 0,
            qsc: -20.0,
            coverage: 0,
            ndiff: 100,
            allseqs: false,
            neff: 0.0,
            m: 1,
            m_template: 1,
            mgaps: 50,
            wg: false,
            matrix: 0,
            pc_hhm_context_engine: PcParams { admix: AdmixMode::HHsearch, pca: 0.90, pcb: 4.00, pcc: 1.0, target_neff: 0.0 },
            pc_prefilter_context_engine: PcParams { admix: AdmixMode::CSBlast, pca: 0.80, pcb: 2.00, pcc: 1.0, target_neff: 0.0 },
            pc_hhm_nocontext_mode: 2,
            pc_hhm_nocontext_a: 1.0,
            pc_hhm_nocontext_b: 1.5,
            pc_hhm_nocontext_c: 1.0,
            pc_prefilter_nocontext_mode: 2,
            pc_prefilter_nocontext_a: 1.0,
            pc_prefilter_nocontext_b: 1.5,
            pc_prefilter_nocontext_c: 1.0,
            gapb: 1.0,
            gapd: 0.15,
            gape: 1.0,
            gapf: 0.6,
            gapg: 0.6,
            gaph: 0.6,
            gapi: 0.6,
            egq: 0.0,
            egt: 0.0,
            ssm: 2,
            ssw: 0.11,
            ssw_realign: 0.11,
            ssa: 1.0,
            shift: -0.03,
            mact: 0.3501f32 as f64,
            corr: 0.1,
            loc: true,
            altali: 4,
            smin: 20.0,
            realign: true,
            premerge: 3,
            columnscore: 1,
            half_window_size_local_aa_bg_freqs: 40,
            min_overlap: 0,
            maxdbstrlen: 200,
            notags: true,
            realign_max: 500,
            maxmem: 3.0,
            maxcol: 32765,
            maxres: 20001,
            maxseq: 65535,
            maxnumdb: 20000,
            csb: 0.85,
            csw: 1.6,
            clusterfile: String::new(),
            nocontxt: false,
            dbsize: 0,
            alphaa: 0.4,
            alphab: 0.02,
            alphac: 0.1,
            max_seqid_db: 90,
            qid_db: 0,
            qsc_db: -20.0,
            coverage_db: 0,
            ndiff_db: 100,
            prefilter: false,
            early_stopping_filter: false,
            filter_thresh: 0.0,
            prefilter_gap_open: 20,
            prefilter_gap_extend: 4,
            prefilter_score_offset: 50,
            prefilter_bit_factor: 4,
            prefilter_evalue_thresh: 1000.0,
            prefilter_evalue_coarse_thresh: 100000.0,
            preprefilter_smax_thresh: 10,
            min_prefilter_hits: 100,
            num_rounds: 2,
            already_seen_filter: true,
            realign_old_hits: false,
            neffmax: 20.0,
            threads: 2,
            interim_filter_full: true,
            device: "cpu".to_string(),
        }
    }
}
