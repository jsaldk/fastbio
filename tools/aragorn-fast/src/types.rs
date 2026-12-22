use std::path::PathBuf;

pub const BASE_A: u8 = 0;
pub const BASE_C: u8 = 1;
pub const BASE_G: u8 = 2;
pub const BASE_T: u8 = 3;
pub const BASE_AMBIG: u8 = 4;
pub const BASE_NOBASE: u8 = 5;

pub const INSERT_I8: i8 = -2;
pub const TERM_I8: i8 = -1;

pub const MAXGCMOD: usize = 16;
pub const NGENECODE: usize = 24;
pub const METAZOAN_MT: usize = 0;
pub const STANDARD: usize = 1;
pub const VERTEBRATE_MT: usize = 2;
pub const MAMMAL_MT: usize = 2;

pub const NAMINOACID: usize = 27;

pub const TRNA_THRESH: f64 = 132.0;
pub const MTRNA_DT_THRESH: f64 = 91.5;
pub const MTRNA_T_THRESH: f64 = 83.5;
pub const MTRNA_D_THRESH: f64 = 85.0;
pub const TMRNA_THRESH: f64 = 325.0;
pub const SRPRNA_THRESH: f64 = 175.0;
pub const CDS_THRESH: f64 = 100.0;
pub const PSEUDOGENE_LEVEL: f64 = 0.95;

pub const ASTEM2_EXT: usize = 9;
pub const ASTEM2_EXTD: usize = 4;
pub const MINTSTEM_DIST: usize = 17 + ASTEM2_EXT;
pub const MAXTSTEM_DIST: usize = 26 + ASTEM2_EXT;
pub const MAXINTRONLEN: usize = 3000;
pub const MINCTRNALEN: usize = 62;
pub const MAXCTRNALEN: usize = 110;
pub const MINTRNALEN: usize = MINCTRNALEN + 1;
pub const MAXTRNALEN: usize = MAXCTRNALEN + ASTEM2_EXT;
pub const MAXETRNALEN: usize = MAXTRNALEN + MAXINTRONLEN;
pub const VARMAX: usize = 26;
pub const VARMIN: usize = 3;
pub const VARDIFF: usize = 23;
pub const MINTPTSDIST: usize = 50;
pub const MAXTPTSDIST: usize = 321;
pub const TPWINDOW: usize = MAXTPTSDIST - MINTPTSDIST + 1;
pub const MINTPDIST: usize = 50;
pub const MAXTPDIST: usize = 250;
pub const MINTAGDIST: usize = 12;
pub const MAXTAGDIST: usize = 102;
pub const MAXPPINTRONDIST: usize = 250;
pub const TMPTRAILER: usize = 145;
pub const MINPPASDIST: usize = MINTSTEM_DIST;
pub const MAXPPASDIST: usize = MAXTSTEM_DIST + MAXPPINTRONDIST;
pub const MAXTMRNALEN: usize = 4 + MAXPPASDIST + MAXTPDIST + MAXTAGDIST + TMPTRAILER;
pub const TSWEEP: usize = 1000;
pub const LSEQ: usize = 20000;

pub const NA: usize = MAXINTRONLEN;
pub const ND: usize = 100;
pub const NH: usize = 2000;
pub const NTH: usize = 3000;
pub const NC: usize = 5000;
pub const INACTIVE: f64 = 2.0e35;
pub const ATBOND: f64 = 2.5;
pub const SIMD_PAD: usize = 64;

pub const MATX: usize = 42;
pub const MATY: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneType {
    NoGene = -1,
    TRna = 0,
    TmRna = 1,
    SrpRna = 2,
    RRna = 3,
    Cds = 4,
}

impl GeneType {
    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    Fasta,
    GenBank,
}

#[derive(Debug, Clone)]
pub struct AnnotatedGene {
    pub start: i64,
    pub stop: i64,
    pub comp: bool,
    pub antistart: i64,
    pub antistop: i64,
    pub genetype: GeneType,
    pub species: String,
}

#[derive(Debug, Clone)]
pub struct SequenceRecord {
    pub name: String,
    pub bases: Vec<u8>,
    pub gc: f64,
    pub datatype: DataType,
    pub annotated: Vec<AnnotatedGene>,
    pub nagene: [usize; 6],
}

#[derive(Debug, Clone)]
pub struct Gene {
    pub name: String,
    pub seq: Vec<i8>,
    pub eseq: Vec<i8>,
    pub nbase: usize,
    pub comp: bool,
    pub start: i64,
    pub stop: i64,
    pub astem1: i32,
    pub astem2: i32,
    pub aatail: i32,
    pub spacer1: i32,
    pub spacer2: i32,
    pub dstem: i32,
    pub dloop: i32,
    pub cstem: i32,
    pub cloop: i32,
    pub intron: i32,
    pub nintron: i32,
    pub anticodon: i32,
    pub var: i32,
    pub varbp: i32,
    pub tstem: i32,
    pub tloop: i32,
    pub genetype: GeneType,
    pub energy: f64,
    pub asst: i32,
    pub tps: i32,
    pub tpe: i32,
}

impl Default for Gene {
    fn default() -> Self {
        Self {
            name: String::new(),
            seq: Vec::new(),
            eseq: Vec::new(),
            nbase: 0,
            comp: false,
            start: 0,
            stop: 0,
            astem1: 7,
            astem2: 7,
            aatail: 1,
            spacer1: 2,
            spacer2: 1,
            dstem: 3,
            dloop: 9,
            cstem: 5,
            cloop: 7,
            intron: 0,
            nintron: 0,
            anticodon: 0,
            var: 15,
            varbp: 0,
            tstem: 5,
            tloop: 7,
            genetype: GeneType::TRna,
            energy: -1.0,
            asst: 0,
            tps: 0,
            tpe: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TrnaLoop {
    pub pos: usize,
    pub stem: i32,
    pub loop_len: i32,
    pub energy: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TrnaDloop {
    pub pos: usize,
    pub end: Option<usize>,
    pub stem: i32,
    pub loop_len: i32,
    pub energy: f64,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub input_path: Option<PathBuf>,
    pub use_stdin: bool,
    pub output_path: Option<PathBuf>,
    pub raw_argv: Vec<String>,
    pub threads: usize,

    pub batch: i32,
    pub repeatsn: bool,
    pub trna: bool,
    pub tmrna: bool,
    pub srprna: bool,
    pub cds: bool,
    pub mtrna: bool,
    pub tvloop: bool,
    pub cloop7: bool,
    pub peptide: bool,
    pub geneticcode: usize,
    pub gcmod: Vec<usize>,
    pub gcfix: bool,
    pub discrim: usize,
    pub extastem: bool,
    pub tarm: i32,
    pub tagthresh: i32,
    pub tarmlength: i32,
    pub showconfig: bool,
    pub libflag: i32,
    pub verbose: bool,
    pub linear: bool,
    pub both: i32,
    pub reportpseudogenes: bool,
    pub energydisp: i32,
    pub secstructdisp: bool,
    pub seqdisp: i32,
    pub aataildisp: bool,
    pub aataildiv: bool,
    pub sp1max: i32,
    pub sp2min: i32,
    pub sp2max: i32,
    pub mtxdetect: bool,
    pub mtcdsscan: bool,
    pub mtcompov: bool,
    pub matchacceptor: bool,
    pub maxintronlen: i32,
    pub minintronlen: i32,
    pub minintronlenreport: i32,
    pub ioverlay: bool,
    pub ifixedpos: bool,
    pub ireportminintronlen: bool,
    pub tmstrict: bool,

    pub trnathresh: f64,
    pub ttscanthresh: f64,
    pub ttarmthresh: f64,
    pub tdarmthresh: f64,
    pub tastemthresh: f64,
    pub tascanthresh: f64,
    pub mttthresh: f64,
    pub mtdthresh: f64,
    pub mtdtthresh: f64,
    pub mttarmthresh: f64,
    pub mtdarmthresh: f64,
    pub tmrnathresh: f64,
    pub tmathresh: f64,
    pub tmcthresh: f64,
    pub tmcathresh: f64,
    pub tmrthresh: f64,
    pub srpthresh: f64,
    pub cdsthresh: f64,
    pub eref: [f64; 5],

    pub aamap: [[usize; 64]; NGENECODE],
}

impl Default for Config {
    fn default() -> Self {
        Self {
            input_path: None,
            use_stdin: false,
            output_path: None,
            raw_argv: Vec::new(),
            threads: 0,
            batch: 0,
            repeatsn: false,
            trna: false,
            tmrna: false,
            srprna: false,
            cds: false,
            mtrna: false,
            tvloop: true,
            cloop7: false,
            peptide: false,
            geneticcode: STANDARD,
            gcmod: Vec::new(),
            gcfix: false,
            discrim: METAZOAN_MT,
            extastem: true,
            tarm: 0,
            tagthresh: 5,
            tarmlength: 5,
            showconfig: true,
            libflag: 0,
            verbose: false,
            linear: false,
            both: 2,
            reportpseudogenes: false,
            energydisp: 0,
            secstructdisp: false,
            seqdisp: 0,
            aataildisp: false,
            aataildiv: false,
            sp1max: 3,
            sp2min: 0,
            sp2max: 2,
            mtxdetect: true,
            mtcdsscan: true,
            mtcompov: false,
            matchacceptor: false,
            maxintronlen: 0,
            minintronlen: 0,
            minintronlenreport: 0,
            ioverlay: false,
            ifixedpos: false,
            ireportminintronlen: false,
            tmstrict: true,

            trnathresh: TRNA_THRESH,
            ttscanthresh: 4.0,
            ttarmthresh: 29.0,
            tdarmthresh: 26.0,
            tastemthresh: 7.5,
            tascanthresh: 8.0,
            mttthresh: MTRNA_T_THRESH,
            mtdthresh: MTRNA_D_THRESH,
            mtdtthresh: MTRNA_DT_THRESH,
            mttarmthresh: -7.9,
            mtdarmthresh: -6.0,
            tmrnathresh: TMRNA_THRESH,
            tmathresh: 14.0,
            tmcthresh: 10.0,
            tmcathresh: 25.0,
            tmrthresh: 9.0,
            srpthresh: SRPRNA_THRESH,
            cdsthresh: CDS_THRESH,
            eref: [TRNA_THRESH, TMRNA_THRESH, SRPRNA_THRESH, 0.0, CDS_THRESH],

            aamap: crate::tables::DEFAULT_AAMAP,
        }
    }
}

impl Config {
    pub fn rewind_size(&self) -> usize {
        let mut rewind = MAXTAGDIST + 20;
        if self.trna || self.mtrna {
            let tmaxlen = MAXTRNALEN + self.maxintronlen as usize;
            if rewind < tmaxlen {
                rewind = tmaxlen;
            }
        }
        if self.tmrna && rewind < MAXTMRNALEN {
            rewind = MAXTMRNALEN;
        }
        if self.peptide && self.tagthresh >= 5 && rewind < TSWEEP {
            rewind = TSWEEP;
        }
        rewind
    }

    pub fn change_thresholds(&mut self, factor: f64) {
        self.cdsthresh *= factor;
        self.srpthresh *= factor;
        self.tmrnathresh *= factor;
        self.mtdtthresh *= factor;
        self.mttthresh *= factor;
        self.mtdthresh *= factor;
        self.trnathresh *= factor;
    }

    pub fn nenergy(&self, g: &Gene) -> f64 {
        let eref = if g.genetype != GeneType::TRna {
            self.eref[g.genetype.idx()]
        } else if self.mtrna {
            if g.dstem == 0 {
                MTRNA_T_THRESH
            } else if g.tstem == 0 {
                MTRNA_D_THRESH
            } else {
                MTRNA_DT_THRESH
            }
        } else {
            self.eref[GeneType::TRna.idx()]
        };
        100.0 * g.energy / eref
    }
}

#[derive(Debug, Default)]
pub struct RunTotals {
    pub ns: usize,
    pub ngene: [usize; 6],
    pub nps: usize,
    pub iamismatch: usize,
    pub annotated: bool,
    pub nagene: [usize; 6],
    pub natfn: usize,
    pub natfp: usize,
    pub natfpd: usize,
    pub natfptv: usize,
    pub nacdsfn: usize,
    pub nacdsfp: usize,
    pub lacds: usize,
    pub ldcds: usize,
    pub nabase: i64,
}

#[inline]
pub fn wrap_pos(pos: i64, psmax: i64) -> i64 {
    ((pos + psmax - 1).rem_euclid(psmax)) + 1
}
