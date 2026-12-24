//! Shared result types for nhmmer, hmmbuild, and hmmalign.

#[derive(Clone, Debug, Default)]
pub struct AliDisplay {
    pub rfline: Option<String>,
    pub mmline: Option<String>,
    pub csline: Option<String>,
    pub model: String,
    pub mline: String,
    pub aseq: String,
    pub ppline: Option<String>,
    pub n: usize,
    pub hmmname: String,
    pub hmmacc: String,
    pub hmmfrom: i32,
    pub hmmto: i32,
    pub m: i32,
    pub sqname: String,
    pub sqacc: String,
    pub sqfrom: i64,
    pub sqto: i64,
    pub l: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Domain {
    pub ienv: i64,
    pub jenv: i64,
    pub iali: i64,
    pub jali: i64,
    pub envsc: f32,
    pub domcorrection: f32,
    pub dombias: f32,
    pub oasc: f32,
    pub bitscore: f32,
    pub lnp: f64,
    pub is_reported: bool,
    pub is_included: bool,
    pub ad: Option<AliDisplay>,
}

/// One genomic nucleotide hit reported by `nhmmer`.
#[derive(Clone, Debug)]
pub struct NhmmerHit {
    pub seq_idx: usize,
    pub target_name: String,
    pub target_acc: Option<String>,
    pub target_desc: Option<String>,
    pub query_name: String,
    pub query_acc: Option<String>,
    pub hmmfrom: i32,
    pub hmmto: i32,
    pub m: i32,
    /// Genomic 1-based alignment coordinates (`alifrom > alito` on minus strand).
    pub alifrom: i64,
    pub alito: i64,
    /// Genomic 1-based envelope coordinates (`envfrom > envto` on minus strand).
    pub envfrom: i64,
    pub envto: i64,
    pub sqlen: i64,
    pub strand: char, // '+' or '-'
    pub score: f32,
    pub bias: f32,
    pub evalue: f64,
    pub pvalue: f64,
    pub acc: f32,
    pub is_reported: bool,
    pub is_included: bool,
    pub ad: Option<AliDisplay>,
}

#[derive(Clone, Debug, Default)]
pub struct PipelineStats {
    pub nmodels: u64,
    pub nseqs: u64,
    pub nres: u64,
    pub nnodes: u64,
    pub pos_past_ssv: u64,
    pub pos_past_bias: u64,
    pub pos_past_vit: u64,
    pub pos_past_fwd: u64,
    pub nhits: u64,
    pub pos_hits: u64,
}

impl PipelineStats {
    pub fn merge(&mut self, o: &PipelineStats) {
        self.nmodels += o.nmodels;
        self.nseqs += o.nseqs;
        self.nres += o.nres;
        self.nnodes += o.nnodes;
        self.pos_past_ssv += o.pos_past_ssv;
        self.pos_past_bias += o.pos_past_bias;
        self.pos_past_vit += o.pos_past_vit;
        self.pos_past_fwd += o.pos_past_fwd;
        self.nhits += o.nhits;
        self.pos_hits += o.pos_hits;
    }
}
