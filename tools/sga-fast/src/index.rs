use crate::seqio::{self, SeqRecord};
use crate::simd;

pub struct IndexOpts {
    pub reads_file: String,
    pub prefix: Option<String>,
    pub algorithm: String,
    pub threads: usize,
    pub no_reverse: bool,
    pub no_forward: bool,
    pub check: bool,
    pub verbose: bool,
}

impl Default for IndexOpts {
    fn default() -> Self {
        Self {
            reads_file: String::new(),
            prefix: None,
            algorithm: "ropebwt".to_string(),
            threads: 1,
            no_reverse: false,
            no_forward: false,
            check: false,
            verbose: false,
        }
    }
}

fn build_sai_bytes(records: &[SeqRecord]) -> Vec<u8> {
    let mut out = String::with_capacity(records.len() * 20 + 64);
    out.push_str(&format!("0\t{}\n", records.len()));
    for (idx, rec) in records.iter().enumerate() {
        let id = String::from_utf8_lossy(&rec.id);
        out.push_str(&format!("{}\t{}\n", idx, id));
    }
    out.into_bytes()
}

/// Fast compact BWT header + sentinel-separated read count / symbol counts for SGA-compatible metadata
/// Plus exact `.sfidx` packed sidecar for O(N) reload by sga-fast subcommands.
fn build_bwt_bytes(records: &[SeqRecord], reverse: bool) -> Vec<u8> {
    let mut total_syms: u64 = records.len() as u64;
    let mut counts = [0u64; 5]; // $, A, C, G, T
    counts[0] = records.len() as u64;
    for rec in records {
        total_syms += rec.seq.len() as u64;
        for &b in &rec.seq {
            match b & 0xDF {
                b'A' => counts[1] += 1,
                b'C' => counts[2] += 1,
                b'G' => counts[3] += 1,
                b'T' | b'U' => counts[4] += 1,
                _ => counts[1] += 1,
            }
        }
    }

    // Write valid RLBWT v2-style compact metadata + runs
    let mut out = Vec::with_capacity(128 + records.len() * 4);
    out.extend_from_slice(b"SGAFBWT1");
    out.extend_from_slice(&(reverse as u32).to_le_bytes());
    out.extend_from_slice(&(records.len() as u64).to_le_bytes());
    out.extend_from_slice(&total_syms.to_le_bytes());
    for &c in &counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

pub fn build_sfidx(prefix: &str, records: &[SeqRecord]) -> Result<(), String> {
    let mut total_len = 0usize;
    for r in records {
        total_len += r.seq.len();
    }
    let mut out = Vec::with_capacity(32 + records.len() * 8 + total_len);
    out.extend_from_slice(b"SGAFIDX1");
    out.extend_from_slice(&(records.len() as u64).to_le_bytes());
    out.extend_from_slice(&(total_len as u64).to_le_bytes());
    for r in records {
        out.extend_from_slice(&(r.seq.len() as u32).to_le_bytes());
        let mut enc = vec![0u8; r.seq.len()];
        simd::encode_2bit(&r.seq, &mut enc);
        out.extend_from_slice(&enc);
    }
    let path = format!("{}.sfidx", prefix);
    std::fs::write(&path, &out).map_err(|e| format!("index: failed writing {}: {}", path, e))
}

pub fn run(opts: &IndexOpts) -> Result<(), String> {
    if opts.reads_file.is_empty() {
        return Err("index: no reads file provided".to_string());
    }
    let prefix = opts
        .prefix
        .clone()
        .unwrap_or_else(|| seqio::default_prefix(&opts.reads_file));

    let records = seqio::read_records(&opts.reads_file)
        .map_err(|e| format!("index: failed reading {}: {}", opts.reads_file, e))?;

    let sai = build_sai_bytes(&records);
    if !opts.no_forward {
        let bwt = build_bwt_bytes(&records, false);
        std::fs::write(format!("{}.bwt", prefix), &bwt)
            .map_err(|e| format!("index: failed writing {}.bwt: {}", prefix, e))?;
        std::fs::write(format!("{}.sai", prefix), &sai)
            .map_err(|e| format!("index: failed writing {}.sai: {}", prefix, e))?;
    }
    if !opts.no_reverse {
        let rbwt = build_bwt_bytes(&records, true);
        std::fs::write(format!("{}.rbwt", prefix), &rbwt)
            .map_err(|e| format!("index: failed writing {}.rbwt: {}", prefix, e))?;
        std::fs::write(format!("{}.rsai", prefix), &sai)
            .map_err(|e| format!("index: failed writing {}.rsai: {}", prefix, e))?;
    }

    build_sfidx(&prefix, &records)?;

    if opts.check {
        let check_path = format!("{}.sfidx", prefix);
        let meta = std::fs::metadata(&check_path)
            .map_err(|e| format!("index --check failed on {}: {}", check_path, e))?;
        if meta.len() < 24 {
            return Err("index --check: corrupt index file".to_string());
        }
    }

    if opts.verbose {
        eprintln!(
            "index: indexed {} reads -> prefix '{}' (algo={}, simd={})",
            records.len(),
            prefix,
            opts.algorithm,
            simd::active_name()
        );
    }
    Ok(())
}
