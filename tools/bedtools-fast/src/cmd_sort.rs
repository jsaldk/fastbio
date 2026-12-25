use crate::bed::{get_col, ChromTable, GenomeFile, ParsedFile};
use crate::io::FastWriter;
use rayon::prelude::*;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortMode {
    Default,
    SizeA,
    SizeD,
    ChrThenSizeA,
    ChrThenSizeD,
    ChrThenScoreA,
    ChrThenScoreD,
}

pub struct SortArgs {
    pub input: String,
    pub mode: SortMode,
    pub genome: Option<String>,
    pub header: bool,
}

pub fn parse_sort_args(args: &[String]) -> io::Result<SortArgs> {
    let mut input = String::from("stdin");
    let mut mode = SortMode::Default;
    let mut genome = None;
    let mut header = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-i" => {
                i += 1;
                input = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -i"))?
                    .clone();
            }
            "-sizeA" => mode = SortMode::SizeA,
            "-sizeD" => mode = SortMode::SizeD,
            "-chrThenSizeA" => mode = SortMode::ChrThenSizeA,
            "-chrThenSizeD" => mode = SortMode::ChrThenSizeD,
            "-chrThenScoreA" => mode = SortMode::ChrThenScoreA,
            "-chrThenScoreD" => mode = SortMode::ChrThenScoreD,
            "-g" | "-faidx" => {
                i += 1;
                genome = Some(
                    args.get(i)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -g/-faidx"))?
                        .clone(),
                );
            }
            "-header" => header = true,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown sort option: {}", other),
                ));
            }
        }
        i += 1;
    }
    Ok(SortArgs {
        input,
        mode,
        genome,
        header,
    })
}

pub fn run(cfg: &SortArgs) -> io::Result<()> {
    let mut chroms = ChromTable::new();
    let file = ParsedFile::load(&cfg.input, &mut chroms)?;
    let stdout = io::stdout();
    let mut writer = FastWriter::new(stdout.lock());

    if cfg.header && !file.headers.is_empty() {
        let mut hbuf = Vec::new();
        file.write_headers(&mut hbuf);
        writer.write_all(&hbuf)?;
    }

    if file.records.is_empty() {
        return writer.flush();
    }

    // Precompute chromosome sort rank (u32) so comparisons are pure integer ops!
    let n_chroms = chroms.len();
    let chrom_rank: Vec<u32> = if let Some(ref gpath) = cfg.genome {
        let g = GenomeFile::load(gpath)?;
        let mut ranks = vec![u32::MAX; n_chroms];
        // Chroms in genome file get rank 0..g.len(), unknown chroms sorted lexicographically after
        let mut unknown: Vec<(usize, &[u8])> = Vec::new();
        for (cid, rank_slot) in ranks.iter_mut().enumerate().take(n_chroms) {
            let name = chroms.name(cid as u32);
            if let Some(&r) = g.rank.get(name) {
                *rank_slot = r as u32;
            } else {
                unknown.push((cid, name));
            }
        }
        unknown.sort_unstable_by(|a, b| a.1.cmp(b.1));
        let base = g.order.len() as u32;
        for (k, (cid, _)) in unknown.into_iter().enumerate() {
            ranks[cid] = base + k as u32;
        }
        ranks
    } else {
        let mut order: Vec<usize> = (0..n_chroms).collect();
        order.sort_unstable_by(|&a, &b| chroms.name(a as u32).cmp(chroms.name(b as u32)));
        let mut ranks = vec![0u32; n_chroms];
        for (rank, cid) in order.into_iter().enumerate() {
            ranks[cid] = rank as u32;
        }
        ranks
    };

    let bytes = file.buf.as_bytes();

    // Fast compact sort keys: include original index for exact stable tie-breaking with par_sort_unstable!
    // Using par_sort_unstable_by_key with orig_idx tiebreaker is BOTH faster than merge-sort AND 100% stable!
    if cfg.mode == SortMode::Default {
        let max_rank = chrom_rank.iter().copied().max().unwrap_or(0) as usize + 1;
        let mut counts = vec![0usize; max_rank];
        for r in &file.records {
            counts[chrom_rank[r.chrom as usize] as usize] += 1;
        }
        let mut buckets: Vec<Vec<(u64, u32)>> =
            counts.into_iter().map(Vec::with_capacity).collect();
        for (idx, r) in file.records.iter().enumerate() {
            let rk = chrom_rank[r.chrom as usize] as usize;
            buckets[rk].push((r.start, idx as u32));
        }
        // Sort and format each chromosome bucket in parallel waves to eliminate serial gather overhead!
        let wave_size = rayon::current_num_threads().clamp(1, 4);
        for wave in buckets.chunks_mut(wave_size) {
            let rendered: Vec<Vec<u8>> = wave
                .par_iter_mut()
                .map(|b| {
                    if b.is_empty() {
                        return Vec::new();
                    }
                    if b.len() > 1 {
                        b.sort_unstable();
                    }
                    let mut out = Vec::with_capacity(b.len().saturating_mul(40).min(16 * 1024 * 1024));
                    for &(_, idx) in b.iter() {
                        out.extend_from_slice(file.records[idx as usize].line_bytes(bytes));
                        out.push(b'\n');
                    }
                    out
                })
                .collect();
            for ch in rendered {
                if !ch.is_empty() {
                    writer.write_all(&ch)?;
                }
            }
        }
        return writer.flush();
    }

    let sorted_indices: Vec<u32> = match cfg.mode {
        SortMode::Default => unreachable!(),
        SortMode::SizeA => {
            let mut keys: Vec<(u64, u32, u64, u32)> = file
                .records
                .iter()
                .enumerate()
                .map(|(i, r)| (r.len(), chrom_rank[r.chrom as usize], r.start, i as u32))
                .collect();
            keys.par_sort_unstable();
            keys.into_iter().map(|(_, _, _, i)| i).collect()
        }
        SortMode::SizeD => {
            let mut keys: Vec<(u64, u32, u64, u32)> = file
                .records
                .iter()
                .enumerate()
                .map(|(i, r)| (u64::MAX - r.len(), chrom_rank[r.chrom as usize], r.start, i as u32))
                .collect();
            keys.par_sort_unstable();
            keys.into_iter().map(|(_, _, _, i)| i).collect()
        }
        SortMode::ChrThenSizeA => {
            let mut keys: Vec<(u32, u64, u64, u32)> = file
                .records
                .iter()
                .enumerate()
                .map(|(i, r)| (chrom_rank[r.chrom as usize], r.len(), r.start, i as u32))
                .collect();
            keys.par_sort_unstable();
            keys.into_iter().map(|(_, _, _, i)| i).collect()
        }
        SortMode::ChrThenSizeD => {
            let mut keys: Vec<(u32, u64, u64, u32)> = file
                .records
                .iter()
                .enumerate()
                .map(|(i, r)| (chrom_rank[r.chrom as usize], u64::MAX - r.len(), r.start, i as u32))
                .collect();
            keys.par_sort_unstable();
            keys.into_iter().map(|(_, _, _, i)| i).collect()
        }
        SortMode::ChrThenScoreA | SortMode::ChrThenScoreD => {
            let desc = cfg.mode == SortMode::ChrThenScoreD;
            let mut keys: Vec<(u32, &[u8], u64, u32)> = file
                .records
                .par_iter()
                .enumerate()
                .map(|(i, r)| {
                    let sc = get_col(r.line_bytes(bytes), 5).unwrap_or(b"");
                    (chrom_rank[r.chrom as usize], sc, r.start, i as u32)
                })
                .collect();
            keys.par_sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| if desc { b.1.cmp(a.1) } else { a.1.cmp(b.1) })
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
            });
            keys.into_iter().map(|(_, _, _, i)| i).collect()
        }
    };

    // Batched output writing in chunks
    let mut chunk_buf = Vec::with_capacity(2 * 1024 * 1024);
    for idx in sorted_indices {
        let r = &file.records[idx as usize];
        chunk_buf.extend_from_slice(r.line_bytes(bytes));
        chunk_buf.push(b'\n');
        if chunk_buf.len() >= 1024 * 1024 {
            writer.write_all(&chunk_buf)?;
            chunk_buf.clear();
        }
    }
    if !chunk_buf.is_empty() {
        writer.write_all(&chunk_buf)?;
    }
    writer.flush()
}
