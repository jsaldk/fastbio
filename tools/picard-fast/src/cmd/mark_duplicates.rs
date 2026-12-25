use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::bam::{
    append_aux_z, copy_aux_filtering, BamRecRef, BAM_FDUP, BAM_FMUNMAP, BAM_FPAIRED,
    BAM_FSECONDARY, BAM_FSUPPLEMENTARY, BAM_FUNMAP,
};
use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput, AlignmentOutput};
use crate::metrics::{estimate_library_size, format_picard_float, write_picard_metrics_header};
use crate::simd;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScoringStrategy {
    SumOfBaseQualities,
    TotalMappedReferenceLength,
    Random,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TaggingPolicy {
    DontTag,
    OpticalOnly,
    All,
}

#[derive(Default, Clone)]
struct LibMetrics {
    unpaired_reads_examined: i64,
    read_pairs_examined: i64,
    secondary_or_supplementary_rds: i64,
    unmapped_reads: i64,
    unpaired_read_duplicates: i64,
    read_pair_duplicates: i64,
    read_pair_optical_duplicates: i64,
}

#[derive(Clone, Copy)]
struct FirstEnd {
    rec_idx: u32,
    lib_id: u16,
    tid: i32,
    pos5: i32,
    is_reverse: bool,
    score: u32,
    tile: i32,
    x: i32,
    y: i32,
}

#[derive(Clone, Copy)]
struct PairEnd {
    lib_id: u16,
    rg_id: u16,
    orientation: u8, // 0=FF, 1=RR, 2=FR, 3=RF
    tid1: i32,
    pos1: i32,
    tid2: i32,
    pos2: i32,
    score: u32,
    rec_idx1: u32,
    rec_idx2: u32,
    tile: i32,
    x: i32,
    y: i32,
}

#[derive(Clone, Copy)]
struct FragEnd {
    lib_id: u16,
    tid: i32,
    pos5: i32,
    is_reverse: bool,
    is_paired: bool,
    score: u32,
    rec_idx: u32,
}

const DUP_NONE: u8 = 0;
const DUP_LB: u8 = 1;
const DUP_SQ: u8 = 2;

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(
        raw_args,
        &[
            ("DS", "DUPLICATE_SCORING_STRATEGY"),
            ("PG", "PROGRAM_RECORD_ID"),
            ("PG_NAME", "PROGRAM_GROUP_NAME"),
            ("PG_VERSION", "PROGRAM_GROUP_VERSION"),
            ("PG_COMMAND", "PROGRAM_GROUP_COMMAND_LINE"),
            ("CO", "COMMENT"),
        ],
    )?;
    if args.help {
        println!(
            "USAGE: MarkDuplicates INPUT=<in.bam> OUTPUT=<out.bam> METRICS_FILE=<metrics.txt> [REMOVE_DUPLICATES=false] [REMOVE_SEQUENCING_DUPLICATES=false] [TAGGING_POLICY=DontTag|OpticalOnly|All] [OPTICAL_DUPLICATE_PIXEL_DISTANCE=100] [DUPLICATE_SCORING_STRATEGY=SUM_OF_BASE_QUALITIES] [CREATE_INDEX=true]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let inputs = args.require_all("INPUT")?;
    let output_path = args.require_str("OUTPUT")?;
    let metrics_path = args.require_str("METRICS_FILE")?;
    let remove_duplicates = args.get_bool("REMOVE_DUPLICATES", false)?;
    let remove_seq_duplicates = args.get_bool("REMOVE_SEQUENCING_DUPLICATES", false)?;
    let add_pg_tag = args.get_bool("ADD_PG_TAG_TO_READS", true)?;
    let clear_dt = args.get_bool("CLEAR_DT", true)?;
    let optical_dist = args.get_i32("OPTICAL_DUPLICATE_PIXEL_DISTANCE", 100)?;
    let max_opt_set = args.get_usize("MAX_OPTICAL_DUPLICATE_SET_SIZE", 300_000)?;
    let read_name_regex = args.get_str("READ_NAME_REGEX").unwrap_or("DEFAULT");
    let detect_optical = optical_dist >= 0 && !read_name_regex.eq_ignore_ascii_case("null");

    let tagging_policy = match args.get_str("TAGGING_POLICY").unwrap_or("DontTag") {
        s if s.eq_ignore_ascii_case("All") => TaggingPolicy::All,
        s if s.eq_ignore_ascii_case("OpticalOnly") => TaggingPolicy::OpticalOnly,
        s if s.eq_ignore_ascii_case("DontTag") => TaggingPolicy::DontTag,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported TAGGING_POLICY: '{}'", other),
            ));
        }
    };

    let scoring = match args
        .get_str("DUPLICATE_SCORING_STRATEGY")
        .unwrap_or("SUM_OF_BASE_QUALITIES")
    {
        s if s.eq_ignore_ascii_case("SUM_OF_BASE_QUALITIES") => {
            ScoringStrategy::SumOfBaseQualities
        }
        s if s.eq_ignore_ascii_case("TOTAL_MAPPED_REFERENCE_LENGTH") => {
            ScoringStrategy::TotalMappedReferenceLength
        }
        s if s.eq_ignore_ascii_case("RANDOM") => ScoringStrategy::Random,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported DUPLICATE_SCORING_STRATEGY: '{}'", other),
            ));
        }
    };

    let assume_sorted = args.get_bool("ASSUME_SORTED", false)?;
    let assume_so = args
        .get_str("ASSUME_SORT_ORDER")
        .filter(|s| !s.eq_ignore_ascii_case("null"))
        .map(|s| s.to_ascii_lowercase());
    let pg_base_id = args.get_str("PROGRAM_RECORD_ID").unwrap_or("MarkDuplicates");
    let pg_name = args.get_str("PROGRAM_GROUP_NAME").unwrap_or("MarkDuplicates");
    let pg_ver = args.get_str("PROGRAM_GROUP_VERSION").unwrap_or("2.23.4");
    let comments = args.get_all("COMMENT");

    // Open first input to inspect header and build RG -> Library table
    let first_in = AlignmentInput::open(&inputs[0], global.threads)?;
    let mut header = first_in.header().clone();
    let mut first_opt = Some(first_in);
    let hdr_so = header.sort_order().map(|s| s.to_ascii_lowercase());
    let is_queryname = match (&assume_so, assume_sorted, &hdr_so) {
        (Some(s), _, _) => s == "queryname",
        (None, true, _) => false,
        (None, false, Some(s)) => s == "queryname",
        _ => false,
    };

    // Build library index + RG index
    let mut lib_names: Vec<String> = Vec::new();
    let mut lib_name_to_id: FxHashMap<String, u16> = FxHashMap::default();
    let mut rg_to_lib: FxHashMap<Vec<u8>, (u16, u16)> = FxHashMap::default();
    let mut next_rg_id: u16 = 1;

    let get_or_add_lib =
        |name: &str, lib_names: &mut Vec<String>, map: &mut FxHashMap<String, u16>| -> u16 {
            if let Some(&id) = map.get(name) {
                return id;
            }
            let id = lib_names.len() as u16;
            lib_names.push(name.to_string());
            map.insert(name.to_string(), id);
            id
        };

    for rg in header.read_groups() {
        let lb = rg.lb.as_deref().unwrap_or("Unknown Library");
        let lid = get_or_add_lib(lb, &mut lib_names, &mut lib_name_to_id);
        let rgid = next_rg_id;
        next_rg_id = next_rg_id.saturating_add(1);
        rg_to_lib.insert(rg.id.into_bytes(), (lid, rgid));
    }
    let unknown_lib_id = if lib_names.is_empty() {
        get_or_add_lib("Unknown Library", &mut lib_names, &mut lib_name_to_id)
    } else {
        *lib_name_to_id.get("Unknown Library").unwrap_or(&u16::MAX)
    };

    let mut lib_metrics: Vec<LibMetrics> = vec![LibMetrics::default(); lib_names.len().max(1)];
    let mut pending_mates: FxHashMap<Vec<u8>, FirstEnd> = FxHashMap::default();
    let mut free_qnames: Vec<Vec<u8>> = Vec::with_capacity(4096);
    let mut pairs: Vec<PairEnd> = Vec::with_capacity(65536);
    let mut frags: Vec<FragEnd> = Vec::with_capacity(65536);
    // For queryname-sorted propagation: groups of record indices sharing a QNAME
    let mut qname_groups: Vec<(u32, u32)> = Vec::new();
    let mut last_qname: Vec<u8> = Vec::new();
    let mut group_start: u32 = 0;

    let mut total_records: u32 = 0;
    let mut unknown_lid_lazy = unknown_lib_id;

    // Pass 1: Scan all inputs (parallel batch extraction when threads > 1)
    #[derive(Clone, Copy)]
    struct Extracted {
        flag: u16,
        lib_id: u16, // u16::MAX means Unknown Library
        rg_id: u16,
        tid: i32,
        pos5: i32,
        is_reverse: bool,
        score: u32,
        tile: i32,
        x: i32,
        y: i32,
    }

    for (inp_idx, inp_path) in inputs.iter().enumerate() {
        let mut reader = if inp_idx == 0 {
            first_opt.take().unwrap()
        } else {
            AlignmentInput::open(inp_path, global.threads)?
        };
        let mut extracted: Vec<Extracted> = Vec::new();
        reader.for_each_batch(|slab, spans| {
            let extract_one = |s: usize, e: usize| -> Extracted {
                let rec = BamRecRef::from_validated(&slab[s..e]);
                let flag = rec.flag();
                let (lib_id, rg_id) = match rec.get_aux_z(b"RG") {
                    Some(rg) => rg_to_lib.get(rg).copied().unwrap_or((u16::MAX, 0)),
                    None => (u16::MAX, 0),
                };
                if (flag & (BAM_FSECONDARY | BAM_FSUPPLEMENTARY | BAM_FUNMAP)) != 0 {
                    return Extracted {
                        flag,
                        lib_id,
                        rg_id,
                        tid: -1,
                        pos5: 0,
                        is_reverse: false,
                        score: 0,
                        tile: -1,
                        x: 0,
                        y: 0,
                    };
                }
                let score = compute_read_score(rec, scoring, lib_id);
                let tid = rec.tid();
                let pos5 = rec.unclipped_five_prime();
                let is_reverse = rec.is_reverse();
                let (tile, x, y) = if detect_optical
                    && (flag & BAM_FPAIRED) != 0
                    && (flag & BAM_FMUNMAP) == 0
                {
                    parse_illumina_coords(rec.qname()).unwrap_or((-1, 0, 0))
                } else {
                    (-1, 0, 0)
                };
                Extracted {
                    flag,
                    lib_id,
                    rg_id,
                    tid,
                    pos5,
                    is_reverse,
                    score,
                    tile,
                    x,
                    y,
                }
            };

            if global.threads > 1 && spans.len() >= 2048 {
                extracted.clear();
                spans
                    .par_iter()
                    .map(|&(s, e)| extract_one(s, e))
                    .collect_into_vec(&mut extracted);
            } else {
                extracted.clear();
                extracted.extend(spans.iter().map(|&(s, e)| extract_one(s, e)));
            }

            for (idx_in_batch, &ex) in extracted.iter().enumerate() {
                let (s, e) = spans[idx_in_batch];
                let rec = BamRecRef::from_validated(&slab[s..e]);
                let rec_idx = total_records;
                total_records += 1;

                if is_queryname {
                    let qn = rec.qname();
                    if rec_idx == 0 {
                        last_qname.extend_from_slice(qn);
                        group_start = 0;
                    } else if qn != last_qname.as_slice() {
                        qname_groups.push((group_start, rec_idx));
                        last_qname.clear();
                        last_qname.extend_from_slice(qn);
                        group_start = rec_idx;
                    }
                }

                let lib_id = if ex.lib_id == u16::MAX {
                    if unknown_lid_lazy == u16::MAX {
                        unknown_lid_lazy = get_or_add_lib(
                            "Unknown Library",
                            &mut lib_names,
                            &mut lib_name_to_id,
                        );
                        if lib_metrics.len() <= unknown_lid_lazy as usize {
                            lib_metrics.resize(unknown_lid_lazy as usize + 1, LibMetrics::default());
                        }
                    }
                    unknown_lid_lazy
                } else {
                    ex.lib_id
                };

                let flag = ex.flag;
                if (flag & (BAM_FSECONDARY | BAM_FSUPPLEMENTARY)) != 0 {
                    lib_metrics[lib_id as usize].secondary_or_supplementary_rds += 1;
                    continue;
                }
                if (flag & BAM_FUNMAP) != 0 {
                    lib_metrics[lib_id as usize].unmapped_reads += 1;
                    continue;
                }

                let is_paired_mapped_mate = (flag & BAM_FPAIRED) != 0 && (flag & BAM_FMUNMAP) == 0;
                if is_paired_mapped_mate {
                    let qn = rec.qname();
                    if let Some((old_key, first)) = pending_mates.remove_entry(qn) {
                        if free_qnames.len() < 65536 {
                            free_qnames.push(old_key);
                        }
                        lib_metrics[lib_id as usize].read_pairs_examined += 1;
                        frags.push(FragEnd {
                            lib_id: first.lib_id,
                            tid: first.tid,
                            pos5: first.pos5,
                            is_reverse: first.is_reverse,
                            is_paired: true,
                            score: first.score,
                            rec_idx: first.rec_idx,
                        });
                        frags.push(FragEnd {
                            lib_id,
                            tid: ex.tid,
                            pos5: ex.pos5,
                            is_reverse: ex.is_reverse,
                            is_paired: true,
                            score: ex.score,
                            rec_idx,
                        });

                        let swap = (ex.tid, ex.pos5, ex.is_reverse)
                            < (first.tid, first.pos5, first.is_reverse);
                        let (t1, p1, r1, i1, t2, p2, r2, i2) = if swap {
                            (
                                ex.tid,
                                ex.pos5,
                                ex.is_reverse,
                                rec_idx,
                                first.tid,
                                first.pos5,
                                first.is_reverse,
                                first.rec_idx,
                            )
                        } else {
                            (
                                first.tid,
                                first.pos5,
                                first.is_reverse,
                                first.rec_idx,
                                ex.tid,
                                ex.pos5,
                                ex.is_reverse,
                                rec_idx,
                            )
                        };
                        let orientation = match (r1, r2) {
                            (false, false) => 0u8,
                            (true, true) => 1u8,
                            (false, true) => 2u8,
                            (true, false) => 3u8,
                        };
                        let pair_score = match scoring {
                            ScoringStrategy::SumOfBaseQualities => {
                                (first.score + ex.score).min(i16::MAX as u32)
                            }
                            ScoringStrategy::TotalMappedReferenceLength => first.score + ex.score,
                            ScoringStrategy::Random => first.score,
                        };
                        pairs.push(PairEnd {
                            lib_id,
                            rg_id: ex.rg_id,
                            orientation,
                            tid1: t1,
                            pos1: p1,
                            tid2: t2,
                            pos2: p2,
                            score: pair_score,
                            rec_idx1: i1,
                            rec_idx2: i2,
                            tile: first.tile,
                            x: first.x,
                            y: first.y,
                        });
                    } else {
                        let mut key = free_qnames.pop().unwrap_or_else(|| Vec::with_capacity(qn.len()));
                        key.clear();
                        key.extend_from_slice(qn);
                        pending_mates.insert(
                            key,
                            FirstEnd {
                                rec_idx,
                                lib_id,
                                tid: ex.tid,
                                pos5: ex.pos5,
                                is_reverse: ex.is_reverse,
                                score: ex.score,
                                tile: ex.tile,
                                x: ex.x,
                                y: ex.y,
                            },
                        );
                    }
                } else {
                    lib_metrics[lib_id as usize].unpaired_reads_examined += 1;
                    frags.push(FragEnd {
                        lib_id,
                        tid: ex.tid,
                        pos5: ex.pos5,
                        is_reverse: ex.is_reverse,
                        is_paired: false,
                        score: ex.score,
                        rec_idx,
                    });
                }
            }
            Ok(())
        })?;
    }
    if is_queryname && total_records > 0 {
        qname_groups.push((group_start, total_records));
    }

    // Any remaining unmatched paired reads (e.g., mate missing from file) count as unpaired
    for (_, orphan) in pending_mates.drain() {
        lib_metrics[orphan.lib_id as usize].unpaired_reads_examined += 1;
        frags.push(FragEnd {
            lib_id: orphan.lib_id,
            tid: orphan.tid,
            pos5: orphan.pos5,
            is_reverse: orphan.is_reverse,
            is_paired: false,
            score: orphan.score,
            rec_idx: orphan.rec_idx,
        });
    }

    let mut dup_state: Vec<u8> = vec![DUP_NONE; total_records as usize];

    // Parallel sort pairs by duplicate key, then highest score, then lowest rec_idx1
    if global.threads > 1 && pairs.len() >= 2048 {
        pairs.par_sort_unstable_by(|a, b| {
            (a.lib_id, a.tid1, a.pos1, a.orientation, a.tid2, a.pos2)
                .cmp(&(b.lib_id, b.tid1, b.pos1, b.orientation, b.tid2, b.pos2))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.rec_idx1.cmp(&b.rec_idx1))
        });
    } else {
        pairs.sort_unstable_by(|a, b| {
            (a.lib_id, a.tid1, a.pos1, a.orientation, a.tid2, a.pos2)
                .cmp(&(b.lib_id, b.tid1, b.pos1, b.orientation, b.tid2, b.pos2))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.rec_idx1.cmp(&b.rec_idx1))
        });
    }

    // Histogram of duplicate set sizes (matching Picard's set_size / all_sets / optical_sets / non_optical_sets)
    let mut hist_all: BTreeMap<usize, u64> = BTreeMap::new();
    let mut hist_opt: BTreeMap<usize, u64> = BTreeMap::new();
    let mut hist_non_opt: BTreeMap<usize, u64> = BTreeMap::new();

    // Mark duplicate pairs + optical duplicates
    let mut i = 0;
    while i < pairs.len() {
        let key = (
            pairs[i].lib_id,
            pairs[i].tid1,
            pairs[i].pos1,
            pairs[i].orientation,
            pairs[i].tid2,
            pairs[i].pos2,
        );
        let mut j = i + 1;
        while j < pairs.len()
            && (
                pairs[j].lib_id,
                pairs[j].tid1,
                pairs[j].pos1,
                pairs[j].orientation,
                pairs[j].tid2,
                pairs[j].pos2,
            ) == key
        {
            j += 1;
        }
        let set_size = j - i;

        if set_size > 1 {
            let group = &pairs[i..j];
            let lib_id = group[0].lib_id as usize;
            lib_metrics[lib_id].read_pair_duplicates += (set_size - 1) as i64;

            let opt_flags = if detect_optical && set_size <= max_opt_set {
                find_optical_duplicates(group, optical_dist)
            } else {
                vec![false; set_size]
            };

            let mut n_opt = 0usize;
            for k in 1..set_size {
                let st = if opt_flags[k] {
                    n_opt += 1;
                    DUP_SQ
                } else {
                    DUP_LB
                };
                dup_state[group[k].rec_idx1 as usize] = st;
                dup_state[group[k].rec_idx2 as usize] = st;
            }
            lib_metrics[lib_id].read_pair_optical_duplicates += n_opt as i64;
            if detect_optical {
                *hist_all.entry(set_size).or_insert(0) += 1;
                if n_opt > 0 {
                    *hist_opt.entry(n_opt + 1).or_insert(0) += 1;
                }
                let non_opt = set_size - n_opt;
                if non_opt > 0 {
                    *hist_non_opt.entry(non_opt).or_insert(0) += 1;
                }
            }
        } else {
            *hist_all.entry(1).or_insert(0) += 1;
            *hist_non_opt.entry(1).or_insert(0) += 1;
        }
        i = j;
    }

    // Parallel sort fragments by (lib_id, tid, pos5, is_reverse), paired before unpaired, highest score first
    if global.threads > 1 && frags.len() >= 2048 {
        frags.par_sort_unstable_by(|a, b| {
            (a.lib_id, a.tid, a.pos5, a.is_reverse)
                .cmp(&(b.lib_id, b.tid, b.pos5, b.is_reverse))
                .then_with(|| b.is_paired.cmp(&a.is_paired))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.rec_idx.cmp(&b.rec_idx))
        });
    } else {
        frags.sort_unstable_by(|a, b| {
            (a.lib_id, a.tid, a.pos5, a.is_reverse)
                .cmp(&(b.lib_id, b.tid, b.pos5, b.is_reverse))
                .then_with(|| b.is_paired.cmp(&a.is_paired))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.rec_idx.cmp(&b.rec_idx))
        });
    }

    // Mark fragment duplicates
    let mut i = 0;
    while i < frags.len() {
        let key = (frags[i].lib_id, frags[i].tid, frags[i].pos5, frags[i].is_reverse);
        let mut j = i + 1;
        while j < frags.len()
            && (frags[j].lib_id, frags[j].tid, frags[j].pos5, frags[j].is_reverse) == key
        {
            j += 1;
        }
        let has_pair = frags[i].is_paired;
        let start_dup = if has_pair { i } else { i + 1 };
        for k in start_dup..j {
            if !frags[k].is_paired {
                dup_state[frags[k].rec_idx as usize] = DUP_LB;
                lib_metrics[frags[k].lib_id as usize].unpaired_read_duplicates += 1;
            }
        }
        i = j;
    }

    // Queryname-sorted propagation: propagate primary dup state to all records in the same QNAME group
    if is_queryname {
        for &(gs, ge) in &qname_groups {
            let mut grp_state = DUP_NONE;
            for idx in gs..ge {
                let s = dup_state[idx as usize];
                if s != DUP_NONE {
                    grp_state = s;
                    break;
                }
            }
            if grp_state != DUP_NONE {
                for idx in gs..ge {
                    dup_state[idx as usize] = grp_state;
                }
            }
        }
    }

    // Prepare output header with @PG and optional @CO
    let cmd_str = crate::cli::format_deterministic_cmd("MarkDuplicates", raw_args);
    let pg_id = if !pg_base_id.eq_ignore_ascii_case("null") {
        Some(header.add_pg_record(pg_base_id, pg_name, pg_ver, &cmd_str))
    } else {
        None
    };
    for co in &comments {
        header.add_comment(co);
    }

    let is_coord_out = header
        .sort_order()
        .as_deref()
        .map(|s| s.eq_ignore_ascii_case("coordinate"))
        .unwrap_or(false);
    let create_index = global.create_index && is_coord_out;

    // Pass 2: Stream records, apply flags/DT/PG tags, write output
    let mut out = AlignmentOutput::create(
        &output_path,
        &header,
        global.compression_level,
        global.threads,
        create_index,
    )?;

    let pg_tag_bytes = if add_pg_tag {
        pg_id.as_deref().map(|s| s.as_bytes())
    } else {
        None
    };

    let mut global_idx: usize = 0;
    let bulk_bam = out.is_bam_without_index();
    for inp_path in &inputs {
        let mut reader = AlignmentInput::open(inp_path, global.threads)?;
        if global.threads > 1 {
            reader.for_each_batch(|slab, spans| {
                let batch_base = global_idx;
                let n = spans.len();
                global_idx += n;
                let dup_slice = &dup_state[batch_base..batch_base + n];
                let chunk_sz = (n / (global.threads * 2)).max(512);
                if bulk_bam {
                    let parts: Vec<Vec<u8>> = spans
                        .par_chunks(chunk_sz)
                        .enumerate()
                        .map(|(ci, span_chunk)| {
                            let c_off = ci * chunk_sz;
                            let mut out_slab = Vec::with_capacity(span_chunk.len() * 260);
                            for (k, &(s, e)) in span_chunk.iter().enumerate() {
                                let st = dup_slice[c_off + k];
                                if should_skip(st, remove_duplicates, remove_seq_duplicates) {
                                    continue;
                                }
                                let rec = BamRecRef::from_validated(&slab[s..e]);
                                let hdr_pos = out_slab.len();
                                out_slab.extend_from_slice(&[0u8; 4]);
                                rewrite_marked_record_append(
                                    rec,
                                    st,
                                    tagging_policy,
                                    clear_dt,
                                    pg_tag_bytes,
                                    &mut out_slab,
                                );
                                let rec_len = (out_slab.len() - hdr_pos - 4) as u32;
                                out_slab[hdr_pos..hdr_pos + 4]
                                    .copy_from_slice(&rec_len.to_le_bytes());
                            }
                            out_slab
                        })
                        .collect();
                    for ps in parts {
                        if !ps.is_empty() {
                            out.write_raw_bam_bytes(&ps)?;
                        }
                    }
                } else {
                    #[allow(clippy::type_complexity)]
                    let parts: Vec<(Vec<u8>, Vec<(usize, usize)>)> = spans
                        .par_chunks(chunk_sz)
                        .enumerate()
                        .map(|(ci, span_chunk)| {
                            let c_off = ci * chunk_sz;
                            let mut out_slab = Vec::with_capacity(span_chunk.len() * 256);
                            let mut out_spans = Vec::with_capacity(span_chunk.len());
                            for (k, &(s, e)) in span_chunk.iter().enumerate() {
                                let st = dup_slice[c_off + k];
                                if should_skip(st, remove_duplicates, remove_seq_duplicates) {
                                    continue;
                                }
                                let rec = BamRecRef::from_validated(&slab[s..e]);
                                let p = out_slab.len();
                                rewrite_marked_record_append(
                                    rec,
                                    st,
                                    tagging_policy,
                                    clear_dt,
                                    pg_tag_bytes,
                                    &mut out_slab,
                                );
                                out_spans.push((p, out_slab.len()));
                            }
                            (out_slab, out_spans)
                        })
                        .collect();
                    for (ps, psp) in parts {
                        for (s, e) in psp {
                            out.write_record(&ps[s..e])?;
                        }
                    }
                }
                Ok(())
            })?;
        } else {
            let mut tmp = Vec::with_capacity(512);
            reader.for_each_record(|rec| {
                let st = dup_state[global_idx];
                global_idx += 1;
                if should_skip(st, remove_duplicates, remove_seq_duplicates) {
                    return Ok(());
                }
                tmp.clear();
                rewrite_marked_record_append(rec, st, tagging_policy, clear_dt, pg_tag_bytes, &mut tmp);
                out.write_record(&tmp)
            })?;
        }
    }
    out.finish()?;

    // Write Picard DuplicationMetrics TSV
    write_dup_metrics(
        &metrics_path,
        &cmd_str,
        &lib_names,
        &lib_metrics,
        &hist_all,
        &hist_opt,
        &hist_non_opt,
    )?;

    Ok(())
}

#[inline]
fn should_skip(state: u8, remove_dups: bool, remove_seq_dups: bool) -> bool {
    (remove_dups && state != DUP_NONE) || (remove_seq_dups && state == DUP_SQ)
}

#[inline]
fn rewrite_marked_record_append(
    rec: BamRecRef<'_>,
    state: u8,
    policy: TaggingPolicy,
    clear_dt: bool,
    pg_tag: Option<&[u8]>,
    out: &mut Vec<u8>,
) {
    let base = out.len();
    let aux_off = rec.aux_offset();
    out.extend_from_slice(&rec.raw[..aux_off]);

    // Update 0x400 flag
    let mut flag = rec.flag();
    if state != DUP_NONE {
        flag |= BAM_FDUP;
    } else {
        flag &= !BAM_FDUP;
    }
    out[base + 14..base + 16].copy_from_slice(&flag.to_le_bytes());

    // Determine DT tag to emit
    let dt_val: Option<&[u8]> = match (policy, state) {
        (TaggingPolicy::All, DUP_LB) => Some(b"LB"),
        (TaggingPolicy::All, DUP_SQ) => Some(b"SQ"),
        (TaggingPolicy::OpticalOnly, DUP_SQ) => Some(b"SQ"),
        _ => None,
    };

    let mut remove: [[u8; 2]; 2] = [[0, 0]; 2];
    let mut n_rem = 0usize;
    if clear_dt || dt_val.is_some() {
        remove[n_rem] = *b"DT";
        n_rem += 1;
    }
    let need_pg = pg_tag.is_some() && rec.get_aux_z(b"PG").is_none();

    if n_rem == 0 {
        out.extend_from_slice(&rec.raw[aux_off..]);
    } else {
        copy_aux_filtering(&rec.raw[aux_off..], &remove[..n_rem], out);
    }
    if need_pg {
        append_aux_z(out, b"PG", pg_tag.unwrap());
    }
    if let Some(dt) = dt_val {
        append_aux_z(out, b"DT", dt);
    }
}

#[inline]
fn compute_read_score(rec: BamRecRef<'_>, strat: ScoringStrategy, lib_id: u16) -> u32 {
    match strat {
        ScoringStrategy::SumOfBaseQualities => {
            simd::sum_qual_ge15(rec.qual()).min(i16::MAX as u32)
        }
        ScoringStrategy::TotalMappedReferenceLength => rec.ref_len().max(0) as u32,
        ScoringStrategy::Random => {
            let mut h: u64 = 0xcbf29ce484222325 ^ (lib_id as u64);
            for &b in rec.qname() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            (h as u32) & 0x7FFF_FFFF
        }
    }
}

/// Fast zero-regex parser for Picard's default `READ_NAME_REGEX`:
/// captures the last 3 `:`-separated integer fields `(tile, x, y)`.
#[inline]
pub fn parse_illumina_coords(qname: &[u8]) -> Option<(i32, i32, i32)> {
    // Scan backward for the last 3 colons
    let mut colons = [0usize; 3];
    let mut found = 0usize;
    for i in (0..qname.len()).rev() {
        if qname[i] == b':' {
            colons[found] = i;
            found += 1;
            if found == 3 {
                break;
            }
        }
    }
    if found < 3 {
        return None;
    }
    let tile = parse_ascii_i32(&qname[colons[2] + 1..colons[1]])?;
    let x = parse_ascii_i32(&qname[colons[1] + 1..colons[0]])?;
    let y = parse_ascii_i32(&qname[colons[0] + 1..])?;
    Some((tile, x, y))
}

#[inline]
fn parse_ascii_i32(b: &[u8]) -> Option<i32> {
    if b.is_empty() {
        return None;
    }
    let mut v: i64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as i64;
        if v > i32::MAX as i64 {
            return None;
        }
    }
    Some(v as i32)
}

/// Picard `OpticalDuplicateFinder`: within a duplicate set sorted best-first (index 0 = kept winner),
/// returns a boolean vector marking which members are optical duplicates (`SQ`).
/// Two members are linked iff they share `(rg_id, tile)` (with `tile >= 0`) and
/// `|x1 - x2| <= dist && |y1 - y2| <= dist`.
fn find_optical_duplicates(group: &[PairEnd], dist: i32) -> Vec<bool> {
    let n = group.len();
    let mut is_opt = vec![false; n];
    if n <= 1 || dist < 0 {
        return is_opt;
    }

    // Sort member indices by (rg_id, tile, x, y) for O(n log n) sweep-line!
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&k| (group[k].rg_id, group[k].tile, group[k].x, group[k].y));

    // Union-Find over `0..n`
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    fn union(p: &mut [usize], a: usize, b: usize) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            // Always keep the smaller index (higher score / winner=0) as root!
            if ra < rb {
                p[rb] = ra;
            } else {
                p[ra] = rb;
            }
        }
    }

    for a_pos in 0..n {
        let a = order[a_pos];
        let ga = group[a];
        if ga.tile < 0 {
            continue;
        }
        for &b in order.iter().take(n).skip(a_pos + 1) {
            let gb = group[b];
            if gb.rg_id != ga.rg_id || gb.tile != ga.tile {
                break;
            }
            if gb.x - ga.x > dist {
                break;
            }
            if (gb.y - ga.y).abs() <= dist {
                union(&mut parent, a, b);
            }
        }
    }

    // In each connected component, its root (lowest index in `group`) is the non-optical representative,
    // and every other member of that component is an optical duplicate!
    for (k, flag) in is_opt.iter_mut().enumerate().take(n).skip(1) {
        if find(&mut parent, k) != k {
            *flag = true;
        }
    }
    is_opt
}

fn write_dup_metrics(
    path: &str,
    cmd_str: &str,
    lib_names: &[String],
    lib_metrics: &[LibMetrics],
    hist_all: &BTreeMap<usize, u64>,
    hist_opt: &BTreeMap<usize, u64>,
    hist_non_opt: &BTreeMap<usize, u64>,
) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    write_picard_metrics_header(&mut w, cmd_str, "picard.sam.DuplicationMetrics")?;
    writeln!(
        w,
        "LIBRARY\tUNPAIRED_READS_EXAMINED\tREAD_PAIRS_EXAMINED\tSECONDARY_OR_SUPPLEMENTARY_RDS\tUNMAPPED_READS\tUNPAIRED_READ_DUPLICATES\tREAD_PAIR_DUPLICATES\tREAD_PAIR_OPTICAL_DUPLICATES\tPERCENT_DUPLICATION\tESTIMATED_LIBRARY_SIZE"
    )?;

    let mut ordered: Vec<(String, &LibMetrics)> = lib_names
        .iter()
        .enumerate()
        .filter_map(|(i, name)| lib_metrics.get(i).map(|m| (name.clone(), m)))
        .filter(|(_, m)| {
            m.unpaired_reads_examined
                + m.read_pairs_examined
                + m.secondary_or_supplementary_rds
                + m.unmapped_reads
                > 0
        })
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, m) in ordered {
        let total_reads = m.unpaired_reads_examined + 2 * m.read_pairs_examined;
        let dup_reads = m.unpaired_read_duplicates + 2 * m.read_pair_duplicates;
        let pct_dup = if total_reads > 0 {
            dup_reads as f64 / total_reads as f64
        } else {
            0.0
        };
        let est = estimate_library_size(
            m.read_pairs_examined - m.read_pair_optical_duplicates,
            m.read_pairs_examined - m.read_pair_duplicates,
        );
        let est_str = est.map(|v| v.to_string()).unwrap_or_default();
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            name,
            m.unpaired_reads_examined,
            m.read_pairs_examined,
            m.secondary_or_supplementary_rds,
            m.unmapped_reads,
            m.unpaired_read_duplicates,
            m.read_pair_duplicates,
            m.read_pair_optical_duplicates,
            format_picard_float(pct_dup),
            est_str
        )?;
    }

    if !hist_all.is_empty() {
        let has_opt = !hist_opt.is_empty();
        writeln!(w)?;
        writeln!(w, "## HISTOGRAM\tjava.lang.Double")?;
        if has_opt {
            writeln!(w, "set_size\tall_sets\toptical_sets\tnon_optical_sets")?;
        } else {
            writeln!(w, "set_size\tall_sets\tnon_optical_sets")?;
        }
        let mut keys: Vec<usize> = hist_all
            .keys()
            .chain(hist_opt.keys())
            .chain(hist_non_opt.keys())
            .copied()
            .collect();
        keys.sort_unstable();
        keys.dedup();
        for k in keys {
            let a = *hist_all.get(&k).unwrap_or(&0);
            let o = *hist_opt.get(&k).unwrap_or(&0);
            let no = *hist_non_opt.get(&k).unwrap_or(&0);
            if has_opt {
                writeln!(w, "{:.1}\t{}\t{}\t{}", k as f64, a, o, no)?;
            } else {
                writeln!(w, "{:.1}\t{}\t{}", k as f64, a, no)?;
            }
        }
    }
    w.flush()
}
