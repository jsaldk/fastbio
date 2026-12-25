use std::io;

use rayon::prelude::*;

use crate::bam::{append_aux_z, copy_aux_filtering, BamRecRef};
use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput, AlignmentOutput};
use crate::sort_util::{update_header_sort_order, RecordSorter, SortOrder};

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(
        raw_args,
        &[
            ("ID", "RGID"),
            ("LB", "RGLB"),
            ("PL", "RGPL"),
            ("PU", "RGPU"),
            ("SM", "RGSM"),
            ("CN", "RGCN"),
            ("DS", "RGDS"),
            ("DT", "RGDT"),
            ("PI", "RGPI"),
            ("PM", "RGPM"),
            ("FO", "RGFO"),
            ("KS", "RGKS"),
        ],
    )?;
    if args.help {
        println!(
            "USAGE: AddOrReplaceReadGroups INPUT=<in.bam> OUTPUT=<out.bam> RGLB=<lb> RGPL=<pl> RGPU=<pu> RGSM=<sm> [RGID=1] [SORT_ORDER=...] [CREATE_INDEX=true]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let input_path = args.require_str("INPUT")?;
    let output_path = args.require_str("OUTPUT")?;
    let rgid = args.get_str("RGID").unwrap_or("1").to_string();
    let rglb = args.require_str("RGLB")?;
    let rgpl = args.require_str("RGPL")?;
    let rgpu = args.require_str("RGPU")?;
    let rgsm = args.require_str("RGSM")?;

    let mut rg_line = format!(
        "@RG\tID:{}\tLB:{}\tPL:{}\tSM:{}\tPU:{}",
        rgid, rglb, rgpl, rgsm, rgpu
    );
    for (arg_key, sam_tag) in [
        ("RGCN", "CN"),
        ("RGDS", "DS"),
        ("RGDT", "DT"),
        ("RGFO", "FO"),
        ("RGKS", "KS"),
        ("RGPI", "PI"),
        ("RGPM", "PM"),
    ] {
        if let Some(val) = args.get_str(arg_key) {
            if !val.eq_ignore_ascii_case("null") {
                rg_line.push('\t');
                rg_line.push_str(sam_tag);
                rg_line.push(':');
                rg_line.push_str(val);
            }
        }
    }

    let req_sort = match args.get_str("SORT_ORDER") {
        Some(s) if !s.eq_ignore_ascii_case("null") => Some(SortOrder::parse(s)?),
        _ => None,
    };

    let mut input = AlignmentInput::open(&input_path, global.threads)?;
    let mut header = input.header().clone();
    header.replace_read_groups(&rg_line);

    let current_so = header.sort_order();
    let need_sort = if let Some(so) = req_sort {
        update_header_sort_order(&mut header, so);
        so != SortOrder::Unsorted
            && current_so
                .as_deref()
                .map(|c| !c.eq_ignore_ascii_case(so.as_str()))
                .unwrap_or(true)
    } else {
        false
    };

    let is_coord_out = header
        .sort_order()
        .as_deref()
        .map(|s| s.eq_ignore_ascii_case("coordinate"))
        .unwrap_or(false);
    let create_index = global.create_index && is_coord_out;
    let rgid_bytes = rgid.as_bytes();

    if need_sort {
        let so = req_sort.unwrap();
        let mut sorter = RecordSorter::new(
            so,
            global.max_records_in_ram,
            global.threads,
            global.tmp_dir.as_deref(),
        )?;
        let mut tmp = Vec::with_capacity(512);
        input.for_each_record(|rec| {
            rewrite_rg_record(rec, rgid_bytes, &mut tmp);
            sorter.push(&tmp)
        })?;
        let mut out = AlignmentOutput::create(
            &output_path,
            &header,
            global.compression_level,
            global.threads,
            create_index,
        )?;
        sorter.drain_sorted(|rec| out.write_record(rec))?;
        return out.finish();
    }

    let mut out = AlignmentOutput::create(
        &output_path,
        &header,
        global.compression_level,
        global.threads,
        create_index,
    )?;

    let bulk_bam = out.is_bam_without_index();
    if global.threads > 1 {
        input.for_each_batch(|slab, spans| {
            let chunk_size = (spans.len() / (global.threads * 2)).max(512);
            if bulk_bam {
                let parts: Vec<Vec<u8>> = spans
                    .par_chunks(chunk_size)
                    .map(|chunk| {
                        let mut out_slab = Vec::with_capacity(chunk.len() * 260);
                        for &(s, e) in chunk {
                            let rec = BamRecRef::from_validated(&slab[s..e]);
                            let hdr_pos = out_slab.len();
                            out_slab.extend_from_slice(&[0u8; 4]);
                            rewrite_rg_record_append(rec, rgid_bytes, &mut out_slab);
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
                    .par_chunks(chunk_size)
                    .map(|chunk| {
                        let mut out_slab = Vec::with_capacity(chunk.len() * 256);
                        let mut out_spans = Vec::with_capacity(chunk.len());
                        for &(s, e) in chunk {
                            let rec = BamRecRef::from_validated(&slab[s..e]);
                            let p = out_slab.len();
                            rewrite_rg_record_append(rec, rgid_bytes, &mut out_slab);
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
        input.for_each_record(|rec| {
            tmp.clear();
            rewrite_rg_record_append(rec, rgid_bytes, &mut tmp);
            out.write_record(&tmp)
        })?;
    }

    out.finish()
}

#[inline]
fn rewrite_rg_record(rec: BamRecRef<'_>, rgid: &[u8], out: &mut Vec<u8>) {
    out.clear();
    rewrite_rg_record_append(rec, rgid, out);
}

#[inline]
fn rewrite_rg_record_append(rec: BamRecRef<'_>, rgid: &[u8], out: &mut Vec<u8>) {
    let aux_off = rec.aux_offset();
    out.extend_from_slice(&rec.raw[..aux_off]);
    copy_aux_filtering(&rec.raw[aux_off..], &[*b"RG"], out);
    append_aux_z(out, b"RG", rgid);
}
