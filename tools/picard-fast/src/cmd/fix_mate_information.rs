use std::fs;
use std::io;
use std::path::PathBuf;

use crate::bam::{
    append_aux_int, append_aux_z, copy_aux_filtering, reg2bin, BamRecRef, BAM_FMREVERSE,
    BAM_FMUNMAP, BAM_FPAIRED, BAM_FPROPER_PAIR, BAM_FREAD1, BAM_FREAD2, BAM_FREVERSE,
    BAM_FSECONDARY, BAM_FSUPPLEMENTARY, BAM_FUNMAP,
};
use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput, AlignmentOutput};
use crate::sort_util::{update_header_sort_order, RecordSorter, SortOrder};

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(raw_args, &[("MC", "ADD_MATE_CIGAR")])?;
    if args.help {
        println!(
            "USAGE: FixMateInformation INPUT=<in.bam> [OUTPUT=<out.bam>] [SORT_ORDER=coordinate|queryname|unsorted] [ADD_MATE_CIGAR=true] [CREATE_INDEX=true]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let inputs = args.require_all("INPUT")?;
    let add_mc = args.get_bool("ADD_MATE_CIGAR", true)?;
    let req_sort = match args.get_str("SORT_ORDER") {
        Some(s) if !s.eq_ignore_ascii_case("null") => Some(SortOrder::parse(s)?),
        _ => None,
    };

    let (output_path, inplace_target) = match args.get_str("OUTPUT") {
        Some(o) => (PathBuf::from(o), None),
        None => {
            let orig = PathBuf::from(&inputs[0]);
            let tmp = orig.with_extension("fixmate.tmp.bam");
            (tmp, Some(orig))
        }
    };

    let mut first_opt = Some(AlignmentInput::open(&inputs[0], global.threads)?);
    let mut header = first_opt.as_ref().unwrap().header().clone();
    let in_so_str = header.sort_order().unwrap_or_else(|| "coordinate".to_string());
    let target_so = match req_sort {
        Some(so) => so,
        None => SortOrder::parse(&in_so_str).unwrap_or(SortOrder::Coordinate),
    };
    let input_is_qname = inputs.len() == 1 && in_so_str.eq_ignore_ascii_case("queryname");
    update_header_sort_order(&mut header, target_so);

    let create_index = global.create_index && target_so == SortOrder::Coordinate;

    let mut qsorter = if !input_is_qname {
        let mut s = RecordSorter::new(
            SortOrder::Queryname,
            global.max_records_in_ram,
            global.threads,
            global.tmp_dir.as_deref(),
        )?;
        for (idx, p) in inputs.iter().enumerate() {
            let mut r = if idx == 0 {
                first_opt.take().unwrap()
            } else {
                AlignmentInput::open(p, global.threads)?
            };
            r.for_each_record(|rec| s.push(rec.raw))?;
        }
        Some(s)
    } else {
        None
    };

    let mut out_sorter = if target_so != SortOrder::Queryname && target_so != SortOrder::Unsorted {
        Some(RecordSorter::new(
            target_so,
            global.max_records_in_ram,
            global.threads,
            global.tmp_dir.as_deref(),
        )?)
    } else {
        None
    };

    let mut direct_out = if out_sorter.is_none() {
        Some(AlignmentOutput::create(
            &output_path,
            &header,
            global.compression_level,
            global.threads,
            create_index,
        )?)
    } else {
        None
    };

    let mut group: Vec<Vec<u8>> = Vec::with_capacity(8);
    let mut cur_qname: Vec<u8> = Vec::new();
    let mut fixed_group: Vec<Vec<u8>> = Vec::with_capacity(8);

    let flush_group = |grp: &mut Vec<Vec<u8>>,
                           fixed: &mut Vec<Vec<u8>>,
                           out_s: &mut Option<RecordSorter>,
                           dir_o: &mut Option<AlignmentOutput>|
     -> io::Result<()> {
        if grp.is_empty() {
            return Ok(());
        }
        fix_qname_group(grp, add_mc, fixed);
        for rec in fixed.iter() {
            if let Some(ref mut s) = out_s {
                s.push(rec)?;
            } else if let Some(ref mut o) = dir_o {
                o.write_record(rec)?;
            }
        }
        grp.clear();
        fixed.clear();
        Ok(())
    };

    if let Some(qs) = qsorter.take() {
        qs.drain_sorted(|raw| {
            let qn = BamRecRef::from_validated(raw).qname();
            if !group.is_empty() && qn != cur_qname.as_slice() {
                flush_group(&mut group, &mut fixed_group, &mut out_sorter, &mut direct_out)?;
            }
            if group.is_empty() {
                cur_qname.clear();
                cur_qname.extend_from_slice(qn);
            }
            group.push(raw.to_vec());
            Ok(())
        })?;
    } else {
        let mut r = first_opt.take().unwrap();
        r.for_each_record(|rec| {
            let qn = rec.qname();
            if !group.is_empty() && qn != cur_qname.as_slice() {
                flush_group(&mut group, &mut fixed_group, &mut out_sorter, &mut direct_out)?;
            }
            if group.is_empty() {
                cur_qname.clear();
                cur_qname.extend_from_slice(qn);
            }
            group.push(rec.raw.to_vec());
            Ok(())
        })?;
    }
    flush_group(&mut group, &mut fixed_group, &mut out_sorter, &mut direct_out)?;

    if let Some(os) = out_sorter {
        let mut out = AlignmentOutput::create(
            &output_path,
            &header,
            global.compression_level,
            global.threads,
            create_index,
        )?;
        os.drain_sorted(|rec| out.write_record(rec))?;
        out.finish()?;
    } else if let Some(o) = direct_out {
        o.finish()?;
    }

    if let Some(orig) = inplace_target {
        let backup = orig.with_extension("bam.old");
        fs::rename(&orig, &backup)?;
        fs::rename(&output_path, &orig)?;
    }
    Ok(())
}

fn fix_qname_group(group: &[Vec<u8>], add_mc: bool, out: &mut Vec<Vec<u8>>) {
    let mut r1_idx: Option<usize> = None;
    let mut r2_idx: Option<usize> = None;

    for (i, raw) in group.iter().enumerate() {
        let r = BamRecRef::from_validated(raw);
        let f = r.flag();
        if (f & BAM_FPAIRED) == 0 || (f & (BAM_FSECONDARY | BAM_FSUPPLEMENTARY)) != 0 {
            continue;
        }
        if (f & BAM_FREAD1) != 0 && r1_idx.is_none() {
            r1_idx = Some(i);
        } else if (f & BAM_FREAD2) != 0 && r2_idx.is_none() {
            r2_idx = Some(i);
        }
    }

    // Clone all records first so we can mutate primary pair + supplementary cleanly
    out.clear();
    out.extend(group.iter().cloned());

    if let (Some(i1), Some(i2)) = (r1_idx, r2_idx) {
        let (r1_fixed, r2_fixed) = fix_primary_pair(&group[i1], &group[i2], add_mc);
        out[i1] = r1_fixed;
        out[i2] = r2_fixed;

        // Fix supplementary records to point to their primary mate
        for (i, raw) in group.iter().enumerate() {
            let r = BamRecRef::from_validated(raw);
            let f = r.flag();
            if (f & BAM_FSUPPLEMENTARY) != 0 && (f & BAM_FSECONDARY) == 0 && (f & BAM_FPAIRED) != 0
            {
                let mate_raw = if (f & BAM_FREAD1) != 0 {
                    &out[i2]
                } else {
                    &out[i1]
                };
                out[i] = fix_supplementary(raw, mate_raw, add_mc);
            }
        }
    }
}

fn fix_primary_pair(raw1: &[u8], raw2: &[u8], add_mc: bool) -> (Vec<u8>, Vec<u8>) {
    let r1 = BamRecRef::from_validated(raw1);
    let r2 = BamRecRef::from_validated(raw2);

    let f1 = r1.flag();
    let f2 = r2.flag();
    let unmap1 = (f1 & BAM_FUNMAP) != 0;
    let unmap2 = (f2 & BAM_FUNMAP) != 0;

    let (tid1, pos1, bin1, tid2, pos2, bin2) = match (unmap1, unmap2) {
        (true, true) => (-1, -1, reg2bin(-1, 0), -1, -1, reg2bin(-1, 0)),
        (true, false) => {
            let t = r2.tid();
            let p = r2.pos();
            (t, p, reg2bin(p, p + 1), t, p, r2.bin())
        }
        (false, true) => {
            let t = r1.tid();
            let p = r1.pos();
            (t, p, r1.bin(), t, p, reg2bin(p, p + 1))
        }
        (false, false) => (r1.tid(), r1.pos(), r1.bin(), r2.tid(), r2.pos(), r2.bin()),
    };

    let mut nf1 = f1 & !(BAM_FMUNMAP | BAM_FMREVERSE);
    let mut nf2 = f2 & !(BAM_FMUNMAP | BAM_FMREVERSE);
    if unmap2 {
        nf1 |= BAM_FMUNMAP;
        nf1 &= !BAM_FPROPER_PAIR;
    }
    if unmap1 {
        nf2 |= BAM_FMUNMAP;
        nf2 &= !BAM_FPROPER_PAIR;
    }
    if (f2 & BAM_FREVERSE) != 0 {
        nf1 |= BAM_FMREVERSE;
    }
    if (f1 & BAM_FREVERSE) != 0 {
        nf2 |= BAM_FMREVERSE;
    }
    if tid1 != tid2 {
        nf1 &= !BAM_FPROPER_PAIR;
        nf2 &= !BAM_FPROPER_PAIR;
    }

    let (tlen1, tlen2) = if !unmap1 && !unmap2 && tid1 >= 0 && tid1 == tid2 {
        let t = compute_picard_tlen(r1, r2);
        (t, -t)
    } else {
        (0, 0)
    };

    let mut mc1 = Vec::new();
    let mut mc2 = Vec::new();
    if add_mc && !unmap2 && r2.n_cigar_op() > 0 {
        r2.format_cigar(&mut mc1);
    }
    if add_mc && !unmap1 && r1.n_cigar_op() > 0 {
        r1.format_cigar(&mut mc2);
    }
    let mq1 = if !unmap2 { Some(r2.mapq() as i32) } else { None };
    let mq2 = if !unmap1 { Some(r1.mapq() as i32) } else { None };

    let out1 = rebuild_record_with_mate(
        r1,
        tid1,
        pos1,
        bin1,
        nf1,
        tid2,
        pos2,
        tlen1,
        if mc1.is_empty() { None } else { Some(&mc1) },
        mq1,
    );
    let out2 = rebuild_record_with_mate(
        r2,
        tid2,
        pos2,
        bin2,
        nf2,
        tid1,
        pos1,
        tlen2,
        if mc2.is_empty() { None } else { Some(&mc2) },
        mq2,
    );
    (out1, out2)
}

fn fix_supplementary(supp_raw: &[u8], mate_raw: &[u8], add_mc: bool) -> Vec<u8> {
    let rs = BamRecRef::from_validated(supp_raw);
    let rm = BamRecRef::from_validated(mate_raw);
    let unmap_s = rs.is_unmapped();
    let unmap_m = rm.is_unmapped();

    let mut nf = rs.flag() & !(BAM_FMUNMAP | BAM_FMREVERSE);
    if unmap_m {
        nf |= BAM_FMUNMAP;
        nf &= !BAM_FPROPER_PAIR;
    }
    if rm.is_reverse() {
        nf |= BAM_FMREVERSE;
    }
    let mtid = rm.tid();
    let mpos = rm.pos();

    let tlen = if !unmap_s && !unmap_m {
        if rm.tlen() != 0 {
            -rm.tlen()
        } else if rs.tid() >= 0 && rs.tid() == mtid {
            compute_picard_tlen(rs, rm)
        } else {
            0
        }
    } else {
        0
    };

    let mut mc = Vec::new();
    if add_mc && !unmap_m && rm.n_cigar_op() > 0 {
        rm.format_cigar(&mut mc);
    }

    rebuild_record_with_mate(
        rs,
        rs.tid(),
        rs.pos(),
        rs.bin(),
        nf,
        mtid,
        mpos,
        tlen,
        if mc.is_empty() { None } else { Some(&mc) },
        None,
    )
}

/// Picard/htsjdk `SamPairUtil.computeInsertSize(first, second)` (1-based aligned 5' ends).
#[inline]
fn compute_picard_tlen(r1: BamRecRef<'_>, r2: BamRecRef<'_>) -> i32 {
    let p1 = if r1.is_reverse() {
        r1.alignment_end_1based()
    } else {
        r1.pos() + 1
    };
    let p2 = if r2.is_reverse() {
        r2.alignment_end_1based()
    } else {
        r2.pos() + 1
    };
    if p2 >= p1 {
        p2 - p1 + 1
    } else {
        p2 - p1 - 1
    }
}

#[allow(clippy::too_many_arguments)]
fn rebuild_record_with_mate(
    rec: BamRecRef<'_>,
    tid: i32,
    pos: i32,
    bin: u16,
    flag: u16,
    mtid: i32,
    mpos: i32,
    tlen: i32,
    mc: Option<&[u8]>,
    mq: Option<i32>,
) -> Vec<u8> {
    let aux_off = rec.aux_offset();
    let mut out = Vec::with_capacity(rec.raw.len() + 24);
    out.extend_from_slice(&rec.raw[..aux_off]);
    out[0..4].copy_from_slice(&tid.to_le_bytes());
    out[4..8].copy_from_slice(&pos.to_le_bytes());
    out[10..12].copy_from_slice(&bin.to_le_bytes());
    out[14..16].copy_from_slice(&flag.to_le_bytes());
    out[20..24].copy_from_slice(&mtid.to_le_bytes());
    out[24..28].copy_from_slice(&mpos.to_le_bytes());
    out[28..32].copy_from_slice(&tlen.to_le_bytes());

    copy_aux_filtering(&rec.raw[aux_off..], &[*b"MC", *b"MQ"], &mut out);
    if let Some(mc_bytes) = mc {
        append_aux_z(&mut out, b"MC", mc_bytes);
    }
    if let Some(mq_val) = mq {
        append_aux_int(&mut out, b"MQ", mq_val);
    }
    out
}
