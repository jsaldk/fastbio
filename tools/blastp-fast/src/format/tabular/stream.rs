//! Opt-in CPU standard tabular writer. Search, traceback and ranking stay unchanged.
use super::{fmt_e, score_strings, seqid_list_string, Field, IdKind, SubjectInfo, Tabular, TabularContext};
use crate::types::{EditOp, Hsp, Query, QueryResult};
use std::io::Write;

#[inline]
fn equal_bytes(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    #[cfg(all(feature = "stream-avx2", target_arch = "x86_64"))]
    if a.len() >= 32 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
        // SAFETY: both slices have the same length and the CPU supports both instructions.
        return unsafe { count_avx2(a, b) };
    }
    a.iter().zip(b).map(|(x, y)| (x == y) as usize).sum()
}

#[cfg(all(feature = "stream-avx2", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn count_avx2(a: &[u8], b: &[u8]) -> usize {
    let end = a.len() & !31;
    let mut total = 0usize;
    if end != 0 {
        // SAFETY: end is a positive multiple of 32 within both slices. The last
        // unaligned vector starts exactly 32 bytes before end. Never read a sentinel.
        unsafe {
            std::arch::asm!(
                "2:",
                "vmovdqu ymm0, ymmword ptr [{a} + {i}]",
                "vpcmpeqb ymm0, ymm0, ymmword ptr [{b} + {i}]",
                "vpmovmskb {mask:e}, ymm0",
                "popcnt {mask:e}, {mask:e}",
                "add {total}, {mask}",
                "add {i}, 32",
                "cmp {i}, {end}",
                "jb 2b",
                a = in(reg) a.as_ptr(), b = in(reg) b.as_ptr(),
                end = in(reg) end, i = inout(reg) 0usize => _,
                total = inout(reg) total, mask = out(reg) _,
                out("ymm0") _, options(nostack, readonly)
            );
        }
    }
    total + a[end..].iter().zip(&b[end..]).map(|(x, y)| (x == y) as usize).sum::<usize>()
}

// NCBIstdaa maps every code to a distinct display byte. Zero is the gap
// character, including when a literal zero occurs opposite a script gap.
fn counts(h: &Hsp, query: &[u8], subject: &[u8]) -> (i32, i32, i32, i32) {
    let mut q = h.query.offset as usize;
    let mut s = h.subject.offset as usize;
    let ungapped = [(EditOp::Sub, h.query.end - h.query.offset)];
    let ops = h.gap_info.as_ref().map_or(&ungapped[..], |g| g.ops.as_slice());
    let (mut length, mut gaps, mut opens, mut identical) = (0, 0, 0, 0);
    let mut last = None;
    for &(op, n) in ops {
        if n <= 0 {
            continue;
        }
        let width = n as usize;
        length += n;
        if op != EditOp::Sub {
            gaps += n;
            if last != Some(op) {
                opens += 1;
            }
        }
        last = Some(op);
        match op {
            EditOp::Sub => {
                identical += equal_bytes(&query[q..q + width], &subject[s..s + width]) as i32;
                q += width;
                s += width;
            }
            EditOp::Ins => {
                identical += query[q..q + width].iter().filter(|&&c| c == 0).count() as i32;
                q += width;
            }
            EditOp::Del => {
                identical += subject[s..s + width].iter().filter(|&&c| c == 0).count() as i32;
                s += width;
            }
        }
    }
    assert_eq!((q, s), (h.query.end as usize, h.subject.end as usize));
    (length, gaps, opens, identical)
}

impl Tabular {
    pub(crate) fn can_stream(&self) -> bool {
        use Field::*;
        matches!(self.fields.as_slice(),
            [QueryAccessionVersion | QuerySeqId, SubjAccessionVersion | SubjectSeqId,
             PercentIdentical, AlignmentLength, Mismatches, GapOpenings,
             QueryStart, QueryEnd, SubjectStart, SubjectEnd, Evalue, BitScore])
    }

    pub(crate) fn stream_query(
        &self, dst: &mut dyn Write, row: &mut Vec<u8>, ctx: &TabularContext,
        query: &Query, result: &QueryResult,
    ) -> Result<(), String> {
        debug_assert!(self.can_stream());
        if self.commented {
            row.clear();
            self.write_header(row, ctx, query, result);
            dst.write_all(row).map_err(|e| format!("write: {e}"))?;
        }
        let kind = if self.fields[1] == Field::SubjectSeqId { IdKind::Full } else { IdKind::AccVer };
        let sep = &self.delimiter;
        for hl in result.hits.iter().take(ctx.hitlist_size) {
            let dl = ctx.subjects.defline(hl.oid)?;
            let info = SubjectInfo::new(&dl, dl.set.is_some());
            let sid = seqid_list_string(&info.ids, kind);
            let subj = ctx.subjects.seq(hl.oid);
            for h in &hl.hsps {
                let (len, gaps, opens, same) = counts(h, &query.seq, subj);
                let pct = if len > 0 { same as f64 / len as f64 * 100.0 } else { 0.0 };
                let (mut ev, bits) = score_strings(h.evalue, h.bit_score);
                if h.evalue >= 1.0e-180 && h.evalue < 0.0009 {
                    ev = fmt_e(h.evalue, 2);
                }
                row.clear();
                row.extend_from_slice(query.id.as_bytes());
                row.extend_from_slice(sep);
                row.extend_from_slice(&sid);
                row.extend_from_slice(sep);
                write!(row, "{pct:.3}").expect("Vec write");
                for v in [len, len - same - gaps, opens, h.query.offset + 1,
                          h.query.end, h.subject.offset + 1, h.subject.end] {
                    row.extend_from_slice(sep);
                    write!(row, "{v}").expect("Vec write");
                }
                row.extend_from_slice(sep);
                row.extend_from_slice(ev.as_bytes());
                row.extend_from_slice(sep);
                row.extend_from_slice(bits.as_bytes());
                row.push(b'\n');
                dst.write_all(row).map_err(|e| format!("write: {e}"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::SubjectSet;
    use crate::format::{parse_outfmt, DisplayMatrix};
    use crate::types::{EditScript, HspList, Seg};

    #[test]
    fn exact_tails_and_unaligned_loads() {
        let a: Vec<_> = (0..640).map(|i| (i % 28) as u8).collect();
        let mut b = a.clone();
        for i in (0..b.len()).step_by(7) {
            b[i] ^= 1;
        }
        for start in 0..32 {
            for n in 0..=513 {
                let x = &a[start..start + n];
                let y = &b[start..start + n];
                let want = (0..n).filter(|&j| x[j] == y[j]).count();
                assert_eq!(equal_bytes(x, y), want);
                assert_eq!(equal_bytes(x, x), n);
            }
        }
    }

    #[test]
    fn differential_scripts() {
        use EditOp::*;
        let mut seed = 20261228u32;
        let mut draw = |bound: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed % bound
        };
        let q: Vec<u8> = (0..4096).map(|_| draw(28) as u8).collect();
        let s: Vec<u8> = q.iter().map(|&x| if draw(5) == 0 { draw(28) as u8 } else { x }).collect();
        for _ in 0..20000 {
            let i = draw(32) as i32;
            let j = if draw(2) != 0 { i } else { draw(32) as i32 };
            let mut script = EditScript::default();
            let (mut qe, mut se) = (i, j);
            for _ in 0..1 + draw(15) {
                let op = [Sub, Sub, Sub, Ins, Del][draw(5) as usize];
                let n = [-1, 0, 1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, draw(200) as i32][draw(14) as usize];
                if op != Del { qe += n.max(0); }
                if op != Ins { se += n.max(0); }
                script.ops.push((op, n));
            }
            let h = Hsp {
                query: Seg { offset: i, end: qe, ..Seg::default() },
                subject: Seg { offset: j, end: se, ..Seg::default() },
                gap_info: Some(script), ..Hsp::default()
            };
            let rows = crate::format::AlnRows::new(&h, &q, &s);
            let (length, gaps, opens) = rows.lengths();
            let equal = rows.query.iter().zip(&rows.subject).filter(|(a, b)| a == b).count();
            assert_eq!(counts(&h, &q, &s), (length, gaps, opens, equal as i32));
        }
    }

    #[test]
    fn same_bytes_as_existing_writer() {
        use EditOp::*;
        let query = Query {
            id: "q_1".into(), title: "q_1 sample".into(),
            seq: (0..300).map(|i| (i % 28) as u8).collect(),
        };
        let mut target = query.clone();
        target.title = "s_2 test".into();
        target.seq[34] = 0;
        target.seq[90] = 12;
        let db = SubjectSet::new("example", vec![target]);
        let matrix = DisplayMatrix::new(|_, _| 1);
        let ctx = TabularContext {
            subjects: &db, matrix: &matrix, hitlist_size: 1, program_version: "test",
        };
        let mut hl = HspList::default();
        for n in [1, 31, 32, 33, 63, 64, 65, 99] {
            for ev in [0.0, 1e-181, 1e-180, 0.00089, 0.0009, 3.0] {
                let mut h = Hsp {
                    query: Seg { offset: 1, end: n+1, ..Seg::default() },
                    subject: Seg { offset: 1, end: n+1, ..Seg::default() },
                    bit_score: 78.9, evalue: ev, ..Hsp::default()
                };
                hl.hsps.push(h.clone());
                h.gap_info = Some(EditScript {
                    ops: vec![(Sub, n), (Ins, 1), (Del, 0), (Ins, 2),
                              (Del, 1), (Del, 2), (Sub, -1), (Sub, n)],
                });
                h.query.end = n*2+4;
                h.subject.end = n*2+4;
                hl.hsps.push(h);
            }
        }
        let result = QueryResult { hits: vec![hl], ..QueryResult::default() };
        for fmt in ["6", "7", "10",
                    "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore"] {
            let mut tab = Tabular::new(&parse_outfmt(fmt).unwrap()).unwrap();
            assert!(tab.can_stream());
            for sep in [tab.delimiter.clone(), b"::".to_vec()] {
                tab.delimiter = sep;
                for r in [&result, &QueryResult::default()] {
                    let mut old = Vec::new();
                    let mut new = Vec::new();
                    tab.write_query(&mut old, &ctx, &query, r).unwrap();
                    tab.stream_query(&mut new, &mut Vec::new(), &ctx, &query, r).unwrap();
                    assert_eq!(new, old);
                }
            }
        }
        let custom = Tabular::new(&parse_outfmt("6 qseqid btop qseq").unwrap()).unwrap();
        assert!(!custom.can_stream());
        let tab = Tabular::new(&parse_outfmt("6").unwrap()).unwrap();
        let mut full = &mut [0u8; 1][..];
        assert!(tab.stream_query(&mut full, &mut Vec::new(), &ctx, &query, &result).is_err());
    }
}
