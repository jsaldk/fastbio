use std::io::{self, Write};

use crate::overlap::{fmt_g, gene_sort};
use crate::scanner::{find_tag_upstream_hairpin, find_taghairpin, vloop_stability};
use crate::tables::{
    aa_name, base_to_u8, cbase, cpbase, gc_content, ltranslate_codon, pseudogene, ptranslate_codon,
    translate_codon, BEM, BP, GENECODE_NAME, TMBEM, VBP,
};
use crate::tag_db::TAG_DATABASE;
use crate::types::{
    AnnotatedGene, Config, DataType, Gene, GeneType, RunTotals, SequenceRecord, ASTEM2_EXTD,
    BASE_T, INSERT_I8, MATX, MATY, TERM_I8, TMPTRAILER,
};

pub fn write_header<W: Write>(w: &mut W, cfg: &Config) -> io::Result<()> {
    if cfg.libflag > 0 {
        writeln!(w, "Library")?;
    }
    if cfg.batch > 0 {
        return Ok(());
    }
    writeln!(w, "------------------------------")?;
    writeln!(w, "ARAGORN v1.2.36   Dean Laslett")?;
    writeln!(w, "------------------------------")?;

    let aragorn = cfg.trna || cfg.tmrna || cfg.cds || cfg.srprna;
    write!(w, "\nPlease reference the following paper")?;
    if aragorn && cfg.mtrna {
        write!(w, "s")?;
    }
    writeln!(w, " if you use this")?;
    writeln!(w, "program as part of any published research.\n")?;
    if aragorn {
        writeln!(w, "Laslett, D. and Canback, B. (2004) ARAGORN, a")?;
        writeln!(w, "program for the detection of transfer RNA and")?;
        writeln!(w, "transfer-messenger RNA genes in nucleotide sequences.")?;
        writeln!(w, "Nucleic Acids Research, 32;11-16.\n")?;
    }
    if cfg.mtrna {
        writeln!(w, "Laslett, D. and Canback, B. (2008) ARWEN: a")?;
        writeln!(w, "program to detect tRNA genes in metazoan mitochondrial")?;
        writeln!(w, "nucleotide sequences")?;
        writeln!(w, "Bioinformatics, 24(2); 172-175.\n\n")?;
    }
    writeln!(w)?;

    let trnatypename = [
        "Metazoan mitochondrial",
        "Cytosolic",
        "Mammalian mitochondrial",
    ];
    if cfg.mtrna {
        writeln!(w, "Searching for {} tRNA genes", trnatypename[cfg.discrim])?;
        if !cfg.tvloop {
            writeln!(w, "TV replacement loop tRNA genes not detected")?;
        }
    } else if cfg.trna {
        write!(w, "Searching for tRNA genes")?;
        if cfg.maxintronlen > 0 {
            writeln!(w, " with introns in anticodon loop")?;
            writeln!(
                w,
                "Intron length from {} to {} bases",
                cfg.minintronlen, cfg.maxintronlen
            )?;
            if cfg.ifixedpos {
                writeln!(w, "Intron position fixed between positions 37 and 38")?;
                writeln!(w, "on C-loop (one base after anticodon)")?;
            }
            if cfg.ioverlay {
                writeln!(w, "Allowing overlay of long tRNA genes")?;
            }
        } else {
            writeln!(w, " with no introns")?;
        }
    }
    if cfg.tmrna {
        writeln!(w, "Searching for tmRNA genes")?;
    }
    if cfg.linear {
        writeln!(w, "Assuming linear topology, search will not wrap around ends")?;
    } else {
        writeln!(w, "Assuming circular topology, search wraps around ends")?;
    }
    if cfg.both == 2 {
        writeln!(w, "Searching both strands")?;
    } else if cfg.both == 1 {
        writeln!(w, "Searching complementary (antisense) strand only")?;
    } else {
        writeln!(w, "Searching single (sense) strand only")?;
    }
    if cfg.mtrna && cfg.mtcompov {
        writeln!(w, "Reporting overlapping candidates on opposite strands")?;
    }
    if cfg.mtrna || cfg.trna || cfg.tmrna {
        writeln!(w, "Using {} genetic code", GENECODE_NAME[cfg.geneticcode])?;
        if !cfg.gcmod.is_empty() {
            writeln!(w, "Specified modifications:")?;
            for &anticodon in &cfg.gcmod {
                let c1 = cpbase((BASE_T as usize - (anticodon & 0x3)) as i8);
                let c2 = cpbase((BASE_T as usize - ((anticodon >> 2) & 0x3)) as i8);
                let c3 = cpbase((BASE_T as usize - ((anticodon >> 4) & 0x3)) as i8);
                writeln!(
                    w,
                    "{c1}{c2}{c3} = {}",
                    crate::tables::AANAME[cfg.aamap[cfg.geneticcode][anticodon]]
                )?;
            }
        }
    }
    writeln!(w, "\n")?;
    Ok(())
}

pub fn write_footer<W: Write>(w: &mut W, cfg: &Config, totals: &RunTotals) -> io::Result<()> {
    if cfg.batch > 0 {
        if totals.ns > 1 && cfg.batch < 2 {
            write!(w, ">end \t{} sequences", totals.ns)?;
            if cfg.trna || cfg.mtrna {
                write!(w, " {} tRNA genes", totals.ngene[GeneType::TRna.idx()])?;
            }
            if cfg.tmrna {
                write!(w, " {} tmRNA genes", totals.ngene[GeneType::TmRna.idx()])?;
            }
            writeln!(w)?;
        }
        return Ok(());
    }

    if totals.ns > 1 {
        writeln!(w, "\n\n{} sequences searched", totals.ns)?;
        if cfg.trna || cfg.mtrna {
            writeln!(w, "Total tRNA genes = {}", totals.ngene[GeneType::TRna.idx()])?;
            if cfg.matchacceptor {
                writeln!(w, "Total iso-acceptor mismatches = {}", totals.iamismatch)?;
            }
        }
        if cfg.tmrna {
            writeln!(w, "Total tmRNA genes = {}", totals.ngene[GeneType::TmRna.idx()])?;
        }
        if cfg.reportpseudogenes && totals.nps > 0 {
            writeln!(w, "Total number of possible pseudogenes = {}", totals.nps)?;
        }
        if totals.annotated {
            if cfg.trna || cfg.mtrna {
                let nag = totals.nagene[GeneType::TRna.idx()];
                writeln!(w, "\nTotal number of annotated tRNA genes = {nag}")?;
                writeln!(w, "Total number of annotated false negatives = {}", totals.natfn)?;
                writeln!(w, "Total number of annotated false positives = {}", totals.natfp)?;
                writeln!(w, "Total number of annotated DRL false positives = {}", totals.natfpd)?;
                writeln!(w, "Total number of annotated TVRL false positives = {}", totals.natfptv)?;
                writeln!(w, "Total annotated sequence length = {} bases", totals.nabase)?;
                let sensitivity = if nag > 0 {
                    100.0 * (nag.saturating_sub(totals.natfn) as f64) / (nag as f64)
                } else {
                    0.0
                };
                let sel1 = if nag > 0 {
                    100.0 * (totals.natfp as f64) / (nag as f64)
                } else {
                    0.0
                };
                let sel2 = if totals.nabase > 0 {
                    1_000_000.0 * (totals.natfp as f64) / (totals.nabase as f64)
                } else {
                    0.0
                };
                writeln!(w, "Sensitivity = {}%", fmt_g(sensitivity))?;
                writeln!(w, "Selectivity = {}% or {} per Megabase\n", fmt_g(sel1), fmt_g(sel2))?;
            }
        }
    }

    if cfg.showconfig {
        write!(w, "Configuration: ")?;
        for arg in &cfg.raw_argv {
            write!(w, "{arg} ")?;
        }
        writeln!(w)?;
    }
    Ok(())
}

pub fn gene_position(g: &Gene, cfg: &Config) -> String {
    let mut start = g.start;
    if cfg.linear && start <= 0 {
        start -= 1;
    }
    if g.comp {
        format!("c[{start},{}]", g.stop)
    } else {
        format!("[{start},{}]", g.stop)
    }
}

pub fn gene_name(g: &Gene, cfg: &Config) -> String {
    match g.genetype {
        GeneType::Cds => "CDS".to_string(),
        GeneType::SrpRna => "srpRNA".to_string(),
        GeneType::TmRna => {
            if g.asst > 0 {
                "tmRNA (Permuted)".to_string()
            } else {
                "tmRNA".to_string()
            }
        }
        GeneType::TRna => {
            let ac = g.anticodon as usize;
            let sm = g.seq.get(ac.wrapping_sub(1)).copied().unwrap_or(5);
            let s0 = g.seq.get(ac).copied().unwrap_or(5);
            let s1 = g.seq.get(ac + 1).copied().unwrap_or(5);
            let s2 = g.seq.get(ac + 2).copied().unwrap_or(5);
            let s3 = g.seq.get(ac + 3).copied().unwrap_or(5);
            let s = [sm, s0, s1, s2, s3];
            let st = if cfg.mtrna { "mtRNA" } else { "tRNA" };
            let mut out = String::new();
            if g.dstem == 0 {
                out.push_str("D-loop ");
            }
            if g.tstem == 0 {
                out.push_str("TV-loop ");
            }
            if g.cloop == 8 {
                let a1 = aa_name(&s[1..4], cfg.geneticcode, &cfg.aamap);
                let a2 = aa_name(&s[2..5], cfg.geneticcode, &cfg.aamap);
                out.push_str(&format!(
                    "{st}-?({a1}|{a2})({}{}{}{})",
                    cbase(s[1]),
                    cbase(s[2]),
                    cbase(s[3]),
                    cbase(s[4])
                ));
            } else if g.cloop == 6 {
                let a1 = aa_name(&s[0..3], cfg.geneticcode, &cfg.aamap);
                let a2 = aa_name(&s[1..4], cfg.geneticcode, &cfg.aamap);
                out.push_str(&format!(
                    "{st}-?({a1}|{a2})({}{})",
                    cbase(s[1]),
                    cbase(s[2])
                ));
            } else {
                let a1 = aa_name(&s[1..4], cfg.geneticcode, &cfg.aamap);
                out.push_str(&format!(
                    "{st}-{a1}({}{}{})",
                    cbase(s[1]),
                    cbase(s[2]),
                    cbase(s[3])
                ));
            }
            out
        }
        _ => String::new(),
    }
}

pub fn write_contig_output<W: Write>(
    w: &mut W,
    rec: &SequenceRecord,
    genes: &mut [Gene],
    cfg: &Config,
    totals: &mut RunTotals,
) -> io::Result<()> {
    let psmax = rec.bases.len() as i64;
    if cfg.verbose {
        eprintln!("{}", rec.name);
        eprintln!("{psmax} nucleotides in sequence");
        eprintln!("Mean G+C content = {:2.1}%", 100.0 * rec.gc);
    }

    if cfg.batch > 0 {
        if cfg.batch < 2 {
            writeln!(w, ">{}", rec.name)?;
        }
        write_batch_gene_set(w, rec, genes, cfg, totals)?;
    } else {
        writeln!(w, "{}", rec.name)?;
        writeln!(w, "{psmax} nucleotides in sequence")?;
        writeln!(w, "Mean G+C content = {:2.1}%", 100.0 * rec.gc)?;
        write_disp_gene_set(w, rec, genes, cfg, totals)?;
    }

    if cfg.verbose {
        eprintln!("{}\nSearch Finished\n", rec.name);
    }
    totals.ns += 1;
    Ok(())
}

fn write_batch_gene_set<W: Write>(
    w: &mut W,
    rec: &SequenceRecord,
    genes: &mut [Gene],
    cfg: &Config,
    totals: &mut RunTotals,
) -> io::Result<()> {
    let psmax = rec.bases.len() as i64;
    let sort = gene_sort(psmax, genes, cfg);
    let n = sort.len();

    if cfg.libflag < 2 {
        if cfg.batch >= 2 {
            let nspaces = (cfg.batch & 0x4) != 0;
            let caps = (cfg.batch & 0x10) != 0;
            if (cfg.batch & 0x8) != 0 {
                for (i, &idx) in sort.iter().enumerate() {
                    write_fasta_seq(w, &genes[idx], totals.ns + 1, i + 1, nspaces, caps, cfg)?;
                }
            } else {
                for &idx in &sort {
                    write_fasta_seq(w, &genes[idx], 0, 0, nspaces, caps, cfg)?;
                }
            }
        } else {
            writeln!(w, "{n} genes found")?;
            for (j, &idx) in sort.iter().enumerate() {
                write!(w, "{:<3} ", j + 1)?;
                genes[idx].energy = cfg.nenergy(&genes[idx]);
                match genes[idx].genetype {
                    GeneType::TRna => write_batch_trna(w, &genes[idx], cfg)?,
                    GeneType::TmRna => write_batch_tmrna(w, &genes[idx], cfg)?,
                    GeneType::SrpRna => {
                        let ps = if genes[idx].energy < 100.0 { '*' } else { ' ' };
                        let pos = gene_position(&genes[idx], cfg);
                        write!(w, "srpRNA{ps}   {pos:>25}")?;
                        if cfg.energydisp > 0 {
                            write!(w, "\t{:5.1}", genes[idx].energy)?;
                        }
                        writeln!(w)?;
                        if cfg.seqdisp > 0 {
                            write_disp_seq(w, &genes[idx], cfg)?;
                        }
                    }
                    GeneType::Cds => {
                        let ps = if genes[idx].energy < 100.0 { '*' } else { ' ' };
                        let pos = gene_position(&genes[idx], cfg);
                        write!(w, "CDS{ps}      {pos:>25}")?;
                        if cfg.energydisp > 0 {
                            write!(w, "\t{:5.1}", genes[idx].energy)?;
                        }
                        writeln!(w)?;
                        if cfg.seqdisp > 0 {
                            write_disp_seq(w, &genes[idx], cfg)?;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if cfg.libflag > 0 {
        for &idx in &sort {
            write_to_library(w, &mut genes[idx], cfg)?;
        }
    }

    // batch_energy_stats
    let mut n_by_type = [0usize; 6];
    let mut nps = 0usize;
    for g in genes.iter() {
        if g.energy >= 0.0 {
            n_by_type[5] += 1;
            n_by_type[g.genetype.idx()] += 1;
            if g.energy < 100.0 {
                nps += 1;
            }
        }
    }
    if cfg.trna || cfg.mtrna {
        totals.ngene[GeneType::TRna.idx()] += n_by_type[GeneType::TRna.idx()];
    }
    if cfg.tmrna {
        totals.ngene[GeneType::TmRna.idx()] += n_by_type[GeneType::TmRna.idx()];
    }
    totals.nps += nps;
    Ok(())
}

fn write_batch_trna<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    let mut anticodon = 1 + g.anticodon;
    if g.nintron > 0 && g.intron <= g.anticodon {
        anticodon += g.nintron;
    }
    let ac = g.anticodon as usize;
    let s = &g.seq[ac..];
    let ps = if cfg.reportpseudogenes && pseudogene(g) {
        '*'
    } else {
        ' '
    };
    let kind = if cfg.mtrna { "mtRNA" } else { "tRNA" };
    let species = match g.cloop {
        6 | 8 => format!("{kind}-???{ps}"),
        _ => format!("{kind}-{}{ps}", aa_name(s, cfg.geneticcode, &cfg.aamap)),
    };
    let pos = gene_position(g, cfg);
    let ls = species.len();
    if ls <= 10 {
        write!(w, "{species:<10}{pos:>28}")?;
    } else if ls <= 17 {
        write!(w, "{species:<17}{pos:>21}")?;
    } else {
        write!(w, "{species:<25}{pos:>13}")?;
    }
    if cfg.energydisp > 0 {
        write!(w, "\t{:5.1}", g.energy)?;
    }
    write!(w, "\t{anticodon:<4}")?;
    match g.cloop {
        6 => write!(w, "\t({}{}) ", cbase(s[0]), cbase(s[1]))?,
        8 => write!(
            w,
            "\t({}{}{}{}) ",
            cbase(s[0]),
            cbase(s[1]),
            cbase(s[2]),
            cbase(s[3])
        )?,
        _ => write!(w, "\t({}{}{})", cbase(s[0]), cbase(s[1]), cbase(s[2]))?,
    }
    if g.nintron > 0 {
        write!(w, "i({},{})", g.intron + 1, g.nintron)?;
    }
    writeln!(w)?;
    if cfg.seqdisp > 0 {
        write_disp_seq(w, g, cfg)?;
    }
    Ok(())
}

fn write_batch_tmrna<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    let permask = [["  ", "p "], ["* ", "p*"]];
    let ps = usize::from(g.energy < 100.0);
    let perm = usize::from(g.asst != 0);
    let pos = gene_position(g, cfg);
    write!(w, "tmRNA{:2}{pos:>31}", permask[perm][ps])?;
    if cfg.energydisp > 0 {
        write!(w, "\t{:5.1}\t", g.energy)?;
    }
    let mut tpe = g.tpe as usize;
    let mut se = tpe + 1;
    while se + 3 <= g.eseq.len() && ltranslate_codon(&g.eseq[se..], g, cfg.geneticcode, &cfg.aamap) == '*' {
        se += 3;
        tpe += 3;
    }
    write!(w, "\t{},{}\t", g.tps + 1, tpe + 1)?;
    let mut sb = g.tps as usize;
    while sb < se && sb + 3 <= g.eseq.len() {
        write!(w, "{}", ltranslate_codon(&g.eseq[sb..], g, cfg.geneticcode, &cfg.aamap))?;
        sb += 3;
    }
    writeln!(w)?;
    if cfg.seqdisp > 0 {
        write_disp_seq(w, g, cfg)?;
    }
    Ok(())
}

fn write_fasta_seq<W: Write>(
    w: &mut W,
    g: &Gene,
    ns: usize,
    n: usize,
    nspaces: bool,
    caps: bool,
    cfg: &Config,
) -> io::Result<()> {
    let (slice, len) = if g.nintron > 0 {
        (&g.eseq[..], g.nbase + g.nintron as usize)
    } else {
        (&g.seq[..], g.nbase)
    };
    let gname = gene_name(g, cfg);
    let gpos = gene_position(g, cfg);
    if nspaces {
        if ns > 0 {
            writeln!(w, ">{ns}-{n}{gname}{gpos}")?;
        } else {
            writeln!(w, ">{gname}{gpos}")?;
        }
    } else if ns > 0 {
        writeln!(w, ">{ns}-{n} {gname} {gpos}")?;
    } else {
        writeln!(w, ">{gname} {gpos}")?;
    }
    let mut col = 0;
    for &b in &slice[..len.min(slice.len())] {
        let ch = if caps { cpbase(b) } else { cbase(b) };
        write!(w, "{ch}")?;
        col += 1;
        if col >= 50 {
            writeln!(w)?;
            col = 0;
        }
    }
    if col > 0 {
        writeln!(w)?;
    }
    Ok(())
}

fn write_disp_gene_set<W: Write>(
    w: &mut W,
    rec: &SequenceRecord,
    genes: &mut [Gene],
    cfg: &Config,
    totals: &mut RunTotals,
) -> io::Result<()> {
    let psmax = rec.bases.len() as i64;
    let sort = gene_sort(psmax, genes, cfg);
    let n = sort.len();
    let annotated = rec.datatype == DataType::GenBank;
    if annotated {
        totals.annotated = true;
    }

    if cfg.libflag < 2 {
        if n > 0 {
            for j in 0..n {
                let i = sort[j];
                genes[i].energy = cfg.nenergy(&genes[i]);
                match genes[i].genetype {
                    GeneType::TRna => {
                        let mut m = [[' '; MATY]; MATX];
                        disp_gene(&mut genes[i], &mut m, cfg);
                        let lbl = format!("{}.", j + 1);
                        xcopy(&mut m, 0, 32, &lbl);
                        disp_matrix(w, &m, MATY)?;
                        if cfg.matchacceptor && iamatch(&rec.name, &genes[i], cfg) == 0 {
                            writeln!(w, "    Iso-acceptor mismatch")?;
                            totals.iamismatch += 1;
                        }
                        if annotated && nearest_annotated_gene(rec, &genes[i], true).is_none() {
                            writeln!(w, "    Annotation false positive")?;
                            if let Some(a) = nearest_annotated_gene(rec, &genes[i], false) {
                                let ag = &rec.annotated[a];
                                let cc = if ag.comp { 'c' } else { ' ' };
                                writeln!(
                                    w,
                                    "    Overlap with {} {cc}({},{})",
                                    ag.species, ag.start, ag.stop
                                )?;
                            }
                            writeln!(w)?;
                        }
                        write_overlap(w, psmax, genes, &sort, i, cfg)?;
                        if cfg.seqdisp > 0 {
                            write_disp_seq(w, &genes[i], cfg)?;
                        }
                        if genes[i].nintron > 0 {
                            write_disp_intron(w, &genes[i], cfg)?;
                        }
                        if cfg.energydisp > 1 {
                            write_trna_score(w, &genes[i])?;
                        }
                    }
                    GeneType::TmRna => {
                        if cfg.secstructdisp {
                            let mut m = [[' '; MATY]; MATX];
                            disp_gene(&mut genes[i], &mut m, cfg);
                            let lbl = format!("{}.", j + 1);
                            xcopy(&mut m, 0, 32, &lbl);
                            disp_matrix(w, &m, MATY)?;
                        } else {
                            writeln!(w, "\n{}.", j + 1)?;
                            writeln!(w, "Location {}", gene_position(&genes[i], cfg))?;
                            if cfg.energydisp > 0 {
                                writeln!(w, "Score = {}", fmt_g(genes[i].energy))?;
                            }
                        }
                        write_overlap(w, psmax, genes, &sort, i, cfg)?;
                        if genes[i].asst == 0 {
                            write_disp_tmrna_seq(w, &genes[i], cfg)?;
                        } else {
                            write_disp_tmrna_perm_seq(w, &genes[i], cfg)?;
                        }
                        if cfg.energydisp > 1 {
                            write_tmrna_score(w, &genes[i], cfg)?;
                        }
                    }
                    GeneType::Cds => {
                        writeln!(w, "\n{}.\nCDS gene", j + 1)?;
                        writeln!(w, "Location {}", gene_position(&genes[i], cfg))?;
                        write_overlap(w, psmax, genes, &sort, i, cfg)?;
                    }
                    _ => {}
                }
                if cfg.libflag > 0 {
                    write_to_library(w, &mut genes[i], cfg)?;
                }
            }
        } else if !rec.name.is_empty() {
            writeln!(w, "\nNothing found in {}\n\n", rec.name)?;
        } else {
            writeln!(w, "\nNothing found\n\n")?;
        }
    } else {
        for &idx in &sort {
            write_to_library(w, &mut genes[idx], cfg)?;
        }
    }

    write_disp_energy_stats(w, rec, genes, cfg, totals)?;
    Ok(())
}

fn write_overlap<W: Write>(
    w: &mut W,
    psmax: i64,
    genes: &[Gene],
    sort: &[usize],
    it: usize,
    cfg: &Config,
) -> io::Result<()> {
    let mut flag = false;
    let mut cross = false;
    let a = genes[it].start;
    let mut b = genes[it].stop;
    let (mut a2, mut b2) = (0i64, 0i64);
    if b < a {
        a2 = a - psmax;
        b2 = b;
        b += psmax;
        cross = true;
    }
    for (j, &i) in sort.iter().enumerate() {
        if i == it {
            continue;
        }
        let e = genes[i].start;
        let mut f = genes[i].stop;
        let mut crosstoo = false;
        let (mut e2, mut f2) = (0i64, 0i64);
        if f < e {
            e2 = e - psmax;
            f2 = f;
            f += psmax;
            crosstoo = true;
        }
        let ov = (a <= f && b >= e)
            || (crosstoo && a <= f2 && b >= e2)
            || (cross && ((a2 <= f && b2 >= e) || (crosstoo && a2 <= f2 && b2 >= e2)));
        if ov {
            if !flag {
                writeln!(w)?;
            }
            let sname = gene_name(&genes[i], cfg);
            let pos = gene_position(&genes[i], cfg);
            writeln!(w, "Overlap with {}: {sname} {pos}", j + 1)?;
            flag = true;
        }
    }
    if flag {
        writeln!(w)?;
    }
    Ok(())
}

fn iamatch(seqname: &str, g: &Gene, cfg: &Config) -> i32 {
    let up = seqname.to_ascii_uppercase();
    let Some(pos) = up.find("TRNA-") else {
        return -1;
    };
    let key: String = up[pos + 5..].chars().take(3).collect();
    let gname = gene_name(g, cfg).to_ascii_uppercase();
    if gname.contains(&key) { 1 } else { 0 }
}

fn nearest_annotated_gene(rec: &SequenceRecord, t: &Gene, matchgenetype: bool) -> Option<usize> {
    let psmax = rec.bases.len() as i64;
    let proximity = if matchgenetype { 40i64 } else { 1i64 };
    let mut best: Option<usize> = None;
    let mut max_score = 0i64;
    let mut a = t.start;
    let mut b = t.stop;
    let mut thresh = b - a;

    let check = |i: usize, ag: &AnnotatedGene, a: i64, b: i64, c: i64, e: i64, thresh: i64, best: &mut Option<usize>, max_score: &mut i64| {
        if a > e || b < c {
            return;
        }
        if matchgenetype && ag.genetype != t.genetype {
            return;
        }
        let score = if a >= c {
            if b >= e { e - a } else { thresh }
        } else if b >= e {
            thresh
        } else {
            b - c
        };
        if score >= proximity && score > *max_score {
            *best = Some(i);
            *max_score = score;
        }
    };

    if b < a {
        b += psmax;
        thresh += psmax;
        for (i, ag) in rec.annotated.iter().enumerate() {
            let mut c = ag.start;
            let mut e = ag.stop;
            if e < c {
                e += psmax;
                check(i, ag, a, b, c, e, thresh, &mut best, &mut max_score);
                c -= psmax;
                e -= psmax;
            }
            check(i, ag, a, b, c, e, thresh, &mut best, &mut max_score);
        }
        a -= psmax;
        b -= psmax;
    }
    for (i, ag) in rec.annotated.iter().enumerate() {
        let mut c = ag.start;
        let mut e = ag.stop;
        if e < c {
            e += psmax;
            check(i, ag, a, b, c, e, thresh, &mut best, &mut max_score);
            c -= psmax;
            e -= psmax;
        }
        check(i, ag, a, b, c, e, thresh, &mut best, &mut max_score);
    }
    best
}

fn write_disp_energy_stats<W: Write>(
    w: &mut W,
    rec: &SequenceRecord,
    genes: &[Gene],
    cfg: &Config,
    totals: &mut RunTotals,
) -> io::Result<()> {
    let mtrna = cfg.mtrna;
    let trna = cfg.trna || mtrna;
    let introns = cfg.trna && cfg.maxintronlen > 0;
    let mut n = [0usize; 6];
    let mut gcmin = [1.0f64; 6];
    let mut gcmax = [0.0f64; 6];
    let mut nps = 0usize;
    let mut ntv = 0usize;
    let mut nd = 0usize;
    let mut nintron = 0usize;

    for g in genes {
        if g.energy >= 0.0 {
            n[5] += 1;
            let gi = g.genetype.idx();
            n[gi] += 1;
            if pseudogene(g) {
                nps += 1;
            }
            if g.genetype == GeneType::TRna {
                if mtrna {
                    if g.tstem == 0 {
                        ntv += 1;
                    }
                    if g.dstem == 0 {
                        nd += 1;
                    }
                }
                if introns && g.nintron > 0 {
                    nintron += 1;
                }
                let gc = gc_content(g);
                if gc < gcmin[gi] {
                    gcmin[gi] = gc;
                }
                if gc > gcmax[gi] {
                    gcmax[gi] = gc;
                }
            }
        }
    }

    writeln!(w, "\n")?;
    if cfg.repeatsn && (n[0] + n[1]) > 0 {
        writeln!(w, "{}\n", rec.name)?;
    }
    if trna {
        totals.ngene[0] += n[0];
        if n[0] > 3 {
            write_freq_table(w, genes, cfg)?;
        }
        if n[0] > 1 || (cfg.tmrna && n[1] > 0) {
            if introns {
                if cfg.minintronlen == 0 {
                    writeln!(w, "Number of tRNA genes with no introns = {}", n[0] - nintron)?;
                }
                writeln!(w, "Number of tRNA genes with C-loop introns = {nintron}")?;
            } else {
                writeln!(w, "Number of tRNA genes = {}", n[0])?;
            }
            if mtrna {
                if cfg.tvloop {
                    writeln!(w, "Number of TV replacement loop tRNA genes = {ntv}")?;
                }
                writeln!(w, "Number of D replacement loop tRNA genes = {nd}")?;
            }
            if n[0] > 1 {
                writeln!(
                    w,
                    "tRNA GC range = {:2.1}% to {:2.1}%",
                    gcmin[0] * 100.0,
                    gcmax[0] * 100.0
                )?;
            }
        }
    }
    if cfg.tmrna {
        totals.ngene[1] += n[1];
        if n[1] > 1 || (trna && n[0] > 0) {
            writeln!(w, "Number of tmRNA genes = {}", n[1])?;
        }
    }
    totals.nps += nps;
    if cfg.reportpseudogenes && nps > 0 && n[5] > 1 {
        writeln!(w, "Number of possible pseudogenes = {nps}")?;
    }
    writeln!(w, "\n")?;
    Ok(())
}

fn write_ftable_entry<W: Write>(
    w: &mut W,
    n: [i8; 3],
    i: usize,
    m: usize,
    cfg: &Config,
) -> io::Result<()> {
    let a = aa_name(&n, cfg.geneticcode, &cfg.aamap);
    if m > 0 {
        if cfg.geneticcode == crate::types::METAZOAN_MT {
            if i < 2 {
                write!(w, " {a:<4} {m:<4}")?;
            } else {
                write!(w, " {a:<18} {m:<4}")?;
            }
        } else {
            write!(w, " {a:<4} {m:<5}")?;
        }
    } else if cfg.geneticcode == crate::types::METAZOAN_MT {
        if i < 2 {
            write!(w, " {a:<4}     ")?;
        } else {
            write!(w, " {a:<18}     ")?;
        }
    } else {
        write!(w, " {a:<4}      ")?;
    }
    Ok(())
}

fn write_freq_table<W: Write>(w: &mut W, genes: &[Gene], cfg: &Config) -> io::Result<()> {
    const CGFLIP: [usize; 4] = [0, 2, 1, 3];
    let mut table = [[[0usize; 4]; 4]; 4];
    let mut ambig = 0usize;

    for g in genes {
        if g.energy >= 0.0 && g.genetype == GeneType::TRna {
            if g.cloop == 7 {
                let ac = g.anticodon as usize;
                let c1 = g.seq.get(ac).copied().unwrap_or(5);
                let c2 = g.seq.get(ac + 1).copied().unwrap_or(5);
                let c3 = g.seq.get(ac + 2).copied().unwrap_or(5);
                if (0..=3).contains(&c1) && (0..=3).contains(&c2) && (0..=3).contains(&c3) {
                    table[c1 as usize][c2 as usize][c3 as usize] += 1;
                } else {
                    ambig += 1;
                }
            } else {
                ambig += 1;
            }
        }
    }

    writeln!(w, "tRNA Anticodon Frequency")?;
    for j in 0..4 {
        let n2 = CGFLIP[j];
        for k in 0..4 {
            let n1 = CGFLIP[k];
            for i in 0..4 {
                let n0 = CGFLIP[i];
                let trip = [n0 as i8, n1 as i8, n2 as i8];
                write!(w, "{}{}{}", cpbase(trip[0]), cpbase(trip[1]), cpbase(trip[2]))?;
                write_ftable_entry(w, trip, i, table[n0][n1][n2], cfg)?;
            }
            writeln!(w)?;
        }
    }
    if ambig > 0 {
        writeln!(w, "Ambiguous: {ambig}")?;
    }
    writeln!(w, "\ntRNA Codon Frequency")?;
    for i in 0..4 {
        let n0 = 3 - CGFLIP[i];
        for j in 0..4 {
            let n1 = 3 - CGFLIP[j];
            for k in 0..4 {
                let n2 = 3 - CGFLIP[k];
                write!(w, "{}{}{}", cpbase(n0 as i8), cpbase(n1 as i8), cpbase(n2 as i8))?;
                let c0 = 3 - n2;
                let c1 = 3 - n1;
                let c2 = 3 - n0;
                let ctrip = [c0 as i8, c1 as i8, c2 as i8];
                write_ftable_entry(w, ctrip, k, table[c0][c1][c2], cfg)?;
            }
            writeln!(w)?;
        }
    }
    if ambig > 0 {
        writeln!(w, "Ambiguous: {ambig}")?;
    }
    writeln!(w)?;
    Ok(())
}

fn write_disp_intron<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    if g.nintron <= 0 {
        return Ok(());
    }
    writeln!(w, "Intron from {}", gene_name(g, cfg))?;
    writeln!(w, "1   .   10    .   20    .   30    .   40    .   50")?;
    let sb = g.intron as usize;
    let se = sb + g.nintron as usize;
    let mut col = 0;
    for &b in &g.eseq[sb..se.min(g.eseq.len())] {
        if b < 0 {
            break;
        }
        write!(w, "{}", cbase(b))?;
        col += 1;
        if col >= 50 {
            writeln!(w)?;
            col = 0;
        }
    }
    if col > 0 {
        writeln!(w)?;
    }
    writeln!(w)?;
    writeln!(w, "Intron Length: {}", g.nintron)?;
    write!(w, "Intron Insertion Position({}-{}): ", g.intron, g.intron + 1)?;
    for i in (sb - 5)..sb {
        write!(w, "{}", cbase(g.eseq[i]))?;
    }
    write!(w, "-Intron-")?;
    for i in se..(se + 5) {
        write!(w, "{}", cbase(g.eseq[i]))?;
    }
    writeln!(w, "\n")?;
    Ok(())
}

fn write_disp_seq<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    const BPLB: [char; 2] = ['.', '('];
    const BPRB: [char; 2] = ['.', ')'];
    let (s, len) = if g.nintron > 0 {
        (&g.eseq[..], g.nbase + g.nintron as usize)
    } else {
        (&g.seq[..], g.nbase)
    };
    if cfg.seqdisp >= 3 {
        if cfg.batch == 0 {
            writeln!(w)?;
        }
        write_fasta_seq(w, g, 0, 0, false, cfg.seqdisp != 3, cfg)?;
    } else {
        if cfg.batch == 0 {
            writeln!(w, "\nPrimary sequence for {}", gene_name(g, cfg))?;
        }
        if cfg.seqdisp == 2 && g.genetype == GeneType::TRna {
            for &b in &s[..len] {
                write!(w, "{}", cbase(b))?;
            }
            writeln!(w)?;
            let mut sl = 0usize;
            let mut sr = len - g.aatail as usize - 1;
            for _ in 0..g.astem1 {
                write!(w, "{}", BPLB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sr]) as usize] as usize])?;
                sl += 1;
                sr -= 1;
            }
            for _ in 0..g.spacer1 {
                write!(w, " ")?;
            }
            sl += g.spacer1 as usize;
            let mut sb = sl + g.dstem as usize - 1;
            sr = sb + g.dstem as usize + g.dloop as usize;
            for _ in 0..g.dstem {
                write!(w, "{}", BPLB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sr]) as usize] as usize])?;
                sl += 1;
                sr -= 1;
            }
            for _ in 0..g.dloop {
                write!(w, "d")?;
            }
            sl += g.dloop as usize;
            for _ in 0..g.dstem {
                write!(w, "{}", BPRB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sb]) as usize] as usize])?;
                sl += 1;
                sb = sb.wrapping_sub(1);
            }
            for _ in 0..g.spacer2 {
                write!(w, " ")?;
            }
            sl += g.spacer2 as usize;
            sb = sl + g.cstem as usize - 1;
            sr = sb + g.cstem as usize + g.cloop as usize + g.nintron as usize;
            for _ in 0..g.cstem {
                write!(w, "{}", BPLB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sr]) as usize] as usize])?;
                sl += 1;
                sr -= 1;
            }
            let hl = g.astem1 + g.spacer1 + 2 * g.dstem + g.dloop + g.spacer2 + g.cstem;
            if g.nintron > 0 {
                let j = g.intron - hl;
                let ab = g.anticodon - hl;
                let ae = ab + g.cloop - 5;
                for i in 0..j {
                    if i >= ab && i <= ae {
                        write!(w, "A")?;
                    } else {
                        write!(w, " ")?;
                    }
                }
                for _ in 0..g.nintron {
                    write!(w, "i")?;
                }
                for i in j..g.cloop {
                    if i >= ab && i <= ae {
                        write!(w, "A")?;
                    } else {
                        write!(w, " ")?;
                    }
                }
            } else {
                let j = g.cloop - 4;
                let ab = g.anticodon - hl;
                let ae = g.cloop - ab - j;
                for _ in 0..ab {
                    write!(w, " ")?;
                }
                for _ in 0..j {
                    write!(w, "A")?;
                }
                for _ in 0..ae {
                    write!(w, " ")?;
                }
            }
            sl += (g.cloop + g.nintron) as usize;
            for _ in 0..g.cstem {
                write!(w, "{}", BPRB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sb]) as usize] as usize])?;
                sl += 1;
                sb = sb.wrapping_sub(1);
            }
            let varbp = find_var_hairpin(g);
            if varbp > 0 {
                let j = ((varbp >> 10) & 0x1f) as usize;
                let k = ((varbp >> 5) & 0x1f) as usize;
                let stem = (varbp & 0x1f) as usize;
                sr = sl + k + stem - 1;
                sl += j;
                sb = sl + stem - 1;
                for _ in 0..j {
                    write!(w, " ")?;
                }
                for _ in 0..stem {
                    write!(w, "{}", BPLB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sr]) as usize] as usize])?;
                    sl += 1;
                    sr -= 1;
                }
                for _ in (j + stem)..k {
                    write!(w, "v")?;
                    sl += 1;
                }
                for _ in 0..stem {
                    write!(w, "{}", BPRB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sb]) as usize] as usize])?;
                    sl += 1;
                    sb = sb.wrapping_sub(1);
                }
                for _ in (k + stem)..(g.var as usize) {
                    write!(w, " ")?;
                    sl += 1;
                }
            } else {
                for _ in 0..g.var {
                    write!(w, " ")?;
                }
                sl += g.var as usize;
            }
            sb = sl + g.tstem as usize - 1;
            sr = sb + g.tstem as usize + g.tloop as usize;
            for _ in 0..g.tstem {
                write!(w, "{}", BPLB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sr]) as usize] as usize])?;
                sl += 1;
                sr -= 1;
            }
            for _ in 0..g.tloop {
                write!(w, "t")?;
            }
            sl += g.tloop as usize;
            for _ in 0..g.tstem {
                write!(w, "{}", BPRB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sb]) as usize] as usize])?;
                sl += 1;
                sb = sb.wrapping_sub(1);
            }
            sb = g.astem1 as usize - 1;
            for _ in 0..g.astem2 {
                write!(w, "{}", BPRB[BP[base_to_u8(s[sl]) as usize][base_to_u8(s[sb]) as usize] as usize])?;
                sl += 1;
                sb = sb.wrapping_sub(1);
            }
            writeln!(w)?;
        } else {
            if cfg.batch == 0 {
                writeln!(w, "1   .   10    .   20    .   30    .   40    .   50")?;
            }
            let mut col = 0;
            for &b in &s[..len] {
                write!(w, "{}", cbase(b))?;
                col += 1;
                if col >= 50 {
                    writeln!(w)?;
                    col = 0;
                }
            }
            if col > 0 {
                writeln!(w)?;
            }
        }
    }
    if cfg.batch == 0 {
        writeln!(w, "\n")?;
    }
    Ok(())
}

fn identify_tag(tag: &str) -> Result<Vec<String>, ()> {
    let bytes = tag.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b'*' {
        end -= 1;
    }
    let mut hits = Vec::new();
    for &(name, db_tag) in &TAG_DATABASE {
        let db = db_tag.as_bytes();
        let mut s = end;
        let mut sd = db.len();
        while s > 0 && sd > 0 {
            s -= 1;
            sd -= 1;
            if bytes[s] != db[sd] {
                break;
            }
            if s == 0 {
                if sd > 0 {
                    if hits.len() >= 21 {
                        return Err(());
                    }
                    hits.push(format!("{name} (partial match)"));
                } else {
                    if hits.len() >= 21 {
                        return Err(());
                    }
                    hits.push(name.to_string());
                }
                break;
            }
            if sd == 0 {
                if hits.len() >= 21 {
                    return Err(());
                }
                hits.push(format!("{name} (partial match)"));
                break;
            }
        }
    }
    Ok(hits)
}

fn write_peptide_tag<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    write!(w, "Tag peptide (at {})\nTag sequence: ", g.tps + 1)?;
    let se = g.tps as usize;
    let mut lx = (g.tpe - g.tps + 1) as usize;
    if se + lx + 3 <= g.eseq.len()
        && ltranslate_codon(&g.eseq[se + lx..], g, cfg.geneticcode, &cfg.aamap) == '*'
    {
        lx += 3;
        if se + lx + 3 <= g.eseq.len()
            && ltranslate_codon(&g.eseq[se + lx..], g, cfg.geneticcode, &cfg.aamap) == '*'
        {
            lx += 3;
        }
    }
    let ncod = lx / 3;
    let mut s = se;
    for i in 0..ncod {
        if i > 0 {
            write!(w, "-")?;
        }
        let c1 = g.eseq[s];
        s += 1;
        if c1 >= 4 || c1 < 0 {
            continue;
        }
        let c2 = g.eseq[s];
        s += 1;
        if c2 >= 4 || c2 < 0 {
            continue;
        }
        let c3 = g.eseq[s];
        s += 1;
        if c3 >= 4 || c3 < 0 {
            continue;
        }
        write!(w, "{}{}{}", cbase(c1), cbase(c2), cbase(c3))?;
    }
    write!(w, "\nTag peptide:  ")?;
    for i in 0..ncod {
        write!(
            w,
            "{}",
            translate_codon(&g.eseq[se + i * 3..], cfg.geneticcode, &cfg.aamap)
        )?;
        if i + 1 < ncod {
            write!(w, "-")?;
        }
    }
    write!(w, "\nTag peptide:  ")?;
    let mut tag = String::with_capacity(ncod);
    for i in 0..ncod {
        let ch = ltranslate_codon(&g.eseq[se + i * 3..], g, cfg.geneticcode, &cfg.aamap);
        tag.push(ch);
        write!(w, "{ch}")?;
    }
    if cfg.energydisp > 0 {
        write!(w, "\nTag Polarity: ")?;
        for i in 0..ncod {
            write!(
                w,
                "{}",
                ptranslate_codon(&g.eseq[se + i * 3..], cfg.geneticcode, &cfg.aamap)
            )?;
        }
    }
    writeln!(w)?;
    match identify_tag(&tag) {
        Ok(hits) if hits.len() > 1 => {
            writeln!(w, "Match with tmRNA tags from:")?;
            let mut col = 0;
            for h in &hits {
                col += 1;
                if col > 3 {
                    writeln!(w)?;
                    col = 1;
                }
                if col > 1 {
                    write!(w, ", ")?;
                }
                write!(w, "{h}")?;
            }
            writeln!(w)?;
        }
        Ok(hits) if hits.len() == 1 => {
            writeln!(w, "Match with {} tmRNA tag", hits[0])?;
        }
        Ok(_) => {
            writeln!(w, "Tag not identified")?;
        }
        Err(()) => {
            writeln!(w, "Match with many tmRNA tags")?;
        }
    }
    writeln!(w)?;
    Ok(())
}

fn write_disp_tmrna_seq<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    if g.nintron <= 0 {
        return Ok(());
    }
    if g.name.is_empty() {
        writeln!(w, "tmRNA Sequence\n")?;
    } else {
        writeln!(w, "tmRNA Sequence in {}\n", g.name)?;
    }
    writeln!(w, "1   .   10    .   20    .   30    .   40    .   50")?;
    let mut col = 0;
    let mut pos = 0usize;
    let emit = |w: &mut W, slice: &[i8], upper: bool, col: &mut usize| -> io::Result<()> {
        for &b in slice {
            let ch = if upper { cpbase(b) } else { cbase(b) };
            write!(w, "{ch}")?;
            *col += 1;
            if *col >= 50 {
                writeln!(w)?;
                *col = 0;
            }
        }
        Ok(())
    };
    let e1 = g.intron as usize;
    emit(w, &g.eseq[pos..e1], false, &mut col)?;
    pos = e1;
    let e2 = g.tps as usize;
    emit(w, &g.eseq[pos..e2], true, &mut col)?;
    pos = e2;
    let mut e3 = (g.tpe + 1) as usize;
    while e3 + 3 <= g.eseq.len()
        && ltranslate_codon(&g.eseq[e3..], g, cfg.geneticcode, &cfg.aamap) == '*'
    {
        e3 += 3;
    }
    emit(w, &g.eseq[pos..e3], false, &mut col)?;
    pos = e3;
    let e4 = (g.intron + g.nintron) as usize;
    emit(w, &g.eseq[pos..e4], true, &mut col)?;
    pos = e4;
    let e5 = g.nbase + g.nintron as usize;
    emit(w, &g.eseq[pos..e5], false, &mut col)?;
    if col > 0 {
        writeln!(w)?;
    }
    writeln!(w)?;
    write!(w, "Resume consensus sequence (at {}): ", g.tps - 6)?;
    let rs = (g.tps - 7) as usize;
    for i in 0..18 {
        write!(w, "{}", cbase(g.eseq[rs + i]))?;
    }
    writeln!(w, "\n")?;
    write_peptide_tag(w, g, cfg)?;
    Ok(())
}

fn write_disp_tmrna_perm_seq<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    if g.nintron <= 0 {
        return Ok(());
    }
    if g.name.is_empty() {
        writeln!(w, "tmRNA Sequence\n")?;
    } else {
        writeln!(w, "tmRNA Sequence in {}\n", g.name)?;
    }
    writeln!(w, "Permuted")?;
    writeln!(w, "1   .   10    .   20    .   30    .   40    .   50")?;
    let mut col = 0;
    let mut pos = 0usize;
    let emit = |w: &mut W, slice: &[i8], upper: bool, col: &mut usize| -> io::Result<()> {
        for &b in slice {
            let ch = if upper { cpbase(b) } else { cbase(b) };
            write!(w, "{ch}")?;
            *col += 1;
            if *col >= 50 {
                writeln!(w)?;
                *col = 0;
            }
        }
        Ok(())
    };
    let e1 = 54usize;
    emit(w, &g.eseq[pos..e1], true, &mut col)?;
    pos = e1;
    let e2 = g.intron as usize;
    emit(w, &g.eseq[pos..e2], false, &mut col)?;
    pos = e2;
    let e3 = g.asst as usize;
    emit(w, &g.eseq[pos..e3], true, &mut col)?;
    pos = e3;
    let e4 = (g.asst + g.astem1 + g.dloop + g.cstem) as usize;
    emit(w, &g.eseq[pos..e4], false, &mut col)?;
    pos = e4;
    let e5 = g.tps as usize;
    emit(w, &g.eseq[pos..e5], true, &mut col)?;
    pos = e5;
    let mut e6 = (g.tpe + 1) as usize;
    while e6 + 3 <= g.eseq.len()
        && ltranslate_codon(&g.eseq[e6..], g, cfg.geneticcode, &cfg.aamap) == '*'
    {
        e6 += 3;
    }
    emit(w, &g.eseq[pos..e6], false, &mut col)?;
    pos = e6;
    let e7 = (g.tpe as usize + TMPTRAILER - 54 + 1).min(g.eseq.len());
    emit(w, &g.eseq[pos..e7], true, &mut col)?;
    if col > 0 {
        writeln!(w)?;
    }
    write!(w, "\nResume consensus sequence (at {}): ", g.tps - 6)?;
    let rs = (g.tps - 7) as usize;
    for i in 0..18 {
        write!(w, "{}", cbase(g.eseq[rs + i]))?;
    }
    writeln!(w, "\n")?;
    write_peptide_tag(w, g, cfg)?;
    Ok(())
}

// ---------- ASCII Cloverleaf Renderer (exact port of build_trna / build_tmrna) ----------

fn find_var_hairpin(g: &Gene) -> i32 {
    if g.genetype != GeneType::TRna || g.var < 13 {
        return 0;
    }
    const A: [u32; 6] = [0, 0, 0x100, 0x400, 0, 0];
    const C: [u32; 6] = [0, 0, 0x400, 0, 0, 0];
    const G: [u32; 6] = [0x100, 0x400, 0, 0x200, 0, 0];
    const T: [u32; 6] = [0x400, 0, 0x200, 0, 0, 0];

    let sb = (g.astem1
        + g.spacer1
        + 2 * g.dstem
        + g.dloop
        + g.spacer2
        + 2 * g.cstem
        + g.cloop
        + g.nintron) as usize;
    let var = g.var as usize;
    if sb + var > g.seq.len() {
        return 0;
    }
    let u: Vec<u8> = g.seq.iter().map(|&b| base_to_u8(b)).collect();
    let mut te = [0u32; 6];
    let mut e = 0u32;
    let mut pos1 = sb;
    let mut pos2 = sb;
    let mut vstem = 0i32;

    let sc = sb + 3;
    let mut se = sb + var - 2;
    let sf = se - 2;
    let b = u[se] as usize;
    te[0] = A[b];
    te[1] = C[b];
    te[2] = G[b];
    te[3] = T[b];
    while se - 1 > sf {
        se -= 1;
        let b = u[se] as usize;
        te[0] = (te[0] >> 4) | A[b];
        te[1] = (te[1] >> 4) | C[b];
        te[2] = (te[2] >> 4) | G[b];
        te[3] = (te[3] >> 4) | T[b];
    }
    se -= 1;
    while se >= sc {
        let b = u[se] as usize;
        te[0] = (te[0] >> 4) | A[b];
        te[1] = (te[1] >> 4) | C[b];
        te[2] = (te[2] >> 4) | G[b];
        te[3] = (te[3] >> 4) | T[b];
        let mut s_i = se as isize - 5;
        let sd_i = se as isize - 7;
        let sb_i = sb as isize;
        let mut m = te[u[s_i as usize] as usize];
        while s_i - 1 > sd_i {
            s_i -= 1;
            m = (m >> 4) + te[u[s_i as usize] as usize];
        }
        s_i -= 1;
        while s_i >= sb_i {
            let s = s_i as usize;
            m = (m >> 4) + te[u[s] as usize];
            let mut c = m & 0xf;
            if c >= 9 {
                let mut stem = 3i32;
                let mut lp = (se as isize - s as isize) - 3;
                let mut sen = se;
                let mut sn = s + 2;
                while lp >= 6 {
                    let cn = VBP[u[sen - 1] as usize][u[sn + 1] as usize];
                    if cn == 0 {
                        break;
                    }
                    c += cn;
                    stem += 1;
                    lp -= 2;
                    sen -= 1;
                    sn += 1;
                }
                if c > e {
                    e = c;
                    pos1 = s;
                    pos2 = sen;
                    vstem = stem;
                }
            }
            s_i -= 1;
        }
        if se == sc {
            break;
        }
        se -= 1;
    }
    if e > 0 {
        (((pos1 - sb) as i32) << 10) + (((pos2 - sb) as i32) << 5) + vstem
    } else {
        0
    }
}

fn base_match(b1: char, b2: char) -> usize {
    const BASE1: [char; 10] = ['a', 'c', 'g', 't', 'g', 't', 'a', 'g', 't', 'g'];
    const BASE2: [char; 10] = ['t', 'g', 'c', 'a', 't', 'g', 'g', 'a', 't', 'g'];
    const SCORE: [usize; 10] = [2, 2, 2, 2, 1, 1, 3, 3, 3, 3];
    for i in 0..10 {
        if b1 == BASE1[i] && b2 == BASE2[i] {
            return SCORE[i];
        }
    }
    0
}

fn remove_inserts(src: &[i8]) -> Vec<i8> {
    let mut out = Vec::with_capacity(src.len());
    let mut skip = false;
    for &c in src {
        if c == TERM_I8 {
            break;
        }
        if c == INSERT_I8 {
            skip = !skip;
            continue;
        }
        if !skip {
            out.push(c);
        }
    }
    out.push(TERM_I8);
    out
}

fn set_m(m: &mut [[char; MATY]; MATX], x: i32, y: i32, ch: char) {
    if x >= 0 && (x as usize) < MATX && y >= 0 && (y as usize) < MATY {
        m[x as usize][y as usize] = ch;
    }
}

fn get_m(m: &[[char; MATY]; MATX], x: i32, y: i32) -> char {
    if x >= 0 && (x as usize) < MATX && y >= 0 && (y as usize) < MATY {
        m[x as usize][y as usize]
    } else {
        ' '
    }
}

fn make_tv(
    seq: &[i8],
    mut idx: usize,
    m: &mut [[char; MATY]; MATX],
    x: &mut i32,
    y: &mut i32,
    orient: usize,
    mut tv: i32,
) -> usize {
    const UX: [i32; 4] = [1, 0, -1, 0];
    const UY: [i32; 4] = [0, 1, 0, -1];
    const VX: [i32; 4] = [0, -1, 0, 1];
    const VY: [i32; 4] = [1, 0, -1, 0];
    const LOOPU: [&[i32]; 26] = [
        &[0], &[0], &[0], &[0], &[0], &[0],
        &[1, 1, 1, 0, 0, -1, -1],
        &[1, 1, 1, 1, 0, -1, -1, -1],
        &[1, 1, 1, 1, 0, 0, -1, -1, -1],
        &[1, 1, 1, 1, 1, 0, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 0, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ];
    const LOOPV: [&[i32]; 26] = [
        &[0], &[0], &[0], &[0], &[0], &[0],
        &[0, 1, 1, 1, 1, 1, 1],
        &[-1, 1, 1, 1, 1, 1, 1, 1],
        &[-1, 1, 1, 1, 1, 1, 1, 1, 0],
        &[-1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
        &[-1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        &[-1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        &[-1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        &[-1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        &[-1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[-1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ];
    let mut px = *x;
    let mut py = *y;
    let mut stem = 0i32;
    if tv < 6 {
        px += UX[orient];
        py += UY[orient];
        for _ in 0..tv {
            px += VX[orient];
            py += VY[orient];
            set_m(m, px, py, cbase(seq[idx]));
            idx += 1;
        }
        py += (6 - tv) * VY[orient];
        *x = px;
        *y = py;
        return idx;
    }
    if tv > 25 {
        stem = if tv % 2 != 0 { (tv - 25) / 2 } else { (tv - 24) / 2 };
        tv -= 2 * stem;
    }
    for _ in 0..stem {
        px += UX[orient];
        py += UY[orient];
        set_m(m, px, py, cbase(seq[idx]));
        idx += 1;
    }
    let tvu = tv as usize;
    for i in 0..tvu {
        px += UX[orient] * LOOPU[tvu][i] + VX[orient] * LOOPV[tvu][i];
        py += UY[orient] * LOOPU[tvu][i] + VY[orient] * LOOPV[tvu][i];
        set_m(m, px, py, cbase(seq[idx]));
        idx += 1;
    }
    px += UX[orient] * LOOPU[tvu][tvu] + VX[orient] * LOOPV[tvu][tvu];
    py += UY[orient] * LOOPU[tvu][tvu] + VY[orient] * LOOPV[tvu][tvu];
    for _ in 0..stem {
        set_m(m, px, py, cbase(seq[idx]));
        idx += 1;
        px -= UX[orient];
        py -= UY[orient];
    }
    *x = px;
    *y = py;
    idx
}

fn make_clover(
    seq: &[i8],
    b: usize,
    e: usize,
    stemlength: usize,
    m: &mut [[char; MATY]; MATX],
    x: &mut i32,
    y: &mut i32,
    orient: usize,
) -> usize {
    const UX: [i32; 9] = [1, 0, -1, 0, 0, 1, 1, -1, -1];
    const UY: [i32; 9] = [0, 1, 0, -1, 1, -1, 1, 1, -1];
    const VX: [i32; 9] = [0, -1, 0, 1, 1, 1, 1, -1, -1];
    const VY: [i32; 9] = [1, 0, -1, 0, 0, 0, 0, 0, 0];
    const LOOPU: [&[i32]; 18] = [
        &[-1], &[0, -1], &[0, 0, -1], &[0, 1, -1, -1], &[0, 1, 0, -1, -1],
        &[0, 1, 0, 0, -1, -1], &[0, 1, 1, 0, -1, -1, -1], &[0, 1, 1, 0, 0, -1, -1, -1],
        &[0, 1, 1, 1, 0, -1, -1, -1, -1], &[0, 1, 1, 1, 0, 0, -1, -1, -1, -1],
        &[0, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1],
    ];
    const LOOPV: [&[i32]; 18] = [
        &[2], &[1, 1], &[0, 1, 1], &[-1, 2, 2, -1], &[-1, 1, 1, 2, -1],
        &[-1, 1, 1, 1, 1, -1], &[-1, 0, 1, 1, 1, 1, -1], &[-1, 0, 1, 1, 1, 1, 0, -1],
        &[-1, 0, 1, 1, 1, 1, 0, 0, -1], &[-1, 0, 0, 1, 1, 1, 1, 0, 0, -1],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 0, 0, -1],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1],
    ];
    const DLOOPU: [&[i32]; 18] = [
        &[-1], &[0, -1], &[0, 0, -1], &[0, 1, -1, -1], &[0, 1, 0, -1, -1],
        &[0, 1, 0, 0, -1, -1], &[0, 1, 1, 0, -1, -1, -1], &[0, 1, 1, 0, 0, -1, -1, -1],
        &[0, 1, 1, 0, 0, 0, -1, -1, -1], &[0, 1, 1, 1, 0, 0, -1, -1, -1, -1],
        &[0, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1],
        &[0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1],
    ];
    const DLOOPV: [&[i32]; 18] = [
        &[2], &[1, 1], &[0, 1, 1], &[-1, 2, 2, -1], &[-1, 1, 1, 2, -1],
        &[-1, 1, 1, 1, 1, -1], &[-1, 0, 1, 1, 1, 1, -1], &[-1, 0, 1, 1, 1, 1, 0, -1],
        &[-1, 0, 1, 1, 1, 1, 1, -1, -1], &[-1, 0, 0, 1, 1, 1, 1, 0, 0, -1],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 0, 0, -1],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1],
        &[-1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1],
    ];
    const BOND1: [char; 4] = [' ', '+', '!', ':'];
    const BOND2: [char; 4] = [' ', '+', '-', '.'];

    let mut px = *x;
    let mut py = *y;
    let mut s = b;
    let se_stem = b + stemlength;
    while s < se_stem {
        set_m(m, px, py, cbase(seq[s]));
        s += 1;
        px += UX[orient];
        py += UY[orient];
    }
    let l = (e as isize - b as isize - 2 * stemlength as isize).max(0) as usize;
    if l < 18 {
        if orient == 3 {
            for i in 0..l {
                px += UX[orient] * DLOOPU[l][i] + VX[orient] * DLOOPV[l][i];
                py += UY[orient] * DLOOPU[l][i] + VY[orient] * DLOOPV[l][i];
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            px += UX[orient] * DLOOPU[l][l] + VX[orient] * DLOOPV[l][l];
            py += UY[orient] * DLOOPU[l][l] + VY[orient] * DLOOPV[l][l];
        } else {
            for i in 0..l {
                px += UX[orient] * LOOPU[l][i] + VX[orient] * LOOPV[l][i];
                py += UY[orient] * LOOPU[l][i] + VY[orient] * LOOPV[l][i];
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            px += UX[orient] * LOOPU[l][l] + VX[orient] * LOOPV[l][l];
            py += UY[orient] * LOOPU[l][l] + VY[orient] * LOOPV[l][l];
        }
    } else {
        let ylgh = (((l as i32) >> 2) - 2) >> 1;
        let ylg = (ylgh << 1) + 2;
        let xlgd = l as i32 - ylg - 2 * ylgh + 1;
        let xlg = (xlgd + 1) >> 1;
        let pxb = px - ylgh * VX[orient];
        let pyb = py - ylgh * VY[orient];
        let pxe = px + xlg * UX[orient] + (ylg - ylgh + 1) * VX[orient];
        let pye = py + xlg * UY[orient] + (ylg - ylgh + 1) * VY[orient];
        if pxb < 0
            || pxb >= MATX as i32
            || pyb < 0
            || pyb >= MATY as i32
            || pxe < 0
            || pxe >= MATX as i32
            || pye < 0
            || pye >= MATY as i32
        {
            px += UX[orient] * LOOPU[0][0] + VX[orient] * LOOPV[0][0];
            py += UY[orient] * LOOPU[0][0] + VY[orient] * LOOPV[0][0];
        } else {
            for _ in 0..ylgh {
                px -= VX[orient];
                py -= VY[orient];
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            for _ in 0..xlg {
                px += UX[orient];
                py += UY[orient];
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            for _ in 1..ylg {
                px += VX[orient];
                py += VY[orient];
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            px += VX[orient];
            py += VY[orient];
            if (xlgd & 1) == 0 {
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            for _ in 0..xlg {
                px -= UX[orient];
                py -= UY[orient];
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            for _ in 1..ylgh {
                px -= VX[orient];
                py -= VY[orient];
                set_m(m, px, py, cbase(seq[s]));
                s += 1;
            }
            px -= UX[orient] + VX[orient];
            py -= UY[orient] + VY[orient];
        }
    }

    let mut sb2 = e - stemlength;
    while sb2 < e {
        let ch = cbase(seq[sb2]);
        sb2 += 1;
        set_m(m, px, py, ch);
        let pair = get_m(m, px - 2 * VX[orient], py - 2 * VY[orient]);
        let bm = base_match(ch, pair);
        let bch = match orient {
            0 | 2 => BOND1[bm],
            _ => BOND2[bm],
        };
        set_m(m, px - VX[orient], py - VY[orient], bch);
        px -= UX[orient];
        py -= UY[orient];
    }
    *x = px;
    *y = py;
    e
}

fn make_dv(
    seq: &[i8],
    mut idx: usize,
    m: &mut [[char; MATY]; MATX],
    dloop: i32,
    orient: usize,
    xp: &mut i32,
    yp: &mut i32,
) -> usize {
    const UX: [i32; 5] = [1, 0, -1, 0, 0];
    const UY: [i32; 5] = [0, 1, 0, -1, 1];
    const VX: [i32; 5] = [0, -1, 0, 1, 1];
    const VY: [i32; 5] = [1, 0, -1, 0, 0];
    const LOOPU: [&[i32]; 22] = [
        &[-1], &[-1, 0], &[-1, -1, 1], &[-1, -1, 0, 1], &[-1, -1, 0, 0, 1],
        &[-1, -1, -1, 0, 1, 1], &[-1, -1, -1, 0, 0, 1, 1], &[-1, -1, -1, -1, 0, 1, 1, 1],
        &[-1, -1, -1, -1, 0, 0, 1, 1, 1], &[-1, -1, -1, -1, -1, 0, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, 0, 0, 1, 1, 1, 1], &[-1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, 0, 0, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, 0, -1, 0, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        &[-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ];
    const LOOPV: [&[i32]; 22] = [
        &[-6], &[-3, -3], &[-2, -2, -2], &[-2, -1, -1, -2], &[-1, -1, -2, -1, -1],
        &[-1, -1, -1, -1, -1, -1], &[0, -1, -1, -1, -1, -1, -1],
        &[0, -1, 0, -1, -1, -1, -1, -1], &[0, -1, 0, -1, -1, -1, 0, -1, -1],
        &[0, 0, -1, 0, -1, -1, -1, 0, -1, -1], &[0, 0, -1, 0, -1, -1, -1, 0, -1, 0, -1],
        &[0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, -1],
        &[0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, -1],
        &[0, 0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, -1],
        &[0, 0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, -1],
        &[0, 0, 0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, -1],
        &[0, 0, 0, 0, 0, -1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, -1],
        &[0, 0, 0, 0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, 0, -1],
        &[0, 0, 0, 0, 0, 0, -1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, -1],
        &[0, 0, 0, 0, 0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, 0, 0, -1],
        &[0, 0, 0, 0, 0, 0, 0, -1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, -1],
        &[0, 0, 0, 0, 0, 0, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, 0, 0, 0, -1],
    ];
    let mut x = *xp;
    let mut y = *yp;
    if dloop < 2 || dloop > 21 {
        x -= 1;
        y -= 6;
        idx += dloop.max(0) as usize;
        *xp = x;
        *yp = y;
        return idx;
    }
    let dl = dloop as usize;
    for i in 0..dl {
        x += UX[orient] * LOOPU[dl][i] + VX[orient] * LOOPV[dl][i];
        y += UY[orient] * LOOPU[dl][i] + VY[orient] * LOOPV[dl][i];
        set_m(m, x, y, cbase(seq[idx]));
        idx += 1;
    }
    x += UX[orient] * LOOPU[dl][dl] + VX[orient] * LOOPV[dl][dl];
    y += UY[orient] * LOOPU[dl][dl] + VY[orient] * LOOPV[dl][dl];
    *xp = x;
    *yp = y;
    idx
}

fn make_var(
    seq: &[i8],
    mut idx: usize,
    m: &mut [[char; MATY]; MATX],
    x: &mut i32,
    y: &mut i32,
    orient: usize,
    mut var: i32,
    varbp: i32,
) -> usize {
    const UX: [i32; 4] = [1, 0, -1, 0];
    const UY: [i32; 4] = [0, 1, 0, -1];
    const VX: [i32; 4] = [0, -1, 0, 1];
    const VY: [i32; 4] = [1, 0, -1, 0];
    const PREU: [[[i32; 4]; 5]; 4] = [
        [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
        [[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]],
        [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0]],
        [[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1]],
    ];
    const PREV: [[[i32; 4]; 5]; 4] = [
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [-1, 0, 0, 0]],
        [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0]],
        [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, -1, 0]],
        [[0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, -1], [0, 0, 0, -1], [0, 0, -1, -1]],
    ];
    const POSTU: [[[i32; 4]; 5]; 4] = [
        [[0, 0, 0, 0], [0, 0, 0, 0], [1, -1, 0, 0], [0, -1, 0, 0], [1, -1, -1, 0]],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, -1, 0, 0], [0, -1, 0, 0], [0, -1, -1, 0]],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, -1, 0, 0], [0, -1, -1, 0], [1, -1, -1, -1]],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, -1, 0, 0], [0, -1, -1, 0], [1, -1, -1, -1]],
    ];
    const POSTV: [[[i32; 4]; 5]; 4] = [
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1]],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1]],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1]],
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 1]],
    ];
    const LOOPU: [&[i32]; 10] = [
        &[2], &[1, 1], &[1, 1, 0], &[1, 0, 1, 0], &[1, 1, 0, 0, 0],
        &[1, 1, 1, -1, -1, 1], &[1, 1, 1, 0, 0, -1, 0], &[1, 1, 1, 1, 0, -1, -1, 0],
        &[1, 1, 1, 1, 0, 0, -1, -1, 0], &[1, 1, 1, 1, 1, 0, -1, -1, -1, 0],
    ];
    const LOOPV: [&[i32]; 10] = [
        &[3], &[1, 2], &[0, 1, 2], &[0, 1, 1, 1], &[-1, 1, 1, 1, 1],
        &[-1, 0, 1, 1, 1, 1], &[-1, -1, 1, 1, 1, 1, 1], &[-1, -1, 0, 1, 1, 1, 1, 1],
        &[-1, -1, -1, 1, 1, 1, 1, 1, 1], &[-1, -1, -1, 0, 1, 1, 1, 1, 1, 1],
    ];

    let mut px = *x;
    let mut py = *y;
    var = var.clamp(0, 30);

    if varbp > 0 {
        let b = ((varbp >> 10) & 0x1f) as usize;
        let stem = (varbp & 0x1f) as usize;
        let e = stem + (((varbp >> 5) & 0x1f) as usize);
        let p_i = var - e as i32;
        if b <= 3 && (1..=4).contains(&p_i) {
            let p = p_i as usize;
            let pxf = px + 2 * UX[orient] + 3 * VX[orient];
            let pyf = py + 2 * UY[orient] + 3 * VY[orient];
            for i in 0..b {
                px += UX[orient] * PREU[b][p][i] + VX[orient] * PREV[b][p][i];
                py += UY[orient] * PREU[b][p][i] + VY[orient] * PREV[b][p][i];
                set_m(m, px, py, cbase(seq[idx]));
                idx += 1;
            }
            px += UX[orient] * PREU[b][p][b] + VX[orient] * PREV[b][p][b];
            py += UY[orient] * PREU[b][p][b] + VY[orient] * PREV[b][p][b];
            idx = make_clover(seq, idx, idx + (e - b), stem, m, &mut px, &mut py, orient + 5);
            for i in 0..p {
                px += UX[orient] * POSTU[b][p][i] + VX[orient] * POSTV[b][p][i];
                py += UY[orient] * POSTU[b][p][i] + VY[orient] * POSTV[b][p][i];
                set_m(m, px, py, cbase(seq[idx]));
                idx += 1;
            }
            *x = pxf;
            *y = pyf;
            return idx;
        }
    }

    let stem = if var > 9 {
        if var % 2 != 0 { (var - 7) / 2 } else { (var - 6) / 2 }
    } else {
        0
    };
    let l = (var - 2 * stem) as usize;
    for _ in 0..stem {
        px += UX[orient] - VX[orient];
        py += UY[orient] - VY[orient];
        set_m(m, px, py, cbase(seq[idx]));
        idx += 1;
    }
    for i in 0..l {
        px += UX[orient] * LOOPU[l][i] + VX[orient] * LOOPV[l][i];
        py += UY[orient] * LOOPU[l][i] + VY[orient] * LOOPV[l][i];
        set_m(m, px, py, cbase(seq[idx]));
        idx += 1;
    }
    px += UX[orient] * LOOPU[l][l] + VX[orient] * LOOPV[l][l];
    py += UY[orient] * LOOPU[l][l] + VY[orient] * LOOPV[l][l];
    for _ in 0..stem {
        set_m(m, px, py, cbase(seq[idx]));
        idx += 1;
        px -= UX[orient] - VX[orient];
        py -= UY[orient] - VY[orient];
    }
    *x = px;
    *y = py;
    idx
}

fn build_trna(g: &mut Gene, m: &mut [[char; MATY]; MATX], mut x: i32, mut y: i32, cfg: &Config) {
    const BOND2: [char; 4] = [' ', '+', '-', '.'];
    g.varbp = find_var_hairpin(g);
    let rseq = remove_inserts(&g.seq);
    let mut idx = 0usize;
    for _ in 0..g.astem1 {
        set_m(m, x, y, cbase(rseq[idx]));
        idx += 1;
        y -= 1;
    }
    if g.spacer1 > 0 {
        x -= 1;
        if g.spacer1 >= 3 {
            set_m(m, x, y + 1, cbase(rseq[idx]));
            idx += 1;
        }
        set_m(m, x, y, cbase(rseq[idx]));
        idx += 1;
        y -= 1;
        x -= 1;
        if g.spacer1 >= 2 {
            set_m(m, x, y, cbase(rseq[idx]));
            idx += 1;
        }
        if g.spacer2 < 2 || g.spacer1 > 1 {
            x -= 1;
            y -= 1;
        }
    }
    if g.dstem > 0 {
        let e = (2 * g.dstem + g.dloop) as usize;
        idx = make_clover(&rseq, idx, idx + e, g.dstem as usize, m, &mut x, &mut y, 2);
        if g.spacer2 > 1 {
            x -= 1;
        }
        y -= 1;
        if g.spacer2 > 0 {
            set_m(m, x, y, cbase(rseq[idx]));
            idx += 1;
        }
        y -= 1;
        if g.spacer2 > 1 {
            if g.spacer1 > 1 {
                x += 1;
            }
            set_m(m, x, y, cbase(rseq[idx]));
            idx += 1;
            if g.spacer1 < 2 {
                y -= 1;
            }
        }
        x += 1;
    } else {
        idx = make_dv(&rseq, idx, m, g.dloop, 0, &mut x, &mut y);
    }
    let ec = (2 * g.cstem + g.cloop) as usize;
    idx = make_clover(&rseq, idx, idx + ec, g.cstem as usize, m, &mut x, &mut y, 3);
    if g.tstem > 0 {
        idx = make_var(&rseq, idx, m, &mut x, &mut y, 0, g.var, g.varbp);
        let et = (2 * g.tstem + g.tloop) as usize;
        idx = make_clover(&rseq, idx, idx + et, g.tstem as usize, m, &mut x, &mut y, 0);
        y += 1;
    } else {
        idx = make_tv(&rseq, idx, m, &mut x, &mut y, 0, g.tloop);
    }
    for _ in 0..g.astem2 {
        let c = rseq.get(idx).copied().unwrap_or(TERM_I8);
        idx += 1;
        if c < 0 {
            break;
        }
        let ch = cbase(c);
        set_m(m, x, y, ch);
        let bm = base_match(ch, get_m(m, x - 2, y));
        set_m(m, x - 1, y, BOND2[bm]);
        y += 1;
    }
    let e_tail = if cfg.aataildisp { ASTEM2_EXTD as i32 } else { g.aatail };
    let j = e_tail.min(2);
    for _ in 0..j {
        let c = rseq.get(idx).copied().unwrap_or(TERM_I8);
        idx += 1;
        if c < 0 {
            break;
        }
        set_m(m, x, y, cbase(c));
        x += 1;
        y += 1;
    }
    for _ in 0..(e_tail - j) {
        let c = rseq.get(idx).copied().unwrap_or(TERM_I8);
        idx += 1;
        if c < 0 {
            break;
        }
        set_m(m, x, y, cbase(c));
        x += 1;
    }
}

fn build_tmrna(g: &Gene, m: &mut [[char; MATY]; MATX], mut x: i32, mut y: i32, cfg: &Config) {
    const BOND2: [char; 4] = [' ', '+', '-', '.'];
    let rseq = remove_inserts(&g.eseq);
    let mut idx = g.asst as usize;
    for _ in 0..g.astem1 {
        set_m(m, x, y, cbase(rseq[idx]));
        idx += 1;
        y -= 1;
    }
    idx = make_dv(&rseq, idx, m, g.dloop, 0, &mut x, &mut y);
    let tarm = (2 * g.tstem + g.tloop) as usize;
    let e = if g.asst > 0 {
        (g.cstem - g.dloop - g.astem1 - g.asst + 54) as usize
    } else {
        (2 * g.cstem + g.cloop + g.nintron) as usize
    };
    idx = make_clover(&rseq, idx, idx + e, g.cstem as usize, m, &mut x, &mut y, 3);
    idx = make_var(&rseq, idx, m, &mut x, &mut y, 0, g.var, g.varbp);
    idx = make_clover(&rseq, idx, idx + tarm, g.tstem as usize, m, &mut x, &mut y, 0);
    y += 1;
    for _ in 0..g.astem2 {
        let c = rseq.get(idx).copied().unwrap_or(TERM_I8);
        idx += 1;
        if c == TERM_I8 {
            break;
        }
        let ch = cbase(c);
        set_m(m, x, y, ch);
        let bm = base_match(ch, get_m(m, x - 2, y));
        set_m(m, x - 1, y, BOND2[bm]);
        y += 1;
    }
    let e_tail = if cfg.aataildisp { ASTEM2_EXTD as i32 } else { g.aatail };
    let j = e_tail.min(2);
    for _ in 0..j {
        let c = rseq.get(idx).copied().unwrap_or(TERM_I8);
        idx += 1;
        if c == TERM_I8 {
            break;
        }
        set_m(m, x, y, cbase(c));
        x += 1;
        y += 1;
    }
    for _ in 0..(e_tail - j) {
        let c = rseq.get(idx).copied().unwrap_or(TERM_I8);
        idx += 1;
        if c == TERM_I8 {
            break;
        }
        set_m(m, x, y, cbase(c));
        x += 1;
    }
}

fn xcopy(m: &mut [[char; MATY]; MATX], mut x: usize, y: usize, s: &str) {
    for ch in s.chars() {
        if x >= MATX {
            break;
        }
        m[x][y] = ch;
        x += 1;
    }
}

fn disp_matrix<W: Write>(w: &mut W, m: &[[char; MATY]; MATX], ylines: usize) -> io::Result<()> {
    for i in (0..ylines).rev() {
        let mut k = MATX - 1;
        while k > 0 && m[k][i] == ' ' {
            k -= 1;
        }
        for j in 0..=k {
            write!(w, "{}", m[j][i])?;
        }
        writeln!(w)?;
    }
    writeln!(w)?;
    Ok(())
}

fn disp_gene(g: &mut Gene, m: &mut [[char; MATY]; MATX], cfg: &Config) {
    match g.genetype {
        GeneType::TmRna => {
            build_tmrna(g, m, 13, 27, cfg);
            xcopy(m, 4, 3, "tmRNA (tRNA domain)");
        }
        GeneType::TRna => {
            build_trna(g, m, 13, 27, cfg);
            let nm = gene_name(g, cfg);
            xcopy(m, 4, 3, &nm);
        }
        _ => {}
    }
    let loc = format!("Sequence {}", gene_position(g, cfg));
    xcopy(m, 4, 1, &loc);
    let gc = gc_content(g);
    let stat = format!("{} bases, %GC = {:2.1}", g.nbase, 100.0 * gc);
    xcopy(m, 4, 2, &stat);
    if cfg.reportpseudogenes && pseudogene(g) {
        xcopy(m, 4, 4, "Possible Pseudogene");
    }
    if cfg.energydisp > 0 {
        let sc = format!("Score = {}\n", fmt_g(g.energy));
        xcopy(m, 4, 0, &sc);
    }
}

fn write_trna_score<W: Write>(w: &mut W, g: &Gene) -> io::Result<()> {
    if g.genetype != GeneType::TRna {
        return Ok(());
    }
    const A: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const C: [f64; 6] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    const G: [f64; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    const T: [f64; 6] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    let u: Vec<u8> = g.seq.iter().map(|&b| base_to_u8(b)).collect();
    let tarm = (2 * g.tstem + g.tloop) as usize;
    let tpos = (g.astem1 + g.spacer1 + g.dloop + 2 * g.dstem + 1 + 2 * g.cstem + g.cloop + g.var) as usize;
    let mut s = tpos + g.tstem as usize - 1;
    let mut eta = 6.0
        * (G[u[s] as usize] + T[u[s + 1] as usize] + T[u[s + 2] as usize] + C[u[s + 3] as usize])
        + 3.0 * A[u[s + 1] as usize];
    s = (s as isize + g.tloop as isize - 3) as usize;
    eta += 2.0
        * (G[u[s] as usize]
            + A[u[s + 1] as usize]
            + T[u[s + 3] as usize]
            + C[u[s + 4] as usize]
            + C[u[s + 5] as usize]);
    for k in 0..(g.tstem as usize) {
        eta += BEM[u[tpos + k] as usize][u[tpos + tarm - 1 - k] as usize];
    }
    eta += BEM[u[tpos + g.tstem as usize] as usize][u[tpos + g.tstem as usize + 4] as usize];
    eta -= 3.0 * (5 - g.tstem) as f64;
    if g.tloop > 7 {
        eta -= 3.0 * (g.tloop - 7) as f64;
    } else {
        eta -= 3.0 * (7 - g.tloop) as f64;
    }
    let astart = usize::from(g.astem1 > 7);
    let mut ea = 0.0;
    for k in 0..7usize {
        ea += BEM[u[astart + k] as usize][u[tpos + tarm + 6 - k] as usize];
    }
    let evls = if g.var > 17 {
        vloop_stability(&u, tpos - g.var as usize, g.var as usize).0
    } else {
        0.0
    };
    writeln!(w)?;
    writeln!(w, "               T-arm score: {}", fmt_g(eta))?;
    writeln!(w, "              A-stem score: {}", fmt_g(ea))?;
    writeln!(w, "          V-loop stability: {}", fmt_g(evls))?;
    writeln!(w)?;
    Ok(())
}

fn write_tmrna_score<W: Write>(w: &mut W, g: &Gene, cfg: &Config) -> io::Result<()> {
    if g.genetype != GeneType::TmRna {
        return Ok(());
    }
    const GTEMPLATE: [u32; 6] = [0x00, 0x00, 0x11, 0x00, 0x00, 0x00];
    const TAGEND_SCORE: [f64; 4] = [36.0, 66.0, 62.0, 72.0];
    const NPS: [u8; 105] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,
        1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 2, 1, 0, 0, 0, 0, 2, 1, 1, 1,
        1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    const A: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const C: [f64; 6] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    const G: [f64; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    const K: [f64; 6] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    const R: [f64; 6] = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    const T: [f64; 6] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    const Y: [f64; 6] = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    const NA_P: [f64; 6] = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    const NV_P: [f64; 6] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    const NM_P: [f64; 6] = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    let u: Vec<u8> = g.eseq.iter().map(|&b| base_to_u8(b)).collect();
    let tarm = (2 * g.tstem + g.tloop) as usize;
    let s = (g.tps - 7) as usize;
    let mut er = A[u[s + 1] as usize]
        + 2.0 * T[u[s + 2] as usize]
        + C[u[s + 2] as usize]
        + 3.0 * A[u[s + 3] as usize]
        + R[u[s + 4] as usize]
        + Y[u[s + 6] as usize]
        + 3.0 * G[u[s + 7] as usize]
        + C[u[s + 8] as usize];
    if cfg.tmstrict {
        er -= NV_P[u[s + 10] as usize]
            + NV_P[u[s + 11] as usize]
            + NM_P[u[s + 14] as usize]
            + NA_P[u[s + 17] as usize];
    }
    er *= 4.0;
    let s2 = (g.tpe - 8) as usize;
    let te = (((NPS[((u[s2] as usize) << 4) + ((u[s2 + 1] as usize) << 2) + u[s2 + 2] as usize] & 1) as usize) << 1)
        | ((NPS[((u[s2 + 3] as usize) << 4) + ((u[s2 + 4] as usize) << 2) + u[s2 + 5] as usize] & 1) as usize);
    let et = TAGEND_SCORE[te];
    let (eal, ehairpin, euhairpin) = if cfg.tmstrict {
        let mut eal_v = 0.0;
        let mut j = -3isize;
        while j < 6 {
            let mut tv = u[(s2 as isize + j) as usize] as usize;
            j += 1;
            tv = (tv << 2) | (u[(s2 as isize + j) as usize] as usize);
            j += 1;
            if tv == 9 {
                eal_v = (11 + 2 * ((j + 1) / 3)) as f64;
            }
            j += 1;
        }
        (
            eal_v,
            find_taghairpin(&u, s2 + 8),
            find_tag_upstream_hairpin(&u, (g.tps - 10) as usize),
        )
    } else {
        (15.0, 16.0, 15.0)
    };
    let (tpos, ed) = if g.asst > 0 {
        ((g.cstem + g.var + 54) as usize, 0.0)
    } else {
        let tp = (g.astem1 + g.dloop + 2 * g.cstem + g.nintron + g.var) as usize;
        (tp, 0.001 * (g.tps as isize - tp as isize) as f64)
    };
    let sv = tpos + g.tstem as usize - 10;
    let mut egga = (K[u[sv] as usize] + G[u[sv + 1] as usize] + A[u[sv + 2] as usize])
        .max(K[u[sv + 1] as usize] + G[u[sv + 2] as usize] + A[u[sv + 3] as usize])
        * 6.0;
    if egga < 18.0 {
        egga = 0.0;
    }
    let st = tpos + tarm + 4;
    let etcca = 10.0
        * (T[u[st] as usize]
            + C[u[st + 1] as usize]
            + C[u[st + 2] as usize]
            + A[u[st + 3] as usize]);
    let sa = g.asst as usize;
    let egg = 7.0 * (G[u[sa + 1] as usize] + G[u[sa + 2] as usize]);
    let mut edgg = 0.0;
    let sd = sa + g.astem1 as usize;
    let mut rbits = GTEMPLATE[u[sd + 3] as usize];
    for p in (sd + 4)..(sd + 7) {
        rbits = (rbits >> 4) + GTEMPLATE[u[p] as usize];
        if (rbits & 3) == 2 {
            edgg = 14.0;
            break;
        }
    }
    let mut sp = tpos + g.tstem as usize - 1;
    let mut eta = if cfg.tmstrict && g.asst == 0 {
        6.0 * (G[u[sp] as usize] + T[u[sp + 1] as usize] + T[u[sp + 2] as usize] + C[u[sp + 3] as usize])
            + 3.0 * A[u[sp + 1] as usize]
    } else {
        6.0 * (G[u[sp] as usize]
            + (G[u[sp + 1] as usize] + T[u[sp + 1] as usize])
            + (G[u[sp + 2] as usize] + T[u[sp + 2] as usize])
            + C[u[sp + 3] as usize])
            + 3.0 * A[u[sp + 1] as usize]
    };
    sp = (sp as isize + g.tloop as isize - 3) as usize;
    eta += 2.0
        * (G[u[sp] as usize]
            + A[u[sp + 1] as usize]
            + T[u[sp + 3] as usize]
            + C[u[sp + 4] as usize]
            + C[u[sp + 5] as usize]);
    for k in 0..(g.tstem as usize) {
        eta += BEM[u[tpos + k] as usize][u[tpos + tarm - 1 - k] as usize];
    }
    eta += BEM[u[tpos + g.tstem as usize] as usize][u[tpos + g.tstem as usize + 4] as usize];
    eta -= 3.0 * (5 - g.tstem) as f64;
    if g.tloop > 7 {
        eta -= 3.0 * (g.tloop - 7) as f64;
    } else {
        eta -= 3.0 * (7 - g.tloop) as f64;
    }
    eta *= 1.59;
    let sc = sa + g.astem1 as usize + g.dloop as usize;
    let mut ec = 0.0;
    for k in 0..(g.cstem as usize) {
        ec += TMBEM[u[sc + k] as usize][u[tpos - g.var as usize - 1 - k] as usize];
    }
    let mut ea = 0.0;
    for k in 0..(g.astem1 as usize) {
        ea += BEM[u[sa + k] as usize][u[tpos + tarm + g.astem1 as usize - 1 - k] as usize];
    }
    let esp = if (g.tpe - g.tps) < 24 { -15.0 } else { 0.0 };
    let e = er + et + ed + eal + esp + egga + egg + etcca + eta + ec + ea + edgg + ehairpin + euhairpin;
    writeln!(w)?;
    writeln!(w, "     Resume sequence score: {}", fmt_g(er))?;
    writeln!(w, "Resume-Tarm distance score: {}", fmt_g(ed))?;
    writeln!(w, "         Tag peptide score: {}", fmt_g(et))?;
    writeln!(w, "     Tag end alanine score: {}", fmt_g(eal))?;
    writeln!(w, "         Short tag penalty: {}", fmt_g(esp))?;
    writeln!(w, "         Tag hairpin score: {}", fmt_g(ehairpin))?;
    writeln!(w, "Tag upstream hairpin score: {}", fmt_g(euhairpin))?;
    writeln!(w, "          V-loop GGA score: {}", fmt_g(egga))?;
    writeln!(w, "           A-stem GG score: {}", fmt_g(egg))?;
    writeln!(w, "         A-stem TCCA score: {}", fmt_g(etcca))?;
    writeln!(w, "           D-loop GG score: {}", fmt_g(edgg))?;
    writeln!(w, "               T-arm score: {}", fmt_g(eta))?;
    writeln!(w, "              C-stem score: {}", fmt_g(ec))?;
    writeln!(w, "              A-stem score: {}", fmt_g(ea))?;
    writeln!(w, "     C-stem + A-stem score: {}", fmt_g(ea + ec))?;
    writeln!(w, "               Total score: {}", fmt_g(e))?;
    writeln!(w, "          Normalised score: {}", fmt_g(cfg.nenergy(g)))?;
    writeln!(w)?;
    Ok(())
}

fn write_seq_lines<W: Write>(w: &mut W, seq: &[i8]) -> io::Result<()> {
    let mut col = 0;
    for &c in seq {
        if c < 0 {
            break;
        }
        write!(w, "{}", cbase(c))?;
        col += 1;
        if col >= 50 {
            writeln!(w)?;
            col = 0;
        }
    }
    if col > 0 {
        writeln!(w)?;
    }
    Ok(())
}

fn write_to_library<W: Write>(w: &mut W, g: &mut Gene, cfg: &Config) -> io::Result<()> {
    let kind = if cfg.mtrna { "mtRNA" } else { "tRNA" };
    write!(w, ">{}", g.name)?;
    if !g.name.to_ascii_uppercase().contains("RNA") {
        match g.genetype {
            GeneType::Cds => write!(w, " CDS")?,
            GeneType::SrpRna => write!(w, " srpRNA")?,
            GeneType::TmRna => {
                if g.asst > 0 {
                    write!(w, " Permuted")?;
                }
                write!(w, " tmRNA")?;
            }
            _ => {
                g.varbp = find_var_hairpin(g);
                if g.tstem == 0 {
                    write!(w, " TV-loop")?;
                } else if g.dstem == 0 {
                    write!(w, " D-loop")?;
                }
                let s = &g.seq[g.anticodon as usize..];
                match g.cloop {
                    6 => write!(w, " {kind}-???({}{})", cbase(s[0]), cbase(s[1]))?,
                    8 => write!(
                        w,
                        " {kind}-???({}{}{}{})",
                        cbase(s[0]),
                        cbase(s[1]),
                        cbase(s[2]),
                        cbase(s[3])
                    )?,
                    _ => write!(
                        w,
                        " {kind}-{}({}{}{})",
                        aa_name(s, cfg.geneticcode, &cfg.aamap),
                        cbase(s[0]),
                        cbase(s[1]),
                        cbase(s[2])
                    )?,
                }
            }
        }
    }
    if g.name.contains("bases)") {
        writeln!(w)?;
    } else {
        writeln!(w, " ({} bases)", g.nbase)?;
    }
    writeln!(w, "sequence =")?;
    write_seq_lines(w, &g.seq)?;
    if g.eseq.first().copied().unwrap_or(TERM_I8) >= 0 {
        writeln!(w, "extended sequence =")?;
        write_seq_lines(w, &g.eseq)?;
    }
    writeln!(w, "nbase = {}", g.nbase)?;
    writeln!(w, "sense = {}", usize::from(g.comp))?;
    writeln!(w, "start = {}", g.start)?;
    writeln!(w, "stop = {}", g.stop)?;
    writeln!(w, "astem1 = {}", g.astem1)?;
    writeln!(w, "astem2 = {}", g.astem2)?;
    writeln!(w, "atail = {}", g.aatail)?;
    writeln!(w, "spacer1 = {}", g.spacer1)?;
    writeln!(w, "spacer2 = {}", g.spacer2)?;
    writeln!(w, "dstem = {}", g.dstem)?;
    writeln!(w, "dloop = {}", g.dloop)?;
    writeln!(w, "cstem = {}", g.cstem)?;
    writeln!(w, "cloop = {}", g.cloop)?;
    writeln!(w, "anticodon = {}", g.anticodon)?;
    writeln!(w, "nintron = {}", g.nintron)?;
    writeln!(w, "intron = {}", g.intron)?;
    write!(w, "asst = {}", g.asst)?;
    if g.genetype == GeneType::TmRna && g.asst > 0 {
        write!(w, " permuted")?;
    }
    writeln!(w, "\ntps = {}", g.tps)?;
    writeln!(w, "tpe = {}", g.tpe)?;
    writeln!(w, "var = {}", g.var)?;
    writeln!(
        w,
        "varbp = {},{},{}",
        (g.varbp >> 10) & 0x1f,
        (g.varbp >> 5) & 0x1f,
        g.varbp & 0x1f
    )?;
    writeln!(w, "tstem = {}", g.tstem)?;
    writeln!(w, "tloop = {}", g.tloop)?;
    writeln!(w, "gc = {}\n", fmt_g(gc_content(g)))?;
    Ok(())
}
