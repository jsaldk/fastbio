use std::env;
use std::path::PathBuf;

use crate::tables::{AANAME, GENECODE_TAG};
use crate::types::{
    Config, BASE_A, BASE_C, BASE_G, BASE_T, LSEQ, MAMMAL_MT, MAXGCMOD, MAXINTRONLEN, MAXTRNALEN,
    METAZOAN_MT, NAMINOACID, NGENECODE, PSEUDOGENE_LEVEL, STANDARD, VERTEBRATE_MT,
};

#[derive(Debug)]
pub enum CliAction {
    Run(Config),
    Help,
    Version,
}

fn upcase_ascii(b: u8) -> u8 {
    if b >= b'a' {
        b.wrapping_sub(32)
    } else {
        b
    }
}

fn soft_contains(hay: &str, needle: &str) -> bool {
    hay.to_ascii_uppercase().contains(&needle.to_ascii_uppercase())
}

fn parse_dconvert<'a>(s: &'a str, r: &mut f64) -> &'a str {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut sgn = 1i32;
    if i < bytes.len() && bytes[i] == b'-' {
        sgn = -1;
        i += 1;
    } else if i < bytes.len() && bytes[i] == b'+' {
        i += 1;
    }
    let mut limit = 0usize;
    let mut shift = 0i32;
    let mut result = 0.0f64;
    if i < bytes.len() && bytes[i].is_ascii_digit() {
        result = (bytes[i] - b'0') as f64;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            limit += 1;
            if limit < 15 {
                result = result * 10.0 + (bytes[i] - b'0') as f64;
            }
            i += 1;
        }
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            limit += 1;
            if limit < 15 {
                result = result * 10.0 + (bytes[i] - b'0') as f64;
                shift += 1;
            }
            i += 1;
        }
    }
    let mut exponent = 0i32;
    let mut expsgn = 1i32;
    if i < bytes.len() && matches!(bytes[i], b'E' | b'e' | b'D' | b'd') {
        i += 1;
        if i < bytes.len() && bytes[i] == b'-' {
            expsgn = -1;
            i += 1;
        } else if i < bytes.len() && bytes[i] == b'+' {
            i += 1;
        }
        if i < bytes.len() && bytes[i].is_ascii_digit() {
            exponent = (bytes[i] - b'0') as i32;
            i += 1;
            let mut expshift = 0usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                exponent = exponent * 10 + (bytes[i] - b'0') as i32;
                i += 1;
                expshift += 1;
                if expshift > 3 {
                    break;
                }
            }
        }
    }
    result *= sgn as f64;
    let mut exp = exponent * expsgn - shift;
    if exp >= 0 {
        while exp > 0 {
            result *= 10.0;
            exp -= 1;
        }
    } else {
        while exp < 0 {
            result /= 10.0;
            exp += 1;
        }
    }
    *r *= 0.01 * result;
    &s[i..]
}

fn parse_lconvert(s: &str) -> (i64, &str) {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut sgn = 1i64;
    if i < bytes.len() && bytes[i] == b'-' {
        sgn = -1;
        i += 1;
    } else if i < bytes.len() && bytes[i] == b'+' {
        i += 1;
    }
    let mut result = 0i64;
    if i < bytes.len() && bytes[i].is_ascii_digit() {
        result = (bytes[i] - b'0') as i64;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            result = result * 10 + (bytes[i] - b'0') as i64;
            i += 1;
        }
    }
    (result * sgn, &s[i..])
}

fn process_genecode_switch(s: &str, cfg: &mut Config) -> Result<(), String> {
    cfg.geneticcode = STANDARD;
    cfg.gcfix = true;
    let bytes = s.as_bytes();
    if !bytes.is_empty() && bytes[0].is_ascii_digit() {
        let (val, _) = parse_lconvert(s);
        if val >= 0 && (val as usize) < NGENECODE {
            cfg.geneticcode = val as usize;
        }
    } else {
        // Match upstream's prefix-length matching against GENECODE_TAG
        // Note: upstream actually had a bug `while (c == *ss++)` vs intended `while ((c = *ss++))`
        // Let's match exact tag prefix case-insensitively (e.g. STD, VERT, YEAST, BACT, MET, INVERT, etc.)
        let upper = s.split(',').next().unwrap_or("").to_ascii_uppercase();
        let mut best: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, tag) in GENECODE_TAG.iter().enumerate() {
            let mut mlen = 0usize;
            for (a, b) in upper.bytes().zip(tag.bytes()) {
                if a != b {
                    break;
                }
                mlen += 1;
            }
            if mlen > best_len {
                best_len = mlen;
                best = Some(i);
            }
        }
        if let Some(m) = best {
            cfg.geneticcode = m;
        } else {
            return Err(format!("Don't know genetic code {s}"));
        }
    }

    cfg.gcmod.clear();
    let mut rest = s;
    while let Some(pos) = rest.find(',') {
        if cfg.gcmod.len() >= MAXGCMOD {
            return Err(format!("Too many genetic code modifications (max={MAXGCMOD})"));
        }
        let part = &rest[pos + 1..];
        let pb = part.as_bytes();
        let mut b = [BASE_A; 3];
        for k in 0..3 {
            if k < pb.len() {
                match upcase_ascii(pb[k]) {
                    b'C' => b[k] = BASE_C,
                    b'G' => b[k] = BASE_G,
                    b'T' | b'U' => b[k] = BASE_T,
                    _ => b[k] = BASE_A,
                }
            }
        }
        let anticodon =
            ((BASE_T - b[2]) as usize) << 4 | ((BASE_T - b[1]) as usize) << 2 | ((BASE_T - b[0]) as usize);
        let Some(eq_pos) = part.find('=') else {
            break;
        };
        let aa_str = &part[eq_pos + 1..];
        let ab = aa_str.as_bytes();
        if ab.len() >= 3 {
            for i in 0..NAMINOACID {
                let nb = AANAME[i].as_bytes();
                if nb.len() >= 3
                    && upcase_ascii(ab[0]) == upcase_ascii(nb[0])
                    && upcase_ascii(ab[1]) == upcase_ascii(nb[1])
                    && upcase_ascii(ab[2]) == upcase_ascii(nb[2])
                {
                    cfg.aamap[cfg.geneticcode][anticodon] = i;
                    cfg.gcmod.push(anticodon);
                    break;
                }
            }
        }
        rest = part;
    }
    Ok(())
}

pub fn default_threads() -> usize {
    if let Ok(v) = env::var("ARAGORN_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    avail.min(16).max(1)
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let mut cfg = Config::default();
    cfg.raw_argv = args.to_vec();
    let mut explicit_threads: Option<usize> = None;

    let mut filecounter = 0usize;
    let mut i = 1usize;
    while i < args.len() {
        let arg = &args[i];

        if arg == "--help" {
            return Ok(CliAction::Help);
        }
        if arg == "--version" {
            return Ok(CliAction::Version);
        }
        if arg == "--threads" {
            i += 1;
            if i >= args.len() {
                return Err("--threads requires a positive integer argument".to_string());
            }
            let n: usize = args[i]
                .parse()
                .map_err(|_| format!("Invalid --threads value: {}", args[i]))?;
            if n == 0 {
                return Err("--threads must be >= 1".to_string());
            }
            explicit_threads = Some(n);
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--threads=") {
            let n: usize = val
                .parse()
                .map_err(|_| format!("Invalid --threads value: {val}"))?;
            if n == 0 {
                return Err("--threads must be >= 1".to_string());
            }
            explicit_threads = Some(n);
            i += 1;
            continue;
        }

        if arg == "-" {
            if filecounter == 0 {
                cfg.use_stdin = true;
                filecounter += 1;
            } else {
                return Err(format!("-{arg} not recognised, type aragorn -h for help"));
            }
            i += 1;
            continue;
        }

        if arg.starts_with('-') && arg.len() >= 2 {
            let s = &arg[1..];
            let sb = s.as_bytes();
            let lv = arg.len();
            let c1 = upcase_ascii(sb[0]);
            let c2 = if lv > 2 { upcase_ascii(sb[1]) } else { b' ' };
            let c3 = if lv > 3 { upcase_ascii(sb[2]) } else { b' ' };
            let c4 = if lv > 4 { upcase_ascii(sb[3]) } else { b' ' };

            match c1 {
                b'E' => {
                    cfg.energydisp = if c2 == b'S' { 2 } else { 1 };
                }
                b'A' => {
                    if c2 == b'7' {
                        cfg.extastem = false;
                    } else if c2 == b'A' {
                        cfg.matchacceptor = true;
                    } else {
                        cfg.secstructdisp = true;
                    }
                }
                b'B' => {
                    if c2 == b'R' {
                        cfg.seqdisp = 2;
                    } else {
                        cfg.libflag = 1;
                    }
                }
                b'X' => {
                    cfg.libflag = 2;
                }
                b'W' => {
                    if cfg.batch < 1 {
                        cfg.batch = 1;
                    }
                }
                b'V' => {
                    cfg.verbose = true;
                }
                b'S' => {
                    if c2 == b'S' {
                        cfg.sp1max = 2;
                        cfg.sp2min = 1;
                        cfg.sp2max = 1;
                    } else if c2 == b'E' {
                        if cfg.seqdisp < 1 {
                            cfg.seqdisp = 1;
                        }
                    } else if c2 == b'C' || c2 == b'-' {
                        cfg.both = 1;
                    } else {
                        cfg.both = 0;
                    }
                }
                b'F' => {
                    if soft_contains(s, "O") {
                        cfg.batch = 2;
                        if soft_contains(s, "S") {
                            cfg.batch |= 0x4;
                        }
                        if soft_contains(s, "N") {
                            cfg.batch |= 0x8;
                        }
                        if soft_contains(s, "C") {
                            cfg.batch |= 0x10;
                        }
                    } else if soft_contains(s, "C") {
                        cfg.seqdisp = 4;
                    } else {
                        cfg.seqdisp = 3;
                    }
                }
                b'D' => {
                    cfg.both = 2;
                }
                b'L' => {
                    cfg.linear = true;
                }
                b'C' => {
                    if c2 == b'7' {
                        cfg.cloop7 = true;
                    } else {
                        cfg.linear = false;
                    }
                }
                b'J' => {
                    if lv > 2 {
                        if c2 == b'R' {
                            cfg.aataildiv = true;
                        }
                        if c3 == b'4' {
                            cfg.aataildisp = true;
                        }
                    } else {
                        cfg.aataildisp = true;
                    }
                }
                b'1' => {
                    cfg.minintronlen = 10;
                }
                b'I' => {
                    let mut idx = 0usize;
                    let mut rem_lv = lv;
                    if c2 == b'O' {
                        cfg.ioverlay = true;
                        idx += 1;
                        rem_lv -= 1;
                    } else if c2 == b'F' {
                        cfg.ifixedpos = true;
                        idx += 1;
                        rem_lv -= 1;
                    } else if c2 == b'R' {
                        cfg.ireportminintronlen = true;
                        idx += 1;
                        rem_lv -= 1;
                    }
                    if c3 == b'O' {
                        cfg.ioverlay = true;
                        idx += 1;
                        rem_lv -= 1;
                    } else if c3 == b'F' {
                        cfg.ifixedpos = true;
                        idx += 1;
                        rem_lv -= 1;
                    } else if c3 == b'R' {
                        cfg.ireportminintronlen = true;
                        idx += 1;
                        rem_lv -= 1;
                    }
                    if c4 == b'O' {
                        cfg.ioverlay = true;
                        idx += 1;
                        rem_lv -= 1;
                    } else if c4 == b'F' {
                        cfg.ifixedpos = true;
                        idx += 1;
                        rem_lv -= 1;
                    } else if c4 == b'R' {
                        cfg.ireportminintronlen = true;
                        idx += 1;
                        rem_lv -= 1;
                    }
                    if rem_lv > 2 {
                        let (l1, rest) = parse_lconvert(&s[idx + 1..]);
                        if let Some(after_comma) = rest.strip_prefix(',') {
                            if cfg.ireportminintronlen {
                                cfg.minintronlenreport = l1 as i32;
                            } else {
                                cfg.minintronlen = l1 as i32;
                            }
                            let (l2, _) = parse_lconvert(after_comma);
                            cfg.maxintronlen = l2 as i32;
                        } else {
                            cfg.maxintronlen = l1 as i32;
                        }
                        let max_allowed = (LSEQ - MAXTRNALEN) as i32;
                        if cfg.maxintronlen > max_allowed {
                            cfg.maxintronlen = max_allowed;
                        }
                        if cfg.maxintronlen > MAXINTRONLEN as i32 {
                            cfg.maxintronlen = MAXINTRONLEN as i32;
                        }
                        if cfg.minintronlen < 0 || cfg.maxintronlen < cfg.minintronlen {
                            return Err(format!("{arg} not understood, type aragorn -h for help"));
                        }
                        if cfg.minintronlenreport < 0 || cfg.maxintronlen < cfg.minintronlenreport {
                            return Err(format!("{arg} not understood, type aragorn -h for help"));
                        }
                    } else {
                        cfg.maxintronlen = MAXINTRONLEN as i32;
                    }
                }
                b'T' => {
                    if c2 == b'V' {
                        cfg.tvloop = false;
                    } else {
                        cfg.trna = true;
                        if lv > 2 {
                            let rest = parse_dconvert(&s[1..], &mut cfg.trnathresh);
                            if let Some(after) = rest.strip_prefix(',') {
                                parse_dconvert(after, &mut cfg.ttarmthresh);
                            }
                        }
                    }
                }
                b'M' => {
                    if c2 == b'T' {
                        cfg.mtrna = true;
                        if !cfg.gcfix {
                            cfg.geneticcode = METAZOAN_MT;
                        }
                        if lv > 3 {
                            let mut sub = &s[2..];
                            let sub_up = sub.to_ascii_uppercase();
                            // Handle extended genetic-code shorthand aliases cleanly if passed
                            if sub_up == "MET" {
                                cfg.geneticcode = METAZOAN_MT;
                                sub = "";
                            } else if sub_up == "VERT" {
                                cfg.geneticcode = VERTEBRATE_MT;
                                sub = "";
                            } else if sub_up == "INV" || sub_up == "INVERT" {
                                cfg.geneticcode = 5;
                                sub = "";
                            } else if sub_up == "YEAST" {
                                cfg.geneticcode = 3;
                                sub = "";
                            } else if sub_up == "PP" || sub_up == "PROT" {
                                cfg.geneticcode = 4;
                                sub = "";
                            } else if sub_up == "CILIATE" {
                                cfg.geneticcode = 6;
                                sub = "";
                            } else if sub_up == "FLATWORM" {
                                cfg.geneticcode = 9;
                                sub = "";
                            } else if sub_up == "EUPLOTE" || sub_up == "EUPLOT" {
                                cfg.geneticcode = 10;
                                sub = "";
                            } else if sub_up == "BACT" {
                                cfg.geneticcode = 11;
                                sub = "";
                            } else if sub_up == "ALL" {
                                cfg.geneticcode = METAZOAN_MT;
                                sub = "";
                            } else if sub.as_bytes().first().copied().map(upcase_ascii) == Some(b'M')
                            {
                                let mut idx = 1usize;
                                while idx < sub.len() {
                                    let ch = upcase_ascii(sub.as_bytes()[idx]);
                                    if ch == b'A' || ch == b'M' || ch == b'L' {
                                        idx += 1;
                                    } else {
                                        break;
                                    }
                                }
                                sub = &sub[idx..];
                                cfg.tvloop = false;
                                cfg.geneticcode = VERTEBRATE_MT;
                                cfg.discrim = MAMMAL_MT;
                            }
                            loop {
                                let ch = sub.as_bytes().first().copied().map(upcase_ascii);
                                match ch {
                                    Some(b'X') => {
                                        cfg.mtxdetect = false;
                                        sub = &sub[1..];
                                    }
                                    Some(b'C') => {
                                        cfg.mtcdsscan = false;
                                        sub = &sub[1..];
                                    }
                                    Some(b'D') => {
                                        cfg.mtcompov = true;
                                        sub = &sub[1..];
                                    }
                                    _ => break,
                                }
                            }
                            if let Some(&first) = sub.as_bytes().first() {
                                if first == b'-' || first == b'.' || first.is_ascii_digit() {
                                    let r1 = parse_dconvert(sub, &mut cfg.mtdtthresh);
                                    if let Some(a1) = r1.strip_prefix(',') {
                                        let r2 = parse_dconvert(a1, &mut cfg.mttthresh);
                                        if let Some(a2) = r2.strip_prefix(',') {
                                            let r3 = parse_dconvert(a2, &mut cfg.mtdthresh);
                                            if let Some(a3) = r3.strip_prefix(',') {
                                                let r4 = parse_dconvert(a3, &mut cfg.mttarmthresh);
                                                if let Some(a4) = r4.strip_prefix(',') {
                                                    parse_dconvert(a4, &mut cfg.mtdarmthresh);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        cfg.tmrna = true;
                        if lv > 2 {
                            parse_dconvert(&s[1..], &mut cfg.tmrnathresh);
                        }
                    }
                }
                b'P' => {
                    if c2 == b'S' {
                        if c3 != b'-' && c3 != b'.' && !c3.is_ascii_digit() {
                            cfg.change_thresholds(PSEUDOGENE_LEVEL);
                        } else {
                            let mut psthresh = 1.0f64;
                            parse_dconvert(&s[2..], &mut psthresh);
                            cfg.change_thresholds(psthresh);
                        }
                    }
                }
                b'G' => {
                    if c2 == b'C' {
                        process_genecode_switch(&s[2..], &mut cfg)?;
                    }
                }
                b'R' => {
                    if c2 == b'N' {
                        cfg.repeatsn = true;
                    } else if c2 == b'P' {
                        cfg.reportpseudogenes = true;
                    } else {
                        cfg.tmstrict = false;
                    }
                }
                b'Q' => {
                    cfg.showconfig = false;
                }
                b'H' => {
                    return Ok(CliAction::Help);
                }
                b'O' => {
                    let out = if lv > 2 {
                        s[1..].to_string()
                    } else {
                        i += 1;
                        if i >= args.len() {
                            return Err("Missing output file after -o".to_string());
                        }
                        args[i].clone()
                    };
                    cfg.output_path = Some(PathBuf::from(out));
                }
                _ => {
                    return Err(format!("-{s} not recognised, type aragorn -h for help"));
                }
            }
        } else if filecounter == 0 {
            cfg.input_path = Some(PathBuf::from(arg));
            filecounter += 1;
        } else if filecounter == 1 {
            cfg.output_path = Some(PathBuf::from(arg));
            filecounter += 1;
        } else {
            return Err(format!("-{arg} not recognised, type aragorn -h for help"));
        }

        i += 1;
    }

    if filecounter == 0 {
        return Err("No sequence file specified, type aragorn -h for help".to_string());
    }

    if !cfg.trna && !cfg.tmrna {
        cfg.trna = true;
        cfg.tmrna = true;
    }
    if cfg.mtrna {
        cfg.trna = false;
    }
    cfg.threads = explicit_threads.unwrap_or_else(default_threads);

    Ok(CliAction::Run(cfg))
}

pub fn help_text() -> String {
    format!(
        "\n----------------------------\n\
ARAGORN v1.2.36 Dean Laslett\n\
----------------------------\n\n\
Please reference the following papers if you use this\n\
program as part of any published research.\n\n\
Laslett, D. and Canback, B. (2004) ARAGORN, a\n\
program for the detection of transfer RNA and transfer-messenger\n\
RNA genes in nucleotide sequences\n\
Nucleic Acids Research, 32;11-16\n\n\
Laslett, D. and Canback, B. (2008) ARWEN: a\n\
program to detect tRNA genes in metazoan mitochondrial\n\
nucleotide sequences\n\
Bioinformatics, 24(2); 172-175.\n\n\n\
ARAGORN detects tRNA, mtRNA, and tmRNA genes.\n\n\
Usage:\n\
aragorn -v -s -d -c -l -a -w -j -ifro<min>,<max> -t -mt -m -tv -gc -seq -br -fasta -fo -o <outfile> [--threads N] <filename>\n\n\
<filename> is assumed to contain one or more sequences\n\
in FASTA format (plain or .gz, or '-' for stdin). Results of the search\n\
are printed to STDOUT. All switches are optional and case-insensitive.\n\
Unless -i is specified, tRNA genes containing introns\n\
are not detected.\n\n\
    -m            Search for tmRNA genes.\n\
    -t            Search for tRNA genes.\n\
                  By default, both are detected.\n\
    -mt           Search for Metazoan mitochondrial tRNA genes.\n\
    -mtmam        Search for Mammalian mitochondrial tRNA genes.\n\
    -mtx          Same as -mt but low scoring tRNA genes are not reported.\n\
    -gc<num>      Use the GenBank transl_table = <num> genetic code.\n\
    -gcstd        Use standard genetic code.\n\
    -gcbact       Use Bacterial/Plant Chloroplast genetic code.\n\
    -i[f|o|r][<min>,]<max>  Search for tRNA genes with C-loop introns (max {MAXINTRONLEN}).\n\
    -c            Assume circular topology (default).\n\
    -l            Assume linear topology.\n\
    -d            Search both strands (default).\n\
    -s / -s+      Search sense strand only.\n\
    -sc / -s-     Search complementary strand only.\n\
    -ss           Stricter canonical spacer lengths.\n\
    -ps[<num>]    Scale scoring thresholds (default 95%).\n\
    -rp           Flag possible pseudogenes.\n\
    -seq          Print out primary sequence.\n\
    -br           Show secondary structure with brackets.\n\
    -fasta        Print out primary sequence in fasta format.\n\
    -fo[n][s][c]  Print out primary sequence in fasta format only.\n\
    -j / -jr / -jr4  3' amino-acyl acceptor display/divergence options.\n\
    -a / -a7 / -aa   tmRNA cloverleaf / acceptor-stem / iso-acceptor options.\n\
    -e / -es      Display scores / detailed score breakdown.\n\
    -v            Verbose progress to STDERR.\n\
    -q            Suppress Configuration footer.\n\
    -w            Print out genes in compact batch mode.\n\
    -o <outfile>  Write output to <outfile>.\n\
    --threads N   Worker threads (or ARAGORN_THREADS env var).\n\n"
    )
}
