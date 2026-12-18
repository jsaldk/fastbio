//! EMBOSS ACD-style command line for needle and water: `-qual value`,
//! `-qual=value`, `-noqual`, unique-prefix abbreviations, numbered associated
//! qualifiers and positional parameters, echoed back into the report header
//! exactly as `acdArgsParse` does.

use crate::report::{Format, Program};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Bool,
    Float,
    Str,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scope {
    /// application qualifier/parameter (param index 1..3 or 0)
    App(u8),
    /// associated with the sequence parameters (asequence/bsequence)
    SeqAssoc,
    /// associated with the outfile parameter
    AlignAssoc,
    General,
}

struct QDef {
    name: &'static str,
    kind: Kind,
    scope: Scope,
    supported: bool,
    needle_only: bool,
}

const fn q(name: &'static str, kind: Kind, scope: Scope, supported: bool) -> QDef {
    QDef { name, kind, scope, supported, needle_only: false }
}
const fn qn(name: &'static str, kind: Kind, scope: Scope) -> QDef {
    QDef { name, kind, scope, supported: true, needle_only: true }
}

static QUALS: &[QDef] = &[
    q("asequence", Kind::Str, Scope::App(1), true),
    q("bsequence", Kind::Str, Scope::App(2), true),
    q("outfile", Kind::Str, Scope::App(3), true),
    q("datafile", Kind::Str, Scope::App(0), true),
    q("gapopen", Kind::Float, Scope::App(0), true),
    q("gapextend", Kind::Float, Scope::App(0), true),
    qn("endweight", Kind::Bool, Scope::App(0)),
    qn("endopen", Kind::Float, Scope::App(0)),
    qn("endextend", Kind::Float, Scope::App(0)),
    q("brief", Kind::Bool, Scope::App(0), true),
    // sequence associated qualifiers
    q("sbegin", Kind::Str, Scope::SeqAssoc, false),
    q("send", Kind::Str, Scope::SeqAssoc, false),
    q("sreverse", Kind::Bool, Scope::SeqAssoc, false),
    q("sask", Kind::Bool, Scope::SeqAssoc, false),
    q("snucleotide", Kind::Bool, Scope::SeqAssoc, true),
    q("sprotein", Kind::Bool, Scope::SeqAssoc, true),
    q("slower", Kind::Bool, Scope::SeqAssoc, false),
    q("supper", Kind::Bool, Scope::SeqAssoc, false),
    q("scircular", Kind::Bool, Scope::SeqAssoc, false),
    q("squick", Kind::Bool, Scope::SeqAssoc, false),
    q("sformat", Kind::Str, Scope::SeqAssoc, true),
    q("iquery", Kind::Str, Scope::SeqAssoc, false),
    q("ioffset", Kind::Str, Scope::SeqAssoc, false),
    q("sdbname", Kind::Str, Scope::SeqAssoc, false),
    q("sid", Kind::Str, Scope::SeqAssoc, false),
    q("ufo", Kind::Str, Scope::SeqAssoc, false),
    q("fformat", Kind::Str, Scope::SeqAssoc, false),
    q("fopenfile", Kind::Str, Scope::SeqAssoc, false),
    // align associated qualifiers
    q("aformat", Kind::Str, Scope::AlignAssoc, true),
    q("aextension", Kind::Str, Scope::AlignAssoc, false),
    q("adirectory", Kind::Str, Scope::AlignAssoc, false),
    q("aname", Kind::Str, Scope::AlignAssoc, false),
    q("awidth", Kind::Str, Scope::AlignAssoc, true),
    q("aaccshow", Kind::Bool, Scope::AlignAssoc, false),
    q("adesshow", Kind::Bool, Scope::AlignAssoc, false),
    q("ausashow", Kind::Bool, Scope::AlignAssoc, false),
    q("aglobal", Kind::Bool, Scope::AlignAssoc, true),
    // general qualifiers
    q("auto", Kind::Bool, Scope::General, true),
    q("stdout", Kind::Bool, Scope::General, true),
    q("filter", Kind::Bool, Scope::General, false),
    q("options", Kind::Bool, Scope::General, true),
    q("debug", Kind::Bool, Scope::General, true),
    q("verbose", Kind::Bool, Scope::General, true),
    q("help", Kind::Bool, Scope::General, true),
    q("warning", Kind::Bool, Scope::General, true),
    q("error", Kind::Bool, Scope::General, true),
    q("fatal", Kind::Bool, Scope::General, true),
    q("die", Kind::Bool, Scope::General, true),
    q("version", Kind::Bool, Scope::General, true),
];

#[derive(Debug, Clone)]
pub struct Options {
    pub program: Program,
    pub asequence: Option<String>,
    pub bsequence: Option<String>,
    pub outfile: Option<String>,
    pub datafile: Option<String>,
    pub gapopen: f32,
    pub gapextend: f32,
    pub endweight: bool,
    pub endopen: f32,
    pub endextend: f32,
    pub brief: bool,
    pub auto: bool,
    pub stdout: bool,
    pub format: Format,
    pub width: usize,
    /// forced type for a and b: Some(true)=protein, Some(false)=nucleotide
    pub a_protein: Option<bool>,
    pub b_protein: Option<bool>,
    pub help: bool,
    pub version: bool,
    // extensions (not echoed)
    pub threads: Option<usize>,
    pub device: String,
    pub info: bool,
    pub mvn: bool,
    /// echoed command line lines
    pub echo: Vec<String>,
}

fn is_word_plain(v: &str) -> bool {
    !v.is_empty() && !v.chars().any(|c| c.is_whitespace()) && !v.chars().any(|c| "*?[]{}|!&^".contains(c))
}

fn bool_value(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "y" | "yes" | "t" | "true" | "1" => Some(true),
        "n" | "no" | "f" | "false" | "0" => Some(false),
        _ => None,
    }
}

fn parse_float(name: &str, v: &str, lo: f32, hi: f32) -> Result<f32, String> {
    let x: f32 = v
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("Error: Bad floating point value '{}' for -{}", v, name))? as f32;
    if x > hi {
        eprintln!(
            "Warning: floating point value out of range {} more than (reset to) {}",
            crate::cfmt::fmt_f("%.3f", x as f64),
            crate::cfmt::fmt_f("%.3f", hi as f64)
        );
        return Ok(hi);
    }
    if x < lo {
        eprintln!(
            "Warning: floating point value out of range {} less than (reset to) {}",
            crate::cfmt::fmt_f("%.3f", x as f64),
            crate::cfmt::fmt_f("%.3f", lo as f64)
        );
        return Ok(lo);
    }
    Ok(x)
}

fn find_qual(program: Program, name: &str) -> Result<&'static QDef, String> {
    let avail = |d: &&QDef| !(d.needle_only && program == Program::Water);
    if let Some(d) = QUALS.iter().filter(avail).find(|d| d.name == name) {
        return Ok(d);
    }
    let cands: Vec<&QDef> = QUALS.iter().filter(avail).filter(|d| d.name.starts_with(name)).collect();
    match cands.len() {
        1 => Ok(cands[0]),
        0 => Err(format!("Error: Unknown qualifier -{}", name)),
        _ => Err(format!(
            "Error: Ambiguous qualifier -{} (matches {})",
            name,
            cands.iter().map(|d| d.name).collect::<Vec<_>>().join(", ")
        )),
    }
}

pub fn parse(program: Program, args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        program,
        asequence: None,
        bsequence: None,
        outfile: None,
        datafile: None,
        gapopen: 10.0,
        gapextend: 0.5,
        endweight: false,
        endopen: 10.0,
        endextend: 0.5,
        brief: true,
        auto: false,
        stdout: false,
        format: Format::SrsPair,
        width: 50,
        a_protein: None,
        b_protein: None,
        help: false,
        version: false,
        threads: None,
        device: "auto".into(),
        info: false,
        mvn: false,
        echo: Vec::new(),
    };
    let mut nparams = 0u8;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        // extensions (double dash), never echoed
        if let Some(ext) = arg.strip_prefix("--") {
            let (k, v) = match ext.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None => (ext.to_string(), None),
            };
            let take = |i: &mut usize| -> Result<String, String> {
                if let Some(v) = v.clone() {
                    return Ok(v);
                }
                *i += 1;
                args.get(*i).cloned().ok_or_else(|| format!("--{} needs a value", k))
            };
            match k.as_str() {
                "threads" | "cpu" => {
                    o.threads = Some(take(&mut i)?.parse().map_err(|_| "bad --threads value".to_string())?)
                }
                "device" => {
                    let d = take(&mut i)?;
                    if !["auto", "cuda", "cpu", "gpu"].contains(&d.as_str()) {
                        return Err(format!("--device must be auto, cuda or cpu (got '{}')", d));
                    }
                    o.device = if d == "gpu" { "cuda".into() } else { d };
                }
                "info" => o.info = true,
                "mvn" | "all-asequences" => o.mvn = true,
                "help" => o.help = true,
                "version" => o.version = true,
                _ => return Err(format!("Unknown option --{}", k)),
            }
            i += 1;
            continue;
        }
        if arg == "-threads" || arg == "-cpu" {
            i += 1;
            let v = args.get(i).ok_or("-threads needs a value")?;
            o.threads = Some(v.parse().map_err(|_| "bad -threads value".to_string())?);
            i += 1;
            continue;
        }
        if arg.starts_with('-') && arg.len() > 1 && !arg[1..].starts_with(|c: char| c.is_ascii_digit() || c == '.') {
            let body = &arg[1..];
            let (qname_raw, inline_val) = match body.split_once('=') {
                Some((k, v)) => (k, Some(v.to_string())),
                None => (body, None),
            };
            // trailing number (associated qualifier index)
            let digits = qname_raw.chars().rev().take_while(|c| c.is_ascii_digit()).count();
            let (stem, number) = if digits > 0 && digits < qname_raw.len() {
                let (s, n) = qname_raw.split_at(qname_raw.len() - digits);
                (s, Some(n.parse::<u32>().unwrap_or(0)))
            } else {
                (qname_raw, None)
            };
            let (def, negated) = match find_qual(program, stem) {
                Ok(d) => (d, false),
                Err(e) => {
                    if let Some(rest) = stem.strip_prefix("no") {
                        match find_qual(program, rest) {
                            Ok(d) if d.kind == Kind::Bool => (d, true),
                            _ => return Err(e),
                        }
                    } else {
                        return Err(e);
                    }
                }
            };
            if !def.supported {
                return Err(format!(
                    "Error: qualifier -{} is not supported by emboss-align-fast",
                    def.name
                ));
            }
            // value
            let mut explicit = inline_val.is_some() && def.kind == Kind::Bool;
            let value: String = match def.kind {
                Kind::Bool => {
                    if let Some(v) = inline_val {
                        v
                    } else if let Some(next) = args.get(i + 1) {
                        if bool_value(next).is_some() {
                            i += 1;
                            explicit = true;
                            next.clone()
                        } else {
                            (if negated { "N" } else { "Y" }).to_string()
                        }
                    } else {
                        (if negated { "N" } else { "Y" }).to_string()
                    }
                }
                _ => {
                    if let Some(v) = inline_val {
                        v
                    } else {
                        i += 1;
                        args.get(i).cloned().ok_or_else(|| format!("Error: qualifier -{} needs a value", def.name))?
                    }
                }
            };
            // echo
            let mut e = String::from("-");
            if negated {
                e.push_str("no");
            }
            e.push_str(def.name);
            let num_echo = match (def.scope, number) {
                (_, Some(n)) => Some(n),
                (Scope::SeqAssoc, None) if nparams > 0 => Some(nparams as u32),
                _ => None,
            };
            if let Some(n) = num_echo {
                e.push_str(&n.to_string());
            }
            if def.kind == Kind::Bool {
                let trivial = if negated { value == "N" } else { value == "Y" };
                if !trivial {
                    e.push(' ');
                    e.push_str(&value);
                }
            } else if is_word_plain(&value) {
                e.push(' ');
                e.push_str(&value);
            } else if !negated {
                e.push_str(&format!(" \"{}\"", value));
            }
            o.echo.push(e);

            // apply
            let bv = || -> Result<bool, String> {
                let b = bool_value(&value).ok_or_else(|| format!("Error: Bad boolean value '{}'", value))?;
                Ok(if negated && explicit { !b } else { b })
            };
            match def.name {
                "asequence" => {
                    o.asequence = Some(value.clone());
                    nparams = nparams.max(1);
                }
                "bsequence" => {
                    o.bsequence = Some(value.clone());
                    nparams = nparams.max(2);
                }
                "outfile" => {
                    o.outfile = Some(value.clone());
                    nparams = nparams.max(3);
                }
                "datafile" => o.datafile = Some(value.clone()),
                "gapopen" => o.gapopen = parse_float("gapopen", &value, 0.0, 100.0)?,
                "gapextend" => o.gapextend = parse_float("gapextend", &value, 0.0, 10.0)?,
                "endopen" => o.endopen = parse_float("endopen", &value, 0.0, 100.0)?,
                "endextend" => o.endextend = parse_float("endextend", &value, 0.0, 10.0)?,
                "endweight" => o.endweight = bv()?,
                "brief" => o.brief = bv()?,
                "auto" => o.auto = bv()?,
                "stdout" => o.stdout = bv()?,
                "help" => o.help = bv()?,
                "version" => o.version = bv()?,
                "aglobal" | "options" | "debug" | "verbose" | "warning" | "error" | "fatal" | "die" => {}
                "aformat" => o.format = Format::parse(&value)?,
                "awidth" => {
                    o.width = value.parse().map_err(|_| format!("Error: Bad integer value '{}'", value))?
                }
                "sformat" => {
                    let f = value.to_ascii_lowercase();
                    if !["fasta", "ncbi", "pearson"].contains(&f.as_str()) {
                        return Err(format!("Error: sequence format '{}' not supported (FASTA only)", value));
                    }
                }
                "sprotein" | "snucleotide" => {
                    let prot = (def.name == "sprotein") == bv()?;
                    let target = number.map(|n| n as u8).unwrap_or(nparams + 1);
                    if number.is_none() {
                        // bare: applies to the next sequence parameter and all later ones
                        if target <= 1 {
                            o.a_protein = Some(prot);
                        }
                        o.b_protein = Some(prot);
                    } else if target == 1 {
                        o.a_protein = Some(prot);
                    } else {
                        o.b_protein = Some(prot);
                    }
                }
                other => return Err(format!("Error: qualifier -{} not handled", other)),
            }
        } else {
            // positional parameter
            let next = [o.asequence.is_none(), o.bsequence.is_none(), o.outfile.is_none()]
                .iter()
                .position(|&free| free)
                .ok_or_else(|| format!("Error: Argument '{}' : Too many parameters", arg))?;
            let pname = ["asequence", "bsequence", "outfile"][next];
            let mut e = format!("[-{}] ", pname);
            if arg.is_empty() {
                e.push_str("\"\"");
            } else if is_word_plain(arg) {
                e.push_str(arg);
            } else {
                e.push_str(&format!("\"{}\"", arg));
            }
            o.echo.push(e);
            match next {
                0 => o.asequence = Some(arg.clone()),
                1 => o.bsequence = Some(arg.clone()),
                _ => o.outfile = Some(arg.clone()),
            }
            nparams = nparams.max(next as u8 + 1);
        }
        i += 1;
    }
    Ok(o)
}

pub fn usage(program: Program) -> String {
    let doc = match program {
        Program::Needle => "Needleman-Wunsch global alignment of two sequences",
        Program::Water => "Smith-Waterman local alignment of sequences",
    };
    let mut s = format!(
        "{doc}\n\
Version: EMBOSS:6.6.0.0 (emboss-align-fast {})\n\n\
   Standard (Mandatory) qualifiers:\n\
  [-asequence]         sequence   Sequence filename (FASTA)\n\
  [-bsequence]         seqall     Sequence(s) filename (FASTA)\n\
   -gapopen            float      [10.0 for any sequence] Gap open penalty (0.0..100.0)\n\
   -gapextend          float      [0.5 for any sequence] Gap extension penalty (0.0..10.0)\n\
  [-outfile]           align      [*.{prog}] Output alignment file name\n\n\
   Additional (Optional) qualifiers:\n\
   -datafile           matrixf    [EBLOSUM62 for protein, EDNAFULL for DNA] Matrix file\n",
        env!("CARGO_PKG_VERSION"),
        prog = program.name()
    );
    if program == Program::Needle {
        s.push_str(
            "   -[no]endweight      boolean    [N] Apply end gap penalties.\n\
   -endopen            float      [10.0 for any sequence] End gap opening penalty\n\
   -endextend          float      [0.5 for any sequence] End gap extension penalty\n",
        );
    }
    s.push_str(
        "\n   Advanced (Unprompted) qualifiers:\n\
   -[no]brief          boolean    [Y] Brief identity and similarity\n\n\
   Associated qualifiers: -sprotein[12] -snucleotide[12] -sformat[12] fasta,\n\
   -aformat[3] srspair|pair|markx0, -awidth[3]\n\
   General qualifiers: -auto -stdout -help -version\n\n\
   emboss-align-fast extensions (not echoed into the report):\n\
   --device auto|cuda|cpu   --threads N   --mvn (every asequence record)   --info\n",
    );
    s
}
