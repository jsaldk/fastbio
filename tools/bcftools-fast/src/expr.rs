//! Clean-room bcftools filter expression compiler & evaluator (`-i` / `-e`).
//! Supports site-level and sample-level expressions (`QUAL`, `FILTER`, `INFO/*`, `FMT/*`, `GT`,
//! `TYPE`, `N_ALT`, `AC`, `AN`, `AF`, `MAF`, `F_MISSING`, `DP`, `GQ`, functions, regex `~`/`!~`,
//! arithmetic, boolean `&&`/`||`/`&`/`|`/`!`).

use std::io;

use regex::Regex;

use crate::simd::{
    colon_subfield, format_field_index, info_field_lookup, parse_f64_fast, parse_gt_diploid_fast,
    parse_i64_fast,
};
use crate::vcf::{
    classify_site, VcfHeader, VcfLineView, VTYPE_BND, VTYPE_INDEL, VTYPE_MNP, VTYPE_OTHER, VTYPE_REF,
    VTYPE_SNP,
};

#[derive(Clone, Debug)]
enum Tok {
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    AndAnd,
    OrOr,
    BitAnd,
    BitOr,
    Bang,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    RegexMatch,
    RegexNotMatch,
    Plus,
    Minus,
    Star,
    Slash,
    Num(f64),
    Str(String),
    Ident(String),
    Missing,
}

fn tokenize(input: &str) -> io::Result<Vec<Tok>> {
    let b = input.as_bytes();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match c {
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b'+' => {
                toks.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                toks.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                toks.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                toks.push(Tok::Slash);
                i += 1;
            }
            b'&' => {
                if i + 1 < b.len() && b[i + 1] == b'&' {
                    toks.push(Tok::AndAnd);
                    i += 2;
                } else {
                    toks.push(Tok::BitAnd);
                    i += 1;
                }
            }
            b'|' => {
                if i + 1 < b.len() && b[i + 1] == b'|' {
                    toks.push(Tok::OrOr);
                    i += 2;
                } else {
                    toks.push(Tok::BitOr);
                    i += 1;
                }
            }
            b'!' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Ne);
                    i += 2;
                } else if i + 1 < b.len() && b[i + 1] == b'~' {
                    toks.push(Tok::RegexNotMatch);
                    i += 2;
                } else {
                    toks.push(Tok::Bang);
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    i += 2;
                } else {
                    i += 1;
                }
                toks.push(Tok::Eq);
            }
            b'~' => {
                toks.push(Tok::RegexMatch);
                i += 1;
            }
            b'<' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Le);
                    i += 2;
                } else {
                    toks.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Ge);
                    i += 2;
                } else {
                    toks.push(Tok::Gt);
                    i += 1;
                }
            }
            b'"' | b'\'' => {
                let quote = c;
                i += 1;
                let mut s = String::new();
                while i < b.len() && b[i] != quote {
                    if b[i] == b'\\' && i + 1 < b.len() {
                        s.push(b[i + 1] as char);
                        i += 2;
                    } else {
                        s.push(b[i] as char);
                        i += 1;
                    }
                }
                if i >= b.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "unterminated string literal in filter expression",
                    ));
                }
                i += 1;
                toks.push(Tok::Str(s));
            }
            b'.' => {
                if i + 1 < b.len() && b[i + 1].is_ascii_digit() {
                    let start = i;
                    i += 1;
                    while i < b.len()
                        && (b[i].is_ascii_digit() || b[i] == b'e' || b[i] == b'E')
                    {
                        i += 1;
                    }
                    let v: f64 = input[start..i].parse().map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "invalid float literal")
                    })?;
                    toks.push(Tok::Num(v));
                } else {
                    toks.push(Tok::Missing);
                    i += 1;
                }
            }
            b'0'..=b'9' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                    i += 1;
                }
                if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                    i += 1;
                    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                        i += 1;
                    }
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let v: f64 = input[start..i].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid number literal")
                })?;
                toks.push(Tok::Num(v));
            }
            _ => {
                // Identifier (may contain `/`, `_`, `.`, `%`, `:`)
                let start = i;
                while i < b.len()
                    && (b[i].is_ascii_alphanumeric()
                        || b[i] == b'_'
                        || b[i] == b'/'
                        || b[i] == b'%'
                        || b[i] == b'.')
                {
                    // Stop before `/` if it's clearly division after an identifier not starting with INFO/FMT/FORMAT
                    if b[i] == b'/' {
                        let prefix = &input[start..i];
                        if prefix != "INFO" && prefix != "FMT" && prefix != "FORMAT" {
                            break;
                        }
                    }
                    i += 1;
                }
                if i == start {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("unexpected character '{}' in expression", c as char),
                    ));
                }
                toks.push(Tok::Ident(input[start..i].to_string()));
            }
        }
    }
    Ok(toks)
}

#[derive(Clone, Debug)]
enum IndexSel {
    All,
    One(usize),
}

#[derive(Clone, Debug)]
enum FieldRef {
    Chrom,
    Pos,
    Id,
    Ref,
    Alt,
    Qual,
    Filter,
    Type,
    NAlt,
    NAlleles,
    Ilen,
    Ac,
    An,
    Af,
    Maf,
    Mac,
    FMissing,
    NMissing,
    InfoTag(Vec<u8>),
    FmtTag(Vec<u8>),
    Gt,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug)]
enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug)]
enum AggFn {
    Min,
    Max,
    Avg,
    Sum,
    Count,
    Strlen,
    NPass,
}

#[derive(Clone, Debug)]
enum ExprNode {
    Num(f64),
    Str(String),
    Missing,
    Field(FieldRef, IndexSel),
    Not(Box<ExprNode>),
    Neg(Box<ExprNode>),
    And(Box<ExprNode>, Box<ExprNode>, bool), // bool = same_sample (& vs &&)
    Or(Box<ExprNode>, Box<ExprNode>, bool),  // bool = same_sample (| vs ||)
    Cmp(CmpOp, Box<ExprNode>, Box<ExprNode>),
    Regex(Box<ExprNode>, Regex, bool), // bool = negated (!~)
    Arith(ArithOp, Box<ExprNode>, Box<ExprNode>),
    Func(AggFn, Box<ExprNode>),
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    header: &'a VcfHeader,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_or(&mut self) -> io::Result<ExprNode> {
        let mut lhs = self.parse_and()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::OrOr => {
                    self.next();
                    let rhs = self.parse_and()?;
                    lhs = ExprNode::Or(Box::new(lhs), Box::new(rhs), false);
                }
                Tok::BitOr => {
                    self.next();
                    let rhs = self.parse_and()?;
                    lhs = ExprNode::Or(Box::new(lhs), Box::new(rhs), true);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> io::Result<ExprNode> {
        let mut lhs = self.parse_cmp()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::AndAnd => {
                    self.next();
                    let rhs = self.parse_cmp()?;
                    lhs = ExprNode::And(Box::new(lhs), Box::new(rhs), false);
                }
                Tok::BitAnd => {
                    self.next();
                    let rhs = self.parse_cmp()?;
                    lhs = ExprNode::And(Box::new(lhs), Box::new(rhs), true);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> io::Result<ExprNode> {
        let mut lhs = self.parse_add()?;
        if let Some(t) = self.peek() {
            match t {
                Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge => {
                    let op = match self.next().unwrap() {
                        Tok::Eq => CmpOp::Eq,
                        Tok::Ne => CmpOp::Ne,
                        Tok::Lt => CmpOp::Lt,
                        Tok::Le => CmpOp::Le,
                        Tok::Gt => CmpOp::Gt,
                        Tok::Ge => CmpOp::Ge,
                        _ => unreachable!(),
                    };
                    let rhs = self.parse_add()?;
                    lhs = ExprNode::Cmp(op, Box::new(lhs), Box::new(rhs));
                }
                Tok::RegexMatch | Tok::RegexNotMatch => {
                    let neg = matches!(self.next().unwrap(), Tok::RegexNotMatch);
                    let rhs = self.parse_add()?;
                    let pat = match rhs {
                        ExprNode::Str(s) => s,
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "regex operator requires a string pattern",
                            ));
                        }
                    };
                    let re = Regex::new(&pat).map_err(|e| {
                        io::Error::new(io::ErrorKind::InvalidInput, format!("invalid regex: {}", e))
                    })?;
                    lhs = ExprNode::Regex(Box::new(lhs), re, neg);
                }
                _ => {}
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> io::Result<ExprNode> {
        let mut lhs = self.parse_mul()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::Plus => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = ExprNode::Arith(ArithOp::Add, Box::new(lhs), Box::new(rhs));
                }
                Tok::Minus => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = ExprNode::Arith(ArithOp::Sub, Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> io::Result<ExprNode> {
        let mut lhs = self.parse_unary()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::Star => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = ExprNode::Arith(ArithOp::Mul, Box::new(lhs), Box::new(rhs));
                }
                Tok::Slash => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = ExprNode::Arith(ArithOp::Div, Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> io::Result<ExprNode> {
        match self.peek() {
            Some(Tok::Bang) => {
                self.next();
                Ok(ExprNode::Not(Box::new(self.parse_unary()?)))
            }
            Some(Tok::Minus) => {
                self.next();
                Ok(ExprNode::Neg(Box::new(self.parse_unary()?)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> io::Result<ExprNode> {
        match self.next() {
            Some(Tok::LParen) => {
                let inner = self.parse_or()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(inner),
                    _ => Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "expected ')' in expression",
                    )),
                }
            }
            Some(Tok::Num(v)) => Ok(ExprNode::Num(v)),
            Some(Tok::Str(s)) => Ok(ExprNode::Str(s)),
            Some(Tok::Missing) => Ok(ExprNode::Missing),
            Some(Tok::Ident(name)) => {
                // Check function call
                if matches!(self.peek(), Some(Tok::LParen)) {
                    let func = match name.to_ascii_uppercase().as_str() {
                        "MIN" => AggFn::Min,
                        "MAX" => AggFn::Max,
                        "AVG" | "MEAN" => AggFn::Avg,
                        "SUM" => AggFn::Sum,
                        "COUNT" => AggFn::Count,
                        "STRLEN" => AggFn::Strlen,
                        "N_PASS" => AggFn::NPass,
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!("unsupported function '{}' in expression", name),
                            ));
                        }
                    };
                    self.next(); // '('
                    let arg = self.parse_or()?;
                    match self.next() {
                        Some(Tok::RParen) => Ok(ExprNode::Func(func, Box::new(arg))),
                        _ => Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "expected ')' after function argument",
                        )),
                    }
                } else {
                    let fref = self.resolve_field(&name);
                    let sel = if matches!(self.peek(), Some(Tok::LBracket)) {
                        self.next(); // '['
                        let s = match self.next() {
                            Some(Tok::Star) => IndexSel::All,
                            Some(Tok::Num(v)) => IndexSel::One(v as usize),
                            _ => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    "expected index or '*' inside '[...]'",
                                ));
                            }
                        };
                        match self.next() {
                            Some(Tok::RBracket) => s,
                            _ => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    "expected ']' in expression",
                                ));
                            }
                        }
                    } else {
                        IndexSel::All
                    };
                    Ok(ExprNode::Field(fref, sel))
                }
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unexpected end of filter expression",
            )),
        }
    }

    fn resolve_field(&self, raw: &str) -> FieldRef {
        let name = raw.strip_prefix('%').unwrap_or(raw);
        if let Some(tag) = name.strip_prefix("INFO/") {
            return FieldRef::InfoTag(tag.as_bytes().to_vec());
        }
        if let Some(tag) = name
            .strip_prefix("FMT/")
            .or_else(|| name.strip_prefix("FORMAT/"))
        {
            if tag == "GT" {
                return FieldRef::Gt;
            }
            return FieldRef::FmtTag(tag.as_bytes().to_vec());
        }
        match name {
            "CHROM" => FieldRef::Chrom,
            "POS" => FieldRef::Pos,
            "ID" => FieldRef::Id,
            "REF" => FieldRef::Ref,
            "ALT" => FieldRef::Alt,
            "QUAL" => FieldRef::Qual,
            "FILTER" => FieldRef::Filter,
            "TYPE" => FieldRef::Type,
            "N_ALT" => FieldRef::NAlt,
            "N_ALLELES" => FieldRef::NAlleles,
            "ILEN" => FieldRef::Ilen,
            "AC" => FieldRef::Ac,
            "AN" => FieldRef::An,
            "AF" => FieldRef::Af,
            "MAF" => FieldRef::Maf,
            "MAC" => FieldRef::Mac,
            "F_MISSING" => FieldRef::FMissing,
            "N_MISSING" => FieldRef::NMissing,
            "GT" => FieldRef::Gt,
            _ => {
                if self.header.infos.contains_key(name) {
                    FieldRef::InfoTag(name.as_bytes().to_vec())
                } else if self.header.formats.contains_key(name) {
                    FieldRef::FmtTag(name.as_bytes().to_vec())
                } else {
                    FieldRef::InfoTag(name.as_bytes().to_vec())
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
enum Val {
    Bool(bool),
    ScalarNum(f64),
    SampleBool(Vec<bool>),
    Nums(Vec<Option<f64>>, bool),      // bool = per_sample
    Strs(Vec<Option<String>>, bool),   // bool = per_sample
    Missing,
}

impl Val {
    #[inline]
    fn as_site_bool(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            Val::ScalarNum(f) => *f != 0.0,
            Val::SampleBool(v) => v.iter().any(|&b| b),
            Val::Nums(v, _) => v.iter().any(|x| matches!(x, Some(f) if *f != 0.0)),
            Val::Strs(v, _) => v.iter().any(|x| matches!(x, Some(s) if !s.is_empty() && s != ".")),
            Val::Missing => false,
        }
    }

    fn as_sample_bools(&self, n_samples: usize) -> Vec<bool> {
        match self {
            Val::SampleBool(v) => v.clone(),
            Val::Bool(b) => vec![*b; n_samples],
            Val::ScalarNum(f) => vec![*f != 0.0; n_samples],
            Val::Nums(v, true) => v
                .iter()
                .map(|x| matches!(x, Some(f) if *f != 0.0))
                .collect(),
            Val::Strs(v, true) => v
                .iter()
                .map(|x| matches!(x, Some(s) if !s.is_empty() && s != "."))
                .collect(),
            _ => vec![self.as_site_bool(); n_samples],
        }
    }
}

#[derive(Clone, Debug)]
pub struct FilterExpr {
    root: ExprNode,
    pub is_exclude: bool,
}

impl FilterExpr {
    pub fn compile(expr: &str, header: &VcfHeader, is_exclude: bool) -> io::Result<Self> {
        let toks = tokenize(expr)?;
        if toks.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty filter expression",
            ));
        }
        let mut p = Parser {
            toks,
            pos: 0,
            header,
        };
        let root = p.parse_or()?;
        if p.pos < p.toks.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unexpected trailing token in expression '{}'", expr),
            ));
        }
        Ok(Self { root, is_exclude })
    }

    /// Evaluate whether the site passes the `-i` / `-e` filter.
    #[inline]
    pub fn site_passes(&self, line: &VcfLineView<'_>, n_samples: usize) -> bool {
        let matched = eval_node(&self.root, line, n_samples).as_site_bool();
        if self.is_exclude { !matched } else { matched }
    }

    /// Evaluate per-sample pass status (for `bcftools filter -S .` / `-S 0`).
    /// Returns `(site_passes, per_sample_passes)`.
    pub fn eval_with_samples(&self, line: &VcfLineView<'_>, n_samples: usize) -> (bool, Vec<bool>) {
        let val = eval_node(&self.root, line, n_samples);
        let site_matched = val.as_site_bool();
        let site_pass = if self.is_exclude {
            !site_matched
        } else {
            site_matched
        };
        let mut smask = val.as_sample_bools(n_samples);
        if self.is_exclude {
            for b in &mut smask {
                *b = !*b;
            }
        }
        (site_pass, smask)
    }
}

fn eval_node(node: &ExprNode, line: &VcfLineView<'_>, n_samples: usize) -> Val {
    match node {
        ExprNode::Num(v) => Val::ScalarNum(*v),
        ExprNode::Str(s) => Val::Strs(vec![Some(s.clone())], false),
        ExprNode::Missing => Val::Missing,
        ExprNode::Not(inner) => match eval_node(inner, line, n_samples) {
            Val::SampleBool(v) => Val::SampleBool(v.into_iter().map(|b| !b).collect()),
            other => Val::Bool(!other.as_site_bool()),
        },
        ExprNode::Neg(inner) => match eval_node(inner, line, n_samples) {
            Val::ScalarNum(f) => Val::ScalarNum(-f),
            Val::Nums(v, ps) => Val::Nums(v.into_iter().map(|x| x.map(|f| -f)).collect(), ps),
            _ => Val::Missing,
        },
        ExprNode::And(a, b, same_sample) => {
            let va = eval_node(a, line, n_samples);
            if !same_sample && !va.as_site_bool() {
                return Val::Bool(false);
            }
            let vb = eval_node(b, line, n_samples);
            if *same_sample || matches!(va, Val::SampleBool(_)) || matches!(vb, Val::SampleBool(_)) {
                let sa = va.as_sample_bools(n_samples);
                let sb = vb.as_sample_bools(n_samples);
                if *same_sample {
                    Val::SampleBool(sa.iter().zip(sb.iter()).map(|(&x, &y)| x && y).collect())
                } else {
                    Val::Bool(va.as_site_bool() && vb.as_site_bool())
                }
            } else {
                Val::Bool(va.as_site_bool() && vb.as_site_bool())
            }
        }
        ExprNode::Or(a, b, same_sample) => {
            let va = eval_node(a, line, n_samples);
            if !same_sample && va.as_site_bool() {
                return Val::Bool(true);
            }
            let vb = eval_node(b, line, n_samples);
            if *same_sample {
                let sa = va.as_sample_bools(n_samples);
                let sb = vb.as_sample_bools(n_samples);
                Val::SampleBool(sa.iter().zip(sb.iter()).map(|(&x, &y)| x || y).collect())
            } else {
                Val::Bool(va.as_site_bool() || vb.as_site_bool())
            }
        }
        ExprNode::Arith(op, a, b) => {
            let va = eval_node(a, line, n_samples);
            let vb = eval_node(b, line, n_samples);
            match (va, vb) {
                (Val::ScalarNum(xf), Val::ScalarNum(yf)) => match op {
                    ArithOp::Add => Val::ScalarNum(xf + yf),
                    ArithOp::Sub => Val::ScalarNum(xf - yf),
                    ArithOp::Mul => Val::ScalarNum(xf * yf),
                    ArithOp::Div => {
                        if yf == 0.0 {
                            Val::Missing
                        } else {
                            Val::ScalarNum(xf / yf)
                        }
                    }
                },
                (Val::Nums(xs, ps1), Val::ScalarNum(yf)) => {
                    let out = xs
                        .into_iter()
                        .map(|x| {
                            x.and_then(|xf| match op {
                                ArithOp::Add => Some(xf + yf),
                                ArithOp::Sub => Some(xf - yf),
                                ArithOp::Mul => Some(xf * yf),
                                ArithOp::Div => if yf == 0.0 { None } else { Some(xf / yf) },
                            })
                        })
                        .collect();
                    Val::Nums(out, ps1)
                }
                (Val::ScalarNum(xf), Val::Nums(ys, ps2)) => {
                    let out = ys
                        .into_iter()
                        .map(|y| {
                            y.and_then(|yf| match op {
                                ArithOp::Add => Some(xf + yf),
                                ArithOp::Sub => Some(xf - yf),
                                ArithOp::Mul => Some(xf * yf),
                                ArithOp::Div => if yf == 0.0 { None } else { Some(xf / yf) },
                            })
                        })
                        .collect();
                    Val::Nums(out, ps2)
                }
                (Val::Nums(xs, ps1), Val::Nums(ys, ps2)) => {
                    let len = xs.len().max(ys.len());
                    let mut out = Vec::with_capacity(len);
                    for i in 0..len {
                        let x = xs.get(i).copied().or_else(|| xs.first().copied()).flatten();
                        let y = ys.get(i).copied().or_else(|| ys.first().copied()).flatten();
                        let r = match (x, y) {
                            (Some(xf), Some(yf)) => match op {
                                ArithOp::Add => Some(xf + yf),
                                ArithOp::Sub => Some(xf - yf),
                                ArithOp::Mul => Some(xf * yf),
                                ArithOp::Div => {
                                    if yf == 0.0 {
                                        None
                                    } else {
                                        Some(xf / yf)
                                    }
                                }
                            },
                            _ => None,
                        };
                        out.push(r);
                    }
                    Val::Nums(out, ps1 || ps2)
                }
                _ => Val::Missing,
            }
        }
        ExprNode::Func(func, arg) => eval_func(*func, arg, line, n_samples),
        ExprNode::Field(fref, sel) => eval_field(fref, sel, line, n_samples),
        ExprNode::Regex(lhs, re, neg) => {
            let lv = eval_node(lhs, line, n_samples);
            match lv {
                Val::Strs(v, true) => Val::SampleBool(
                    v.iter()
                        .map(|opt| {
                            let m = opt.as_deref().map(|s| re.is_match(s)).unwrap_or(false);
                            if *neg { !m } else { m }
                        })
                        .collect(),
                ),
                Val::Strs(v, false) => {
                    let any_m = v
                        .iter()
                        .any(|opt| opt.as_deref().map(|s| re.is_match(s)).unwrap_or(false));
                    Val::Bool(if *neg { !any_m } else { any_m })
                }
                _ => Val::Bool(*neg),
            }
        }
        ExprNode::Cmp(op, lhs, rhs) => eval_cmp(*op, lhs, rhs, line, n_samples),
    }
}

fn eval_func(func: AggFn, arg: &ExprNode, line: &VcfLineView<'_>, n_samples: usize) -> Val {
    match func {
        AggFn::NPass => {
            let v = eval_node(arg, line, n_samples);
            let sm = v.as_sample_bools(n_samples);
            let cnt = sm.iter().filter(|&&b| b).count() as f64;
            Val::Nums(vec![Some(cnt)], false)
        }
        AggFn::Count => {
            let v = eval_node(arg, line, n_samples);
            let cnt = match v {
                Val::SampleBool(sm) => sm.iter().filter(|&&b| b).count(),
                Val::Nums(xs, _) => xs.iter().filter(|x| x.is_some()).count(),
                Val::Strs(xs, _) => xs.iter().filter(|x| x.is_some()).count(),
                Val::Bool(b) => usize::from(b),
                Val::ScalarNum(_) => 1,
                Val::Missing => 0,
            };
            Val::Nums(vec![Some(cnt as f64)], false)
        }
        AggFn::Strlen => match eval_node(arg, line, n_samples) {
            Val::Strs(xs, ps) => Val::Nums(
                xs.into_iter()
                    .map(|o| o.map(|s| s.len() as f64))
                    .collect(),
                ps,
            ),
            _ => Val::Missing,
        },
        AggFn::Min | AggFn::Max | AggFn::Avg | AggFn::Sum => {
            let v = eval_node(arg, line, n_samples);
            let Val::Nums(xs, _) = v else {
                return Val::Missing;
            };
            let mut vals = xs.into_iter().flatten();
            let Some(first) = vals.next() else {
                return Val::Missing;
            };
            let mut mn = first;
            let mut mx = first;
            let mut sum = first;
            let mut cnt = 1usize;
            for x in vals {
                if x < mn {
                    mn = x;
                }
                if x > mx {
                    mx = x;
                }
                sum += x;
                cnt += 1;
            }
            let res = match func {
                AggFn::Min => mn,
                AggFn::Max => mx,
                AggFn::Sum => sum,
                AggFn::Avg => sum / (cnt as f64),
                _ => unreachable!(),
            };
            Val::Nums(vec![Some(res)], false)
        }
    }
}

fn eval_cmp(op: CmpOp, lhs: &ExprNode, rhs: &ExprNode, line: &VcfLineView<'_>, n_samples: usize) -> Val {
    // Special-case GT category matching (`GT="het"`, `GT="hom"`, `GT="ref"`, `GT="alt"`, `GT="mis"`, `GT="0/1"`)
    if let ExprNode::Field(FieldRef::Gt, sel) = lhs {
        if let ExprNode::Str(pat) = rhs {
            return eval_gt_cmp(op, sel, pat, line, n_samples);
        }
    }

    let lv = eval_node(lhs, line, n_samples);
    let rv = eval_node(rhs, line, n_samples);

    // Missing comparison: `X == .` or `X != .`
    if matches!(rv, Val::Missing) {
        let want_missing = matches!(op, CmpOp::Eq);
        return match lv {
            Val::Missing => Val::Bool(want_missing),
            Val::Nums(xs, true) => Val::SampleBool(
                xs.iter()
                    .map(|x| if want_missing { x.is_none() } else { x.is_some() })
                    .collect(),
            ),
            Val::Strs(xs, true) => Val::SampleBool(
                xs.iter()
                    .map(|x| if want_missing { x.is_none() } else { x.is_some() })
                    .collect(),
            ),
            Val::Nums(xs, false) => {
                let is_m = xs.is_empty() || xs.iter().all(|x| x.is_none());
                Val::Bool(if want_missing { is_m } else { !is_m })
            }
            Val::Strs(xs, false) => {
                let is_m = xs.is_empty() || xs.iter().all(|x| x.is_none());
                Val::Bool(if want_missing { is_m } else { !is_m })
            }
            _ => Val::Bool(!want_missing),
        };
    }

    match (lv, rv) {
        (Val::ScalarNum(a), Val::ScalarNum(b)) => Val::Bool(cmp_f64(op, a, b)),
        (Val::Nums(xs, ps_l), Val::ScalarNum(b)) => {
            if ps_l {
                Val::SampleBool(
                    xs.iter()
                        .map(|&x| x.map(|a| cmp_f64(op, a, b)).unwrap_or(false))
                        .collect(),
                )
            } else {
                let mut any_v = false;
                let mut hit = false;
                let mut all_ne = true;
                for x in xs {
                    if let Some(a) = x {
                        any_v = true;
                        if cmp_f64(op, a, b) {
                            hit = true;
                        } else {
                            all_ne = false;
                        }
                    }
                }
                if !any_v {
                    Val::Bool(false)
                } else if matches!(op, CmpOp::Ne) {
                    Val::Bool(all_ne)
                } else {
                    Val::Bool(hit)
                }
            }
        }
        (Val::ScalarNum(a), Val::Nums(ys, ps_r)) => {
            if ps_r {
                Val::SampleBool(
                    ys.iter()
                        .map(|&y| y.map(|b| cmp_f64(op, a, b)).unwrap_or(false))
                        .collect(),
                )
            } else {
                let mut any_v = false;
                let mut hit = false;
                let mut all_ne = true;
                for y in ys {
                    if let Some(b) = y {
                        any_v = true;
                        if cmp_f64(op, a, b) {
                            hit = true;
                        } else {
                            all_ne = false;
                        }
                    }
                }
                if !any_v {
                    Val::Bool(false)
                } else if matches!(op, CmpOp::Ne) {
                    Val::Bool(all_ne)
                } else {
                    Val::Bool(hit)
                }
            }
        }
        (Val::Nums(xs, ps_l), Val::Nums(ys, ps_r)) => {
            if ps_l && !ps_r {
                let y = ys.first().copied().flatten();
                let mut mask = Vec::with_capacity(xs.len());
                for x in xs {
                    mask.push(match (x, y) {
                        (Some(a), Some(b)) => cmp_f64(op, a, b),
                        _ => false,
                    });
                }
                Val::SampleBool(mask)
            } else if ps_l && ps_r {
                let mask: Vec<bool> = xs
                    .iter()
                    .zip(ys.iter())
                    .map(|(&x, &y)| match (x, y) {
                        (Some(a), Some(b)) => cmp_f64(op, a, b),
                        _ => false,
                    })
                    .collect();
                Val::SampleBool(mask)
            } else {
                // Site-level comparison: true if any pair satisfies op (for !=, true if all non-missing !=)
                let mut any_valid = false;
                let mut hit = false;
                let mut all_ne = true;
                for x in &xs {
                    for y in &ys {
                        if let (Some(a), Some(b)) = (*x, *y) {
                            any_valid = true;
                            if cmp_f64(op, a, b) {
                                hit = true;
                            } else {
                                all_ne = false;
                            }
                        }
                    }
                }
                if !any_valid {
                    Val::Bool(false)
                } else if matches!(op, CmpOp::Ne) {
                    Val::Bool(all_ne)
                } else {
                    Val::Bool(hit)
                }
            }
        }
        (Val::Strs(xs, ps_l), Val::Strs(ys, _)) => {
            if ps_l {
                let y = ys.first().and_then(|o| o.as_deref());
                Val::SampleBool(
                    xs.iter()
                        .map(|opt| match (opt.as_deref(), y) {
                            (Some(a), Some(b)) => cmp_str(op, a, b),
                            _ => false,
                        })
                        .collect(),
                )
            } else {
                let mut any_valid = false;
                let mut hit = false;
                let mut all_ne = true;
                for x in &xs {
                    for y in &ys {
                        if let (Some(a), Some(b)) = (x.as_deref(), y.as_deref()) {
                            any_valid = true;
                            if cmp_str(op, a, b) {
                                hit = true;
                            } else {
                                all_ne = false;
                            }
                        }
                    }
                }
                if !any_valid {
                    Val::Bool(false)
                } else if matches!(op, CmpOp::Ne) {
                    Val::Bool(all_ne)
                } else {
                    Val::Bool(hit)
                }
            }
        }
        _ => Val::Bool(false),
    }
}

#[inline]
fn cmp_f64(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Eq => (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0),
        CmpOp::Ne => (a - b).abs() > 1e-9 * a.abs().max(b.abs()).max(1.0),
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

#[inline]
fn cmp_str(op: CmpOp, a: &str, b: &str) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn eval_gt_cmp(op: CmpOp, sel: &IndexSel, pat: &str, line: &VcfLineView<'_>, n_samples: usize) -> Val {
    let want_eq = matches!(op, CmpOp::Eq);
    let (Some(fmt), Some(sraw)) = (line.format, line.samples_slice) else {
        return Val::SampleBool(vec![false; n_samples]);
    };
    let Some(gt_idx) = format_field_index(fmt, b"GT") else {
        return Val::SampleBool(vec![false; n_samples]);
    };
    let mut mask = Vec::with_capacity(n_samples);
    let mut ss = 0usize;
    let mut si = 0usize;
    while ss <= sraw.len() {
        let se = memchr::memchr(b'\t', &sraw[ss..])
            .map(|r| ss + r)
            .unwrap_or(sraw.len());
        let selected = match sel {
            IndexSel::All => true,
            IndexSel::One(k) => si == *k,
        };
        if selected {
            let gt = colon_subfield(&sraw[ss..se], gt_idx).unwrap_or(b".");
            let m = gt_matches_pattern(gt, pat);
            mask.push(if want_eq { m } else { !m });
        }
        si += 1;
        if se == sraw.len() {
            break;
        }
        ss = se + 1;
    }
    Val::SampleBool(mask)
}

#[inline]
fn gt_matches_pattern(gt: &[u8], pat: &str) -> bool {
    let (a1, a2, ploidy, _phased, has_miss) = parse_gt_diploid_fast(gt);
    match pat {
        "mis" | "miss" | "." | "./." | ".|." => has_miss || ploidy == 0,
        "ref" | "RR" => !has_miss && ploidy > 0 && a1 == 0 && (ploidy == 1 || a2 == 0),
        "alt" => !has_miss && ploidy > 0 && (a1 > 0 || (ploidy >= 2 && a2 > 0)),
        "het" => !has_miss && ploidy == 2 && a1 != a2,
        "hom" => !has_miss && ploidy == 2 && a1 == a2,
        "AA" | "alt-hom" => !has_miss && ploidy == 2 && a1 > 0 && a1 == a2,
        "RA" | "AR" => !has_miss && ploidy == 2 && ((a1 == 0 && a2 > 0) || (a1 > 0 && a2 == 0)),
        "AA_het" => !has_miss && ploidy == 2 && a1 > 0 && a2 > 0 && a1 != a2,
        "hap" => !has_miss && ploidy == 1,
        _ => gt == pat.as_bytes(),
    }
}

fn eval_field(fref: &FieldRef, sel: &IndexSel, line: &VcfLineView<'_>, n_samples: usize) -> Val {
    match fref {
        FieldRef::Chrom => Val::Strs(
            vec![Some(String::from_utf8_lossy(line.chrom).into_owned())],
            false,
        ),
        FieldRef::Pos => Val::ScalarNum(line.pos as f64),
        FieldRef::Id => {
            if line.id == b"." {
                Val::Missing
            } else {
                Val::Strs(
                    vec![Some(String::from_utf8_lossy(line.id).into_owned())],
                    false,
                )
            }
        }
        FieldRef::Ref => Val::Strs(
            vec![Some(String::from_utf8_lossy(line.ref_allele).into_owned())],
            false,
        ),
        FieldRef::Alt => {
            if line.alt == b"." {
                Val::Missing
            } else {
                let mut v = Vec::new();
                let mut s = 0;
                loop {
                    let e = memchr::memchr(b',', &line.alt[s..])
                        .map(|r| s + r)
                        .unwrap_or(line.alt.len());
                    v.push(Some(String::from_utf8_lossy(&line.alt[s..e]).into_owned()));
                    if e == line.alt.len() {
                        break;
                    }
                    s = e + 1;
                }
                apply_sel_strs(v, sel, false)
            }
        }
        FieldRef::Qual => match parse_f64_fast(line.qual) {
            Some(q) => Val::ScalarNum(q),
            None => Val::Missing,
        },
        FieldRef::Filter => {
            if line.filter == b"." {
                Val::Strs(vec![Some(".".to_string())], false)
            } else {
                let mut v = Vec::new();
                let mut s = 0;
                loop {
                    let e = memchr::memchr(b';', &line.filter[s..])
                        .map(|r| s + r)
                        .unwrap_or(line.filter.len());
                    v.push(Some(String::from_utf8_lossy(&line.filter[s..e]).into_owned()));
                    if e == line.filter.len() {
                        break;
                    }
                    s = e + 1;
                }
                Val::Strs(v, false)
            }
        }
        FieldRef::Type => {
            let (mask, _) = classify_site(line.ref_allele, line.alt);
            let mut types = Vec::new();
            if mask == VTYPE_REF {
                types.push(Some("ref".to_string()));
            } else {
                if (mask & VTYPE_SNP) != 0 {
                    types.push(Some("snp".to_string()));
                }
                if (mask & VTYPE_MNP) != 0 {
                    types.push(Some("mnp".to_string()));
                }
                if (mask & VTYPE_INDEL) != 0 {
                    types.push(Some("indel".to_string()));
                }
                if (mask & VTYPE_BND) != 0 {
                    types.push(Some("bnd".to_string()));
                }
                if (mask & VTYPE_OTHER) != 0 {
                    types.push(Some("other".to_string()));
                }
            }
            Val::Strs(types, false)
        }
        FieldRef::NAlt => {
            let (_, n_alt) = classify_site(line.ref_allele, line.alt);
            Val::ScalarNum(n_alt as f64)
        }
        FieldRef::NAlleles => {
            let (_, n_alt) = classify_site(line.ref_allele, line.alt);
            Val::ScalarNum((n_alt + 1) as f64)
        }
        FieldRef::Ilen => {
            if line.alt == b"." {
                return Val::Nums(vec![Some(0.0)], false);
            }
            let rlen = line.ref_allele.len() as i64;
            let mut v = Vec::new();
            let mut s = 0;
            loop {
                let e = memchr::memchr(b',', &line.alt[s..])
                    .map(|r| s + r)
                    .unwrap_or(line.alt.len());
                let alen = (e - s) as i64;
                v.push(Some((alen - rlen) as f64));
                if e == line.alt.len() {
                    break;
                }
                s = e + 1;
            }
            apply_sel_nums(v, sel, false)
        }
        FieldRef::Ac | FieldRef::An | FieldRef::Af | FieldRef::Maf | FieldRef::Mac
        | FieldRef::FMissing | FieldRef::NMissing => {
            let stats = compute_site_gt_stats(line, n_samples);
            match fref {
                FieldRef::Ac => apply_sel_nums(
                    stats.ac.iter().map(|&c| Some(c as f64)).collect(),
                    sel,
                    false,
                ),
                FieldRef::An => Val::Nums(vec![Some(stats.an as f64)], false),
                FieldRef::Af => {
                    if stats.an == 0 {
                        Val::Missing
                    } else {
                        let an = stats.an as f64;
                        apply_sel_nums(
                            stats.ac.iter().map(|&c| Some((c as f64) / an)).collect(),
                            sel,
                            false,
                        )
                    }
                }
                FieldRef::Maf => {
                    if stats.an == 0 {
                        Val::Missing
                    } else {
                        let an = stats.an as f64;
                        let nref: u64 = stats.ac.iter().sum();
                        let ref_cnt = stats.an.saturating_sub(nref);
                        let mut min_cnt = ref_cnt;
                        for &c in &stats.ac {
                            if c < min_cnt {
                                min_cnt = c;
                            }
                        }
                        Val::Nums(vec![Some((min_cnt as f64) / an)], false)
                    }
                }
                FieldRef::Mac => {
                    let nref: u64 = stats.ac.iter().sum();
                    let ref_cnt = stats.an.saturating_sub(nref);
                    let mut min_cnt = ref_cnt;
                    for &c in &stats.ac {
                        if c < min_cnt {
                            min_cnt = c;
                        }
                    }
                    Val::Nums(vec![Some(min_cnt as f64)], false)
                }
                FieldRef::NMissing => Val::Nums(vec![Some(stats.n_missing_samples as f64)], false),
                FieldRef::FMissing => {
                    if n_samples == 0 {
                        Val::Nums(vec![Some(0.0)], false)
                    } else {
                        Val::Nums(
                            vec![Some((stats.n_missing_samples as f64) / (n_samples as f64))],
                            false,
                        )
                    }
                }
                _ => unreachable!(),
            }
        }
        FieldRef::InfoTag(key) => match info_field_lookup(line.info, key) {
            None => Val::Missing,
            Some(None) => Val::ScalarNum(1.0), // Flag present
            Some(Some(vb)) => {
                // Fast zero-allocation scalar path when no comma in INFO value
                if matches!(sel, IndexSel::All | IndexSel::One(0)) && memchr::memchr(b',', vb).is_none() {
                    if vb == b"." || vb.is_empty() {
                        return Val::Missing;
                    }
                    if let Some(f) = parse_f64_fast(vb) {
                        return Val::ScalarNum(f);
                    }
                    return Val::Strs(vec![Some(String::from_utf8_lossy(vb).into_owned())], false);
                }
                // Multi-value vector path
                let mut nums = Vec::new();
                let mut all_num = true;
                let mut s = 0;
                loop {
                    let e = memchr::memchr(b',', &vb[s..])
                        .map(|r| s + r)
                        .unwrap_or(vb.len());
                    let tok = &vb[s..e];
                    if tok == b"." || tok.is_empty() {
                        nums.push(None);
                    } else if let Some(f) = parse_f64_fast(tok) {
                        nums.push(Some(f));
                    } else {
                        all_num = false;
                        break;
                    }
                    if e == vb.len() {
                        break;
                    }
                    s = e + 1;
                }
                if all_num {
                    apply_sel_nums(nums, sel, false)
                } else {
                    let mut strs = Vec::new();
                    let mut s = 0;
                    loop {
                        let e = memchr::memchr(b',', &vb[s..])
                            .map(|r| s + r)
                            .unwrap_or(vb.len());
                        let tok = &vb[s..e];
                        if tok == b"." || tok.is_empty() {
                            strs.push(None);
                        } else {
                            strs.push(Some(String::from_utf8_lossy(tok).into_owned()));
                        }
                        if e == vb.len() {
                            break;
                        }
                        s = e + 1;
                    }
                    apply_sel_strs(strs, sel, false)
                }
            }
        },
        FieldRef::FmtTag(key) => {
            let (Some(fmt), Some(sraw)) = (line.format, line.samples_slice) else {
                return Val::Missing;
            };
            let Some(fidx) = format_field_index(fmt, key) else {
                return Val::Missing;
            };
            let mut nums = Vec::with_capacity(n_samples);
            let mut strs = Vec::new();
            let mut is_str = false;
            let mut ss = 0usize;
            while ss <= sraw.len() {
                let se = memchr::memchr(b'\t', &sraw[ss..])
                    .map(|r| ss + r)
                    .unwrap_or(sraw.len());
                let sub = colon_subfield(&sraw[ss..se], fidx).unwrap_or(b".");
                if !is_str {
                    if sub == b"." || sub.is_empty() {
                        nums.push(None);
                    } else if let Some(f) = parse_f64_fast(sub) {
                        nums.push(Some(f));
                    } else {
                        is_str = true;
                        for prev in &nums {
                            strs.push(prev.map(|f| f.to_string()));
                        }
                        strs.push(Some(String::from_utf8_lossy(sub).into_owned()));
                    }
                } else if sub == b"." || sub.is_empty() {
                    strs.push(None);
                } else {
                    strs.push(Some(String::from_utf8_lossy(sub).into_owned()));
                }
                if se == sraw.len() {
                    break;
                }
                ss = se + 1;
            }
            if is_str {
                apply_sel_strs(strs, sel, true)
            } else {
                apply_sel_nums(nums, sel, true)
            }
        }
        FieldRef::Gt => {
            let (Some(fmt), Some(sraw)) = (line.format, line.samples_slice) else {
                return Val::Missing;
            };
            let Some(fidx) = format_field_index(fmt, b"GT") else {
                return Val::Missing;
            };
            let mut strs = Vec::with_capacity(n_samples);
            let mut ss = 0usize;
            while ss <= sraw.len() {
                let se = memchr::memchr(b'\t', &sraw[ss..])
                    .map(|r| ss + r)
                    .unwrap_or(sraw.len());
                let sub = colon_subfield(&sraw[ss..se], fidx).unwrap_or(b".");
                strs.push(Some(String::from_utf8_lossy(sub).into_owned()));
                if se == sraw.len() {
                    break;
                }
                ss = se + 1;
            }
            apply_sel_strs(strs, sel, true)
        }
    }
}

fn apply_sel_nums(v: Vec<Option<f64>>, sel: &IndexSel, per_sample: bool) -> Val {
    match sel {
        IndexSel::All => Val::Nums(v, per_sample),
        IndexSel::One(k) => Val::Nums(vec![v.get(*k).copied().flatten()], false),
    }
}

fn apply_sel_strs(v: Vec<Option<String>>, sel: &IndexSel, per_sample: bool) -> Val {
    match sel {
        IndexSel::All => Val::Strs(v, per_sample),
        IndexSel::One(k) => Val::Strs(vec![v.get(*k).cloned().flatten()], false),
    }
}

pub struct SiteGtStats {
    pub ac: Vec<u64>,
    pub an: u64,
    pub n_missing_samples: u64,
    pub n_hom_ref: u64,
    pub n_hom_alt: u64,
    pub n_het: u64,
    pub all_phased: bool,
}

/// Compute AC, AN, missingness, hom/het/phased counts from GT (falling back to INFO/AC, INFO/AN if no samples).
pub fn compute_site_gt_stats(line: &VcfLineView<'_>, n_samples: usize) -> SiteGtStats {
    let (_, n_alt) = classify_site(line.ref_allele, line.alt);
    let mut ac = vec![0u64; n_alt];
    let mut an = 0u64;
    let mut n_missing_samples = 0u64;
    let mut n_hom_ref = 0u64;
    let mut n_hom_alt = 0u64;
    let mut n_het = 0u64;
    let mut all_phased = true;

    if n_samples > 0 {
        if let (Some(fmt), Some(sraw)) = (line.format, line.samples_slice) {
            if let Some(gt_idx) = format_field_index(fmt, b"GT") {
                let mut ss = 0usize;
                while ss <= sraw.len() {
                    let se = memchr::memchr(b'\t', &sraw[ss..])
                        .map(|r| ss + r)
                        .unwrap_or(sraw.len());
                    let gt = colon_subfield(&sraw[ss..se], gt_idx).unwrap_or(b".");
                    let (a1, a2, ploidy, phased, has_miss) = parse_gt_diploid_fast(gt);
                    if ploidy >= 2 && !phased {
                        all_phased = false;
                    }
                    if ploidy == 0 || (ploidy == 1 && a1 < 0) || (ploidy == 2 && a1 < 0 && a2 < 0) {
                        n_missing_samples += 1;
                    } else if has_miss {
                        n_missing_samples += 1;
                        if a1 >= 0 {
                            an += 1;
                            if a1 > 0 && (a1 as usize) <= n_alt {
                                ac[(a1 - 1) as usize] += 1;
                            }
                        }
                        if ploidy >= 2 && a2 >= 0 {
                            an += 1;
                            if a2 > 0 && (a2 as usize) <= n_alt {
                                ac[(a2 - 1) as usize] += 1;
                            }
                        }
                    } else {
                        if ploidy == 1 {
                            an += 1;
                            if a1 == 0 {
                                n_hom_ref += 1;
                            } else {
                                n_hom_alt += 1;
                                if (a1 as usize) <= n_alt {
                                    ac[(a1 - 1) as usize] += 1;
                                }
                            }
                        } else if ploidy == 2 {
                            an += 2;
                            if a1 > 0 && (a1 as usize) <= n_alt {
                                ac[(a1 - 1) as usize] += 1;
                            }
                            if a2 > 0 && (a2 as usize) <= n_alt {
                                ac[(a2 - 1) as usize] += 1;
                            }
                            if a1 == a2 {
                                if a1 == 0 {
                                    n_hom_ref += 1;
                                } else {
                                    n_hom_alt += 1;
                                }
                            } else {
                                n_het += 1;
                            }
                        } else {
                            // Polyploid fallback
                            let mut tmp = Vec::new();
                            crate::simd::parse_gt_alleles(gt, &mut tmp);
                            for &(a, ph) in &tmp {
                                if !ph && tmp.len() > 1 {
                                    all_phased = false;
                                }
                                if a >= 0 {
                                    an += 1;
                                    if a > 0 && (a as usize) <= n_alt {
                                        ac[(a - 1) as usize] += 1;
                                    }
                                }
                            }
                        }
                    }
                    if se == sraw.len() {
                        break;
                    }
                    ss = se + 1;
                }
                return SiteGtStats {
                    ac,
                    an,
                    n_missing_samples,
                    n_hom_ref,
                    n_hom_alt,
                    n_het,
                    all_phased,
                };
            }
        }
    }

    // Fallback to INFO/AC and INFO/AN when no GT present
    if let Some(Some(an_b)) = info_field_lookup(line.info, b"AN") {
        if let Some(v) = parse_i64_fast(an_b) {
            an = v.max(0) as u64;
        }
    }
    if let Some(Some(ac_b)) = info_field_lookup(line.info, b"AC") {
        let mut s = 0usize;
        let mut ai = 0usize;
        while s <= ac_b.len() && ai < ac.len() {
            let e = memchr::memchr(b',', &ac_b[s..])
                .map(|r| s + r)
                .unwrap_or(ac_b.len());
            if let Some(v) = parse_i64_fast(&ac_b[s..e]) {
                ac[ai] = v.max(0) as u64;
            }
            ai += 1;
            if e == ac_b.len() {
                break;
            }
            s = e + 1;
        }
    }
    SiteGtStats {
        ac,
        an,
        n_missing_samples,
        n_hom_ref,
        n_hom_alt,
        n_het,
        all_phased,
    }
}
