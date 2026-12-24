/// Clean-room zero-copy ASN.1 text parser for NCBI `Blast4-archive` (`-outfmt 11`).

#[derive(Clone, Debug)]
pub struct ArchiveQuery {
    pub local_id: String,
    pub seqid: String,
    pub accver: String,
    pub acc: String,
    pub gi: u64,
    pub title: String,
    pub length: usize,
    pub seq: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ArchiveAlign {
    pub query_id: String,
    pub subject_oid: Option<u32>,
    pub subject_id: String,
    pub score: i64,
    pub blast_score: i64,
    pub evalue: f64,
    pub bit_score: f64,
    pub num_ident: usize,
    pub num_positives: usize,
    pub comp_adj: i32,
    pub starts: Vec<i64>, // pairs [q_start0, s_start0, q_start1, s_start1, ...]
    pub lens: Vec<usize>,
    pub strands: Vec<String>, // pairs [q_strand, s_strand, ...]
}

#[derive(Clone, Debug)]
pub struct KaBlock {
    pub lambda: f64,
    pub k: f64,
    pub h: f64,
    pub gapped: bool,
}

#[derive(Clone, Debug)]
pub struct BlastArchive {
    pub version: String,
    pub program: String,
    pub database: String,
    pub matrix: String,
    pub gap_open: i64,
    pub gap_extend: i64,
    pub word_threshold: i64,
    pub window_size: i64,
    pub effective_search_space: i64,
    pub ka_blocks: Vec<KaBlock>,
    pub queries: Vec<ArchiveQuery>,
    pub alignments: Vec<ArchiveAlign>,
}

#[derive(Copy, Clone)]
struct Lex<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Lex<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\r' | b'\n' | b',' => self.i += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    fn next_ident(&mut self) -> Option<&'a str> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c.is_ascii_alphanumeric() || c == b'-' || c == b'_' || c == b'.' {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start {
            None
        } else {
            std::str::from_utf8(&self.b[start..self.i]).ok()
        }
    }

    fn next_string_into(&mut self, out: &mut String) -> bool {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return false;
        }
        self.i += 1;
        out.clear();
        let mut span = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                if span < self.i {
                    out.push_str(&String::from_utf8_lossy(&self.b[span..self.i]));
                }
                self.i += 1;
                if self.b.get(self.i) == Some(&b'"') {
                    out.push('"');
                    self.i += 1;
                    span = self.i;
                } else {
                    return true;
                }
            } else if c == b'\n' || c == b'\r' {
                if span < self.i {
                    out.push_str(&String::from_utf8_lossy(&self.b[span..self.i]));
                }
                self.i += 1;
                span = self.i;
            } else {
                self.i += 1;
            }
        }
        if span < self.i {
            out.push_str(&String::from_utf8_lossy(&self.b[span..self.i]));
        }
        true
    }

    fn next_string(&mut self) -> Option<String> {
        let mut out = String::new();
        if self.next_string_into(&mut out) {
            Some(out)
        } else {
            None
        }
    }

    fn skip_string(&mut self) {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return;
        }
        self.i += 1;
        while self.i < self.b.len() {
            if self.b[self.i] == b'"' {
                self.i += 1;
                if self.b.get(self.i) == Some(&b'"') {
                    self.i += 1;
                } else {
                    break;
                }
            } else {
                self.i += 1;
            }
        }
    }

    fn next_i64(&mut self) -> Option<i64> {
        self.next_ident()?.parse::<i64>().ok()
    }

    fn expect_char(&mut self, ch: u8) -> bool {
        self.skip_ws();
        if self.b.get(self.i) == Some(&ch) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    /// Parses NCBI ASN.1 `REAL ::= { mantissa, base, exponent }`.
    fn next_real(&mut self) -> Option<f64> {
        if !self.expect_char(b'{') {
            return self.next_ident()?.parse::<f64>().ok();
        }
        let mant = self.next_i64()? as f64;
        let base = self.next_i64()? as f64;
        let exp = self.next_i64()? as i32;
        self.expect_char(b'}');
        Some(mant * base.powi(exp))
    }

    /// Skips a single ASN.1 value (nested `{ ... }`, quoted string, or bare token).
    fn skip_value(&mut self) {
        self.skip_ws();
        match self.b.get(self.i).copied() {
            Some(b'{') => {
                self.i += 1;
                let mut depth = 1usize;
                while self.i < self.b.len() && depth > 0 {
                    match self.b[self.i] {
                        b'"' => {
                            self.skip_string();
                        }
                        b'{' => {
                            depth += 1;
                            self.i += 1;
                        }
                        b'}' => {
                            depth -= 1;
                            self.i += 1;
                        }
                        _ => self.i += 1,
                    }
                }
            }
            Some(b'"') => {
                self.skip_string();
            }
            Some(b'\'') => {
                self.i += 1;
                while self.i < self.b.len() && self.b[self.i] != b'\'' {
                    self.i += 1;
                }
                if self.i < self.b.len() {
                    self.i += 1;
                }
                // optional trailing H/B
                if matches!(self.b.get(self.i), Some(b'H') | Some(b'B')) {
                    self.i += 1;
                }
            }
            Some(_) => {
                // Skip identifier/choice value; if followed by `{` or string, skip that too.
                let _ = self.next_ident();
                self.skip_ws();
                if matches!(self.b.get(self.i), Some(b'{') | Some(b'"') | Some(b'\'')) {
                    self.skip_value();
                }
            }
            None => {}
        }
    }
}

pub fn parse_blast4_archives(data: &[u8]) -> Result<Vec<BlastArchive>, String> {
    let mut lex = Lex::new(data);
    let mut out = Vec::new();

    while let Some(tok) = lex.next_ident() {
        if tok != "Blast4-archive" {
            if out.is_empty() {
                return Err(format!("expected Blast4-archive ASN.1 text, got '{tok}'"));
            }
            break;
        }
        if lex.next_ident() == Some("::=") {
            // consumed
        } else {
            lex.skip_ws();
            if lex.b[lex.i..].starts_with(b"::=") {
                lex.i += 3;
            }
        }
        if !lex.expect_char(b'{') {
            return Err("missing '{' after Blast4-archive".to_string());
        }

        let mut archive = BlastArchive {
            version: "2.9.0+".to_string(),
            program: "blastp".to_string(),
            database: String::new(),
            matrix: "BLOSUM62".to_string(),
            gap_open: 11,
            gap_extend: 1,
            word_threshold: 11,
            window_size: 40,
            effective_search_space: 0,
            ka_blocks: Vec::new(),
            queries: Vec::new(),
            alignments: Vec::new(),
        };

        while let Some(c) = lex.peek() {
            if c == b'}' {
                lex.i += 1;
                break;
            }
            let field = match lex.next_ident() {
                Some(f) => f,
                None => break,
            };
            match field {
                "request" => parse_request(&mut lex, &mut archive)?,
                "results" => parse_results(&mut lex, &mut archive)?,
                _ => lex.skip_value(),
            }
        }
        out.push(archive);
    }

    if out.is_empty() {
        return Err("empty archive input".to_string());
    }
    Ok(out)
}

pub fn parse_blast4_archive(data: &[u8]) -> Result<BlastArchive, String> {
    parse_blast4_archives(data)?
        .into_iter()
        .next()
        .ok_or_else(|| "empty archive input".to_string())
}

fn parse_request(lex: &mut Lex, archive: &mut BlastArchive) -> Result<(), String> {
    if !lex.expect_char(b'{') {
        return Err("malformed request block".to_string());
    }
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        let field = match lex.next_ident() {
            Some(f) => f,
            None => break,
        };
        match field {
            "ident" => {
                if let Some(s) = lex.next_string() {
                    archive.version = s;
                }
            }
            "body" => {
                let kind = lex.next_ident().unwrap_or("");
                if kind == "queue-search" {
                    parse_queue_search(lex, archive)?;
                } else {
                    lex.skip_value();
                }
            }
            _ => lex.skip_value(),
        }
    }
    Ok(())
}

fn parse_queue_search(lex: &mut Lex, archive: &mut BlastArchive) -> Result<(), String> {
    if !lex.expect_char(b'{') {
        return Err("malformed queue-search block".to_string());
    }
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        let field = match lex.next_ident() {
            Some(f) => f,
            None => break,
        };
        match field {
            "program" => {
                if let Some(s) = lex.next_string() {
                    archive.program = s;
                }
            }
            "subject" => {
                let kind = lex.next_ident().unwrap_or("");
                if kind == "database" {
                    if let Some(s) = lex.next_string() {
                        archive.database = s;
                    }
                } else {
                    lex.skip_value();
                }
            }
            "queries" => {
                let kind = lex.next_ident().unwrap_or("");
                if kind == "bioseq-set" {
                    parse_bioseq_set(lex, &mut archive.queries);
                } else {
                    lex.skip_value();
                }
            }
            "algorithm-options" => {
                parse_algorithm_options(lex, archive);
            }
            _ => lex.skip_value(),
        }
    }
    Ok(())
}

fn parse_bioseq_set(lex: &mut Lex, queries: &mut Vec<ArchiveQuery>) {
    if !lex.expect_char(b'{') {
        return;
    }
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        let field = match lex.next_ident() {
            Some(f) => f,
            None => break,
        };
        if field == "seq-set" && lex.expect_char(b'{') {
            while let Some(sc) = lex.peek() {
                if sc == b'}' {
                    lex.i += 1;
                    break;
                }
                let kind = lex.next_ident().unwrap_or("");
                if kind == "seq" {
                    if let Some(q) = parse_seq(lex) {
                        queries.push(q);
                    }
                } else {
                    lex.skip_value();
                }
            }
        } else {
            lex.skip_value();
        }
    }
}

fn parse_seq(lex: &mut Lex) -> Option<ArchiveQuery> {
    if !lex.expect_char(b'{') {
        return None;
    }
    let mut q = ArchiveQuery {
        local_id: String::new(),
        seqid: String::new(),
        accver: String::new(),
        acc: String::new(),
        gi: 0,
        title: String::new(),
        length: 0,
        seq: Vec::new(),
    };
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        let field = lex.next_ident()?;
        match field {
            "id" => {
                if lex.expect_char(b'{') {
                    while let Some(ic) = lex.peek() {
                        if ic == b'}' {
                            lex.i += 1;
                            break;
                        }
                        if let Some((sid, _oid)) = parse_one_seq_id(lex) {
                            if q.local_id.is_empty() {
                                q.local_id = sid;
                            }
                        }
                    }
                }
            }
            "descr" => {
                if lex.expect_char(b'{') {
                    while let Some(dc) = lex.peek() {
                        if dc == b'}' {
                            lex.i += 1;
                            break;
                        }
                        let dfield = lex.next_ident().unwrap_or("");
                        if dfield == "title" {
                            if let Some(t) = lex.next_string() {
                                q.title = t;
                            }
                        } else {
                            lex.skip_value();
                        }
                    }
                }
            }
            "inst" => {
                if lex.expect_char(b'{') {
                    while let Some(ic) = lex.peek() {
                        if ic == b'}' {
                            lex.i += 1;
                            break;
                        }
                        let ifield = lex.next_ident().unwrap_or("");
                        match ifield {
                            "length" => {
                                q.length = lex.next_i64().unwrap_or(0) as usize;
                            }
                            "seq-data" => {
                                let kind = lex.next_ident().unwrap_or("");
                                match kind {
                                    "ncbieaa" | "iupacaa" | "iupacna" => {
                                        if let Some(s) = lex.next_string() {
                                            q.seq = s.into_bytes();
                                        }
                                    }
                                    _ => lex.skip_value(),
                                }
                            }
                            _ => lex.skip_value(),
                        }
                    }
                }
            }
            _ => lex.skip_value(),
        }
    }
    // Derive user-facing query ID from title when present (matching BLAST+ CFastaReader behavior).
    if !q.title.is_empty() {
        let tok = q.title.split_ascii_whitespace().next().unwrap_or("");
        q.seqid = tok.to_string();
        q.accver = tok.to_string();
        q.acc = tok.to_string();
    } else {
        q.seqid = q.local_id.clone();
        q.accver = q.local_id.clone();
        q.acc = q.local_id.clone();
    }
    if q.length == 0 {
        q.length = q.seq.len();
    }
    Some(q)
}

fn parse_results(lex: &mut Lex, archive: &mut BlastArchive) -> Result<(), String> {
    if !lex.expect_char(b'{') {
        return Err("malformed results block".to_string());
    }
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        let field = match lex.next_ident() {
            Some(f) => f,
            None => break,
        };
        if field == "alignments" && lex.expect_char(b'{') {
            while let Some(ac) = lex.peek() {
                if ac == b'}' {
                    lex.i += 1;
                    break;
                }
                if let Some(al) = parse_seq_align(lex) {
                    archive.alignments.push(al);
                }
            }
        } else if field == "ka-blocks" && lex.expect_char(b'{') {
            while let Some(kc) = lex.peek() {
                if kc == b'}' {
                    lex.i += 1;
                    break;
                }
                if let Some(kb) = parse_ka_block(lex) {
                    archive.ka_blocks.push(kb);
                }
            }
        } else {
            lex.skip_value();
        }
    }
    Ok(())
}

fn parse_algorithm_options(lex: &mut Lex, archive: &mut BlastArchive) {
    if !lex.expect_char(b'{') {
        return;
    }
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        if !lex.expect_char(b'{') {
            lex.skip_value();
            continue;
        }
        let mut name = String::new();
        let mut ival: Option<i64> = None;
        let mut sval: Option<String> = None;
        while let Some(ic) = lex.peek() {
            if ic == b'}' {
                lex.i += 1;
                break;
            }
            let f = lex.next_ident().unwrap_or("");
            match f {
                "name" => name = lex.next_string().unwrap_or_default(),
                "value" => {
                    let kind = lex.next_ident().unwrap_or("");
                    match kind {
                        "integer" | "big-integer" => ival = lex.next_i64(),
                        "string" => sval = lex.next_string(),
                        _ => lex.skip_value(),
                    }
                }
                _ => lex.skip_value(),
            }
        }
        match name.as_str() {
            "MatrixName" => {
                if let Some(s) = sval {
                    archive.matrix = s;
                }
            }
            "GapOpeningCost" => {
                if let Some(v) = ival {
                    archive.gap_open = v;
                }
            }
            "GapExtensionCost" => {
                if let Some(v) = ival {
                    archive.gap_extend = v;
                }
            }
            "WordThreshold" => {
                if let Some(v) = ival {
                    archive.word_threshold = v;
                }
            }
            "WindowSize" => {
                if let Some(v) = ival {
                    archive.window_size = v;
                }
            }
            "EffectiveSearchSpace" => {
                if let Some(v) = ival {
                    archive.effective_search_space = v;
                }
            }
            _ => {}
        }
    }
}

fn parse_ka_block(lex: &mut Lex) -> Option<KaBlock> {
    if !lex.expect_char(b'{') {
        return None;
    }
    let mut kb = KaBlock {
        lambda: 0.0,
        k: 0.0,
        h: 0.0,
        gapped: false,
    };
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        let f = lex.next_ident()?;
        match f {
            "lambda" => kb.lambda = lex.next_real().unwrap_or(0.0),
            "k" => kb.k = lex.next_real().unwrap_or(0.0),
            "h" => kb.h = lex.next_real().unwrap_or(0.0),
            "gapped" => {
                let b = lex.next_ident().unwrap_or("FALSE");
                kb.gapped = b.eq_ignore_ascii_case("TRUE");
            }
            _ => lex.skip_value(),
        }
    }
    Some(kb)
}

fn parse_seq_align(lex: &mut Lex) -> Option<ArchiveAlign> {
    if !lex.expect_char(b'{') {
        return None;
    }
    let mut al = ArchiveAlign {
        query_id: String::new(),
        subject_oid: None,
        subject_id: String::new(),
        score: 0,
        blast_score: 0,
        evalue: 0.0,
        bit_score: 0.0,
        num_ident: 0,
        num_positives: 0,
        comp_adj: 0,
        starts: Vec::new(),
        lens: Vec::new(),
        strands: Vec::new(),
    };
    while let Some(c) = lex.peek() {
        if c == b'}' {
            lex.i += 1;
            break;
        }
        let field = lex.next_ident()?;
        match field {
            "score" => {
                if lex.expect_char(b'{') {
                    let mut sname = String::with_capacity(32);
                    while let Some(sc) = lex.peek() {
                        if sc == b'}' {
                            lex.i += 1;
                            break;
                        }
                        if lex.expect_char(b'{') {
                            sname.clear();
                            let mut ival: Option<i64> = None;
                            let mut rval: Option<f64> = None;
                            while let Some(kc) = lex.peek() {
                                if kc == b'}' {
                                    lex.i += 1;
                                    break;
                                }
                                let kf = lex.next_ident().unwrap_or("");
                                match kf {
                                    "id" => {
                                        let kind = lex.next_ident().unwrap_or("");
                                        if kind == "str" {
                                            lex.next_string_into(&mut sname);
                                        } else {
                                            lex.skip_value();
                                        }
                                    }
                                    "value" => {
                                        let kind = lex.next_ident().unwrap_or("");
                                        match kind {
                                            "int" => ival = lex.next_i64(),
                                            "real" => rval = lex.next_real(),
                                            _ => lex.skip_value(),
                                        }
                                    }
                                    _ => lex.skip_value(),
                                }
                            }
                            match sname.as_str() {
                                "score" => al.score = ival.unwrap_or(0),
                                "blast_score" => al.blast_score = ival.unwrap_or(0),
                                "e_value" => al.evalue = rval.unwrap_or(0.0),
                                "bit_score" => al.bit_score = rval.unwrap_or(0.0),
                                "num_ident" => al.num_ident = ival.unwrap_or(0) as usize,
                                "num_positives" => al.num_positives = ival.unwrap_or(0) as usize,
                                "comp_adjustment_method" => al.comp_adj = ival.unwrap_or(0) as i32,
                                _ => {}
                            }
                        } else {
                            lex.skip_value();
                        }
                    }
                }
            }
            "segs" => {
                let kind = lex.next_ident().unwrap_or("");
                if kind == "denseg" && lex.expect_char(b'{') {
                    while let Some(dc) = lex.peek() {
                        if dc == b'}' {
                            lex.i += 1;
                            break;
                        }
                        let df = lex.next_ident().unwrap_or("");
                        match df {
                            "ids" => {
                                if lex.expect_char(b'{') {
                                    let mut idx = 0usize;
                                    while let Some(ic) = lex.peek() {
                                        if ic == b'}' {
                                            lex.i += 1;
                                            break;
                                        }
                                        if let Some((sid, oid)) = parse_one_seq_id(lex) {
                                            if idx == 0 {
                                                al.query_id = sid;
                                            } else if idx == 1 {
                                                al.subject_id = sid;
                                                al.subject_oid = oid;
                                            }
                                            idx += 1;
                                        }
                                    }
                                }
                            }
                            "starts" => {
                                if lex.expect_char(b'{') {
                                    while let Some(vc) = lex.peek() {
                                        if vc == b'}' {
                                            lex.i += 1;
                                            break;
                                        }
                                        if let Some(v) = lex.next_i64() {
                                            al.starts.push(v);
                                        }
                                    }
                                }
                            }
                            "lens" => {
                                if lex.expect_char(b'{') {
                                    while let Some(vc) = lex.peek() {
                                        if vc == b'}' {
                                            lex.i += 1;
                                            break;
                                        }
                                        if let Some(v) = lex.next_i64() {
                                            al.lens.push(v as usize);
                                        }
                                    }
                                }
                            }
                            "strands" => {
                                if lex.expect_char(b'{') {
                                    while let Some(vc) = lex.peek() {
                                        if vc == b'}' {
                                            lex.i += 1;
                                            break;
                                        }
                                        if let Some(s) = lex.next_ident() {
                                            al.strands.push(s.to_string());
                                        }
                                    }
                                }
                            }
                            _ => lex.skip_value(),
                        }
                    }
                } else {
                    lex.skip_value();
                }
            }
            _ => lex.skip_value(),
        }
    }
    Some(al)
}

fn parse_one_seq_id(lex: &mut Lex) -> Option<(String, Option<u32>)> {
    let choice = lex.next_ident()?;
    match choice {
        "local" => {
            let sub = lex.next_ident().unwrap_or("");
            if sub == "str" {
                let s = lex.next_string()?;
                Some((s, None))
            } else if sub == "id" {
                let n = lex.next_i64()?;
                Some((format!("lcl|{n}"), None))
            } else {
                lex.skip_value();
                None
            }
        }
        "general" => {
            if !lex.expect_char(b'{') {
                return None;
            }
            let mut db = String::new();
            let mut tag_str = String::new();
            let mut tag_id: Option<u32> = None;
            while let Some(c) = lex.peek() {
                if c == b'}' {
                    lex.i += 1;
                    break;
                }
                let f = lex.next_ident().unwrap_or("");
                match f {
                    "db" => db = lex.next_string().unwrap_or_default(),
                    "tag" => {
                        let sub = lex.next_ident().unwrap_or("");
                        if sub == "id" {
                            tag_id = lex.next_i64().map(|x| x as u32);
                        } else if sub == "str" {
                            tag_str = lex.next_string().unwrap_or_default();
                        } else {
                            lex.skip_value();
                        }
                    }
                    _ => lex.skip_value(),
                }
            }
            if db == "BL_ORD_ID" {
                let oid = tag_id.unwrap_or(0);
                Some((format!("BL_ORD_ID:{oid}"), Some(oid)))
            } else if !tag_str.is_empty() {
                Some((format!("gnl|{db}|{tag_str}"), None))
            } else {
                Some((format!("gnl|{db}|{}", tag_id.unwrap_or(0)), None))
            }
        }
        "gi" => {
            let g = lex.next_i64()?;
            Some((format!("gi|{g}"), None))
        }
        "swissprot" | "genbank" | "embl" | "ddbj" | "other" => {
            if !lex.expect_char(b'{') {
                return None;
            }
            let mut acc = String::new();
            let mut ver: Option<u32> = None;
            while let Some(c) = lex.peek() {
                if c == b'}' {
                    lex.i += 1;
                    break;
                }
                let f = lex.next_ident().unwrap_or("");
                match f {
                    "accession" => acc = lex.next_string().unwrap_or_default(),
                    "version" => ver = lex.next_i64().map(|x| x as u32),
                    _ => lex.skip_value(),
                }
            }
            let av = match ver {
                Some(v) => format!("{acc}.{v}"),
                None => acc,
            };
            Some((av, None))
        }
        _ => {
            lex.skip_value();
            None
        }
    }
}
