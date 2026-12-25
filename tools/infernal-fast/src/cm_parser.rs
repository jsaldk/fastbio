//! Parser for both ASCII Infernal `.cm` (`INFERNAL1/a` + `HMMER3/f`) and binary `.i1m` files.

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::cm_model::{CmModel, ExpTailStats, NodeType, Plan7Hmm, StateType};

const CM_BIN_MAGIC: u32 = 0xe3ed_b0b2;
const HMM_BIN_MAGIC: u32 = 0xe8ed_edba;

/// Load all CM models from a `.cm` (ASCII) or `.i1m` (binary) file.
/// If `path` has a companion `<path>.i1m` binary file (from `cmpress`) and `path` itself
/// does not exist or is a pressed prefix, automatically loads `<path>.i1m`.
pub fn load_cm_file<P: AsRef<Path>>(path: P) -> io::Result<Vec<CmModel>> {
    let p = path.as_ref();
    let resolved = resolve_cm_path(p)?;
    let mut f = File::open(&resolved)?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;

    if buf.len() >= 4 {
        let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        if magic == CM_BIN_MAGIC {
            return parse_i1m_binary(&buf);
        }
    }
    let text = std::str::from_utf8(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("UTF-8 error: {}", e)))?;
    parse_cm_ascii(text)
}

fn resolve_cm_path(p: &Path) -> io::Result<PathBuf> {
    if p.exists() {
        // Prefer companion .i1m if the user passed a pressed `.cm`? Wait: if `.cm.i1m` exists
        // and is newer or equal, binary load is 20x faster and identical. Check first if p is .i1m:
        if p.extension().and_then(|s| s.to_str()) == Some("i1m") {
            return Ok(p.to_path_buf());
        }
        return Ok(p.to_path_buf());
    }
    let mut with_i1m = p.as_os_str().to_os_string();
    with_i1m.push(".i1m");
    let cand = PathBuf::from(with_i1m);
    if cand.exists() {
        return Ok(cand);
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("CM file not found: {}", p.display()),
    ))
}

// ---------------------------------------------------------------------------
// Binary `.i1m` parser
// ---------------------------------------------------------------------------

struct BinCursor<'a> {
    buf: &'a [u8],
    off: usize,
}

impl<'a> BinCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, off: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.off)
    }

    fn read_bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.off + n > self.buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("unexpected EOF at offset {} (need {})", self.off, n),
            ));
        }
        let s = &self.buf[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }

    #[inline]
    fn read_u32(&mut self) -> io::Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i32(&mut self) -> io::Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i64(&mut self) -> io::Result<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> io::Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_f64(&mut self) -> io::Result<f64> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_len_string(&mut self) -> io::Result<Option<String>> {
        let n = self.read_i32()?;
        if n <= 0 {
            return Ok(None);
        }
        let bytes = self.read_bytes(n as usize)?;
        let slice = if bytes.last() == Some(&0) {
            &bytes[..bytes.len() - 1]
        } else {
            bytes
        };
        Ok(Some(String::from_utf8_lossy(slice).into_owned()))
    }
}

pub fn parse_i1m_binary(buf: &[u8]) -> io::Result<Vec<CmModel>> {
    let mut cur = BinCursor::new(buf);
    let mut models = Vec::new();

    while cur.remaining() > 0 {
        let magic = cur.read_u32()?;
        if magic != CM_BIN_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad CM binary magic: 0x{:08x}", magic),
            ));
        }
        let flags = cur.read_u32()?;
        let m = cur.read_i32()? as usize;
        let nodes = cur.read_i32()? as usize;
        let clen = cur.read_i32()? as usize;
        let _abc = cur.read_i32()?;

        let mut sttype = Vec::with_capacity(m);
        for &b in cur.read_bytes(m)? {
            sttype.push(StateType::from_u8(b).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad sttype {}", b))
            })?);
        }

        let mut ndidx = Vec::with_capacity(m);
        for _ in 0..m {
            ndidx.push(cur.read_i32()? as usize);
        }
        let _stid = cur.read_bytes(m)?;

        let mut cfirst = Vec::with_capacity(m);
        for _ in 0..m {
            cfirst.push(cur.read_i32()?);
        }
        let mut cnum = Vec::with_capacity(m);
        for _ in 0..m {
            cnum.push(cur.read_i32()?);
        }
        let mut plast = Vec::with_capacity(m);
        for _ in 0..m {
            plast.push(cur.read_i32()?);
        }
        let mut pnum = Vec::with_capacity(m);
        for _ in 0..m {
            pnum.push(cur.read_i32()?);
        }

        let mut nodemap = Vec::with_capacity(nodes);
        for _ in 0..nodes {
            nodemap.push(cur.read_i32()? as usize);
        }
        let mut ndtype = Vec::with_capacity(nodes);
        for &b in cur.read_bytes(nodes)? {
            ndtype.push(NodeType::from_u8(b).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad ndtype {}", b))
            })?);
        }

        let mut dmin1 = Vec::with_capacity(m);
        let mut dmax1 = Vec::with_capacity(m);
        let mut dmin2 = Vec::with_capacity(m);
        let mut dmax2 = Vec::with_capacity(m);
        for _ in 0..m {
            dmin1.push(cur.read_i32()?);
        }
        for _ in 0..m {
            dmax1.push(cur.read_i32()?);
        }
        for _ in 0..m {
            dmin2.push(cur.read_i32()?);
        }
        for _ in 0..m {
            dmax2.push(cur.read_i32()?);
        }

        let mut t_prob = vec![[0.0f32; 6]; m];
        let mut e_prob = vec![[0.0f32; 16]; m];
        for v in 0..m {
            for val in &mut t_prob[v] {
                *val = cur.read_f32()?;
            }
            for val in &mut e_prob[v] {
                *val = cur.read_f32()?;
            }
        }

        let name = cur.read_len_string()?.unwrap_or_default();
        let acc = if flags & 0x0002 != 0 {
            cur.read_len_string()?
        } else {
            None
        };
        let desc = if flags & 0x0004 != 0 {
            cur.read_len_string()?
        } else {
            None
        };
        if flags & 0x0008 != 0 {
            let _rf = cur.read_bytes(clen + 2)?;
        }
        if flags & 0x0080 != 0 {
            let _cons = cur.read_bytes(clen + 2)?;
        }
        if flags & 0x0100 != 0 {
            let _map = cur.read_bytes(4 * (clen + 1))?;
        }

        let w = cur.read_i32()?.max(1) as usize;
        let _ctime = cur.read_len_string()?;
        let _comlog = cur.read_len_string()?;

        let pbegin = cur.read_f32()?;
        let pend = cur.read_f32()?;
        let _beta_w = cur.read_f64()?;
        let _beta_qdb1 = cur.read_f64()?;
        let _beta_qdb2 = cur.read_f64()?;
        let n2omega = cur.read_f32()?;
        let n3omega = cur.read_f32()?;
        let el_selfsc = cur.read_f32()?;
        let _nseq = cur.read_i32()?;
        let _effn = cur.read_f32()?;
        let _cksum = cur.read_u32()?;

        let mut null = [0.25f32; 4];
        for val in &mut null {
            *val = cur.read_f32()?;
        }

        let ga = if flags & 0x0010 != 0 {
            Some(cur.read_f32()?)
        } else {
            None
        };
        let tc = if flags & 0x0020 != 0 {
            Some(cur.read_f32()?)
        } else {
            None
        };
        let nc = if flags & 0x0040 != 0 {
            Some(cur.read_f32()?)
        } else {
            None
        };

        let efp7_gf = if flags & 0x0200 != 0 {
            let mu = cur.read_f32()?;
            let lam = cur.read_f32()?;
            Some((mu, lam))
        } else {
            None
        };

        let stats = if flags & 0x1000 != 0 {
            let mut arr = [ExpTailStats::default(); 4];
            for slot in &mut arr {
                *slot = ExpTailStats {
                    lambda: cur.read_f64()?,
                    mu_extrap: cur.read_f64()?,
                    mu_orig: cur.read_f64()?,
                    dbsize: cur.read_i64()?,
                    nrandhits: cur.read_i32()?,
                    tailp: cur.read_f64()?,
                };
            }
            Some(arr)
        } else {
            None
        };

        let fp7 = if flags & 0x10000 != 0 {
            Some(parse_p7_hmm_binary(&mut cur)?)
        } else {
            None
        };

        let mut cm = CmModel {
            name,
            acc,
            desc,
            m,
            nodes,
            clen,
            w,
            pbegin,
            pend,
            n2omega,
            n3omega,
            el_selfsc,
            null,
            ga,
            tc,
            nc,
            efp7_gf,
            stats,
            sttype,
            ndidx,
            ndtype,
            nodemap,
            cfirst,
            cnum,
            plast,
            pnum,
            dmin1,
            dmax1,
            dmin2,
            dmax2,
            t_prob,
            e_prob,
            tsc: Vec::new(),
            esc: Vec::new(),
            esc_singlet: Vec::new(),
            esc_pair: Vec::new(),
            beginsc: Vec::new(),
            begin_targets: Vec::new(),
            endsc: Vec::new(),
            node_lpos: Vec::new(),
            node_rpos: Vec::new(),
            state_col_l: Vec::new(),
            state_col_r: Vec::new(),
            fp7,
            dp_cache: std::sync::OnceLock::new(),
        };
        cm.finalize();
        models.push(cm);
    }

    Ok(models)
}

fn parse_p7_hmm_binary(cur: &mut BinCursor<'_>) -> io::Result<Plan7Hmm> {
    let hmagic = cur.read_u32()?;
    if hmagic != HMM_BIN_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad HMMER3/f binary magic: 0x{:08x}", hmagic),
        ));
    }
    let hflags = cur.read_u32()?;
    let hm = cur.read_i32()? as usize;
    let habc = cur.read_i32()?;
    let k_alpha = if habc == 1 { 4 } else { 20 };
    if k_alpha != 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported HMM alphabet size {}", k_alpha),
        ));
    }

    let mut mat = vec![[0.25f32; 4]; hm + 1];
    for row in mat.iter_mut().skip(1) {
        for val in row {
            *val = cur.read_f32()?;
        }
    }
    let mut ins = vec![[0.25f32; 4]; hm + 1];
    for row in &mut ins {
        for val in row {
            *val = cur.read_f32()?;
        }
    }
    let mut t = vec![[0.0f32; 7]; hm + 1];
    for row in &mut t {
        for val in row {
            *val = cur.read_f32()?;
        }
    }

    let name = cur.read_len_string()?.unwrap_or_default();
    let acc = if hflags & 0x0002 != 0 {
        cur.read_len_string()?
    } else {
        None
    };
    let desc = if hflags & 0x0200 != 0 {
        cur.read_len_string()?
    } else {
        None
    };
    if hflags & 0x0001 != 0 {
        let _rf = cur.read_bytes(hm + 2)?;
    }
    if hflags & 0x20000 != 0 {
        let _mm = cur.read_bytes(hm + 2)?;
    }
    let cons = if hflags & 0x8000 != 0 {
        let b = cur.read_bytes(hm + 2)?;
        Some(String::from_utf8_lossy(&b[..hm + 1]).into_owned())
    } else {
        None
    };
    let cs = if hflags & 0x0008 != 0 {
        let b = cur.read_bytes(hm + 2)?;
        Some(String::from_utf8_lossy(&b[..hm + 1]).into_owned())
    } else {
        None
    };
    if hflags & 0x0010 != 0 {
        let _ca = cur.read_bytes(hm + 2)?;
    }
    let _comlog = cur.read_len_string()?;
    let _nseq = cur.read_i32()?;
    let _eff_nseq = cur.read_f32()?;
    let _max_length = cur.read_i32()?;
    let _ctime = cur.read_len_string()?;
    if hflags & 0x0080 != 0 {
        let _map = cur.read_bytes(4 * (hm + 1))?;
    }
    let _checksum = cur.read_u32()?;
    let mut evparam = [0.0f32; 6];
    for val in &mut evparam {
        *val = cur.read_f32()?;
    }
    let mut _cutoff = [0.0f32; 6];
    for val in &mut _cutoff {
        *val = cur.read_f32()?;
    }
    let mut compo = [0.25f32; 4];
    if hflags & 0x10000 != 0 {
        for val in &mut compo {
            *val = cur.read_f32()?;
        }
    }

    Ok(Plan7Hmm {
        name,
        acc,
        desc,
        m: hm,
        mat,
        ins,
        t,
        compo,
        evparam,
        cons,
        cs,
    })
}

// ---------------------------------------------------------------------------
// ASCII `.cm` parser (`INFERNAL1/a` + embedded `HMMER3/f`)
// ---------------------------------------------------------------------------

pub fn parse_cm_ascii(text: &str) -> io::Result<Vec<CmModel>> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    let mut models = Vec::new();

    while i < lines.len() {
        let line = lines[i].trim();
        if line.is_empty() {
            i += 1;
            continue;
        }
        if line.starts_with("INFERNAL1/") {
            let (mut cm, next_i) = parse_one_cm_ascii(&lines, i)?;
            i = next_i;
            // Check if an embedded HMMER3/f follows immediately
            while i < lines.len() && lines[i].trim().is_empty() {
                i += 1;
            }
            if i < lines.len() && lines[i].trim_start().starts_with("HMMER3/") {
                let (hmm, next_i2) = parse_one_hmm_ascii(&lines, i)?;
                cm.fp7 = Some(hmm);
                i = next_i2;
            }
            cm.finalize();
            models.push(cm);
        } else {
            i += 1;
        }
    }

    Ok(models)
}

fn parse_bit_to_prob(tok: &str) -> io::Result<f32> {
    if tok == "*" {
        return Ok(0.0);
    }
    let v: f32 = tok
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, format!("bad float {}", tok)))?;
    Ok(2.0f32.powf(v))
}

fn parse_nlog_to_prob(tok: &str) -> io::Result<f32> {
    if tok == "*" {
        return Ok(0.0);
    }
    let v: f32 = tok
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, format!("bad float {}", tok)))?;
    Ok((-v).exp())
}

fn parse_one_cm_ascii(lines: &[&str], start: usize) -> io::Result<(CmModel, usize)> {
    let mut i = start + 1;
    let mut name = String::new();
    let mut acc = None;
    let mut desc = None;
    let mut m = 0usize;
    let mut nodes = 0usize;
    let mut clen = 0usize;
    let mut w = 0usize;
    let mut pbegin = 0.05f32;
    let mut pend = 0.05f32;
    let mut n2omega = 1.52588e-5f32;
    let mut n3omega = 1.52588e-5f32;
    let mut el_selfsc = -0.08926734f32;
    let mut null = [0.25f32; 4];
    let mut ga = None;
    let mut tc = None;
    let mut nc = None;
    let mut efp7_gf = None;
    let mut stats_arr = [ExpTailStats::default(); 4];
    let mut has_stats = false;

    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        if line == "CM" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let tag = match parts.next() {
            Some(t) => t,
            None => continue,
        };
        match tag {
            "NAME" => name = parts.next().unwrap_or("").to_string(),
            "ACC" => acc = Some(parts.next().unwrap_or("").to_string()),
            "DESC" => {
                if let Some(rest) = line.strip_prefix("DESC") {
                    desc = Some(rest.trim().to_string());
                }
            }
            "STATES" => m = parts.next().unwrap_or("0").parse().unwrap_or(0),
            "NODES" => nodes = parts.next().unwrap_or("0").parse().unwrap_or(0),
            "CLEN" => clen = parts.next().unwrap_or("0").parse().unwrap_or(0),
            "W" => w = parts.next().unwrap_or("0").parse().unwrap_or(0),
            "PBEGIN" => pbegin = parts.next().unwrap_or("0.05").parse().unwrap_or(0.05),
            "PEND" => pend = parts.next().unwrap_or("0.05").parse().unwrap_or(0.05),
            "N2OMEGA" => n2omega = parts.next().unwrap_or("1.52588e-5").parse().unwrap_or(1.52588e-5),
            "N3OMEGA" => n3omega = parts.next().unwrap_or("1.52588e-5").parse().unwrap_or(1.52588e-5),
            "ELSELF" => el_selfsc = parts.next().unwrap_or("-0.08926734").parse().unwrap_or(-0.08926734),
            "NULL" => {
                for val in &mut null {
                    if let Some(tok) = parts.next() {
                        let bits: f32 = tok.parse().unwrap_or(0.0);
                        *val = 0.25 * 2.0f32.powf(bits);
                    }
                }
            }
            "GA" => ga = parts.next().and_then(|s| s.parse().ok()),
            "TC" => tc = parts.next().and_then(|s| s.parse().ok()),
            "NC" => nc = parts.next().and_then(|s| s.parse().ok()),
            "EFP7GF" => {
                if let (Some(a), Some(b)) = (parts.next(), parts.next()) {
                    if let (Ok(mu), Ok(lam)) = (a.parse::<f32>(), b.parse::<f32>()) {
                        efp7_gf = Some((mu, lam));
                    }
                }
            }
            "ECMGC" | "ECMGI" | "ECMLC" | "ECMLI" => {
                let idx = match tag {
                    "ECMGC" => 0,
                    "ECMGI" => 1,
                    "ECMLC" => 2,
                    _ => 3,
                };
                let toks: Vec<&str> = parts.collect();
                if toks.len() >= 6 {
                    stats_arr[idx] = ExpTailStats {
                        lambda: toks[0].parse().unwrap_or(0.0),
                        mu_extrap: toks[1].parse().unwrap_or(0.0),
                        mu_orig: toks[2].parse().unwrap_or(0.0),
                        dbsize: toks[3].parse().unwrap_or(0),
                        nrandhits: toks[4].parse().unwrap_or(0),
                        tailp: toks[5].parse().unwrap_or(0.0),
                    };
                    has_stats = true;
                }
            }
            _ => {}
        }
    }

    let mut sttype = vec![StateType::D; m];
    let mut ndidx = vec![0usize; m];
    let mut ndtype = vec![NodeType::Root; nodes];
    let mut nodemap = vec![0usize; nodes];
    let mut cfirst = vec![0i32; m];
    let mut cnum = vec![0i32; m];
    let mut plast = vec![0i32; m];
    let mut pnum = vec![0i32; m];
    let mut dmin1 = vec![0i32; m];
    let mut dmax1 = vec![0i32; m];
    let mut dmin2 = vec![0i32; m];
    let mut dmax2 = vec![0i32; m];
    let mut t_prob = vec![[0.0f32; 6]; m];
    let mut e_prob = vec![[0.0f32; 16]; m];

    let mut cur_node = 0usize;
    let mut first_in_node = true;

    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        if line == "//" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            // Node header: `[ MATP 2 ] ...`
            if let Some(end_br) = line.find(']') {
                let inner = &line[1..end_br];
                let mut parts = inner.split_whitespace();
                if let (Some(nt_s), Some(nid_s)) = (parts.next(), parts.next()) {
                    let nid: usize = nid_s.parse().unwrap_or(0);
                    let nt = NodeType::parse(nt_s).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("bad node {}", nt_s))
                    })?;
                    cur_node = nid;
                    ndtype[nid] = nt;
                    first_in_node = true;
                }
            }
            continue;
        }

        // State line: `ST v plast pnum cfirst cnum dmin2 dmin1 dmax1 dmax2 [trans...] [emits...]`
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 10 {
            continue;
        }
        let st = StateType::parse(toks[0]).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("bad state {}", toks[0]))
        })?;
        let v: usize = toks[1].parse().unwrap_or(0);
        if first_in_node {
            nodemap[cur_node] = v;
            first_in_node = false;
        }
        sttype[v] = st;
        ndidx[v] = cur_node;
        plast[v] = toks[2].parse().unwrap_or(0);
        pnum[v] = toks[3].parse().unwrap_or(0);
        cfirst[v] = toks[4].parse().unwrap_or(0);
        cnum[v] = toks[5].parse().unwrap_or(0);
        dmin2[v] = toks[6].parse().unwrap_or(0);
        dmin1[v] = toks[7].parse().unwrap_or(0);
        dmax1[v] = toks[8].parse().unwrap_or(0);
        dmax2[v] = toks[9].parse().unwrap_or(0);

        let mut pos = 10usize;
        if st != StateType::B && st != StateType::E {
            let nt = cnum[v].max(0) as usize;
            for val in t_prob[v].iter_mut().take(nt.min(6)) {
                if pos < toks.len() {
                    *val = parse_bit_to_prob(toks[pos])?;
                    pos += 1;
                }
            }
        }
        match st {
            StateType::ML | StateType::MR | StateType::IL | StateType::IR => {
                for a in 0..4 {
                    if pos < toks.len() {
                        e_prob[v][a] = parse_bit_to_prob(toks[pos])? * null[a];
                        pos += 1;
                    }
                }
            }
            StateType::MP => {
                for a in 0..4 {
                    for b in 0..4 {
                        if pos < toks.len() {
                            e_prob[v][a * 4 + b] =
                                parse_bit_to_prob(toks[pos])? * null[a] * null[b];
                            pos += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let cm = CmModel {
        name,
        acc,
        desc,
        m,
        nodes,
        clen,
        w: w.max(1),
        pbegin,
        pend,
        n2omega,
        n3omega,
        el_selfsc,
        null,
        ga,
        tc,
        nc,
        efp7_gf,
        stats: if has_stats { Some(stats_arr) } else { None },
        sttype,
        ndidx,
        ndtype,
        nodemap,
        cfirst,
        cnum,
        plast,
        pnum,
        dmin1,
        dmax1,
        dmin2,
        dmax2,
        t_prob,
        e_prob,
        tsc: Vec::new(),
        esc: Vec::new(),
        esc_singlet: Vec::new(),
        esc_pair: Vec::new(),
        beginsc: Vec::new(),
        begin_targets: Vec::new(),
        endsc: Vec::new(),
        node_lpos: Vec::new(),
        node_rpos: Vec::new(),
        state_col_l: Vec::new(),
        state_col_r: Vec::new(),
        fp7: None,
        dp_cache: std::sync::OnceLock::new(),
    };
    Ok((cm, i))
}

fn parse_one_hmm_ascii(lines: &[&str], start: usize) -> io::Result<(Plan7Hmm, usize)> {
    let mut i = start + 1;
    let mut name = String::new();
    let mut acc = None;
    let mut desc = None;
    let mut hm = 0usize;
    let mut evparam = [0.0f32; 6];

    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        if line.starts_with("HMM ") {
            // Skip the transition header line (`m->m m->i ...`)
            if i < lines.len() {
                i += 1;
            }
            break;
        }
        let mut parts = line.split_whitespace();
        let tag = match parts.next() {
            Some(t) => t,
            None => continue,
        };
        match tag {
            "NAME" => name = parts.next().unwrap_or("").to_string(),
            "ACC" => acc = Some(parts.next().unwrap_or("").to_string()),
            "DESC" => {
                if let Some(rest) = line.strip_prefix("DESC") {
                    desc = Some(rest.trim().to_string());
                }
            }
            "LENG" => hm = parts.next().unwrap_or("0").parse().unwrap_or(0),
            "STATS" => {
                let toks: Vec<&str> = parts.collect();
                if toks.len() >= 4 && toks[0] == "LOCAL" {
                    let p0: f32 = toks[2].parse().unwrap_or(0.0);
                    let p1: f32 = toks[3].parse().unwrap_or(0.0);
                    match toks[1] {
                        "MSV" => {
                            evparam[0] = p0;
                            evparam[1] = p1;
                        }
                        "VITERBI" => {
                            evparam[2] = p0;
                            evparam[3] = p1;
                        }
                        "FORWARD" => {
                            evparam[4] = p0;
                            evparam[5] = p1;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let mut mat = vec![[0.25f32; 4]; hm + 1];
    let mut ins = vec![[0.25f32; 4]; hm + 1];
    let mut t = vec![[0.0f32; 7]; hm + 1];
    let mut compo = [0.25f32; 4];

    // Optional COMPO line, then ins[0] and t[0]
    if i < lines.len() && lines[i].trim_start().starts_with("COMPO") {
        let toks: Vec<&str> = lines[i].split_whitespace().collect();
        for a in 0..4 {
            if 1 + a < toks.len() {
                compo[a] = parse_nlog_to_prob(toks[1 + a])?;
            }
        }
        i += 1;
    }
    if i < lines.len() {
        let toks: Vec<&str> = lines[i].split_whitespace().collect();
        for a in 0..4 {
            if a < toks.len() {
                ins[0][a] = parse_nlog_to_prob(toks[a])?;
            }
        }
        i += 1;
    }
    if i < lines.len() {
        let toks: Vec<&str> = lines[i].split_whitespace().collect();
        for j in 0..7 {
            if j < toks.len() {
                t[0][j] = parse_nlog_to_prob(toks[j])?;
            }
        }
        i += 1;
    }

    let mut cons_chars = vec![b' '; hm + 1];
    let mut cs_chars = vec![b' '; hm + 1];
    let mut has_cons = false;
    let mut has_cs = false;

    for k in 1..=hm {
        if i + 2 >= lines.len() {
            break;
        }
        let mtoks: Vec<&str> = lines[i].split_whitespace().collect();
        if mtoks.first() == Some(&"//") {
            i += 1;
            break;
        }
        for a in 0..4 {
            if 1 + a < mtoks.len() {
                mat[k][a] = parse_nlog_to_prob(mtoks[1 + a])?;
            }
        }
        if mtoks.len() >= 7 {
            if let Some(b) = mtoks[6].as_bytes().first() {
                cons_chars[k] = *b;
                has_cons = true;
            }
        }
        if mtoks.len() >= 9 {
            if let Some(b) = mtoks[8].as_bytes().first() {
                cs_chars[k] = *b;
                has_cs = true;
            }
        }
        i += 1;

        let itoks: Vec<&str> = lines[i].split_whitespace().collect();
        for a in 0..4 {
            if a < itoks.len() {
                ins[k][a] = parse_nlog_to_prob(itoks[a])?;
            }
        }
        i += 1;

        let ttoks: Vec<&str> = lines[i].split_whitespace().collect();
        for j in 0..7 {
            if j < ttoks.len() {
                t[k][j] = parse_nlog_to_prob(ttoks[j])?;
            }
        }
        i += 1;
    }

    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        if line == "//" {
            break;
        }
    }

    Ok((
        Plan7Hmm {
            name,
            acc,
            desc,
            m: hm,
            mat,
            ins,
            t,
            compo,
            evparam,
            cons: if has_cons {
                Some(String::from_utf8_lossy(&cons_chars).into_owned())
            } else {
                None
            },
            cs: if has_cs {
                Some(String::from_utf8_lossy(&cs_chars).into_owned())
            } else {
                None
            },
        },
        i,
    ))
}
