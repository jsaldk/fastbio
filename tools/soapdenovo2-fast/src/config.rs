use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct LibConfig {
    pub avg_ins: usize,
    pub reverse_seq: bool,
    pub asm_flags: u32,
    pub rank: usize,
    pub q1: Option<String>,
    pub q2: Option<String>,
    pub q: Vec<String>,
    pub f1: Option<String>,
    pub f2: Option<String>,
    pub f: Vec<String>,
}

impl Default for LibConfig {
    fn default() -> Self {
        Self {
            avg_ins: 300,
            reverse_seq: false,
            asm_flags: 3,
            rank: 1,
            q1: None,
            q2: None,
            q: Vec::new(),
            f1: None,
            f2: None,
            f: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SoapConfig {
    pub max_rd_len: usize,
    pub libs: Vec<LibConfig>,
}

pub fn parse_config(path: &Path) -> Result<SoapConfig, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read config '{}': {e}", path.display()))?;
    let mut max_rd_len: usize = 0;
    let mut libs: Vec<LibConfig> = Vec::new();
    let mut cur: Option<LibConfig> = None;

    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.eq_ignore_ascii_case("[LIB]") {
            if let Some(lib) = cur.take() {
                libs.push(lib);
            }
            cur = Some(LibConfig::default());
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!("config line {}: expected key=value, got '{}'", lineno + 1, line));
        };
        let key = k.trim();
        let val = v.trim();
        match (cur.as_mut(), key) {
            (_, "max_rd_len") => {
                max_rd_len = val
                    .parse::<usize>()
                    .map_err(|e| format!("config line {}: bad max_rd_len '{val}': {e}", lineno + 1))?;
            }
            (Some(lib), "avg_ins") => {
                lib.avg_ins = val
                    .parse::<usize>()
                    .map_err(|e| format!("config line {}: bad avg_ins '{val}': {e}", lineno + 1))?;
            }
            (Some(lib), "reverse_seq") => {
                lib.reverse_seq = val != "0";
            }
            (Some(lib), "asm_flags") => {
                lib.asm_flags = val
                    .parse::<u32>()
                    .map_err(|e| format!("config line {}: bad asm_flags '{val}': {e}", lineno + 1))?;
            }
            (Some(lib), "rank") => {
                lib.rank = val
                    .parse::<usize>()
                    .map_err(|e| format!("config line {}: bad rank '{val}': {e}", lineno + 1))?;
            }
            (Some(lib), "q1") => lib.q1 = Some(val.to_string()),
            (Some(lib), "q2") => lib.q2 = Some(val.to_string()),
            (Some(lib), "q") => lib.q.push(val.to_string()),
            (Some(lib), "f1") => lib.f1 = Some(val.to_string()),
            (Some(lib), "f2") => lib.f2 = Some(val.to_string()),
            (Some(lib), "f") => lib.f.push(val.to_string()),
            (Some(_), "rd_len_cutoff" | "pair_num_cutoff" | "map_len") => {}
            (None, _) => {
                return Err(format!("config line {}: key '{key}' outside [LIB]", lineno + 1));
            }
            (Some(_), other) => {
                eprintln!("warning: ignoring unknown config key '{other}' on line {}", lineno + 1);
            }
        }
    }
    if let Some(lib) = cur.take() {
        libs.push(lib);
    }
    if libs.is_empty() {
        return Err("config file defines no [LIB] sections".to_string());
    }
    Ok(SoapConfig { max_rd_len, libs })
}
