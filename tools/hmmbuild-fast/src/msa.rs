/// Multiple sequence alignment parser supporting Stockholm (multi-MSA),
/// aligned FASTA, and Clustal formats.
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Msa {
    pub name: String,
    pub names: Vec<String>,
    pub seqs: Vec<Vec<u8>>,
    pub rf: Option<Vec<u8>>,
    pub weights: Option<Vec<f64>>,
}

impl Msa {
    #[inline]
    pub fn nseq(&self) -> usize {
        self.seqs.len()
    }

    #[inline]
    pub fn alen(&self) -> usize {
        self.seqs.first().map(|s| s.len()).unwrap_or(0)
    }
}

pub fn read_msas(path: &Path, informat: Option<&str>) -> Result<Vec<Msa>, String> {
    let data = fs::read_to_string(path)
        .map_err(|e| format!("failed to read MSA '{}': {e}", path.display()))?;
    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed")
        .to_string();

    let fmt = match informat {
        Some(f) => f.to_ascii_lowercase(),
        None => detect_format(&data),
    };

    let msas = match fmt.as_str() {
        "stockholm" | "pfam" | "sto" => parse_stockholm(&data, &default_name)?,
        "fasta" | "afa" | "a2m" => vec![parse_aligned_fasta(&data, &default_name)?],
        "clustal" | "clustallike" | "aln" => vec![parse_clustal(&data, &default_name)?],
        other => return Err(format!("unsupported MSA format '{other}'")),
    };

    if msas.is_empty() {
        return Err(format!("no alignments found in '{}'", path.display()));
    }
    Ok(msas)
}

fn detect_format(data: &str) -> String {
    for line in data.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("# STOCKHOLM") {
            return "stockholm".to_string();
        }
        if t.starts_with('>') {
            return "fasta".to_string();
        }
        if t.starts_with("CLUSTAL") || t.starts_with("MUSCLE") || t.starts_with("PROBCONS") {
            return "clustal".to_string();
        }
        break;
    }
    "fasta".to_string()
}

pub fn parse_stockholm(data: &str, default_name: &str) -> Result<Vec<Msa>, String> {
    let mut msas = Vec::new();
    let mut order: Vec<String> = Vec::new();
    let mut seq_map: HashMap<String, Vec<u8>> = HashMap::new();
    let mut wt_map: HashMap<String, f64> = HashMap::new();
    let mut rf: Vec<u8> = Vec::new();
    let mut msa_name: Option<String> = None;
    let mut has_any = false;

    let flush = |order: &mut Vec<String>,
                 seq_map: &mut HashMap<String, Vec<u8>>,
                 wt_map: &mut HashMap<String, f64>,
                 rf: &mut Vec<u8>,
                 msa_name: &mut Option<String>,
                 msas: &mut Vec<Msa>|
     -> Result<(), String> {
        if order.is_empty() {
            rf.clear();
            wt_map.clear();
            *msa_name = None;
            return Ok(());
        }
        let mut names = Vec::with_capacity(order.len());
        let mut seqs = Vec::with_capacity(order.len());
        let mut expected_len = None;
        let has_wt = wt_map.len() == order.len();
        let mut weights = if has_wt {
            Some(Vec::with_capacity(order.len()))
        } else {
            None
        };
        for name in order.drain(..) {
            let seq = seq_map.remove(&name).unwrap_or_default();
            if let Some(el) = expected_len {
                if seq.len() != el {
                    return Err(format!(
                        "Stockholm alignment length mismatch for '{name}': {} != {el}",
                        seq.len()
                    ));
                }
            } else {
                expected_len = Some(seq.len());
            }
            if let Some(ws) = weights.as_mut() {
                ws.push(*wt_map.get(&name).unwrap_or(&1.0));
            }
            names.push(name);
            seqs.push(seq);
        }
        let rf_opt = if rf.is_empty() {
            None
        } else {
            Some(std::mem::take(rf))
        };
        let nm = msa_name
            .take()
            .unwrap_or_else(|| default_name.to_string());
        wt_map.clear();
        seq_map.clear();
        msas.push(Msa {
            name: nm,
            names,
            seqs,
            rf: rf_opt,
            weights,
        });
        Ok(())
    };

    for raw in data.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line == "//" {
            flush(&mut order, &mut seq_map, &mut wt_map, &mut rf, &mut msa_name, &mut msas)?;
            has_any = false;
            continue;
        }
        if line.starts_with('#') {
            has_any = true;
            if let Some(rest) = line.strip_prefix("#=GF ID") {
                let id = rest.trim();
                if !id.is_empty() {
                    msa_name = Some(id.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("#=GS") {
                let mut parts = rest.split_whitespace();
                if let (Some(sname), Some(tag), Some(val)) =
                    (parts.next(), parts.next(), parts.next())
                {
                    if tag == "WT" {
                        if let Ok(w) = val.parse::<f64>() {
                            wt_map.insert(sname.to_string(), w);
                        }
                    }
                }
            } else if let Some(rest) = line.strip_prefix("#=GC RF") {
                rf.extend_from_slice(rest.trim().as_bytes());
            }
            continue;
        }
        has_any = true;
        let mut parts = line.split_whitespace();
        let (Some(name), Some(seq_str)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let Some(buf) = seq_map.get_mut(name) {
            buf.extend_from_slice(seq_str.as_bytes());
        } else {
            order.push(name.to_string());
            seq_map.insert(name.to_string(), seq_str.as_bytes().to_vec());
        }
    }

    if has_any && !order.is_empty() {
        flush(&mut order, &mut seq_map, &mut wt_map, &mut rf, &mut msa_name, &mut msas)?;
    }
    Ok(msas)
}

pub fn parse_aligned_fasta(data: &str, default_name: &str) -> Result<Msa, String> {
    let mut names = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    for raw in data.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(nm) = cur_name.take() {
                names.push(nm);
                seqs.push(std::mem::take(&mut cur_seq));
            }
            let nm = rest.split_whitespace().next().unwrap_or("seq").to_string();
            cur_name = Some(nm);
        } else if cur_name.is_some() {
            for &b in line.as_bytes() {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(b);
                }
            }
        }
    }
    if let Some(nm) = cur_name.take() {
        names.push(nm);
        seqs.push(cur_seq);
    }
    if seqs.is_empty() {
        return Err("empty FASTA alignment".to_string());
    }
    let alen = seqs[0].len();
    for (i, s) in seqs.iter().enumerate() {
        if s.len() != alen {
            return Err(format!(
                "aligned FASTA length mismatch at '{}': {} != {alen}",
                names[i],
                s.len()
            ));
        }
    }
    Ok(Msa {
        name: default_name.to_string(),
        names,
        seqs,
        rf: None,
        weights: None,
    })
}

pub fn parse_clustal(data: &str, default_name: &str) -> Result<Msa, String> {
    let mut order: Vec<String> = Vec::new();
    let mut seq_map: HashMap<String, Vec<u8>> = HashMap::new();
    let mut first = true;

    for raw in data.lines() {
        let line = raw.trim_end();
        if first {
            first = false;
            if line.starts_with("CLUSTAL")
                || line.starts_with("MUSCLE")
                || line.starts_with("PROBCONS")
            {
                continue;
            }
        }
        let t = line.trim();
        if t.is_empty()
            || line.starts_with(' ')
            || line.starts_with('*')
            || line.starts_with(':')
            || line.starts_with('.')
        {
            continue;
        }
        let mut parts = t.split_whitespace();
        let (Some(name), Some(chunk)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let Some(buf) = seq_map.get_mut(name) {
            buf.extend_from_slice(chunk.as_bytes());
        } else {
            order.push(name.to_string());
            seq_map.insert(name.to_string(), chunk.as_bytes().to_vec());
        }
    }
    if order.is_empty() {
        return Err("empty Clustal alignment".to_string());
    }
    let mut names = Vec::with_capacity(order.len());
    let mut seqs = Vec::with_capacity(order.len());
    let mut alen = None;
    for nm in order {
        let s = seq_map.remove(&nm).unwrap_or_default();
        if let Some(el) = alen {
            if s.len() != el {
                return Err(format!("Clustal length mismatch at '{nm}': {} != {el}", s.len()));
            }
        } else {
            alen = Some(s.len());
        }
        names.push(nm);
        seqs.push(s);
    }
    Ok(Msa {
        name: default_name.to_string(),
        names,
        seqs,
        rf: None,
        weights: None,
    })
}
