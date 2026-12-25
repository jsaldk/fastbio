use crate::config::ContaminantDef;

#[derive(Clone, Debug)]
pub struct Contaminant {
    pub name: String,
    forward: Vec<u8>,
    reverse: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ContaminantHit {
    pub name: String,
    pub length: usize,
    pub percent_id: usize,
}

impl ContaminantHit {
    pub fn display_string(&self) -> String {
        format!("{} ({}% over {}bp)", self.name, self.percent_id, self.length)
    }
}

impl Contaminant {
    pub fn from_def(def: &ContaminantDef) -> Option<Self> {
        let forward: Vec<u8> = def.seq.iter().map(|b| b.to_ascii_uppercase()).collect();
        let mut reverse = vec![0u8; forward.len()];
        for (i, &b) in forward.iter().enumerate() {
            let comp = match b {
                b'A' => b'T',
                b'T' => b'A',
                b'C' => b'G',
                b'G' => b'C',
                _ => return None,
            };
            reverse[forward.len() - 1 - i] = comp;
        }
        Some(Self {
            name: def.name.clone(),
            forward,
            reverse,
        })
    }

    pub fn find_match(&self, query_upper: &[u8]) -> Option<ContaminantHit> {
        let qlen = query_upper.len();
        if (8..20).contains(&qlen) {
            if contains_subslice(&self.forward, query_upper) {
                return Some(ContaminantHit {
                    name: self.name.clone(),
                    length: qlen,
                    percent_id: 100,
                });
            }
            if contains_subslice(&self.reverse, query_upper) {
                return Some(ContaminantHit {
                    name: self.name.clone(),
                    length: qlen,
                    percent_id: 100,
                });
            }
        }

        let mut best: Option<ContaminantHit> = None;
        let flen = self.forward.len() as isize;
        let start_off = -(flen - 20);
        let end_off = (qlen as isize) - 20;

        for offset in start_off..end_off {
            if let Some(hit) = self.find_match_at(&self.forward, query_upper, offset) {
                if best.as_ref().is_none_or(|b| hit.length > b.length) {
                    best = Some(hit);
                }
            }
        }
        for offset in start_off..end_off {
            if let Some(hit) = self.find_match_at(&self.reverse, query_upper, offset) {
                if best.as_ref().is_none_or(|b| hit.length > b.length) {
                    best = Some(hit);
                }
            }
        }
        best
    }

    /// Exact port of `Contaminant.findMatch(char[] ca, char[] qb, int offset, int direction)`.
    fn find_match_at(&self, ca: &[u8], qb: &[u8], offset: isize) -> Option<ContaminantHit> {
        let mut best: Option<ContaminantHit> = None;
        let mut mismatch_count: usize = 0;
        let mut start: usize = 0;
        let mut end: usize = 0;

        for (i, &cb) in ca.iter().enumerate() {
            let qi = i as isize + offset;
            if qi < 0 {
                start = i + 1;
                continue;
            }
            if qi >= qb.len() as isize {
                break;
            }
            if cb == qb[qi as usize] {
                end = i;
            } else {
                mismatch_count += 1;
                if mismatch_count > 1 {
                    let match_len = if end >= start { end - start + 1 } else { 0 };
                    if match_len > 20 {
                        let id = ((match_len - (mismatch_count - 1)) * 100) / match_len;
                        let better = match &best {
                            None => true,
                            Some(b) => {
                                match_len > b.length || (match_len == b.length && id > b.percent_id)
                            }
                        };
                        if better {
                            best = Some(ContaminantHit {
                                name: self.name.clone(),
                                length: match_len,
                                percent_id: id,
                            });
                        }
                    }
                    start = i + 1;
                    end = i + 1;
                    mismatch_count = 0;
                }
            }
        }

        let match_len = if end >= start { end - start + 1 } else { 0 };
        if match_len > 20 {
            let id = ((match_len.saturating_sub(mismatch_count)) * 100) / match_len;
            let better = match &best {
                None => true,
                Some(b) => match_len > b.length || (match_len == b.length && id > b.percent_id),
            };
            if better {
                best = Some(ContaminantHit {
                    name: self.name.clone(),
                    length: match_len,
                    percent_id: id,
                });
            }
        }
        best
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

pub struct ContaminantFinder {
    contaminants: Vec<Contaminant>,
}

impl ContaminantFinder {
    pub fn new(defs: &[ContaminantDef]) -> Self {
        let contaminants = defs.iter().filter_map(Contaminant::from_def).collect();
        Self { contaminants }
    }

    pub fn find_hit(&self, seq: &[u8]) -> Option<ContaminantHit> {
        let upper: Vec<u8> = seq.iter().map(|b| b.to_ascii_uppercase()).collect();
        let mut best: Option<ContaminantHit> = None;
        for c in &self.contaminants {
            if let Some(hit) = c.find_match(&upper) {
                if best.as_ref().is_none_or(|b| hit.length > b.length) {
                    best = Some(hit);
                }
            }
        }
        best
    }
}
