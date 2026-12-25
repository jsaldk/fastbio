use crate::db::AnnotIndex;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const ANNOTATIONS_HEADER: [&str; 13] = [
    "Preferred_name",
    "GOs",
    "EC",
    "KEGG_ko",
    "KEGG_Pathway",
    "KEGG_Module",
    "KEGG_Reaction",
    "KEGG_rclass",
    "BRITE",
    "KEGG_TC",
    "CAZy",
    "BiGG_Reaction",
    "PFAMs",
];

#[derive(Clone, Debug)]
pub struct SeedHit {
    pub query: String,
    pub seed_ortholog: String,
    pub evalue: f64,
    pub score: f64,
    pub raw_evalue: String,
    pub raw_score: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetOrthologs {
    One2One,
    Many2One,
    One2Many,
    Many2Many,
    All,
}

impl TargetOrthologs {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "one2one" => Ok(Self::One2One),
            "many2one" => Ok(Self::Many2One),
            "one2many" => Ok(Self::One2Many),
            "many2many" => Ok(Self::Many2Many),
            "all" => Ok(Self::All),
            other => Err(format!(
                "invalid --target_orthologs '{other}'; expected one2one, many2one, one2many, many2many, or all"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::One2One => "one2one",
            Self::Many2One => "many2one",
            Self::One2Many => "one2many",
            Self::Many2Many => "many2many",
            Self::All => "all",
        }
    }
}

type OrthologKey = (String, Vec<String>);
type OrthologyMap = BTreeMap<OrthologKey, BTreeSet<OrthologKey>>;

#[derive(Clone, Debug)]
pub struct AnnotParams {
    pub tax_scope: Option<String>,
    pub target_orthologs: TargetOrthologs,
    pub target_taxa: Option<HashSet<String>>,
    pub excluded_taxa: Option<HashSet<String>>,
    pub target_go_ev: Option<HashSet<String>>,
    pub excluded_go_ev: Option<HashSet<String>>,
    pub cpu: usize,
}

#[derive(Clone, Debug)]
pub struct OrthologGroupRow {
    pub query: String,
    pub orth_type: String,
    pub species_label: String,
    pub orthologs: String,
}

#[derive(Clone, Debug)]
pub struct AnnotatedRow {
    pub query: String,
    pub seed_ortholog: String,
    pub evalue: String,
    pub score: String,
    pub eggnog_ogs: String,
    pub max_annot_lvl: String,
    pub cog_category: String,
    pub description: String,
    pub fields: [String; 13],
    pub ortholog_rows: Vec<OrthologGroupRow>,
}

pub fn parse_go_evidence(spec: &str) -> Option<HashSet<String>> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "" | "all" => None,
        "non-electronic" => Some(
            ["EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP", "IBA", "IBD", "IKR", "IRD", "ISS", "ISO", "ISA", "ISM", "IGC", "RCA", "TAS", "NAS", "IC"]
                .into_iter()
                .map(str::to_string)
                .collect(),
        ),
        "experimental" => Some(
            ["EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"]
                .into_iter()
                .map(str::to_string)
                .collect(),
        ),
        other => {
            let set: HashSet<String> = other
                .split(',')
                .map(|s| s.trim().to_ascii_uppercase())
                .filter(|s| !s.is_empty())
                .collect();
            if set.is_empty() { None } else { Some(set) }
        }
    }
}

pub fn parse_and_filter_seed_hits(
    path: &Path,
    max_evalue: f64,
    min_score: f64,
) -> Result<(Vec<SeedHit>, usize), String> {
    let f = File::open(path)
        .map_err(|e| format!("failed to open hits file {}: {e}", path.display()))?;
    let mut best_by_query: HashMap<String, SeedHit> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut total_rows = 0usize;

    for (lineno, line_res) in BufReader::new(f).lines().enumerate() {
        let line = line_res
            .map_err(|e| format!("read error in {}:{}: {e}", path.display(), lineno + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 4 {
            return Err(format!(
                "{}:{}: expected >= 4 tab columns for seed hit, got {}",
                path.display(),
                lineno + 1,
                cols.len()
            ));
        }
        total_rows += 1;
        let query = cols[0].trim();
        let seed = cols[1].trim();
        let raw_ev = cols[2].trim();
        let raw_sc = cols[3].trim();
        let evalue = raw_ev.parse::<f64>().map_err(|e| {
            format!(
                "{}:{}: invalid evalue '{raw_ev}': {e}",
                path.display(),
                lineno + 1
            )
        })?;
        let score = raw_sc.parse::<f64>().map_err(|e| {
            format!(
                "{}:{}: invalid score '{raw_sc}': {e}",
                path.display(),
                lineno + 1
            )
        })?;
        if evalue > max_evalue || score < min_score {
            continue;
        }
        let candidate = SeedHit {
            query: query.to_string(),
            seed_ortholog: seed.to_string(),
            evalue,
            score,
            raw_evalue: raw_ev.to_string(),
            raw_score: raw_sc.to_string(),
        };
        if let Some(prev) = best_by_query.get_mut(query) {
            let better = candidate.score > prev.score
                || (candidate.score == prev.score && candidate.evalue < prev.evalue)
                || (candidate.score == prev.score
                    && candidate.evalue == prev.evalue
                    && candidate.seed_ortholog < prev.seed_ortholog);
            if better {
                *prev = candidate;
            }
        } else {
            order.push(query.to_string());
            best_by_query.insert(query.to_string(), candidate);
        }
    }

    let mut out = Vec::with_capacity(order.len());
    for q in order {
        if let Some(hit) = best_by_query.remove(&q) {
            out.push(hit);
        }
    }
    Ok((out, total_rows))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedOg {
    raw: String,
    og: String,
    level: String,
}

fn parse_ogs(raw: &str) -> Vec<ParsedOg> {
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((og, rest)) = tok.split_once('@') {
            let level = rest.split('|').next().unwrap_or("").trim();
            out.push(ParsedOg {
                raw: tok.to_string(),
                og: og.trim().to_string(),
                level: level.to_string(),
            });
        }
    }
    out
}

#[derive(Default)]
struct OrthologySets {
    one2one: BTreeSet<String>,
    one2many: BTreeSet<String>,
    many2one: BTreeSet<String>,
    many2many: BTreeSet<String>,
    all: BTreeSet<String>,
}

impl OrthologySets {
    fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    fn select(&self, target: TargetOrthologs) -> &BTreeSet<String> {
        match target {
            TargetOrthologs::One2One => &self.one2one,
            TargetOrthologs::Many2One => &self.many2one,
            TargetOrthologs::One2Many => &self.one2many,
            TargetOrthologs::Many2Many => &self.many2many,
            TargetOrthologs::All => &self.all,
        }
    }
}

fn by_species(side: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for member in side.split(',') {
        let m = member.trim();
        if m.is_empty() {
            continue;
        }
        if let Some((tax, _)) = m.split_once('.') {
            map.entry(tax.to_string()).or_default().insert(m.to_string());
        }
    }
    map
}

fn set_coorthologs(
    by_sp1: &BTreeMap<String, BTreeSet<String>>,
    by_sp2: &BTreeMap<String, BTreeSet<String>>,
    member: &str,
    orthology: &mut OrthologyMap,
) {
    for (sp1, co1) in by_sp1 {
        if co1.contains(member) {
            let key1 = (sp1.clone(), co1.iter().cloned().collect::<Vec<_>>());
            let entry = orthology.entry(key1).or_default();
            for (sp2, co2) in by_sp2 {
                entry.insert((sp2.clone(), co2.iter().cloned().collect::<Vec<_>>()));
            }
        }
    }
}

fn setup_orthology(
    member: &str,
    ogs: &[ParsedOg],
    event_ids: &[u64],
    db: &AnnotIndex,
) -> OrthologySets {
    let target_levels: HashSet<&str> = ogs.iter().map(|o| o.level.as_str()).collect();
    let mut orthology: OrthologyMap = BTreeMap::new();

    for &eid in event_ids {
        for ev in db.iter_events_by_id(eid) {
            let level = db.str_at(ev.level);
            if !target_levels.contains(level) {
                continue;
            }
            let by_sp1 = by_species(db.str_at(ev.side1));
            let by_sp2 = by_species(db.str_at(ev.side2));
            set_coorthologs(&by_sp1, &by_sp2, member, &mut orthology);
            set_coorthologs(&by_sp2, &by_sp1, member, &mut orthology);
        }
    }

    let mut sets = OrthologySets::default();
    for ((_, co1), targets) in orthology {
        for m in &co1 {
            sets.all.insert(m.clone());
        }
        let prefix = if co1.len() == 1 { "one2" } else { "many2" };
        for (_, co2) in targets {
            for m in &co2 {
                sets.all.insert(m.clone());
            }
            let bucket = match (prefix, co2.len() == 1) {
                ("one2", true) => &mut sets.one2one,
                ("one2", false) => &mut sets.one2many,
                (_, true) => &mut sets.many2one,
                (_, false) => &mut sets.many2many,
            };
            for m in &co1 {
                bucket.insert(m.clone());
            }
            for m in &co2 {
                bucket.insert(m.clone());
            }
        }
    }
    sets
}

fn parse_gos(gos: &str, target_ev: &Option<HashSet<String>>, excluded_ev: &Option<HashSet<String>>) -> Vec<String> {
    let mut out = Vec::new();
    for token in gos.trim().split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let mut parts = token.split('|');
        let _cat = parts.next();
        let Some(gid) = parts.next() else {
            continue;
        };
        let Some(gev) = parts.next() else {
            continue;
        };
        let gev_upper = gev.trim().to_ascii_uppercase();
        if let Some(ref allow) = target_ev {
            if !allow.contains(&gev_upper) {
                continue;
            }
        }
        if let Some(ref deny) = excluded_ev {
            if deny.contains(&gev_upper) {
                continue;
            }
        }
        out.push(gid.trim().to_string());
    }
    out
}

pub fn annotate_single_hit(hit: &SeedHit, db: &AnnotIndex, params: &AnnotParams) -> Option<AnnotatedRow> {
    let prot = db.get_prot(&hit.seed_ortholog)?;
    let all_nogs = parse_ogs(db.str_at(prot.ogs));

    let best_idx = if let Some(ref scope) = params.tax_scope {
        all_nogs
            .iter()
            .position(|o| o.level == *scope)
            .unwrap_or(0)
    } else {
        0
    };

    let event_ids: Vec<u64> = db
        .str_at(prot.orthoindex)
        .split(',')
        .filter_map(|s| s.trim().parse::<u64>().ok())
        .collect();

    let (orth_sets, chosen_og_label) = if all_nogs.is_empty() {
        let mut s = OrthologySets::default();
        s.one2one.insert(hit.seed_ortholog.clone());
        s.all.insert(hit.seed_ortholog.clone());
        (s, None)
    } else {
        let primary = setup_orthology(&hit.seed_ortholog, &all_nogs[best_idx..], &event_ids, db);
        if !primary.is_empty() {
            (primary, Some(all_nogs[best_idx].clone()))
        } else {
            let mut found = None;
            for i in (0..best_idx).rev() {
                let candidate = setup_orthology(&hit.seed_ortholog, &all_nogs[i..=i], &event_ids, db);
                if !candidate.is_empty() {
                    found = Some((candidate, Some(all_nogs[i].clone())));
                    break;
                }
            }
            found.unwrap_or_else(|| {
                let mut s = OrthologySets::default();
                s.one2one.insert(hit.seed_ortholog.clone());
                s.all.insert(hit.seed_ortholog.clone());
                (s, Some(all_nogs[best_idx].clone()))
            })
        }
    };

    let mut annot_seqs: Vec<String> = orth_sets
        .select(params.target_orthologs)
        .iter()
        .filter(|m| {
            let tax = m.split_once('.').map(|(t, _)| t).unwrap_or("");
            if let Some(ref allowed) = params.target_taxa {
                if !allowed.contains(tax) {
                    return false;
                }
            }
            if let Some(ref denied) = params.excluded_taxa {
                if denied.contains(tax) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    if annot_seqs.is_empty() {
        annot_seqs.push(hit.seed_ortholog.clone());
    }

    // Summarize annotations matching upstream eggnogmapper/annotation/annota.py
    let mut counters: [BTreeMap<String, usize>; 13] = Default::default();
    for seq in &annot_seqs {
        let Some(p) = db.get_prot(seq) else {
            continue;
        };
        for (i, slot) in counters.iter_mut().enumerate() {
            let raw = db.str_at(p.fields[i]);
            if raw.is_empty() {
                continue;
            }
            if i == 0 {
                let v = raw.trim();
                if !v.is_empty() {
                    *slot.entry(v.to_string()).or_insert(0) += 1;
                }
            } else if i == 1 {
                for gid in parse_gos(raw, &params.target_go_ev, &params.excluded_go_ev) {
                    *slot.entry(gid).or_insert(0) += 1;
                }
            } else {
                for tok in raw.split(',') {
                    let v = tok.trim();
                    if !v.is_empty() {
                        *slot.entry(v.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    let mut fields: [String; 13] = Default::default();
    let total_c = annot_seqs.len() as f64;
    for (i, out_field) in fields.iter_mut().enumerate() {
        if i == 0 {
            // Preferred_name: most common with freq >= 2, deterministic lex tie-break
            let best = counters[0]
                .iter()
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)));
            *out_field = match best {
                Some((name, &freq)) if freq >= 2 => name.clone(),
                _ => "-".to_string(),
            };
        } else if i == 12 {
            // PFAMs: count > 1 AND count / total_c > 0.05 (strict >)
            let kept: Vec<&str> = counters[12]
                .iter()
                .filter(|(_, &c)| c > 1 && (c as f64) / total_c > 0.05)
                .map(|(k, _)| k.as_str())
                .collect();
            *out_field = if kept.is_empty() {
                "-".to_string()
            } else {
                kept.join(",")
            };
        } else {
            let kept: Vec<&str> = counters[i].keys().map(|k| k.as_str()).collect();
            *out_field = if kept.is_empty() {
                "-".to_string()
            } else {
                kept.join(",")
            };
        }
    }

    let (max_annot_lvl, cog_cat, desc) = match chosen_og_label {
        Some(ref parsed) => {
            let og_rec = db.get_og(&parsed.og, &parsed.level);
            let cog = og_rec
                .map(|r| db.str_at(r.cog_categories))
                .filter(|s| !s.is_empty())
                .unwrap_or("-");
            let d = og_rec
                .map(|r| db.str_at(r.description))
                .filter(|s| !s.is_empty())
                .unwrap_or("-");
            (
                format!("{}|{}", parsed.level, parsed.og),
                cog.to_string(),
                d.to_string(),
            )
        }
        None => ("-".to_string(), "-".to_string(), "-".to_string()),
    };

    let eggnog_ogs = if all_nogs.is_empty() {
        "-".to_string()
    } else {
        all_nogs
            .iter()
            .map(|o| o.raw.as_str())
            .collect::<Vec<_>>()
            .join(",")
    };

    // Build optional ortholog report rows
    let annot_set: HashSet<&str> = annot_seqs.iter().map(|s| s.as_str()).collect();
    let mut ortholog_rows = Vec::new();
    for (orth_type, members) in [
        ("one2one", &orth_sets.one2one),
        ("one2many", &orth_sets.one2many),
        ("many2one", &orth_sets.many2one),
        ("many2many", &orth_sets.many2many),
    ] {
        if members.is_empty() {
            continue;
        }
        let mut by_tax: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for m in members {
            let (tid, seq) = m.split_once('.').unwrap_or(("", m.as_str()));
            let formatted = if annot_set.contains(m.as_str()) {
                format!("*{seq}")
            } else {
                seq.to_string()
            };
            by_tax.entry(tid).or_default().push(formatted);
        }
        for (tid, mut names) in by_tax {
            names.sort();
            let tname = db.tax_name(tid).unwrap_or(tid);
            ortholog_rows.push(OrthologGroupRow {
                query: hit.query.clone(),
                orth_type: orth_type.to_string(),
                species_label: format!("{tname}({tid})"),
                orthologs: names.join(","),
            });
        }
    }

    Some(AnnotatedRow {
        query: hit.query.clone(),
        seed_ortholog: hit.seed_ortholog.clone(),
        evalue: hit.raw_evalue.clone(),
        score: hit.raw_score.clone(),
        eggnog_ogs,
        max_annot_lvl,
        cog_category: cog_cat,
        description: desc,
        fields,
        ortholog_rows,
    })
}

pub fn annotate_hits_parallel(
    hits: &[SeedHit],
    db: &AnnotIndex,
    params: &AnnotParams,
) -> Vec<Option<AnnotatedRow>> {
    let threads = params.cpu.max(1).min(hits.len().max(1));
    if threads == 1 || hits.len() < 64 {
        return hits
            .iter()
            .map(|h| annotate_single_hit(h, db, params))
            .collect();
    }

    let chunk_size = hits.len().div_ceil(threads);
    let mut chunks_out: Vec<Vec<Option<AnnotatedRow>>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in hits.chunks(chunk_size) {
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .map(|h| annotate_single_hit(h, db, params))
                    .collect::<Vec<_>>()
            }));
        }
        handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });

    let mut flat = Vec::with_capacity(hits.len());
    for mut c in chunks_out.drain(..) {
        flat.append(&mut c);
    }
    flat
}
