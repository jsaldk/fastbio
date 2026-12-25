//! Deterministic OrthoFinder-compatible orthogroup output writers and provenance manifest.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::adapters::{BackendProbe, DeviceReport};
use crate::fasta::ProteomeIndex;

#[derive(Debug, Clone)]
pub struct StageTiming {
    pub stage: String,
    pub elapsed_ms: f64,
    pub cached: bool,
}

#[derive(Debug, Clone)]
pub struct OrthogroupStats {
    pub total_genes: usize,
    pub genes_in_orthogroups: usize,
    pub unassigned_genes: usize,
    pub num_orthogroups: usize,
    pub single_copy_orthogroups: usize,
    pub species_specific_orthogroups: usize,
    pub mean_orthogroup_size: f64,
}

pub fn write_orthogroups(
    index: &ProteomeIndex,
    clusters: &[Vec<u32>],
    out_dir: &Path,
) -> io::Result<OrthogroupStats> {
    fs::create_dir_all(out_dir)?;
    let n_species = index.species.len();

    let mut assigned_groups: Vec<&[u32]> = Vec::new();
    let mut unassigned: Vec<u32> = Vec::new();
    for c in clusters {
        if c.len() >= 2 {
            assigned_groups.push(c.as_slice());
        } else {
            unassigned.extend_from_slice(c);
        }
    }
    unassigned.sort_unstable();

    // Sort groups by descending size, then smallest OrthoFinder ID (already deterministic).
    assigned_groups.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

    let mut tsv_w = BufWriter::new(File::create(out_dir.join("Orthogroups.tsv"))?);
    let mut txt_w = BufWriter::new(File::create(out_dir.join("Orthogroups.txt"))?);
    let mut sc_w = BufWriter::new(File::create(
        out_dir.join("Orthogroups_SingleCopyOrthologues.txt"),
    )?);
    let mut ua_w = BufWriter::new(File::create(
        out_dir.join("Orthogroups_UnassignedGenes.tsv"),
    )?);

    // Header row: Orthogroup\tSpecies0\tSpecies1...
    write!(tsv_w, "Orthogroup")?;
    write!(ua_w, "Orthogroup")?;
    for sp in &index.species {
        write!(tsv_w, "\t{}", sp.name)?;
        write!(ua_w, "\t{}", sp.name)?;
    }
    writeln!(tsv_w)?;
    writeln!(ua_w)?;

    let mut genes_in_og = 0usize;
    let mut single_copy = 0usize;
    let mut species_specific = 0usize;

    for (og_idx, group) in assigned_groups.iter().enumerate() {
        let og_name = format!("OG{og_idx:07}");
        let mut by_sp: Vec<Vec<&str>> = vec![Vec::new(); n_species];
        let mut txt_genes: Vec<&str> = Vec::with_capacity(group.len());
        for &gid in *group {
            let seq = &index.sequences[gid as usize];
            by_sp[seq.species_id as usize].push(&seq.header);
            txt_genes.push(&seq.header);
        }
        txt_genes.sort_unstable();
        writeln!(txt_w, "{og_name}: {}", txt_genes.join(" "))?;

        write!(tsv_w, "{og_name}")?;
        let mut present_species = 0usize;
        let mut all_single = true;
        for sp_genes in &mut by_sp {
            sp_genes.sort_unstable();
            if !sp_genes.is_empty() {
                present_species += 1;
            }
            if sp_genes.len() != 1 {
                all_single = false;
            }
            write!(tsv_w, "\t{}", sp_genes.join(", "))?;
        }
        writeln!(tsv_w)?;

        if present_species == n_species && all_single {
            writeln!(sc_w, "{og_name}")?;
            single_copy += 1;
        }
        if present_species == 1 {
            species_specific += 1;
        }
        genes_in_og += group.len();
    }

    for (ua_idx, &gid) in unassigned.iter().enumerate() {
        let og_name = format!("OG{:07}", assigned_groups.len() + ua_idx);
        let seq = &index.sequences[gid as usize];
        write!(ua_w, "{og_name}")?;
        for sp_id in 0..n_species {
            if sp_id == seq.species_id as usize {
                write!(ua_w, "\t{}", seq.header)?;
            } else {
                write!(ua_w, "\t")?;
            }
        }
        writeln!(ua_w)?;
    }

    tsv_w.flush()?;
    txt_w.flush()?;
    sc_w.flush()?;
    ua_w.flush()?;

    let total_genes = index.sequences.len();
    let num_orthogroups = assigned_groups.len();
    let mean_size = if num_orthogroups > 0 {
        genes_in_og as f64 / num_orthogroups as f64
    } else {
        0.0
    };
    let pct_assigned = if total_genes > 0 {
        100.0 * genes_in_og as f64 / total_genes as f64
    } else {
        0.0
    };

    let mut st_w = BufWriter::new(File::create(out_dir.join("Statistics_Overall.tsv"))?);
    writeln!(st_w, "Metric\tValue")?;
    writeln!(st_w, "Number of species\t{n_species}")?;
    writeln!(st_w, "Number of genes\t{total_genes}")?;
    writeln!(st_w, "Number of genes in orthogroups\t{genes_in_og}")?;
    writeln!(st_w, "Number of unassigned genes\t{}", unassigned.len())?;
    writeln!(st_w, "Percentage of genes in orthogroups\t{pct_assigned:.2}")?;
    writeln!(st_w, "Number of orthogroups\t{num_orthogroups}")?;
    writeln!(st_w, "Number of single-copy orthogroups\t{single_copy}")?;
    writeln!(
        st_w,
        "Number of species-specific orthogroups\t{species_specific}"
    )?;
    writeln!(st_w, "Mean orthogroup size\t{mean_size:.2}")?;
    st_w.flush()?;

    Ok(OrthogroupStats {
        total_genes,
        genes_in_orthogroups: genes_in_og,
        unassigned_genes: unassigned.len(),
        num_orthogroups,
        single_copy_orthogroups: single_copy,
        species_specific_orthogroups: species_specific,
        mean_orthogroup_size: mean_size,
    })
}

pub struct ManifestContext<'a> {
    pub device: &'a DeviceReport,
    pub probes: &'a [BackendProbe],
    pub timings: &'a [StageTiming],
    pub stats: &'a OrthogroupStats,
    pub content_sha256: &'a str,
    pub threads: usize,
    pub inflation: f64,
    pub edges_count: usize,
}

pub fn write_manifest(path: &Path, ctx: &ManifestContext<'_>) -> io::Result<()> {
    let ManifestContext {
        device,
        probes,
        timings,
        stats,
        content_sha256,
        threads,
        inflation,
        edges_count,
    } = *ctx;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!(
        "  \"tool\": \"orthofinder-fast\",\n  \"version\": \"{}\",\n",
        env!("CARGO_PKG_VERSION")
    ));
    s.push_str(&format!("  \"threads\": {threads},\n"));
    s.push_str(&format!("  \"inflation\": {inflation:.4},\n"));
    s.push_str(&format!("  \"graph_edges\": {edges_count},\n"));
    s.push_str(&format!(
        "  \"proteomes_sha256\": \"{}\",\n",
        json_escape(content_sha256)
    ));
    s.push_str(&format!(
        "  \"device\": {{\"requested\": \"{}\", \"selected\": \"{}\", \"fallback_reason\": {}}},\n",
        device.requested.as_str(),
        device.selected,
        match &device.fallback_reason {
            Some(r) => format!("\"{}\"", json_escape(r)),
            None => "null".to_string(),
        }
    ));
    s.push_str("  \"backends\": [\n");
    for (i, p) in probes.iter().enumerate() {
        let comma = if i + 1 < probes.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"stage\": \"{}\", \"name\": \"{}\", \"kind\": \"{}\", \"qualified\": {}, \"version\": {}}}{}\n",
            p.stage.as_str(),
            json_escape(&p.name),
            p.kind.as_str(),
            p.qualified,
            match &p.version {
                Some(v) => format!("\"{}\"", json_escape(v)),
                None => "null".to_string(),
            },
            comma
        ));
    }
    s.push_str("  ],\n");
    s.push_str("  \"timings\": [\n");
    for (i, t) in timings.iter().enumerate() {
        let comma = if i + 1 < timings.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"stage\": \"{}\", \"elapsed_ms\": {:.3}, \"cached\": {}}}{}\n",
            json_escape(&t.stage),
            t.elapsed_ms,
            t.cached,
            comma
        ));
    }
    s.push_str("  ],\n");
    s.push_str(&format!(
        "  \"stats\": {{\"total_genes\": {}, \"genes_in_orthogroups\": {}, \"unassigned_genes\": {}, \"num_orthogroups\": {}, \"single_copy_orthogroups\": {}, \"species_specific_orthogroups\": {}, \"mean_orthogroup_size\": {:.4}}}\n",
        stats.total_genes,
        stats.genes_in_orthogroups,
        stats.unassigned_genes,
        stats.num_orthogroups,
        stats.single_copy_orthogroups,
        stats.species_specific_orthogroups,
        stats.mean_orthogroup_size
    ));
    s.push_str("}\n");
    fs::write(path, s)
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
