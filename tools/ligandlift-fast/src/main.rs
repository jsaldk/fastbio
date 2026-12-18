mod format;
mod kabsch;
mod pack;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process;

use rayon::prelude::*;

use crate::format::{
    emit_ligand_json, emit_row_json, write_json_str, OutputFormat, ASSEMBLY_HEADER, LIGAND_COLUMNS,
};
use crate::kabsch::{
    evaluate_transfer, map_alignment_positions, parse_ligand_pdb, parse_renum_site_indices,
    parse_structure_text, transform_ligand_pdb_lines,
};
use crate::pack::{ligand_name, receptor_name, ChemQuery, MmapPack, RowQuery, SortOrder};

const DEFAULT_STRUCTURES_DIR: &str = "structures";

fn default_pack_path() -> PathBuf {
    if let Ok(p) = env::var("LIGANDLIFT_PACK") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            let cand = bin_dir.join("../data/ligandlift.llpack");
            if cand.is_file() {
                return cand;
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".cache/fastbio/ligandlift-fast/ligandlift.llpack");
    }
    PathBuf::from("ligandlift.llpack")
}

fn resolve_pack_path(arg: Option<&str>) -> PathBuf {
    match arg {
        Some(p) => {
            let pb = PathBuf::from(p);
            if pb.is_dir() {
                pb.join("ligandlift.llpack")
            } else {
                pb
            }
        }
        None => default_pack_path(),
    }
}

fn resolve_structures_dir(arg: Option<&str>, pack_path: &Path) -> PathBuf {
    if let Some(s) = arg {
        return PathBuf::from(s);
    }
    if let Ok(s) = env::var("LIGANDLIFT_STRUCTURES") {
        if !s.is_empty() {
            return PathBuf::from(s);
        }
    }
    if let Some(parent) = pack_path.parent() {
        let cand = parent.join("structures");
        if cand.is_dir() {
            return cand;
        }
    }
    PathBuf::from(DEFAULT_STRUCTURES_DIR)
}

fn print_usage() {
    eprintln!(
        "ligandlift-fast 0.1.0 - pure Rust mmap-backed LigandLift + 3D Kabsch/clash transfer\n\
         \n\
         USAGE:\n\
           ligandlift-fast [--pack <path>] [--format tsv|json] <subcommand> [options]\n\
         \n\
         SUBCOMMANDS:\n\
           pdb <pdb> [--chain <ch>] [--nr] [--order pdbid|lig3|uniprot|reso] [--limit N]\n\
           uniprot <id> [--nr] [--order ...] [--limit N]\n\
           ligand <ccd|metal|regular|rna|dna|peptide> [--nr] [--order ...] [--limit N]\n\
           ec <ec|0> [--nr] [--order ...] [--limit N]\n\
           go <GO:xxxxxxx|0> [--nr] [--order ...] [--limit N]\n\
           taxon <taxid> [--nr] [--order ...] [--limit N]\n\
           pubmed <pmid> [--nr] [--order ...] [--limit N]\n\
           ligname <substr> [--nr] [--order ...] [--limit N]\n\
           site <pdb:chain:BSnn> [--nr] [--order ...] [--limit N]\n\
           ligand-info <ccd>\n\
           chem [--smiles S] [--inchikey K] [--inchi I] [--formula F] [--id X] [--name N]\n\
           assembly <pdb>\n\
           fetch <receptor|ligand> <id> [-o <path>] [--renumber] [--structures-dir <dir>]\n\
           transfer --query <pdb|cif> [--donor-site <pdb:chain:BSnn> | --donor-rec <pdb|cif> --donor-lig <pdb>]\n\
                    [--pairs t1:q1,... | --qstart N --tstart N --qaln S --taln S] [--site-res \"A10 B12\"]\n\
                    [--shell 6.0] [--bb-clash 2.0] [--allatom-clash 1.8] [-o <out.pdb>] [--structures-dir <dir>]\n\
           transfer --batch <tasks.tsv> [--threads N] [--structures-dir <dir>]\n\
           batch <queries.tsv>   (TSV lines: <cmd>\\t<value>[\\t<chain>])"
    );
}

fn parse_order(s: &str) -> Result<SortOrder, String> {
    match s {
        "pdbid" => Ok(SortOrder::PdbId),
        "lig3" => Ok(SortOrder::Lig3),
        "uniprot" => Ok(SortOrder::Uniprot),
        "reso" => Ok(SortOrder::Reso),
        _ => Err(format!("invalid --order: {s}")),
    }
}

fn emit_rows(pack: &MmapPack, indices: &[u32], fmt: OutputFormat) -> io::Result<()> {
    let stdout = io::stdout();
    let mut w = BufWriter::with_capacity(1 << 16, stdout.lock());
    match fmt {
        OutputFormat::Tsv => {
            for &idx in indices {
                let (t20, seq) = pack.row_text_and_seq(idx);
                w.write_all(t20.as_bytes())?;
                w.write_all(b"\t")?;
                w.write_all(seq.as_bytes())?;
                w.write_all(b"\n")?;
            }
        }
        OutputFormat::Json => {
            if indices.is_empty() {
                w.write_all(b"[]\n")?;
            } else {
                w.write_all(b"[\n")?;
                for (i, &idx) in indices.iter().enumerate() {
                    let (t20, seq) = pack.row_text_and_seq(idx);
                    emit_row_json(&mut w, t20, seq)?;
                    if i + 1 < indices.len() {
                        w.write_all(b",\n")?;
                    } else {
                        w.write_all(b"\n")?;
                    }
                }
                w.write_all(b"]\n")?;
            }
        }
    }
    w.flush()
}

fn run_lookup(pack: &MmapPack, cmd: &str, args: &[String], fmt: OutputFormat) -> Result<(), String> {
    let mut q = RowQuery::default();
    let mut value: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chain" => {
                i += 1;
                q.chain = Some(args.get(i).ok_or("--chain requires a value")?.clone());
            }
            "--nr" => q.nr = true,
            "--order" => {
                i += 1;
                q.order = Some(parse_order(args.get(i).ok_or("--order requires a value")?)?);
            }
            "--limit" => {
                i += 1;
                let s = args.get(i).ok_or("--limit requires a value")?;
                q.limit = Some(s.parse().map_err(|_| format!("invalid --limit: {s}"))?);
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            s if s.starts_with('-') => return Err(format!("unknown option: {s}")),
            s => {
                if value.is_none() {
                    value = Some(s.to_string());
                } else {
                    return Err(format!("unexpected argument: {s}"));
                }
            }
        }
        i += 1;
    }
    let val = value.ok_or_else(|| format!("{cmd}: missing value"))?;
    match cmd {
        "pdb" => q.pdb = Some(val),
        "uniprot" => q.uniprot = Some(val),
        "ligand" => q.ligand = Some(val),
        "ec" => q.ec = Some(val),
        "go" => q.go = Some(val),
        "taxon" => q.taxid = Some(val),
        "pubmed" => q.pubmed = Some(val),
        "ligname" => q.ligname = Some(val),
        "site" => q.site = Some(val),
        _ => unreachable!(),
    }
    let hits = pack.query_rows(&q);
    emit_rows(pack, &hits, fmt).map_err(|e| e.to_string())
}

fn run_ligand_info(pack: &MmapPack, args: &[String], fmt: OutputFormat) -> Result<(), String> {
    let ccd = args.first().ok_or("ligand-info: missing ccd")?;
    let info = pack
        .ligand_info(ccd)
        .ok_or_else(|| format!("ligandlift-fast: no ligand {ccd}"))?;
    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    match fmt {
        OutputFormat::Tsv => {
            for i in 0..9 {
                writeln!(w, "{}\t{}", LIGAND_COLUMNS[i], info.fields[i])
                    .map_err(|e| e.to_string())?;
            }
            write!(w, "smiles_programs\t").map_err(|e| e.to_string())?;
            for (idx, (smi, prog)) in info.smiles_programs.iter().enumerate() {
                if idx > 0 {
                    write!(w, "; ").map_err(|e| e.to_string())?;
                }
                write!(w, "{smi} ({prog})").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
            writeln!(w, "metal\t{}", if info.metal { "True" } else { "False" })
                .map_err(|e| e.to_string())?;
            writeln!(w, "biolip_rows\t{}", info.biolip_rows).map_err(|e| e.to_string())?;
        }
        OutputFormat::Json => {
            writeln!(w, "{{").map_err(|e| e.to_string())?;
            for i in 0..9 {
                write!(w, " ").map_err(|e| e.to_string())?;
                write_json_str(&mut w, LIGAND_COLUMNS[i]).map_err(|e| e.to_string())?;
                write!(w, ": ").map_err(|e| e.to_string())?;
                write_json_str(&mut w, info.fields[i]).map_err(|e| e.to_string())?;
                writeln!(w, ",").map_err(|e| e.to_string())?;
            }
            if info.smiles_programs.is_empty() {
                writeln!(w, " \"smiles_programs\": [],").map_err(|e| e.to_string())?;
            } else {
                writeln!(w, " \"smiles_programs\": [").map_err(|e| e.to_string())?;
                for (idx, (smi, prog)) in info.smiles_programs.iter().enumerate() {
                    writeln!(w, "  {{").map_err(|e| e.to_string())?;
                    write!(w, "   \"smiles\": ").map_err(|e| e.to_string())?;
                    write_json_str(&mut w, smi).map_err(|e| e.to_string())?;
                    writeln!(w, ",").map_err(|e| e.to_string())?;
                    write!(w, "   \"program\": ").map_err(|e| e.to_string())?;
                    write_json_str(&mut w, prog).map_err(|e| e.to_string())?;
                    writeln!(w).map_err(|e| e.to_string())?;
                    if idx + 1 < info.smiles_programs.len() {
                        writeln!(w, "  }},").map_err(|e| e.to_string())?;
                    } else {
                        writeln!(w, "  }}").map_err(|e| e.to_string())?;
                    }
                }
                writeln!(w, " ],").map_err(|e| e.to_string())?;
            }
            writeln!(w, " \"metal\": {},", if info.metal { "true" } else { "false" })
                .map_err(|e| e.to_string())?;
            writeln!(w, " \"biolip_rows\": {}", info.biolip_rows).map_err(|e| e.to_string())?;
            writeln!(w, "}}").map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn run_chem(pack: &MmapPack, args: &[String], fmt: OutputFormat) -> Result<(), String> {
    let mut q = ChemQuery::default();
    let mut any = false;
    let mut i = 0;
    while i < args.len() {
        let opt = args[i].as_str();
        i += 1;
        let val = args.get(i).ok_or_else(|| format!("{opt} requires a value"))?.clone();
        match opt {
            "--smiles" => q.smiles = Some(val),
            "--inchikey" => q.inchikey = Some(val),
            "--inchi" => q.inchi = Some(val),
            "--formula" => q.formula = Some(val),
            "--id" => q.xref = Some(val),
            "--name" => q.ligname = Some(val),
            _ => return Err(format!("unknown chem option: {opt}")),
        }
        any = true;
        i += 1;
    }
    if !any {
        return Err(
            "ligandlift-fast chem: give one of --smiles, --inchikey, --inchi, --formula, --id, --name"
                .to_string(),
        );
    }
    let recs = pack.query_chem(&q);
    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    match fmt {
        OutputFormat::Tsv => {
            writeln!(w, "{}", LIGAND_COLUMNS.join("\t")).map_err(|e| e.to_string())?;
            for r in &recs {
                writeln!(w, "{}", r.join("\t")).map_err(|e| e.to_string())?;
            }
        }
        OutputFormat::Json => {
            if recs.is_empty() {
                w.write_all(b"[]\n").map_err(|e| e.to_string())?;
            } else {
                w.write_all(b"[\n").map_err(|e| e.to_string())?;
                for (idx, r) in recs.iter().enumerate() {
                    emit_ligand_json(&mut w, r).map_err(|e| e.to_string())?;
                    if idx + 1 < recs.len() {
                        w.write_all(b",\n").map_err(|e| e.to_string())?;
                    } else {
                        w.write_all(b"\n").map_err(|e| e.to_string())?;
                    }
                }
                w.write_all(b"]\n").map_err(|e| e.to_string())?;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn run_assembly(pack: &MmapPack, args: &[String], fmt: OutputFormat) -> Result<(), String> {
    let pdb = args.first().ok_or("assembly: missing pdb")?;
    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    match pack.assembly_sites(pdb).map_err(|e| e.to_string())? {
        None => match fmt {
            OutputFormat::Tsv => w.write_all(b"\n").map_err(|e| e.to_string())?,
            OutputFormat::Json => w.write_all(b"[]\n").map_err(|e| e.to_string())?,
        },
        Some((tsv, json)) => match fmt {
            OutputFormat::Tsv => {
                w.write_all(ASSEMBLY_HEADER.as_bytes()).map_err(|e| e.to_string())?;
                w.write_all(&tsv).map_err(|e| e.to_string())?;
            }
            OutputFormat::Json => {
                w.write_all(&json).map_err(|e| e.to_string())?;
            }
        },
    }
    w.flush().map_err(|e| e.to_string())
}

fn run_fetch(
    pack: &MmapPack,
    pack_path: &Path,
    args: &[String],
) -> Result<(), String> {
    let mut pos: Vec<String> = Vec::new();
    let mut out_path: Option<PathBuf> = None;
    let mut renumber = false;
    let mut struct_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("-o requires a path")?));
            }
            "--renumber" => renumber = true,
            "--structures-dir" => {
                i += 1;
                struct_dir = Some(args.get(i).ok_or("--structures-dir requires a dir")?.clone());
            }
            s if s.starts_with('-') => return Err(format!("unknown fetch option: {s}")),
            s => pos.push(s.to_string()),
        }
        i += 1;
    }
    if pos.len() != 2 {
        return Err("fetch requires: <receptor|ligand> <id>".to_string());
    }
    let kind = pos[0].as_str();
    let id = pos[1].as_str();
    let parts: Vec<&str> = id.split(':').collect();
    let name = match kind {
        "receptor" => {
            if parts.len() != 2 {
                return Err("receptor id must be pdb:chain".to_string());
            }
            receptor_name(parts[0], parts[1])
        }
        "ligand" => {
            if parts.len() != 4 {
                return Err("ligand id must be pdb:ccd:chain:serial".to_string());
            }
            ligand_name(parts[0], parts[1], parts[2], parts[3])
        }
        _ => return Err(format!("fetch kind must be receptor or ligand, got {kind}")),
    };
    let sdir = resolve_structures_dir(struct_dir.as_deref(), pack_path);
    let data = pack
        .fetch_structure(&sdir, &name, renumber)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("ligandlift-fast: no {kind} file {name}"))?;
    if let Some(op) = out_path {
        fs::write(op, &data).map_err(|e| e.to_string())?;
    } else {
        io::stdout().write_all(&data).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn is_cif_path(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("cif" | "mmcif")
    )
}

struct TransferTask {
    id: String,
    query_path: PathBuf,
    donor_site: Option<String>,
    donor_rec_path: Option<PathBuf>,
    donor_lig_path: Option<PathBuf>,
    pairs_spec: Option<String>,
    qstart: Option<usize>,
    tstart: Option<usize>,
    qaln: Option<String>,
    taln: Option<String>,
    site_res: Option<String>,
    shell_a: f64,
    bb_clash: f64,
    allatom_clash: f64,
    out_pdb: Option<PathBuf>,
}

struct TransferOutputRow {
    id: String,
    donor: String,
    ccd: String,
    n_fit: usize,
    site_rmsd: f64,
    lig_n_atoms: usize,
    bb_clash_count: usize,
    bb_clash_frac: f64,
    min_bb_dist: f64,
    allatom_clash_count: usize,
    allatom_clash_frac: f64,
    min_allatom_dist: f64,
}

fn execute_transfer(
    task: &TransferTask,
    pack: Option<&MmapPack>,
    sdir: &Path,
) -> Result<TransferOutputRow, String> {
    let q_txt = fs::read_to_string(&task.query_path)
        .map_err(|e| format!("failed to read query {:?}: {e}", task.query_path))?;
    let q_struct = parse_structure_text(&q_txt, is_cif_path(&task.query_path));

    let donor_label: String;
    let mut ccd = String::new();
    let mut site_indices: Option<Vec<usize>> = task.site_res.as_deref().map(parse_renum_site_indices);

    let (d_rec_txt, d_rec_is_cif, d_lig_txt) = if let Some(ref ds) = task.donor_site {
        let pk = pack.ok_or("transfer --donor-site requires a pack file")?;
        let mut rq = RowQuery::default();
        rq.site = Some(ds.clone());
        rq.limit = Some(1);
        let hits = pk.query_rows(&rq);
        if hits.is_empty() {
            return Err(format!("donor site not found in pack: {ds}"));
        }
        let (t20, _) = pk.row_text_and_seq(hits[0]);
        let cols: Vec<&str> = t20.split('\t').collect();
        let pdb = cols[0];
        let rch = cols[1];
        ccd = cols[4].to_string();
        let lch = cols[5];
        let lser = cols[6];
        if site_indices.is_none() && !cols[8].is_empty() {
            site_indices = Some(parse_renum_site_indices(cols[8]));
        }
        donor_label = ds.clone();
        let rname = receptor_name(pdb, rch);
        let lname = ligand_name(pdb, &ccd, lch, lser);
        let rbytes = pk
            .fetch_structure(sdir, &rname, false)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("missing donor receptor blob: {rname}"))?;
        let lbytes = pk
            .fetch_structure(sdir, &lname, false)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("missing donor ligand blob: {lname}"))?;
        (
            String::from_utf8_lossy(&rbytes).into_owned(),
            false,
            String::from_utf8_lossy(&lbytes).into_owned(),
        )
    } else {
        let rp = task
            .donor_rec_path
            .as_ref()
            .ok_or("transfer requires --donor-site or --donor-rec")?;
        let rtxt = fs::read_to_string(rp).map_err(|e| format!("read donor rec {:?}: {e}", rp))?;
        let ltxt = if let Some(ref lp) = task.donor_lig_path {
            fs::read_to_string(lp).map_err(|e| format!("read donor lig {:?}: {e}", lp))?
        } else {
            String::new()
        };
        donor_label = rp
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("donor")
            .to_string();
        (rtxt, is_cif_path(rp), ltxt)
    };

    let d_struct = parse_structure_text(&d_rec_txt, d_rec_is_cif);
    let d_lig_coords = parse_ligand_pdb(&d_lig_txt);

    let t2q: HashMap<usize, usize> = if let (Some(qa), Some(ta)) = (&task.qaln, &task.taln) {
        map_alignment_positions(task.qstart.unwrap_or(1), task.tstart.unwrap_or(1), qa, ta)
    } else if let Some(ref ps) = task.pairs_spec {
        let mut m = HashMap::new();
        for tok in ps.split(',') {
            let tok = tok.trim();
            if tok.is_empty() {
                continue;
            }
            let mut ab = tok.split(':');
            if let (Some(a), Some(b)) = (ab.next(), ab.next()) {
                let ti: usize = a.parse().map_err(|_| format!("bad pair token: {tok}"))?;
                let qi: usize = b.parse().map_err(|_| format!("bad pair token: {tok}"))?;
                m.insert(ti, qi);
            }
        }
        m
    } else {
        // Default: match by identical PDB resseq if overlapping >= 3, else 1..min(n_d, n_q)
        let mut m = HashMap::new();
        for (&ti, &rseq) in &d_struct.resseq_by_idx1 {
            if let Some(&qi) = q_struct.idx1_by_resseq.get(&rseq) {
                if d_struct.ca_by_idx1.contains_key(&ti) && q_struct.ca_by_idx1.contains_key(&qi) {
                    m.insert(ti, qi);
                }
            }
        }
        if m.len() < 3 {
            m.clear();
            let n = d_struct.n_residues.min(q_struct.n_residues);
            for k in 1..=n {
                if d_struct.ca_by_idx1.contains_key(&k) && q_struct.ca_by_idx1.contains_key(&k) {
                    m.insert(k, k);
                }
            }
        }
        m
    };

    let res = evaluate_transfer(
        &q_struct,
        &d_struct,
        &d_lig_coords,
        &t2q,
        site_indices.as_deref(),
        task.shell_a,
        task.bb_clash,
        task.allatom_clash,
    )?;

    if let Some(ref out_p) = task.out_pdb {
        let mut lines: Vec<String> = Vec::new();
        lines.push(format!(
            "REMARK 951 LIGANDLIFT-FAST TRANSFER DONOR={} CCD={} SITE_RMSD_A={:.4} FIT_RES={}",
            donor_label,
            if ccd.is_empty() { "-" } else { &ccd },
            res.site_rmsd,
            res.n_fit
        ));
        for l in q_txt.lines() {
            if l.starts_with("ATOM  ") || l.starts_with("TER") {
                lines.push(l.to_string());
            }
        }
        lines.push("TER".to_string());
        lines.extend(transform_ligand_pdb_lines(&d_lig_txt, &res.r, res.t, 'L'));
        lines.push("END".to_string());
        if let Some(parent) = out_p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(out_p, lines.join("\n") + "\n").map_err(|e| e.to_string())?;
    }

    Ok(TransferOutputRow {
        id: task.id.clone(),
        donor: donor_label,
        ccd,
        n_fit: res.n_fit,
        site_rmsd: res.site_rmsd,
        lig_n_atoms: res.lig_n_atoms,
        bb_clash_count: res.bb_clash_count,
        bb_clash_frac: res.bb_clash_frac,
        min_bb_dist: res.min_bb_dist,
        allatom_clash_count: res.allatom_clash_count,
        allatom_clash_frac: res.allatom_clash_frac,
        min_allatom_dist: res.min_allatom_dist,
    })
}

fn fmt_opt_f64(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        String::new()
    }
}

fn emit_transfer_rows(rows: &[TransferOutputRow], fmt: OutputFormat) -> io::Result<()> {
    let stdout = io::stdout();
    let mut w = BufWriter::new(stdout.lock());
    match fmt {
        OutputFormat::Tsv => {
            writeln!(
                w,
                "id\tdonor\tccd\tn_fit\tsite_rmsd_A\tlig_n_atoms\tbb_clash_count\tbb_clash_frac\tmin_bb_dist_A\tallatom_clash_count\tallatom_clash_frac\tmin_allatom_dist_A"
            )?;
            for r in rows {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    r.id,
                    r.donor,
                    r.ccd,
                    r.n_fit,
                    r.site_rmsd,
                    r.lig_n_atoms,
                    r.bb_clash_count,
                    fmt_opt_f64(r.bb_clash_frac, 6),
                    fmt_opt_f64(r.min_bb_dist, 6),
                    r.allatom_clash_count,
                    fmt_opt_f64(r.allatom_clash_frac, 6),
                    fmt_opt_f64(r.min_allatom_dist, 6),
                )?;
            }
        }
        OutputFormat::Json => {
            writeln!(w, "[")?;
            for (idx, r) in rows.iter().enumerate() {
                writeln!(w, " {{")?;
                write!(w, "  \"id\": ")?;
                write_json_str(&mut w, &r.id)?;
                writeln!(w, ",")?;
                write!(w, "  \"donor\": ")?;
                write_json_str(&mut w, &r.donor)?;
                writeln!(w, ",")?;
                write!(w, "  \"ccd\": ")?;
                write_json_str(&mut w, &r.ccd)?;
                writeln!(w, ",")?;
                writeln!(w, "  \"n_fit\": {},", r.n_fit)?;
                writeln!(w, "  \"site_rmsd_A\": {:.6},", r.site_rmsd)?;
                writeln!(w, "  \"lig_n_atoms\": {},", r.lig_n_atoms)?;
                writeln!(w, "  \"bb_clash_count\": {},", r.bb_clash_count)?;
                if r.bb_clash_frac.is_finite() {
                    writeln!(w, "  \"bb_clash_frac\": {:.6},", r.bb_clash_frac)?;
                } else {
                    writeln!(w, "  \"bb_clash_frac\": null,")?;
                }
                if r.min_bb_dist.is_finite() {
                    writeln!(w, "  \"min_bb_dist_A\": {:.6},", r.min_bb_dist)?;
                } else {
                    writeln!(w, "  \"min_bb_dist_A\": null,")?;
                }
                writeln!(w, "  \"allatom_clash_count\": {},", r.allatom_clash_count)?;
                if r.allatom_clash_frac.is_finite() {
                    writeln!(w, "  \"allatom_clash_frac\": {:.6},", r.allatom_clash_frac)?;
                } else {
                    writeln!(w, "  \"allatom_clash_frac\": null,")?;
                }
                if r.min_allatom_dist.is_finite() {
                    writeln!(w, "  \"min_allatom_dist_A\": {:.6}", r.min_allatom_dist)?;
                } else {
                    writeln!(w, "  \"min_allatom_dist_A\": null")?;
                }
                if idx + 1 < rows.len() {
                    writeln!(w, " }},")?;
                } else {
                    writeln!(w, " }}")?;
                }
            }
            writeln!(w, "]")?;
        }
    }
    w.flush()
}

fn run_transfer(pack_path: &Path, args: &[String], fmt: OutputFormat) -> Result<(), String> {
    let mut query_path: Option<PathBuf> = None;
    let mut donor_site: Option<String> = None;
    let mut donor_rec: Option<PathBuf> = None;
    let mut donor_lig: Option<PathBuf> = None;
    let mut pairs_spec: Option<String> = None;
    let mut qstart: Option<usize> = None;
    let mut tstart: Option<usize> = None;
    let mut qaln: Option<String> = None;
    let mut taln: Option<String> = None;
    let mut site_res: Option<String> = None;
    let mut shell_a: f64 = 6.0;
    let mut bb_clash: f64 = 2.0;
    let mut allatom_clash: f64 = 1.8;
    let mut out_pdb: Option<PathBuf> = None;
    let mut batch_file: Option<PathBuf> = None;
    let mut threads: usize = 4;
    let mut struct_dir: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let opt = args[i].as_str();
        i += 1;
        let next_val = |args: &[String], idx: usize, name: &str| -> Result<String, String> {
            args.get(idx)
                .cloned()
                .ok_or_else(|| format!("{name} requires a value"))
        };
        match opt {
            "--query" => query_path = Some(PathBuf::from(next_val(args, i, opt)?)),
            "--donor-site" => donor_site = Some(next_val(args, i, opt)?),
            "--donor-rec" => donor_rec = Some(PathBuf::from(next_val(args, i, opt)?)),
            "--donor-lig" => donor_lig = Some(PathBuf::from(next_val(args, i, opt)?)),
            "--pairs" => pairs_spec = Some(next_val(args, i, opt)?),
            "--qstart" => {
                qstart = Some(
                    next_val(args, i, opt)?
                        .parse()
                        .map_err(|_| "bad --qstart")?,
                )
            }
            "--tstart" => {
                tstart = Some(
                    next_val(args, i, opt)?
                        .parse()
                        .map_err(|_| "bad --tstart")?,
                )
            }
            "--qaln" => qaln = Some(next_val(args, i, opt)?),
            "--taln" => taln = Some(next_val(args, i, opt)?),
            "--site-res" => site_res = Some(next_val(args, i, opt)?),
            "--shell" => {
                shell_a = next_val(args, i, opt)?
                    .parse()
                    .map_err(|_| "bad --shell")?
            }
            "--bb-clash" => {
                bb_clash = next_val(args, i, opt)?
                    .parse()
                    .map_err(|_| "bad --bb-clash")?
            }
            "--allatom-clash" => {
                allatom_clash = next_val(args, i, opt)?
                    .parse()
                    .map_err(|_| "bad --allatom-clash")?
            }
            "-o" | "--output" => out_pdb = Some(PathBuf::from(next_val(args, i, opt)?)),
            "--batch" => batch_file = Some(PathBuf::from(next_val(args, i, opt)?)),
            "--threads" => {
                threads = next_val(args, i, opt)?
                    .parse()
                    .map_err(|_| "bad --threads")?
            }
            "--structures-dir" => struct_dir = Some(next_val(args, i, opt)?),
            _ => return Err(format!("unknown transfer option: {opt}")),
        }
        i += 1;
    }

    let sdir = resolve_structures_dir(struct_dir.as_deref(), pack_path);

    if let Some(bf) = batch_file {
        let content = fs::read_to_string(&bf).map_err(|e| format!("read batch {:?}: {e}", bf))?;
        let mut tasks = Vec::new();
        let mut need_pack = false;
        for (line_no, line) in content.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || (line_no == 0 && line.starts_with("id\t")) {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 3 {
                return Err(format!("batch line {}: expected >=3 tab columns", line_no + 1));
            }
            let id = f[0].to_string();
            let q_p = PathBuf::from(f[1]);
            let d_spec = f[2];
            let (d_site, d_rec, d_lig) = if d_spec.contains(':') && !Path::new(d_spec).exists() {
                need_pack = true;
                (Some(d_spec.to_string()), None, None)
            } else {
                let lig_p = f.get(3).filter(|s| !s.is_empty()).map(PathBuf::from);
                (None, Some(PathBuf::from(d_spec)), lig_p)
            };
            let pairs = f.get(4).filter(|s| !s.is_empty()).map(|s| s.to_string());
            let qs = f.get(5).and_then(|s| s.parse::<usize>().ok());
            let ts = f.get(6).and_then(|s| s.parse::<usize>().ok());
            let qa = f.get(7).filter(|s| !s.is_empty()).map(|s| s.to_string());
            let ta = f.get(8).filter(|s| !s.is_empty()).map(|s| s.to_string());
            let sr = f.get(9).filter(|s| !s.is_empty()).map(|s| s.to_string());
            let op = f.get(10).filter(|s| !s.is_empty()).map(PathBuf::from);
            tasks.push(TransferTask {
                id,
                query_path: q_p,
                donor_site: d_site,
                donor_rec_path: d_rec,
                donor_lig_path: d_lig,
                pairs_spec: pairs,
                qstart: qs,
                tstart: ts,
                qaln: qa,
                taln: ta,
                site_res: sr,
                shell_a,
                bb_clash,
                allatom_clash,
                out_pdb: op,
            });
        }
        let pack = if need_pack {
            Some(MmapPack::open(pack_path).map_err(|e| format!("open pack: {e}"))?)
        } else {
            None
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.clamp(1, 32))
            .build()
            .map_err(|e| e.to_string())?;
        let results: Result<Vec<TransferOutputRow>, String> = pool.install(|| {
            tasks
                .par_iter()
                .map(|t| execute_transfer(t, pack.as_ref(), &sdir))
                .collect()
        });
        let rows = results?;
        return emit_transfer_rows(&rows, fmt).map_err(|e| e.to_string());
    }

    let qp = query_path.ok_or("transfer requires --query <pdb|cif> or --batch <tasks.tsv>")?;
    let pack = if donor_site.is_some() {
        Some(MmapPack::open(pack_path).map_err(|e| format!("open pack: {e}"))?)
    } else {
        None
    };
    let id = qp
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("query")
        .to_string();
    let task = TransferTask {
        id,
        query_path: qp,
        donor_site,
        donor_rec_path: donor_rec,
        donor_lig_path: donor_lig,
        pairs_spec,
        qstart,
        tstart,
        qaln,
        taln,
        site_res,
        shell_a,
        bb_clash,
        allatom_clash,
        out_pdb,
    };
    let row = execute_transfer(&task, pack.as_ref(), &sdir)?;
    emit_transfer_rows(&[row], fmt).map_err(|e| e.to_string())
}

fn run_batch(pack: &MmapPack, args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("batch requires <queries.tsv>")?;
    let content = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let stdout = io::stdout();
    let mut w = BufWriter::with_capacity(1 << 16, stdout.lock());
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 2 {
            continue;
        }
        let cmd = f[0];
        let val = f[1];
        let mut q = RowQuery::default();
        match cmd {
            "pdb" => {
                q.pdb = Some(val.to_string());
                if f.len() >= 3 && !f[2].is_empty() {
                    q.chain = Some(f[2].to_string());
                }
            }
            "uniprot" => q.uniprot = Some(val.to_string()),
            "ligand" => q.ligand = Some(val.to_string()),
            "ec" => q.ec = Some(val.to_string()),
            "go" => q.go = Some(val.to_string()),
            "taxon" => q.taxid = Some(val.to_string()),
            "pubmed" => q.pubmed = Some(val.to_string()),
            "ligname" => q.ligname = Some(val.to_string()),
            "site" => q.site = Some(val.to_string()),
            "ligand-info" => {
                let count = pack.ligand_info(val).map(|i| i.biolip_rows).unwrap_or(0);
                writeln!(w, "{cmd}\t{val}\t{count}").map_err(|e| e.to_string())?;
                continue;
            }
            "assembly" => {
                let hit = pack.assembly_sites(val).map_err(|e| e.to_string())?.is_some() as usize;
                writeln!(w, "{cmd}\t{val}\t{hit}").map_err(|e| e.to_string())?;
                continue;
            }
            _ => return Err(format!("unsupported batch cmd: {cmd}")),
        }
        let hits = pack.query_rows(&q);
        writeln!(w, "{cmd}\t{val}\t{}", hits.len()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn main() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() {
        print_usage();
        process::exit(1);
    }

    // Parse global flags (--pack, --db, --format) from anywhere in argv
    let mut pack_arg: Option<String> = None;
    let mut fmt = OutputFormat::Tsv;
    let mut rest: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--pack" | "--db" => {
                i += 1;
                if i >= raw_args.len() {
                    eprintln!("ligandlift-fast: --pack/--db requires a path");
                    process::exit(2);
                }
                pack_arg = Some(raw_args[i].clone());
            }
            "--format" => {
                i += 1;
                if i >= raw_args.len() {
                    eprintln!("ligandlift-fast: --format requires tsv or json");
                    process::exit(2);
                }
                fmt = match raw_args[i].as_str() {
                    "tsv" => OutputFormat::Tsv,
                    "json" => OutputFormat::Json,
                    other => {
                        eprintln!("ligandlift-fast: invalid --format: {other}");
                        process::exit(2);
                    }
                };
            }
            "-h" | "--help" if rest.is_empty() => {
                print_usage();
                return;
            }
            "-V" | "--version" if rest.is_empty() => {
                println!("ligandlift-fast 0.1.0");
                return;
            }
            _ => rest.push(raw_args[i].clone()),
        }
        i += 1;
    }

    if rest.is_empty() {
        print_usage();
        process::exit(1);
    }

    let cmd = rest[0].as_str();
    let sub_args = &rest[1..];
    let pack_path = resolve_pack_path(pack_arg.as_deref());

    let res = if cmd == "transfer" {
        run_transfer(&pack_path, sub_args, fmt)
    } else {
        let pack = match MmapPack::open(&pack_path) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("ligandlift-fast: failed to open pack {:?}: {e}", pack_path);
                process::exit(1);
            }
        };
        match cmd {
            "pdb" | "uniprot" | "ligand" | "ec" | "go" | "taxon" | "pubmed" | "ligname"
            | "site" => run_lookup(&pack, cmd, sub_args, fmt),
            "ligand-info" => run_ligand_info(&pack, sub_args, fmt),
            "chem" => run_chem(&pack, sub_args, fmt),
            "assembly" => run_assembly(&pack, sub_args, fmt),
            "fetch" => run_fetch(&pack, &pack_path, sub_args),
            "batch" => run_batch(&pack, sub_args),
            "info" => {
                println!(
                    "pack\t{}\nrows\t{}\nseqs\t{}\nligands\t{}\nsmiles_progs\t{}\nasm_pdbs\t{}\nstructures\t{}",
                    pack_path.display(),
                    pack.num_rows,
                    pack.num_seqs,
                    pack.num_ligands,
                    pack.num_smiles_progs,
                    pack.num_asm_pdbs,
                    pack.num_structures,
                );
                Ok(())
            }
            _ => Err(format!("unknown subcommand: {cmd}")),
        }
    };

    if let Err(e) = res {
        eprintln!("{e}");
        process::exit(1);
    }
}
