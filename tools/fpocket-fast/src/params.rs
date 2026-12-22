//! fpocket 4.0 command line (getopt_long compatible) plus fpocket-fast
//! extensions (`-F` list, directory input, `--device`, `--threads`, `--info`).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub pdb_path: String,
    pub pdb_list: Option<String>,
    pub min_apol_neigh: i32,
    pub asph_min_size: f32,
    pub asph_max_size: f32,
    pub clust_max_dist: f32,
    pub nb_mcv_iter: i32,
    pub min_pock_nb_asph: i32,
    pub refine_min_apolar_asphere_prop: f32,
    pub min_as_density: f32,
    pub clustering_method: u8,
    pub distance_measure: u8,
    pub db_run: bool,
    pub grid_calc: bool,
    pub model_number: i32,
    pub chain_delete: [u8; 20],
    pub chain_is_kept: bool,
    pub chain_as_ligand: [u8; 20],
    pub xlig_resnumber: i32,
    pub xlig_resname: [u8; 3],
    pub xlig_chain: u8,
    pub write_mode: u8,
    pub topology_path: String,
    pub device: Device,
    pub threads: usize,
    pub info: bool,
    pub quiet: bool,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            pdb_path: String::new(),
            pdb_list: None,
            min_apol_neigh: 3,
            asph_min_size: 3.4,
            asph_max_size: 6.2,
            clust_max_dist: 2.4,
            nb_mcv_iter: 300,
            min_pock_nb_asph: 15,
            refine_min_apolar_asphere_prop: 0.0,
            min_as_density: 0.7,
            clustering_method: b's',
            distance_measure: b'e',
            db_run: false,
            grid_calc: false,
            model_number: 0,
            chain_delete: [0; 20],
            chain_is_kept: false,
            chain_as_ligand: [0; 20],
            xlig_resnumber: -1,
            xlig_resname: [0; 3],
            xlig_chain: 0,
            write_mode: b'd',
            topology_path: String::new(),
            device: Device::Auto,
            threads: 0,
            info: false,
            quiet: false,
            seed: 0x5EED_F0C4_E7FA_57u64,
        }
    }
}

/// Emulates `strcpy(arr, arg)` followed by fpocket's strtok loop that copies
/// the first character of every token to arr[n].
fn strtok_chars(arg: &str, seps: &[u8]) -> [u8; 20] {
    let mut arr = [0u8; 20];
    let b = arg.as_bytes();
    let n = b.len().min(19);
    arr[..n].copy_from_slice(&b[..n]);
    // tokenize a copy (strtok writes NULs at separators as it goes)
    let mut tokens: Vec<usize> = Vec::new();
    let mut i = 0;
    let mut work = arr;
    loop {
        while i < 20 && work[i] != 0 && seps.contains(&work[i]) {
            i += 1;
        }
        if i >= 20 || work[i] == 0 {
            break;
        }
        tokens.push(i);
        while i < 20 && work[i] != 0 && !seps.contains(&work[i]) {
            i += 1;
        }
        if i < 20 && work[i] != 0 {
            work[i] = 0;
            i += 1;
        } else {
            break;
        }
    }
    let mut out = work;
    for (k, &t) in tokens.iter().enumerate() {
        out[k] = work[t];
    }
    out
}

pub const USAGE: &str = "
:||: fpocket 4.0 (fpocket-fast native drop-in) :||:

Mandatory parameters :
\tfpocket -f --file pdb or cif file
\t[ fpocket -F --fileList fileList ]


Optional output parameters
\t-x --calculate_interaction_grids\t: Specify this flag if you want fpocket to
\t\t\t\t\t\t  calculate VdW and Coulomb grids for each pocket
\t-d --pocket_descr_stdout\t\t: Put this flag if you want to write fpocket
\t\t\t\t\t\t  descriptors to the standard output


Optional input parameters
\t-l --model_number (int)\t\t\t: Number of Model to analyze.\t
\t-y --topology_file (string)\t\t: File name of a topology file (Amber prmtop).\t
\t-r --custom_ligand (string)\t\t: String specifying a ligand like: residuenumber:residuename:chain_code (ie. 1224:PU8:A).\t
\t-a --chain_as_ligand (char)\t\t: Character specifying a chain as a ligand\t


Optional pocket detection parameters (default parameters)
\t-m --min_alpha_size (float)\t\t: Minimum radius of an alpha-sphere.\t(3.4)
\t-M --max_alpha_size (float)\t\t: Maximum radius of an alpha-sphere.\t(6.2)
\t-D --clustering_distance (float)\t: Distance threshold for clustering algorithm\t(2.4)
\t-C --clustering_method (char)\t\t: Specify the clustering method wanted for
\t\t\t\t\t\t  grouping voronoi vertices together (s)
\t\t\t\t\t\t  s : single linkage clustering
\t-e --clustering_measure (char)\t\t: Specify the distance measure for clustering\t(e)
\t\t\t\t\t\t  e : euclidean distance
\t\t\t\t\t\t  b : Manhattan distance
\t-i --min_spheres_per_pocket (int)\t: Minimum number of a-sphere per pocket.\t(15)
\t-p --ratio_apol_spheres_pocket (float)\t: Minimum proportion of apolar sphere in
\t\t\t\t\t\t  a pocket (remove otherwise) (0.0)
\t-A --number_apol_asph_pocket (int)\t: Minimum number of apolar neighbor for
\t\t\t\t\t\t  an a-sphere to be considered as apolar.   (3)
\t-v --iterations_volume_mc (integer)\t: Number of Monte-Carlo iteration for the
\t\t\t\t\t\t  calculation of each pocket volume.(300)
\t-c --drop_chains (char)\t\t\t: Name of the chains to be deleted before pocket detection,
\t\t\t\t\t\t  able to delete up to (20) chains (ie : -c A,B,E)
\t-k --keep_chains (char)\t\t\t: Name of the chains to be kept before pocket detection,
\t\t\t\t\t\t  able to keep up to (20) chains (ie : -k A,B,C,E)
\t-w --write_mode (char)\t\t\t: Writing mode to be used after pocket detection,
\t\t\t\t\t\t  d -> default (same format outpout as input)
\t\t\t\t\t\t  b or both -> both pdb and mmcif | p or pdb ->pdb | m or cif or mmcif-> mmcif

fpocket-fast extensions
\t-F --fileList (file)\t\t\t: text file with one structure path per line (batch mode)
\t-f <directory>\t\t\t\t: process every *.pdb / *.cif file of a directory
\t--threads (int)\t\t\t\t: worker threads (default: all available CPUs)
\t--device auto|cuda|cpu\t\t\t: Monte-Carlo volume backend (default auto)
\t--info\t\t\t\t\t: print build, CPU SIMD and GPU information and exit
";

pub fn parse_args(args: &[String]) -> Result<Params, String> {
    let mut p = Params::default();
    // short options taking an argument
    let with_arg = b"fFmMipDCevylrcakwsn";
    let long: &[(&str, char, bool)] = &[
        ("file", 'f', true),
        ("fileList", 'F', true),
        ("min_alpha_size", 'm', true),
        ("max_alpha_size", 'M', true),
        ("min_spheres_per_pocket", 'i', true),
        ("min_ratio_apolar_spheres_per_pocket", 'p', true),
        ("ratio_apol_spheres_pocket", 'p', true),
        ("clustering_distance", 'D', true),
        ("clustering_method", 'C', true),
        ("clustering_distance_measure", 'e', true),
        ("clustering_measure", 'e', true),
        ("pocket_descr_stdout", 'd', false),
        ("calculate_interaction_grids", 'x', false),
        ("number_apol_asph_pocket", 'A', true),
        ("iterations_volume_mc", 'v', true),
        ("topology_file", 'y', true),
        ("model_number", 'l', true),
        ("custom_ligand", 'r', true),
        ("drop_chains", 'c', true),
        ("chain_as_ligand", 'a', true),
        ("keep_chains", 'k', true),
        ("write_mode", 'w', true),
        ("threads", 'T', true),
        ("device", 'G', true),
        ("info", 'I', false),
        ("quiet", 'q', false),
        ("seed", 'S', true),
    ];
    let mut opts: Vec<(char, Option<String>)> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if let Some(rest) = a.strip_prefix("--") {
            let (name, val) = match rest.find('=') {
                Some(k) => (&rest[..k], Some(rest[k + 1..].to_string())),
                None => (rest, None),
            };
            match long.iter().find(|l| l.0 == name) {
                Some(&(_, c, needs)) => {
                    if needs {
                        let v = match val {
                            Some(v) => v,
                            None => {
                                i += 1;
                                args.get(i).cloned().ok_or_else(|| {
                                    format!("option --{} requires an argument", name)
                                })?
                            }
                        };
                        opts.push((c, Some(v)));
                    } else {
                        opts.push((c, None));
                    }
                }
                None => eprintln!("! fpocket-fast: ignoring unknown option --{}", name),
            }
        } else if a.len() > 1 && a.starts_with('-') {
            let b = a.as_bytes();
            let mut j = 1;
            while j < b.len() {
                let c = b[j] as char;
                if with_arg.contains(&b[j]) {
                    let v = if j + 1 < b.len() {
                        a[j + 1..].to_string()
                    } else {
                        i += 1;
                        args.get(i)
                            .cloned()
                            .ok_or_else(|| format!("option -{} requires an argument", c))?
                    };
                    opts.push((c, Some(v)));
                    break;
                } else if c == 'd' || c == 'x' {
                    opts.push((c, None));
                } else {
                    eprintln!("! fpocket-fast: ignoring unknown option -{}", c);
                }
                j += 1;
            }
        }
        i += 1;
    }
    let atof = |s: &str| crate::cfmt::atof(s.as_bytes());
    let atoi = |s: &str| crate::cfmt::atoi(s.as_bytes());
    for (c, v) in opts {
        let v = v.unwrap_or_default();
        match c {
            'f' => p.pdb_path = v,
            'F' => p.pdb_list = Some(v),
            'm' => p.asph_min_size = atof(&v) as f32,
            'M' => p.asph_max_size = atof(&v) as f32,
            'i' => p.min_pock_nb_asph = atoi(&v),
            'p' => p.refine_min_apolar_asphere_prop = atof(&v) as f32,
            'D' => p.clust_max_dist = atof(&v) as f32,
            'C' => p.clustering_method = v.as_bytes().first().copied().unwrap_or(b's'),
            'e' => p.distance_measure = v.as_bytes().first().copied().unwrap_or(b'e'),
            'd' => p.db_run = true,
            'x' => p.grid_calc = true,
            'A' => p.min_apol_neigh = atof(&v) as f32 as i32,
            'v' => p.nb_mcv_iter = atoi(&v),
            'y' => p.topology_path = v,
            'l' => p.model_number = atoi(&v),
            'r' => {
                let parts: Vec<&str> = v.split(':').filter(|s| !s.is_empty()).collect();
                if let Some(x) = parts.first() {
                    p.xlig_resnumber = atoi(x);
                }
                if let Some(x) = parts.get(1) {
                    let b = x.as_bytes();
                    for k in 0..3 {
                        p.xlig_resname[k] = b.get(k).copied().unwrap_or(0);
                    }
                }
                if let Some(x) = parts.get(2) {
                    p.xlig_chain = x.as_bytes().first().copied().unwrap_or(0);
                }
            }
            'c' => {
                p.chain_delete = strtok_chars(&v, b",:");
                p.chain_is_kept = false;
            }
            'k' => {
                p.chain_delete = strtok_chars(&v, b",:");
                p.chain_is_kept = true;
            }
            'a' => {
                p.chain_as_ligand = strtok_chars(&v, b",");
                p.xlig_resnumber = 0;
            }
            'w' => {
                let ok = matches!(
                    v.as_bytes().first(),
                    Some(b'd') | Some(b'b') | Some(b'p') | Some(b'm')
                ) || v == "both"
                    || v == "pdb"
                    || v == "cif"
                    || v == "mmcif";
                if !ok {
                    println!("Writing mode invalid, set to default");
                } else if v == "cif" {
                    p.write_mode = b'm';
                } else {
                    p.write_mode = v.as_bytes()[0];
                }
            }
            's' | 'n' => eprintln!(
                "! fpocket-fast: -{} is not an fpocket 4.0 parameter; ignored",
                c
            ),
            'T' => p.threads = atoi(&v).max(0) as usize,
            'G' => {
                p.device = match v.as_str() {
                    "cuda" | "gpu" => Device::Cuda,
                    "cpu" => Device::Cpu,
                    "auto" => Device::Auto,
                    _ => return Err(format!("unknown --device {}", v)),
                }
            }
            'I' => p.info = true,
            'q' => p.quiet = true,
            'S' => p.seed = atoi(&v) as u64,
            _ => {}
        }
    }
    if p.write_mode == b'd' {
        if p.pdb_path.contains(".cif") {
            p.write_mode = b'm';
        } else if p.pdb_path.contains(".pdb") {
            p.write_mode = b'p';
        }
    }
    Ok(p)
}

/// Per-file write mode resolution (list/directory mode decides per file).
pub fn write_mode_for(p: &Params, path: &str) -> u8 {
    if p.write_mode != b'd' {
        return p.write_mode;
    }
    if path.contains(".cif") {
        b'm'
    } else {
        b'p'
    }
}

pub fn is_cif(path: &str) -> bool {
    path.contains(".cif")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strtok_like_fpocket() {
        let a = strtok_chars("A,B,C", b",");
        assert_eq!(&a[..6], &[b'A', b'B', b'C', 0, b'C', 0]);
        let k = strtok_chars("AB", b",:");
        assert_eq!(&k[..3], &[b'A', b'B', 0]);
    }
    #[test]
    fn parse_basic() {
        let args: Vec<String> = [
            "fpocket",
            "-f",
            "x.pdb",
            "-m",
            "3.0",
            "-M6.0",
            "-dx",
            "--threads=4",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let p = parse_args(&args).unwrap();
        assert_eq!(p.pdb_path, "x.pdb");
        assert_eq!(p.asph_min_size, 3.0);
        assert_eq!(p.asph_max_size, 6.0);
        assert!(p.db_run && p.grid_calc);
        assert_eq!(p.threads, 4);
        assert_eq!(p.write_mode, b'p');
    }

    #[test]
    fn short_a_ignored_like_upstream_long_form_applies() {
        // Upstream fpocket 4.0 omits 'A' from its getopt string, so short -A
        // is ignored (keeping default min_apol_neigh = 3) while the long form
        // --number_apol_asph_pocket applies.
        let args_short: Vec<String> = ["fpocket", "-f", "x.pdb", "-A", "4"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let p_short = parse_args(&args_short).unwrap();
        assert_eq!(p_short.min_apol_neigh, Params::default().min_apol_neigh);

        let args_long: Vec<String> = [
            "fpocket",
            "-f",
            "x.pdb",
            "--number_apol_asph_pocket",
            "4",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let p_long = parse_args(&args_long).unwrap();
        assert_eq!(p_long.min_apol_neigh, 4);
    }
}
