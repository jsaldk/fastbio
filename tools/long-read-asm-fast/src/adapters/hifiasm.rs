use crate::device::{DeviceChoice, DeviceReport};
use crate::json::{json_opt_str, json_str, json_str_array};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HifiasmConfig {
    pub reads: Vec<String>,
    pub out_prefix: String,
    pub threads: usize,
    pub kmer_len: usize,
    pub min_window: usize,
    pub bloom_bits: usize,
    pub correction_rounds: usize,
    pub purge_level: usize,
    pub ont_mode: bool,
    pub primary_mode: bool,
    pub ul_reads: Vec<String>,
    pub h1: Option<String>,
    pub h2: Option<String>,
    pub device: DeviceChoice,
}

impl HifiasmConfig {
    pub fn parse_args(args: &[String]) -> Result<Self, String> {
        let mut reads: Vec<String> = Vec::new();
        let mut out_prefix = "hifiasm.asm".to_string();
        let mut threads: usize = 1;
        let mut kmer_len: usize = 51;
        let mut min_window: usize = 51;
        let mut bloom_bits: usize = 37;
        let mut correction_rounds: usize = 3;
        let mut purge_level: usize = 3;
        let mut ont_mode = false;
        let mut primary_mode = false;
        let mut ul_reads: Vec<String> = Vec::new();
        let mut h1: Option<String> = None;
        let mut h2: Option<String> = None;
        let mut device = DeviceChoice::Cpu;

        let mut i = 0usize;
        while i < args.len() {
            let a = args[i].as_str();
            match a {
                "-o" => {
                    i += 1;
                    out_prefix = args
                        .get(i)
                        .ok_or_else(|| "missing value for -o".to_string())?
                        .clone();
                }
                "-t" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| "missing value for -t".to_string())?;
                    threads = v
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n >= 1)
                        .ok_or_else(|| format!("invalid thread count '{v}'"))?;
                }
                "-k" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| "missing value for -k".to_string())?;
                    kmer_len = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid -k value '{v}'"))?;
                }
                "-w" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| "missing value for -w".to_string())?;
                    min_window = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid -w value '{v}'"))?;
                }
                "-f" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| "missing value for -f".to_string())?;
                    bloom_bits = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid -f value '{v}'"))?;
                }
                "-r" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| "missing value for -r".to_string())?;
                    correction_rounds = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid -r value '{v}'"))?;
                }
                "-l" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| "missing value for -l".to_string())?;
                    purge_level = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid -l value '{v}'"))?;
                }
                "--ont" => {
                    ont_mode = true;
                }
                "--primary" => {
                    primary_mode = true;
                }
                "--ul" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| "missing value for --ul".to_string())?;
                    ul_reads.push(v.clone());
                }
                "--h1" => {
                    i += 1;
                    h1 = Some(
                        args.get(i)
                            .ok_or_else(|| "missing value for --h1".to_string())?
                            .clone(),
                    );
                }
                "--h2" => {
                    i += 1;
                    h2 = Some(
                        args.get(i)
                            .ok_or_else(|| "missing value for --h2".to_string())?
                            .clone(),
                    );
                }
                "--device" => {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| "missing value for --device".to_string())?;
                    device = DeviceChoice::parse(v)?;
                }
                other if other.starts_with('-') => {
                    return Err(format!("unsupported or unknown hifiasm adapter option '{other}'"));
                }
                positional => {
                    reads.push(positional.to_string());
                }
            }
            i += 1;
        }

        if reads.is_empty() {
            return Err("hifiasm plan requires at least one read file".to_string());
        }

        Ok(Self {
            reads,
            out_prefix,
            threads,
            kmer_len,
            min_window,
            bloom_bits,
            correction_rounds,
            purge_level,
            ont_mode,
            primary_mode,
            ul_reads,
            h1,
            h2,
            device,
        })
    }

    pub fn render_manifest_json(&self) -> String {
        let dev = DeviceReport::resolve(self.device);
        let stages = [
            (
                "00-preprofile",
                "long-read-asm-fast",
                "native-ready",
                "HPC minimizer sketch coverage estimation, exact N50/N90, Q-score and overlap-graph QC.",
            ),
            (
                "01-read-overlap",
                "hifiasm-stock",
                "blocked-upstream-missing",
                "All-vs-all HPC minimizer seeding and overlap discovery; primary hotspot pending local hifiasm pin.",
            ),
            (
                "02-error-correction",
                "hifiasm-stock",
                "blocked-upstream-missing",
                "Haplotype-aware read error correction rounds (-r).",
            ),
            (
                "03-string-graph",
                "hifiasm-stock",
                "blocked-upstream-missing",
                "Deterministic phased string graph construction.",
            ),
            (
                "04-unitig-output",
                "hifiasm-stock",
                "blocked-upstream-missing",
                "Unitig GFA output emission.",
            ),
            (
                "05-purge-dups",
                "hifiasm-stock",
                "blocked-upstream-missing",
                "Haplotig duplicate purging controlled by -l.",
            ),
            (
                "06-phasing",
                "hifiasm-stock",
                "blocked-upstream-missing",
                "Optional Hi-C (--h1/--h2) and UL (--ul) integration.",
            ),
        ];

        let mut stages_json = Vec::with_capacity(stages.len());
        for (name, engine, status, note) in stages {
            stages_json.push(format!(
                "{{\"stage\":{},\"engine\":{},\"status\":{},\"note\":{}}}",
                json_str(name),
                json_str(engine),
                json_str(status),
                json_str(note),
            ));
        }

        let mut upstream_argv = vec![
            "hifiasm".to_string(),
            "-o".to_string(),
            self.out_prefix.clone(),
            "-t".to_string(),
            self.threads.to_string(),
            "-k".to_string(),
            self.kmer_len.to_string(),
            "-w".to_string(),
            self.min_window.to_string(),
            "-f".to_string(),
            self.bloom_bits.to_string(),
            "-r".to_string(),
            self.correction_rounds.to_string(),
            "-l".to_string(),
            self.purge_level.to_string(),
        ];
        if self.ont_mode {
            upstream_argv.push("--ont".to_string());
        }
        if self.primary_mode {
            upstream_argv.push("--primary".to_string());
        }
        for u in &self.ul_reads {
            upstream_argv.push("--ul".to_string());
            upstream_argv.push(u.clone());
        }
        if let Some(h1) = &self.h1 {
            upstream_argv.push("--h1".to_string());
            upstream_argv.push(h1.clone());
        }
        if let Some(h2) = &self.h2 {
            upstream_argv.push("--h2".to_string());
            upstream_argv.push(h2.clone());
        }
        upstream_argv.extend(self.reads.iter().cloned());

        format!(
            concat!(
                "{{\n",
                "  \"schema\": \"long-read-asm-fast.adapter-manifest.v1\",\n",
                "  \"assembler\": \"hifiasm\",\n",
                "  \"upstream_repo\": \"https://github.com/chhylp123/hifiasm\",\n",
                "  \"upstream_license\": \"MIT\",\n",
                "  \"adapter_license\": \"MIT\",\n",
                "  \"source_bundled\": false,\n",
                "  \"pin_status\": \"unpinned-local-missing\",\n",
                "  \"local_binary_status\": \"missing\",\n",
                "  \"reads\": {},\n",
                "  \"out_prefix\": {},\n",
                "  \"threads\": {},\n",
                "  \"kmer_len\": {},\n",
                "  \"min_window\": {},\n",
                "  \"bloom_bits\": {},\n",
                "  \"correction_rounds\": {},\n",
                "  \"purge_level\": {},\n",
                "  \"ont_mode\": {},\n",
                "  \"primary_mode\": {},\n",
                "  \"ul_reads\": {},\n",
                "  \"h1\": {},\n",
                "  \"h2\": {},\n",
                "  \"device\": {{\"requested\":{},\"active\":{},\"fallback_used\":{},\"reason\":{}}},\n",
                "  \"fastbio_reuse\": {{\n",
                "    \"minimap2-fast\": \"available-on-nfs-v0.3.0\",\n",
                "    \"samtools-fast\": \"available-on-nfs-v0.3.0\",\n",
                "    \"fastgz\": \"missing-local\"\n",
                "  }},\n",
                "  \"upstream_argv\": {},\n",
                "  \"stages\": [\n    {}\n  ]\n",
                "}}\n"
            ),
            json_str_array(&self.reads),
            json_str(&self.out_prefix),
            self.threads,
            self.kmer_len,
            self.min_window,
            self.bloom_bits,
            self.correction_rounds,
            self.purge_level,
            self.ont_mode,
            self.primary_mode,
            json_str_array(&self.ul_reads),
            json_opt_str(self.h1.as_deref()),
            json_opt_str(self.h2.as_deref()),
            json_str(dev.requested.as_str()),
            json_str(dev.active),
            dev.fallback_used,
            json_str(dev.reason),
            json_str_array(&upstream_argv),
            stages_json.join(",\n    "),
        )
    }
}
