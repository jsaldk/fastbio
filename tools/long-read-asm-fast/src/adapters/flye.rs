use crate::device::{DeviceChoice, DeviceReport};
use crate::json::{json_opt_str, json_str, json_str_array};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlyePreset {
    NanoRaw,
    NanoCorr,
    NanoHq,
    PacbioRaw,
    PacbioCorr,
    PacbioHifi,
    Subassemblies,
}

impl FlyePreset {
    pub fn flag(self) -> &'static str {
        match self {
            Self::NanoRaw => "--nano-raw",
            Self::NanoCorr => "--nano-corr",
            Self::NanoHq => "--nano-hq",
            Self::PacbioRaw => "--pacbio-raw",
            Self::PacbioCorr => "--pacbio-corr",
            Self::PacbioHifi => "--pacbio-hifi",
            Self::Subassemblies => "--subassemblies",
        }
    }

    pub fn from_flag(flag: &str) -> Option<Self> {
        match flag {
            "--nano-raw" => Some(Self::NanoRaw),
            "--nano-corr" => Some(Self::NanoCorr),
            "--nano-hq" => Some(Self::NanoHq),
            "--pacbio-raw" => Some(Self::PacbioRaw),
            "--pacbio-corr" => Some(Self::PacbioCorr),
            "--pacbio-hifi" => Some(Self::PacbioHifi),
            "--subassemblies" => Some(Self::Subassemblies),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlyeConfig {
    pub preset: FlyePreset,
    pub reads: Vec<String>,
    pub out_dir: String,
    pub threads: usize,
    pub genome_size: Option<String>,
    pub iterations: usize,
    pub meta: bool,
    pub min_overlap: Option<usize>,
    pub resume: bool,
    pub resume_from: Option<String>,
    pub device: DeviceChoice,
}

impl FlyeConfig {
    pub fn parse_args(args: &[String]) -> Result<Self, String> {
        let mut preset: Option<FlyePreset> = None;
        let mut reads: Vec<String> = Vec::new();
        let mut out_dir: Option<String> = None;
        let mut threads: usize = 1;
        let mut genome_size: Option<String> = None;
        let mut iterations: usize = 1;
        let mut meta = false;
        let mut min_overlap: Option<usize> = None;
        let mut resume = false;
        let mut resume_from: Option<String> = None;
        let mut device = DeviceChoice::Cpu;

        let mut i = 0usize;
        while i < args.len() {
            let a = args[i].as_str();
            if let Some(p) = FlyePreset::from_flag(a) {
                if preset.is_some() {
                    return Err(format!("multiple Flye input presets specified (saw '{a}')"));
                }
                preset = Some(p);
                i += 1;
                let mut grabbed = 0usize;
                while i < args.len() && !args[i].starts_with('-') {
                    reads.push(args[i].clone());
                    grabbed += 1;
                    i += 1;
                }
                if grabbed == 0 {
                    return Err(format!("Flye preset '{a}' requires at least one read file"));
                }
                continue;
            }
            match a {
                "--out-dir" | "-o" => {
                    i += 1;
                    out_dir = Some(
                        args.get(i)
                            .ok_or_else(|| format!("missing value for {a}"))?
                            .clone(),
                    );
                }
                "--threads" | "-t" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| format!("missing value for {a}"))?;
                    threads = v
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n >= 1)
                        .ok_or_else(|| format!("invalid thread count '{v}'"))?;
                }
                "--genome-size" | "-g" => {
                    i += 1;
                    genome_size = Some(
                        args.get(i)
                            .ok_or_else(|| format!("missing value for {a}"))?
                            .clone(),
                    );
                }
                "--iterations" | "-i" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| format!("missing value for {a}"))?;
                    iterations = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --iterations value '{v}'"))?;
                }
                "--meta" => {
                    meta = true;
                }
                "--min-overlap" | "-m" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| format!("missing value for {a}"))?;
                    min_overlap = Some(
                        v.parse::<usize>()
                            .map_err(|_| format!("invalid --min-overlap value '{v}'"))?,
                    );
                }
                "--resume" => {
                    resume = true;
                }
                "--resume-from" => {
                    i += 1;
                    resume_from = Some(
                        args.get(i)
                            .ok_or_else(|| format!("missing value for {a}"))?
                            .clone(),
                    );
                    resume = true;
                }
                "--device" => {
                    i += 1;
                    let v = args.get(i).ok_or_else(|| format!("missing value for {a}"))?;
                    device = DeviceChoice::parse(v)?;
                }
                other => {
                    return Err(format!("unsupported or unknown Flye adapter option '{other}'"));
                }
            }
            i += 1;
        }

        let preset = preset.ok_or_else(|| {
            "Flye plan requires one input preset (--nano-raw|--nano-corr|--nano-hq|--pacbio-raw|--pacbio-corr|--pacbio-hifi|--subassemblies) <reads...>"
                .to_string()
        })?;
        let out_dir = out_dir.unwrap_or_else(|| "flye_out".to_string());

        Ok(Self {
            preset,
            reads,
            out_dir,
            threads,
            genome_size,
            iterations,
            meta,
            min_overlap,
            resume,
            resume_from,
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
                "Exact N50/N90, Q-score distribution, HPC minimizer coverage estimate, duplicate/low-Q triage.",
            ),
            (
                "01-configure",
                "flye-stock",
                "blocked-upstream-missing",
                "Parameter sizing from genome size and read-length distribution.",
            ),
            (
                "02-assembly",
                "flye-stock",
                "blocked-upstream-missing",
                "Repeat-graph disjointig construction; primary CPU hotspot pending local Flye pin.",
            ),
            (
                "03-consensus",
                "flye-stock+minimap2-fast-candidate",
                "blocked-upstream-missing",
                "Overlap/consensus stage; candidate for minimap2-fast reuse where CLI contract matches.",
            ),
            (
                "04-repeat",
                "flye-stock",
                "blocked-upstream-missing",
                "Repeat graph resolution (deterministic graph semantics preserved).",
            ),
            (
                "05-trestle",
                "flye-stock",
                "blocked-upstream-missing",
                "Heterozygous/tandem repeat resolution.",
            ),
            (
                "06-polishing",
                "flye-stock+minimap2-fast-candidate+samtools-fast-candidate",
                "blocked-upstream-missing",
                "Iterative read-to-draft polishing; iterations match upstream --iterations.",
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

        let mut upstream_argv = vec!["flye".to_string(), self.preset.flag().to_string()];
        upstream_argv.extend(self.reads.iter().cloned());
        upstream_argv.push("--out-dir".to_string());
        upstream_argv.push(self.out_dir.clone());
        upstream_argv.push("--threads".to_string());
        upstream_argv.push(self.threads.to_string());
        if let Some(gs) = &self.genome_size {
            upstream_argv.push("--genome-size".to_string());
            upstream_argv.push(gs.clone());
        }
        upstream_argv.push("--iterations".to_string());
        upstream_argv.push(self.iterations.to_string());
        if self.meta {
            upstream_argv.push("--meta".to_string());
        }
        if let Some(mo) = self.min_overlap {
            upstream_argv.push("--min-overlap".to_string());
            upstream_argv.push(mo.to_string());
        }
        if let Some(rf) = &self.resume_from {
            upstream_argv.push("--resume-from".to_string());
            upstream_argv.push(rf.clone());
        } else if self.resume {
            upstream_argv.push("--resume".to_string());
        }

        format!(
            concat!(
                "{{\n",
                "  \"schema\": \"long-read-asm-fast.adapter-manifest.v1\",\n",
                "  \"assembler\": \"flye\",\n",
                "  \"upstream_repo\": \"https://github.com/mikolmogorov/Flye\",\n",
                "  \"upstream_license\": \"BSD-3-Clause\",\n",
                "  \"adapter_license\": \"MIT\",\n",
                "  \"source_bundled\": false,\n",
                "  \"pin_status\": \"unpinned-local-missing\",\n",
                "  \"local_binary_status\": \"missing\",\n",
                "  \"preset\": {},\n",
                "  \"reads\": {},\n",
                "  \"out_dir\": {},\n",
                "  \"threads\": {},\n",
                "  \"genome_size\": {},\n",
                "  \"iterations\": {},\n",
                "  \"meta\": {},\n",
                "  \"min_overlap\": {},\n",
                "  \"resume\": {},\n",
                "  \"resume_from\": {},\n",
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
            json_str(self.preset.flag()),
            json_str_array(&self.reads),
            json_str(&self.out_dir),
            self.threads,
            json_opt_str(self.genome_size.as_deref()),
            self.iterations,
            self.meta,
            match self.min_overlap {
                Some(v) => v.to_string(),
                None => "null".to_string(),
            },
            self.resume,
            json_opt_str(self.resume_from.as_deref()),
            json_str(dev.requested.as_str()),
            json_str(dev.active),
            dev.fallback_used,
            json_str(dev.reason),
            json_str_array(&upstream_argv),
            stages_json.join(",\n    "),
        )
    }
}
