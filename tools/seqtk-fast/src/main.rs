mod cmd_comp;
mod cmd_fqchk;
mod cmd_misc;
mod cmd_sample;
mod cmd_seq;
mod cmd_subseq;
mod cmd_trimfq;
mod fastx;
mod parallel;
mod simd;
mod tables;

use std::env;
use std::process;

/* POSIX getopt-compatible short-option parser supporting clustered flags (-rA, -q20, -q 20, --) */
pub struct OptParser<'a> {
    args: &'a [String],
    spec: &'a str,
    idx: usize,
    char_pos: usize,
    done: bool,
    positional: Vec<String>,
}

impl<'a> OptParser<'a> {
    pub fn new(args: &'a [String], spec: &'a str) -> Self {
        Self {
            args,
            spec,
            idx: 0,
            char_pos: 0,
            done: false,
            positional: Vec::new(),
        }
    }

    fn takes_arg(&self, ch: char) -> Option<bool> {
        let bytes = self.spec.as_bytes();
        for i in 0..bytes.len() {
            if bytes[i] as char == ch && bytes[i] != b':' {
                let needs = i + 1 < bytes.len() && bytes[i + 1] == b':';
                return Some(needs);
            }
        }
        None
    }

    pub fn next_opt(&mut self) -> Option<(char, Option<&'a str>)> {
        while self.idx < self.args.len() {
            if self.done {
                self.positional.push(self.args[self.idx].clone());
                self.idx += 1;
                continue;
            }
            let arg = &self.args[self.idx];
            if self.char_pos == 0 {
                if arg == "--" {
                    self.done = true;
                    self.idx += 1;
                    continue;
                }
                if !arg.starts_with('-') || arg == "-" {
                    // GNU getopt permutes options after positionals too; keep positionals and continue scanning
                    self.positional.push(arg.clone());
                    self.idx += 1;
                    continue;
                }
                self.char_pos = 1;
            }

            let bytes = arg.as_bytes();
            if self.char_pos >= bytes.len() {
                self.char_pos = 0;
                self.idx += 1;
                continue;
            }

            let ch = bytes[self.char_pos] as char;
            self.char_pos += 1;

            match self.takes_arg(ch) {
                Some(true) => {
                    if self.char_pos < bytes.len() {
                        let val = &arg[self.char_pos..];
                        self.char_pos = 0;
                        self.idx += 1;
                        return Some((ch, Some(val)));
                    } else {
                        self.char_pos = 0;
                        self.idx += 1;
                        if self.idx < self.args.len() {
                            let val = self.args[self.idx].as_str();
                            self.idx += 1;
                            return Some((ch, Some(val)));
                        } else {
                            return Some(('?', None));
                        }
                    }
                }
                Some(false) => {
                    if self.char_pos >= bytes.len() {
                        self.char_pos = 0;
                        self.idx += 1;
                    }
                    return Some((ch, None));
                }
                None => {
                    if self.char_pos >= bytes.len() {
                        self.char_pos = 0;
                        self.idx += 1;
                    }
                    return Some(('?', None));
                }
            }
        }
        None
    }

    pub fn rest(mut self) -> Vec<String> {
        while self.idx < self.args.len() {
            self.positional.push(self.args[self.idx].clone());
            self.idx += 1;
        }
        self.positional
    }
}

fn usage() -> i32 {
    eprintln!();
    eprintln!("Usage:   seqtk <command> <arguments>");
    eprintln!("Version: 1.1-r93-dirty\n");
    eprintln!("Command: seq       common transformation of FASTA/Q");
    eprintln!("         comp      get the nucleotide composition of FASTA/Q");
    eprintln!("         sample    subsample sequences");
    eprintln!("         subseq    extract subsequences from FASTA/Q");
    eprintln!("         fqchk     fastq QC (base/quality summary)");
    eprintln!("         mergepe   interleave two PE FASTA/Q files");
    eprintln!("         trimfq    trim FASTQ using the Phred algorithm\n");
    eprintln!("         hety      regional heterozygosity");
    eprintln!("         gc        identify high- or low-GC regions");
    eprintln!("         mutfa     point mutate FASTA at specified positions");
    eprintln!("         mergefa   merge two FASTA/Q files");
    eprintln!("         famask    apply a X-coded FASTA to a source FASTA");
    eprintln!("         dropse    drop unpaired from interleaved PE FASTA/Q");
    eprintln!("         rename    rename sequence names");
    eprintln!("         randbase  choose a random base from hets");
    eprintln!("         cutN      cut sequence at long N");
    eprintln!("         listhet   extract the position of each het\n");
    1
}

fn main() {
    let raw_args: Vec<String> = env::args().collect();

    let mut global_threads: usize = env::var("SEQTK_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);

    let mut cmd_idx = 1usize;
    while cmd_idx < raw_args.len() {
        let a = &raw_args[cmd_idx];
        if a == "-@" && cmd_idx + 1 < raw_args.len() {
            global_threads = raw_args[cmd_idx + 1].parse().unwrap_or(0);
            cmd_idx += 2;
        } else if let Some(rest) = a.strip_prefix("-@") {
            global_threads = rest.parse().unwrap_or(0);
            cmd_idx += 1;
        } else if a == "--info" {
            println!("seqtk-fast 0.2.0 (seqtk 1.1 compatible; SIMD: {})", simd::simd_name());
            process::exit(0);
        } else {
            break;
        }
    }

    if cmd_idx >= raw_args.len() {
        process::exit(usage());
    }

    let cmd = raw_args[cmd_idx].as_str();
    let sub_args = &raw_args[cmd_idx + 1..];

    let code = match cmd {
        "comp" => cmd_comp::run(sub_args, global_threads),
        "fqchk" => cmd_fqchk::run(sub_args, global_threads),
        "hety" => cmd_misc::run_hety(sub_args),
        "gc" => cmd_misc::run_gc(sub_args, global_threads),
        "subseq" => cmd_subseq::run(sub_args, global_threads),
        "mutfa" => cmd_misc::run_mutfa(sub_args),
        "mergefa" => cmd_misc::run_mergefa(sub_args),
        "mergepe" => cmd_misc::run_mergepe(sub_args),
        "dropse" => cmd_misc::run_dropse(sub_args),
        "randbase" => cmd_misc::run_randbase(sub_args),
        "cutN" => cmd_misc::run_cutn(sub_args, global_threads),
        "listhet" => cmd_misc::run_listhet(sub_args),
        "famask" => cmd_misc::run_famask(sub_args),
        "trimfq" => cmd_trimfq::run(sub_args, global_threads),
        "hrun" => cmd_misc::run_hrun(sub_args),
        "sample" => cmd_sample::run(sub_args, global_threads),
        "seq" => cmd_seq::run(sub_args, global_threads),
        "kfreq" => cmd_misc::run_kfreq(sub_args),
        "rename" => cmd_misc::run_rename(sub_args),
        _ => {
            eprintln!("[main] unrecognized command '{}'. Abort!", cmd);
            1
        }
    };

    process::exit(code);
}
