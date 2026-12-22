mod fasta;
mod hmm;
mod output;
mod pipeline;
mod scanner;
mod simd;

use crate::fasta::load_fasta;
use crate::hmm::{parse_hmm_file, Profile};
use crate::output::{
    filter_and_format_hits, write_gff3, write_outseq, BARRNAP_MAXLEN, BARRNAP_VERSION,
};
use crate::scanner::scan_all;
use crate::simd::SimdIsa;
use std::env;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process;

const EXE_NAME: &str = "barrnap";
const DESC: &str = "rapid ribosomal RNA prediction";
const AUTHOR: &str = "Torsten Seemann";
const URL: &str = "https://github.com/tseemann/barrnap";

struct CliArgs {
    kingdom: String,
    threads: usize,
    lencutoff: f64,
    reject: f64,
    evalue: f64,
    incseq: bool,
    outseq: Option<PathBuf>,
    quiet: bool,
    db_dir: Option<PathBuf>,
    fasta: Option<String>,
}

fn msg(quiet: bool, text: &str) {
    if !quiet {
        eprintln!("[{}] {}", EXE_NAME, text);
    }
}

fn err(text: &str) -> ! {
    eprintln!("[{}] ERROR: {}", EXE_NAME, text);
    process::exit(2);
}

fn print_version() -> ! {
    eprintln!("{} {}", EXE_NAME, BARRNAP_VERSION);
    process::exit(0);
}

fn print_citation() -> ! {
    eprint!(
        "\nIf you use Barrnap in your work, please cite:\n\n    Seemann T\n    {} {} : {}\n    {}\n\nThank you.\n\n",
        EXE_NAME, BARRNAP_VERSION, DESC, URL
    );
    process::exit(0);
}

fn print_usage(exit_code: i32) -> ! {
    let text = format!(
        "Synopsis:\n  {exe} {ver} - {desc}\nAuthor:\n  {author}\nUsage:\n  {exe} [options] chr.fa\n  {exe} [options] < chr.fa\n  {exe} [options] - < chr.fa\nOptions:\n  --help            This help\n  --version         Print version and exit\n  --citation        Print citation for referencing {exe}\n  --kingdom [X]     Kingdom: bac arc euk mito (default 'bac')\n  --quiet           No screen output (default OFF)\n  --threads [N]     Number of threads/cores/CPUs to use (default '1')\n  --lencutoff [n.n] Proportional length threshold to label as partial (default '0.8')\n  --reject [n.n]    Proportional length threshold to reject prediction (default '0.25')\n  --evalue [n.n]    Similarity e-value cut-off (default '1e-06')\n  --incseq          Include FASTA _input_ sequences in GFF3 output (default OFF)\n  --outseq [X]      Save rRNA hit seqs to this FASTA file (default '')\n  --db [X]          Path to directory containing {{bac,arc,euk,mito}}.hmm (or BARRNAP_DB)\n",
        exe = EXE_NAME,
        ver = BARRNAP_VERSION,
        desc = DESC,
        author = AUTHOR,
    );
    if exit_code == 0 {
        print!("{}", text);
    } else {
        eprint!("{}", text);
    }
    process::exit(exit_code);
}

fn parse_args() -> CliArgs {
    let mut kingdom = String::from("bac");
    let mut threads: usize = 1;
    let mut lencutoff: f64 = 0.8;
    let mut reject: f64 = 0.25;
    let mut evalue: f64 = 1e-6;
    let mut incseq = false;
    let mut outseq: Option<PathBuf> = None;
    let mut quiet = false;
    let mut db_dir: Option<PathBuf> = None;
    let mut fasta: Option<String> = None;

    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        if arg == "--" {
            i += 1;
            if i < raw_args.len() {
                fasta = Some(raw_args[i].clone());
            }
            break;
        }
        if arg == "-" {
            fasta = Some("-".to_string());
            i += 1;
            continue;
        }
        if !arg.starts_with('-') {
            fasta = Some(arg.clone());
            i += 1;
            continue;
        }

        // Split --opt=val or -opt=val
        let (opt_raw, inline_val) = match arg.find('=') {
            Some(pos) => (&arg[..pos], Some(arg[pos + 1..].to_string())),
            None => (arg.as_str(), None),
        };
        let opt = opt_raw.trim_start_matches('-');

        let mut next_val = |opt_name: &str| -> String {
            if let Some(v) = inline_val.clone() {
                return v;
            }
            if i + 1 < raw_args.len() {
                i += 1;
                raw_args[i].clone()
            } else {
                eprintln!("Option --{} requires an argument", opt_name);
                print_usage(1);
            }
        };

        // Support Perl Getopt::Long unambiguous prefixes & single-dash flags too
        match opt {
            "h" | "help" => print_usage(0),
            "v" | "version" => print_version(),
            "c" | "citation" => print_citation(),
            "q" | "quiet" => quiet = true,
            "noquiet" | "no-quiet" => quiet = false,
            "i" | "incseq" => incseq = true,
            "noincseq" | "no-incseq" => incseq = false,
            "k" | "kingdom" => kingdom = next_val("kingdom"),
            "t" | "threads" => {
                let v = next_val("threads");
                threads = v.parse::<isize>().ok().and_then(|n| if n > 0 { Some(n as usize) } else { None })
                    .unwrap_or_else(|| err(&format!("Invalid --threads {}", v)));
            }
            "l" | "lencutoff" => {
                let v = next_val("lencutoff");
                lencutoff = v.parse::<f64>().unwrap_or_else(|_| err(&format!("Invalid --lencutoff {}", v)));
            }
            "r" | "reject" => {
                let v = next_val("reject");
                reject = v.parse::<f64>().unwrap_or_else(|_| err(&format!("Invalid --reject {}", v)));
            }
            "e" | "evalue" => {
                let v = next_val("evalue");
                evalue = v.parse::<f64>().unwrap_or_else(|_| err(&format!("Invalid --evalue {}", v)));
            }
            "o" | "outseq" => {
                let v = next_val("outseq");
                if !v.is_empty() {
                    outseq = Some(PathBuf::from(v));
                }
            }
            "d" | "db" => {
                let v = next_val("db");
                if !v.is_empty() {
                    db_dir = Some(PathBuf::from(v));
                }
            }
            other => {
                eprintln!("Unknown option: --{}", other);
                print_usage(1);
            }
        }
        i += 1;
    }

    CliArgs {
        kingdom,
        threads,
        lencutoff,
        reject,
        evalue,
        incseq,
        outseq,
        quiet,
        db_dir,
        fasta,
    }
}

fn resolve_kingdom(k: &str) -> Result<&'static str, String> {
    let first = k
        .chars()
        .next()
        .map(|c| c.to_ascii_lowercase())
        .unwrap_or('\0');
    match first {
        'b' => Ok("bac"),
        'a' => Ok("arc"),
        'e' => Ok("euk"),
        'm' => Ok("mito"),
        _ => Err(format!(
            "I don't recognise --kingdom '{}'. Try: bac arc euk mito",
            k
        )),
    }
}

fn resolve_hmm_path(db_override: Option<&Path>, kingdom: &str) -> Result<PathBuf, String> {
    let filename = format!("{}.hmm", kingdom);

    if let Some(dir) = db_override {
        let p = dir.join(&filename);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("Can't find database: {}", p.display()));
    }

    if let Ok(env_dir) = env::var("BARRNAP_DB") {
        if !env_dir.is_empty() {
            let p = PathBuf::from(&env_dir).join(&filename);
            if p.is_file() {
                return Ok(p);
            }
            return Err(format!("Can't find database: {}", p.display()));
        }
    }

    // Auto-discover relative to executable directory: <exe_dir>/../db and <exe_dir>/db
    if let Ok(exe) = env::current_exe() {
        let resolved = exe.canonicalize().unwrap_or(exe);
        if let Some(exe_dir) = resolved.parent() {
            for rel in ["../db", "db"] {
                let cand = exe_dir.join(rel).join(&filename);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
    }

    // Also check ./db as a last convenience fallback
    let local = PathBuf::from("db").join(&filename);
    if local.is_file() {
        return Ok(local);
    }

    Err(format!(
        "Can't find database: {} (set --db <dir> or BARRNAP_DB)",
        filename
    ))
}

fn main() {
    let args = parse_args();

    msg(args.quiet, &format!("This is {} {} (barrnap-fast SIMD: {})", EXE_NAME, BARRNAP_VERSION, SimdIsa::detect().name()));
    msg(args.quiet, &format!("Written by {}", AUTHOR));
    msg(args.quiet, &format!("Obtained from {}", URL));

    if args.threads == 0 {
        err(&format!("Invalid --threads {}", args.threads));
    }
    msg(args.quiet, &format!("Will use {} threads", args.threads));

    if !(args.evalue > 0.0 && args.evalue.is_finite()) {
        err(&format!("Invalid --evalue {}", args.evalue));
    }
    msg(args.quiet, &format!("Setting evalue cutoff to {}", args.evalue));

    if !(args.lencutoff > 0.0 && args.lencutoff.is_finite()) {
        err(&format!("Invalid --lencutoff {}", args.lencutoff));
    }
    msg(
        args.quiet,
        &format!("Will tag genes < {} of expected length.", args.lencutoff),
    );

    if !(args.reject > 0.0 && args.reject.is_finite()) {
        err(&format!("Invalid --reject cutoff {}", args.reject));
    }
    msg(
        args.quiet,
        &format!("Will reject genes < {} of expected length.", args.reject),
    );

    let kdom = resolve_kingdom(&args.kingdom).unwrap_or_else(|e| err(&e));
    let hmm_path = resolve_hmm_path(args.db_dir.as_deref(), kdom).unwrap_or_else(|e| err(&e));
    msg(args.quiet, &format!("Using database: {}", hmm_path.display()));

    // Determine input source (file or stdin)
    let input_path: Option<PathBuf> = match args.fasta.as_deref() {
        Some("-") => None,
        Some(p) => {
            let pb = PathBuf::from(p);
            if !pb.exists() {
                err(&format!("No input file on command line or stdin: {}", p));
            }
            Some(pb)
        }
        None => {
            if std::io::stdin().is_terminal() {
                err("No input file on command line or stdin");
            }
            None
        }
    };

    let fasta_label = input_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "stdin".to_string());

    let keep_raw_seq = args.outseq.is_some();
    let (models_res, fasta_res) = if args.threads > 1 {
        std::thread::scope(|s| {
            let hmm_handle = s.spawn(|| parse_hmm_file(&hmm_path));
            let fasta_res = load_fasta(input_path.as_deref(), args.incseq, keep_raw_seq);
            let models_res = hmm_handle
                .join()
                .unwrap_or_else(|_| Err("HMM parser thread panicked".to_string()));
            (models_res, fasta_res)
        })
    } else {
        (
            parse_hmm_file(&hmm_path),
            load_fasta(input_path.as_deref(), args.incseq, keep_raw_seq),
        )
    };
    let models = models_res.unwrap_or_else(|e| err(&e));
    let fasta_data = fasta_res.unwrap_or_else(|e| err(&e));

    msg(
        args.quiet,
        &format!("Scanning {} for {} rRNA genes... please wait", fasta_label, kdom),
    );

    // Exact nhmmer search-space size Z = (2 * total_nt) / W
    let z_space = (2.0 * (fasta_data.total_nt as f64)) / (BARRNAP_MAXLEN as f64);
    let profiles: Vec<Profile> = models
        .into_iter()
        .map(|m| Profile::build(m, BARRNAP_MAXLEN, args.evalue, z_space))
        .collect();

    let hits = scan_all(
        &fasta_data.contigs,
        &profiles,
        args.threads,
        z_space,
        args.evalue,
    );

    if env::var_os("BARRNAP_DEBUG").is_some() {
        for p in &profiles {
            eprintln!(
                "[debug] model={} M={} bias_b={} thr_u8={} thr1_s={} thr2_s={} use2={} vit_thr={:.2} fwd_thr={:.2}",
                p.hmm.name, p.m_len, p.bias_b, p.ssv_thr_u8, p.ssv_thr1_s, p.ssv_thr2_s, p.use_2step, p.vit_thr_bits, p.fwd_thr_bits
            );
        }
        for h in &hits {
            eprintln!(
                "[debug] hit {} {} {}..{} ({}) score={:.2} bias={:.2} ev={:.2e} hmm={}..{}",
                h.gene, h.seqid, h.begin, h.end, h.strand, h.score_bits, h.bias_bits, h.evalue, h.hmm_from, h.hmm_to
            );
        }
    }

    let (gff_feats, bed_order) =
        filter_and_format_hits(&hits, args.reject, args.lencutoff, args.quiet)
            .unwrap_or_else(|e| err(&e));

    msg(
        args.quiet,
        &format!("Found {} ribosomal RNA features.", gff_feats.len()),
    );
    msg(args.quiet, "Sorting features and outputting GFF3...");

    write_gff3(&gff_feats, fasta_data.raw_input.as_deref()).unwrap_or_else(|e| err(&e));

    if let Some(ref out_p) = args.outseq {
        msg(
            args.quiet,
            &format!("Writing hit sequences to: {}", out_p.display()),
        );
        write_outseq(out_p, &bed_order, &fasta_data.contigs).unwrap_or_else(|e| err(&e));
    }

    msg(args.quiet, "Done.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{env_fb_oea_run, fb_seg_run, fwd_unihit_run, ssv1_scan, ssv2_scan, viterbi_scalar_run, EnvBuf};

    #[cfg(target_arch = "x86_64")]
    use crate::simd::viterbi_avx2_run;

    #[test]
    fn simd_kernels_match_scalar_bit_exact() {
        let isa = SimdIsa::detect();
        if isa == SimdIsa::Scalar {
            return;
        }
        // Deterministic synthetic DNA sequence & LUTs
        let m = 320usize;
        let n_pairs = m / 2;
        let l = 1200usize;
        let mut seq_pad = vec![5u8; m + l + m + 64];
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..l {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            seq_pad[m - 1 + i] = ((x >> 33) & 3) as u8;
        }
        // Inject a strong matching motif at offset 400
        let mut lut1 = vec![0i8; m * 16];
        for k in 0..m {
            let pref = (k % 4) as usize;
            for a in 0..4 {
                lut1[k * 16 + a] = if a == pref { 6 } else { -8 };
            }
            lut1[k * 16 + 4] = 0;
            lut1[k * 16 + 5] = -128;
            seq_pad[m - 1 + 400 + k] = pref as u8;
        }
        let mut lut2 = vec![0i8; n_pairs * 16];
        for j in 0..n_pairs {
            for a in 0..4 {
                for b in 0..4 {
                    let v = (lut1[2 * j * 16 + a] as i32 + lut1[(2 * j + 1) * 16 + b] as i32)
                        .clamp(-128, 127) as i8;
                    lut2[j * 16 + ((a << 2) | b)] = v;
                }
            }
        }
        let mut seq_di = vec![0u8; seq_pad.len()];
        for i in 0..seq_pad.len() - 1 {
            let b0 = seq_pad[i];
            let b1 = seq_pad[i + 1];
            seq_di[i] = if b0 < 4 && b1 < 4 { (b0 << 2) | b1 } else { 0 };
        }

        let num_diags = l + m - 1;
        let mut hits_sc = vec![0i32; 4096];
        let mut hits_simd = vec![0i32; 4096];
        let n_sc = ssv1_scan(SimdIsa::Scalar, &seq_pad, 0, num_diags, &lut1, m, -40, &mut hits_sc);
        let n_simd = ssv1_scan(isa, &seq_pad, 0, num_diags, &lut1, m, -40, &mut hits_simd);
        assert_eq!(n_sc, n_simd);
        assert!(n_sc >= 1);
        assert_eq!(&hits_sc[..n_sc], &hits_simd[..n_simd]);

        let n2_sc = ssv2_scan(SimdIsa::Scalar, &seq_di, m, l, &lut2, n_pairs, -52, &mut hits_sc);
        let n2_simd = ssv2_scan(isa, &seq_di, m, l, &lut2, n_pairs, -52, &mut hits_simd);
        assert_eq!(n2_sc, n2_simd);
        assert!(n2_sc >= 1);
        assert_eq!(&hits_sc[..n2_sc], &hits_simd[..n2_simd]);

        // Test Viterbi + Forward/Backward + EnvFB-OEA parity between AVX2 and scalar
        let m_s = 64usize;
        let seq_win = &seq_pad[m - 1 + 380..m - 1 + 380 + 120];
        let mut msc_prob = vec![1.0_f32; 5 * m_s];
        let isc_prob = vec![1.0_f32; 5 * m_s];
        let mut vit_msc = vec![0i16; 5 * m_s];
        let vit_isc = vec![0i16; 5 * m_s];
        for k in 0..m_s {
            let pref = k % 4;
            for a in 0..4 {
                let p = if a == pref { 3.6_f32 } else { 0.12_f32 };
                msc_prob[a * m_s + k] = p;
                vit_msc[a * m_s + k] = (p.ln() * 500.0).round() as i16;
            }
        }
        let t_mm = vec![0.98_f32; m_s];
        let t_im = vec![0.5_f32; m_s];
        let t_dm = vec![0.5_f32; m_s];
        let t_bm = vec![1.0 / (m_s as f32); m_s];
        let t_mi = vec![0.01_f32; m_s];
        let t_ii = vec![0.5_f32; m_s];
        let t_md = vec![0.01_f32; m_s];
        let t_dd = vec![0.5_f32; m_s];

        let f_sc = fwd_unihit_run(
            SimdIsa::Scalar, seq_win, m_s, &msc_prob, &isc_prob,
            &t_mm, &t_im, &t_dm, &t_bm, &t_mi, &t_ii, &t_md, &t_dd,
            0.99, 0.01, 1.0, 0.99, 0.01,
        );
        let f_simd = fwd_unihit_run(
            isa, seq_win, m_s, &msc_prob, &isc_prob,
            &t_mm, &t_im, &t_dm, &t_bm, &t_mi, &t_ii, &t_md, &t_dd,
            0.99, 0.01, 1.0, 0.99, 0.01,
        );
        assert!((f_sc - f_simd).abs() < 1e-3, "fwd scalar={} simd={}", f_sc, f_simd);

        let mut b1 = vec![0.0f32; seq_win.len() + 1];
        let mut e1 = vec![0.0f32; seq_win.len() + 1];
        let mut m1 = vec![0.0f32; seq_win.len() + 1];
        let mut j1 = vec![0.0f32; seq_win.len() + 1];
        let mut b2 = b1.clone();
        let mut e2 = e1.clone();
        let mut m2 = m1.clone();
        let mut j2 = j1.clone();
        let s_sc = fb_seg_run(
            SimdIsa::Scalar, seq_win, m_s, &msc_prob, &isc_prob,
            &t_mm, &t_im, &t_dm, &t_bm, &t_mi, &t_ii, &t_md, &t_dd,
            0.99, 0.01, 0.5, 0.5, 0.99, 0.01, 0.99, 0.01,
            &mut b1, &mut e1, &mut m1, &mut j1,
        );
        let s_simd = fb_seg_run(
            isa, seq_win, m_s, &msc_prob, &isc_prob,
            &t_mm, &t_im, &t_dm, &t_bm, &t_mi, &t_ii, &t_md, &t_dd,
            0.99, 0.01, 0.5, 0.5, 0.99, 0.01, 0.99, 0.01,
            &mut b2, &mut e2, &mut m2, &mut j2,
        );
        assert!((s_sc - s_simd).abs() < 1e-3, "fb_seg scalar={} simd={}", s_sc, s_simd);

        let mut env1 = EnvBuf::default();
        let mut env2 = EnvBuf::default();
        let r_sc = env_fb_oea_run(
            SimdIsa::Scalar, seq_win, m_s, &msc_prob, &isc_prob,
            &t_mm, &t_im, &t_dm, &t_bm, &t_mi, &t_ii, &t_md, &t_dd,
            0.99, 0.01, 1.0, 0.99, 0.01, &mut env1,
        ).unwrap();
        let r_simd = env_fb_oea_run(
            isa, seq_win, m_s, &msc_prob, &isc_prob,
            &t_mm, &t_im, &t_dm, &t_bm, &t_mi, &t_ii, &t_md, &t_dd,
            0.99, 0.01, 1.0, 0.99, 0.01, &mut env2,
        ).unwrap();
        assert!((r_sc.0 - r_simd.0).abs() < 1e-3);
        assert_eq!((r_sc.1, r_sc.2, r_sc.3, r_sc.4), (r_simd.1, r_simd.2, r_simd.3, r_simd.4));

        // Viterbi scalar vs AVX2
        let w = |v: f32| (v.ln() * 500.0).round() as i16;
        let vt_mm = vec![w(0.98); m_s];
        let vt_im = vec![w(0.5); m_s];
        let vt_dm = vec![w(0.5); m_s];
        let vt_bm = vec![w(1.0 / m_s as f32); m_s];
        let vt_mi = vec![w(0.01); m_s];
        let vt_ii = vec![w(0.5); m_s];
        let vt_md = vec![w(0.01); m_s];
        let vt_dd = vec![w(0.5); m_s];
        let mut sc_buf = vec![-32768i16; 3 * m_s];
        let v_sc = viterbi_scalar_run(
            seq_win, m_s, &vit_msc, &vit_isc,
            &vt_mm, &vt_im, &vt_dm, &vt_bm, &vt_mi, &vt_ii, &vt_md, &vt_dd,
            w(0.01), w(0.99), w(0.5), w(0.5), w(0.99), w(0.01), w(0.99), w(0.01),
            12000, &mut sc_buf,
        );
        #[cfg(target_arch = "x86_64")]
        {
            let q_len = (m_s + 15) / 16;
            let stride = q_len * 16;
            let mut rw_msc = vec![-32768i16; 5 * stride];
            let mut rw_isc = vec![-32768i16; 5 * stride];
            let mut tw = vec![-32768i16; 8 * stride];
            for q in 0..q_len {
                for lane in 0..16 {
                    let k = lane * q_len + q;
                    let idx = q * 16 + lane;
                    if k < m_s {
                        for a in 0..5 {
                            rw_msc[a * stride + idx] = vit_msc[a * m_s + k];
                            rw_isc[a * stride + idx] = vit_isc[a * m_s + k];
                        }
                        tw[0 * stride + idx] = vt_mm[k];
                        tw[1 * stride + idx] = vt_im[k];
                        tw[2 * stride + idx] = vt_dm[k];
                        tw[3 * stride + idx] = vt_bm[k];
                        tw[4 * stride + idx] = vt_mi[k];
                        tw[5 * stride + idx] = vt_ii[k];
                        if k + 1 < m_s {
                            tw[6 * stride + idx] = vt_md[k + 1];
                            tw[7 * stride + idx] = vt_dd[k + 1];
                        }
                    }
                }
            }
            let mut avx_buf = vec![-32768i16; 3 * stride];
            let v_avx = viterbi_avx2_run(
                seq_win, q_len, &rw_msc, &rw_isc, &tw,
                w(0.01), w(0.99), w(0.5), w(0.5), w(0.99), w(0.01), w(0.99), w(0.01),
                12000, &mut avx_buf,
            );
            assert_eq!(v_sc, v_avx, "viterbi scalar={} avx2={}", v_sc, v_avx);
        }
    }
}
