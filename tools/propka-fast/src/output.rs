use std::fmt::Write;
use std::sync::OnceLock;

use crate::group::{Conformation, Determinant, Group};
use crate::params::Parameters;
use crate::profile::{get_charge_profile_and_pi, get_folding_profile};

pub const PROPKA_COMPAT_VERSION: &str = "3.5.1";

#[cfg(unix)]
fn today_yyyy_mm_dd() -> String {
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: isize,
        tm_zone: *const i8,
    }
    extern "C" {
        fn time(t: *mut i64) -> i64;
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }
    unsafe {
        let t = time(std::ptr::null_mut());
        let mut tm = std::mem::zeroed::<Tm>();
        if !localtime_r(&t, &mut tm).is_null() {
            return format!(
                "{:04}-{:02}-{:02}",
                tm.tm_year + 1900,
                tm.tm_mon + 1,
                tm.tm_mday
            );
        }
    }
    "1970-01-01".to_string()
}

#[cfg(not(unix))]
fn today_yyyy_mm_dd() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86400) + 719468;
    let era = z.div_euclid(146097);
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{yr:04}-{m:02}-{d:02}")
}

const THE_LINE: &str = "--------------------------------------------------------------------------------------------------------";

pub fn propka_header() -> &'static str {
    static HDR: OnceLock<String> = OnceLock::new();
    HDR.get_or_init(|| {
        let today = today_yyyy_mm_dd();
        format!(
            "propka{ver:<53} {today:>43}\n\
\n\
-------------------------------------------------------------------------------\n\
--                                                                           --\n\
--  PROPKA: A PROTEIN PKA PREDICTOR                                          --\n\
--                                                                           --\n\
--  VERSION 1.0,  04/25/2004,  IOWA CITY                                     --\n\
--  BY HUI LI                                                                --\n\
--                                                                           --\n\
--  VERSION 2.0,  11/05/2007, IOWA CITY/COPENHAGEN                           --\n\
--  BY DELPHINE C. BAS AND DAVID M. ROGERS                                   --\n\
--                                                                           --\n\
--  VERSION 3.0,  01/06/2011, COPENHAGEN                                     --\n\
--  BY MATS H.M. OLSSON AND CHRESTEN R. SONDERGARD                           --\n\
--                                                                           --\n\
--  VERSION 3.1,  07/01/2011, COPENHAGEN                                     --\n\
--  BY CHRESTEN R. SONDERGARD AND MATS H.M. OLSSON                           --\n\
--                                                                           --\n\
--  VERSION 3.2,  06/17/2020, PLANET EARTH                                   --\n\
--  SEE ABOVE FOR AUTHORS                                                    --\n\
--                                                                           --\n\
-------------------------------------------------------------------------------\n",
            ver = PROPKA_COMPAT_VERSION,
            today = today
        )
    })
}

pub fn references_header() -> &'static str {
    "\n\
-------------------------------------------------------------------------------\n\
References:\n\
\n\
Very Fast Empirical Prediction and Rationalization of Protein pKa Values.\n\
Hui Li, Andrew D. Robertson and Jan H. Jensen. PROTEINS: Structure, Function,\n\
and Bioinformatics. 61:704-721 (2005)\n\
\n\
Very Fast Prediction and Rationalization of pKa Values for Protein-Ligand\n\
Complexes.  Delphine C. Bas, David M. Rogers and Jan H. Jensen.  PROTEINS:\n\
Structure, Function, and Bioinformatics 73:765-783 (2008)\n\
\n\
PROPKA3: Consistent Treatment of Internal and Surface Residues in Empirical\n\
pKa predictions.  Mats H.M. Olsson, Chresten R. Sondergard, Michal Rostkowski,\n\
and Jan H. Jensen.  Journal of Chemical Theory and Computation, 7(2):525-537\n\
(2011)\n\
\n\
Improved Treatment of Ligands and Coupling Effects in Empirical Calculation\n\
and Rationalization of pKa Values.  Chresten R. Sondergaard, Mats H.M. Olsson,\n\
Michal Rostkowski, and Jan H. Jensen.  Journal of Chemical Theory and\n\
Computation, (2011)\n\
-------------------------------------------------------------------------------\n"
}

fn determinants_header() -> &'static str {
    concat!(
        "\n",
        "---------  -----   ------   ---------------------    --------------    --------------    --------------\n",
        "                            DESOLVATION  EFFECTS       SIDECHAIN          BACKBONE        COULOMBIC\n",
        " RESIDUE    pKa    BURIED     REGULAR      RE        HYDROGEN BOND     HYDROGEN BOND      INTERACTION\n",
        "---------  -----   ------   ---------   ---------    --------------    --------------    --------------\n"
    )
}

/// Fast exact `{:width.2}` formatter falling back to stdlib near `.xx5` ties,
/// non-finite, negative zero, or huge magnitudes.
#[inline]
fn push_f64_2(out: &mut String, v: f64, width: usize) {
    if v.is_finite() && !(v == 0.0 && v.is_sign_negative()) {
        let x = v.abs() * 100.0;
        if x < 1e9 {
            let fl = x.floor();
            let frac = x - fl;
            if (frac - 0.5).abs() > 1e-6 {
                let mut n = (fl as u64) + u64::from(frac > 0.5);
                let neg = v < 0.0 && !(n == 0 && !v.is_sign_negative());
                // Note: Rust `format!("{:.2}", -0.001)` prints "-0.00" (preserves sign bit!).
                let mut buf = [0u8; 24];
                let mut i = buf.len();
                i -= 1;
                buf[i] = b'0' + (n % 10) as u8;
                n /= 10;
                i -= 1;
                buf[i] = b'0' + (n % 10) as u8;
                n /= 10;
                i -= 1;
                buf[i] = b'.';
                loop {
                    i -= 1;
                    buf[i] = b'0' + (n % 10) as u8;
                    n /= 10;
                    if n == 0 {
                        break;
                    }
                }
                if neg {
                    i -= 1;
                    buf[i] = b'-';
                }
                let len = buf.len() - i;
                if len < width {
                    for _ in len..width {
                        out.push(' ');
                    }
                }
                // SAFETY: buf[i..] contains only ASCII digits, '.', '-'.
                out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
                return;
            }
        }
    }
    let _ = write!(out, "{v:>width$.2}");
}

#[inline]
fn format_det(list: &[Determinant], idx: usize, out: &mut String) {
    if idx >= list.len() {
        out.push_str("    0.00 XXX   0 X");
    } else {
        let d = &list[idx];
        push_f64_2(out, d.value, 8);
        out.push(' ');
        out.push_str(d.label.as_str());
    }
}

fn append_group_determinants(group: &Group, remove_penalised: bool, out: &mut String) {
    if group.coupled_titrating_label.is_some() && remove_penalised {
        return;
    }
    let n_lines = 1
        .max(group.det_sidechain.len())
        .max(group.det_backbone.len())
        .max(group.det_coulomb.len());
    for line_no in 0..n_lines {
        out.push_str(group.label.as_str());
        if line_no == 0 {
            let star = if !group.non_covalently_coupled.is_empty() {
                '*'
            } else {
                ' '
            };
            let _ = write!(
                out,
                " {:6.2}{} {:4}{:>2}  {:6.2} {:4} {:6.2} {:4}",
                group.pka_value,
                star,
                (100.0 * group.buried) as i32,
                "%",
                group.energy_volume,
                group.num_volume as i32,
                group.energy_local,
                group.num_local as i32,
            );
        } else {
            let _ = write!(out, "{:>40}", " ");
        }
        format_det(&group.det_sidechain, line_no, out);
        format_det(&group.det_backbone, line_no, out);
        format_det(&group.det_coulomb, line_no, out);
        out.push('\n');
    }
    out.push('\n');
}

fn append_group_summary(group: &Group, remove_penalised: bool, out: &mut String) {
    if group.coupled_titrating_label.is_some() && remove_penalised {
        return;
    }
    let ligand_type = if group.is_hetatm {
        group.group_type.as_str()
    } else {
        ""
    };
    let penalty = match &group.coupled_titrating_label {
        Some(lbl) => format!(" NB: Discarded due to coupling with {}", lbl.as_str()),
        None => String::new(),
    };
    let _ = writeln!(
        out,
        "   {:>9} {:8.2} {:10.2} {:>18}   {}",
        group.label.as_str(), group.pka_value, group.model_pka, ligand_type, penalty
    );
}

pub fn format_pka_file(
    avr: &Conformation,
    params: &Parameters,
    reference: &str,
    window: [f64; 3],
    grid: [f64; 3],
    display_coupled: bool,
) -> String {
    let mut out = String::with_capacity(32 * 1024);
    let _ = writeln!(out, "{}", propka_header());
    let _ = writeln!(out, "{}", references_header());
    out.push('\n');

    // Determinants section
    let _ = writeln!(out, "{}", determinants_header());
    for &chain in &avr.chains {
        for res_type in &params.write_out_order {
            for g in &avr.groups {
                if g.chain_id == chain && g.residue_type == res_type.as_str() {
                    append_group_determinants(g, params.remove_penalised_group, &mut out);
                }
            }
        }
    }
    if avr.non_covalently_coupled_groups && !display_coupled {
        out.push_str(
            "Coupled residues (marked *) were detected.Please rerun PropKa with the --display-coupled-residues \n\
             or -d option for detailed information.\n",
        );
    }

    // Summary section
    out.push_str(THE_LINE);
    out.push('\n');
    out.push_str("SUMMARY OF THIS PREDICTION\n");
    out.push_str("       Group      pKa  model-pKa   ligand atom-type\n");
    for res_type in &params.write_out_order {
        for g in &avr.groups {
            if g.residue_type == res_type.as_str() {
                append_group_summary(g, params.remove_penalised_group, &mut out);
            }
        }
    }
    out.push_str(THE_LINE);
    out.push('\n');

    // Folding profile section
    out.push_str(THE_LINE);
    out.push('\n');
    let _ = writeln!(
        out,
        "Free energy of {:>9} (kcal/mol) as a function of pH (using {} reference)",
        "folding", reference
    );
    let fp = get_folding_profile(avr, reference, grid);
    let delta_milli = ((window[2] * 100.0).round() as i64) * 10;
    let w_min_milli = (window[0] * 1000.0).round() as i64;
    let w_max_milli = (window[1] * 1000.0).round() as i64;
    for &(ph, dg) in &fp.profile {
        let ph_milli = (ph * 1000.0).round() as i64;
        if ph_milli >= w_min_milli && ph_milli <= w_max_milli && delta_milli > 0 {
            let rem = ph_milli.rem_euclid(delta_milli);
            if !(50..=950).contains(&rem) {
                push_f64_2(&mut out, ph_milli as f64 / 1000.0, 6);
                push_f64_2(&mut out, dg, 10);
                out.push('\n');
            }
        }
    }
    out.push('\n');

    match fp.opt.0 {
        Some(ph_opt) => {
            let _ = writeln!(
                out,
                "The pH of optimum stability is {:>4.1} for which the free energy is {:>6.1} kcal/mol at 298K",
                ph_opt, fp.opt.1
            );
        }
        None => {
            out.push_str("Could not determine pH optimum\n");
        }
    }
    match fp.range_80pct {
        (Some(lo), Some(hi)) => {
            let _ = writeln!(
                out,
                "The free energy is within 80 % of maximum at pH {:>4.1} to {:>4.1}",
                lo, hi
            );
        }
        _ => {
            out.push_str("Could not determine pH values where the free energy is within 80 % of minimum\n");
        }
    }
    match fp.stability_range {
        (Some(lo), Some(hi)) => {
            let _ = writeln!(
                out,
                "The free energy is negative in the range {:>4.1} - {:>4.1}\n",
                lo, hi
            );
        }
        _ => {
            out.push_str("Could not determine the pH-range where the free energy is negative\n\n");
        }
    }

    // Charge profile section
    out.push_str("Protein charge of folded and unfolded state as a function of pH\n");
    out.push_str("    pH  unfolded  folded\n");
    let (cp, (pi_pro, pi_mod)) = get_charge_profile_and_pi(avr, grid);
    for (ph, q_mod, q_pro) in cp {
        push_f64_2(&mut out, ph, 6);
        push_f64_2(&mut out, q_mod, 10);
        push_f64_2(&mut out, q_pro, 8);
        out.push('\n');
    }
    let _ = writeln!(
        out,
        "The pI is {pi_pro:>5.2} (folded) and {pi_mod:>5.2} (unfolded)"
    );

    out
}
