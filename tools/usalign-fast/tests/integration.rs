//! Comprehensive integration & parity test suite for usalign-fast.
//! Runs offline with zero external crates (`cargo test --release --offline`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_usalign-fast"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let base = std::env::var("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("usalign_fast_tests"));
    let p = base.join(format!("test_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn write_helix_pdb(path: &PathBuf, n: usize, chain: char, shift: (f64, f64, f64), rot_z: f64, is_rna: bool) {
    let mut s = String::new();
    let aa = ["ALA", "GLY", "LEU", "VAL", "SER", "THR", "ASP", "GLU", "LYS", "ARG"];
    let nt = ["  A", "  C", "  G", "  U"];
    let (cz, sz) = (rot_z.cos(), rot_z.sin());
    for i in 0..n {
        let ang = if is_rna { i as f64 * 0.56 } else { i as f64 * 1.745 };
        let rad = if is_rna { 9.0 } else { 2.3 };
        let step = if is_rna { 2.75 } else { 1.5 };
        let x0 = rad * ang.cos();
        let y0 = rad * ang.sin();
        let z0 = i as f64 * step;
        let x = cz * x0 - sz * y0 + shift.0;
        let y = sz * x0 + cz * y0 + shift.1;
        let z = z0 + shift.2;
        if is_rna {
            let b = nt[i % nt.len()];
            s.push_str(&format!(
                "ATOM  {:5}  C3' {} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C\n",
                i + 1, b, chain, i + 1, x, y, z
            ));
        } else {
            let r = aa[i % aa.len()];
            s.push_str(&format!(
                "ATOM  {:5}  CA  {} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C\n",
                i + 1, r, chain, i + 1, x, y, z
            ));
        }
    }
    s.push_str("TER\nEND\n");
    fs::write(path, s).unwrap();
}

#[test]
fn test_version_help_info() {
    for flag in ["-v", "-version", "-h", "--info"] {
        let out = Command::new(bin_path()).arg(flag).output().unwrap();
        assert!(out.status.success(), "flag {} failed", flag);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!stdout.is_empty(), "empty stdout for {}", flag);
    }
    // Verify pure CPU default in --info
    let out = Command::new(bin_path()).arg("--info").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("device: cpu"), "expected cpu default in --info: {}", stdout);
}

#[test]
fn test_fail_closed_errors() {
    let dir = temp_dir("fail");
    let p1 = dir.join("a.pdb");
    write_helix_pdb(&p1, 40, 'A', (0.0, 0.0, 0.0), 0.0, false);

    // Unsupported -mm 4 and -mm 6
    for bad_mm in ["4", "6", "2"] {
        let out = Command::new(bin_path())
            .args([p1.to_str().unwrap(), p1.to_str().unwrap(), "-mm", bad_mm])
            .output()
            .unwrap();
        assert!(!out.status.success(), "-mm {} must fail closed", bad_mm);
    }

    // Missing file
    let out = Command::new(bin_path())
        .args([p1.to_str().unwrap(), "/nonexistent/missing.pdb"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "missing file must fail closed");

    // Empty file
    let empty = dir.join("empty.pdb");
    fs::write(&empty, "").unwrap();
    let out = Command::new(bin_path())
        .args([p1.to_str().unwrap(), empty.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success(), "empty file must fail closed");

    // Malformed garbage file
    let junk = dir.join("junk.pdb");
    fs::write(&junk, "NOT A PDB FILE AT ALL\n12345\n").unwrap();
    let out = Command::new(bin_path())
        .args([p1.to_str().unwrap(), junk.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success(), "malformed file must fail closed");

    // -mm 1 with -ter 2 must fail closed
    let out = Command::new(bin_path())
        .args([p1.to_str().unwrap(), p1.to_str().unwrap(), "-mm", "1", "-ter", "2"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "-mm 1 -ter 2 must fail closed");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_monomer_rigid_rotation_and_formats() {
    let dir = temp_dir("mono");
    let p1 = dir.join("h1.pdb");
    let p2 = dir.join("h2.pdb");
    let mat = dir.join("matrix.txt");
    let sup = dir.join("sup");
    write_helix_pdb(&p1, 60, 'A', (0.0, 0.0, 0.0), 0.0, false);
    write_helix_pdb(&p2, 60, 'A', (14.5, -8.2, 23.1), 1.37, false);

    // -outfmt 2
    let out = Command::new(bin_path())
        .args([p1.to_str().unwrap(), p2.to_str().unwrap(), "-outfmt", "2", "-m", mat.to_str().unwrap(), "-o", sup.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let txt = String::from_utf8_lossy(&out.stdout);
    let cols: Vec<&str> = txt.lines().last().unwrap().split('\t').collect();
    assert_eq!(cols.len(), 11);
    let tm1: f64 = cols[2].parse().unwrap();
    let tm2: f64 = cols[3].parse().unwrap();
    let rmsd: f64 = cols[4].parse().unwrap();
    assert!(tm1 > 0.999 && tm2 > 0.999, "expected TM~1.0, got {} {}", tm1, tm2);
    assert!(rmsd < 0.05, "expected RMSD~0, got {}", rmsd);
    assert!(mat.exists(), "-m matrix file missing");
    assert!(dir.join("sup.pdb").exists(), "-o sup.pdb missing");
    assert!(dir.join("sup.pml").exists(), "-o sup.pml missing");

    // -outfmt 0, 1, -a T, -u 80, -d 3.5, -fast, -se, -byresi 1, -byresi 5, -mm 3
    for extra in [
        vec!["-outfmt", "0", "-a", "T", "-u", "80", "-d", "3.5"],
        vec!["-outfmt", "1"],
        vec!["-fast", "-outfmt", "2"],
        vec!["-se", "-outfmt", "2"],
        vec!["-byresi", "1", "-outfmt", "2"],
        vec!["-byresi", "5", "-outfmt", "2"],
        vec!["-mm", "3", "-outfmt", "2"],
    ] {
        let o = Command::new(bin_path())
            .arg(p1.to_str().unwrap())
            .arg(p2.to_str().unwrap())
            .args(&extra)
            .output()
            .unwrap();
        assert!(o.status.success(), "extra {:?} failed: {}", extra, String::from_utf8_lossy(&o.stderr));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_rna_auto_and_d0_formula() {
    let dir = temp_dir("rna");
    let r1 = dir.join("r1.pdb");
    let r2 = dir.join("r2.pdb");
    write_helix_pdb(&r1, 45, 'A', (0.0, 0.0, 0.0), 0.0, true);
    write_helix_pdb(&r2, 45, 'A', (9.0, -5.0, 11.0), 0.9, true);

    let out_rna = Command::new(bin_path())
        .args([r1.to_str().unwrap(), r2.to_str().unwrap(), "-mol", "RNA", "-outfmt", "-1"])
        .output()
        .unwrap();
    assert!(out_rna.status.success());
    let s_rna = String::from_utf8_lossy(&out_rna.stdout);
    assert!(s_rna.contains("d0=1.50"), "expected RNA d0(45)=1.50, got:\n{}", s_rna);
    assert!(s_rna.contains("TM-score= 1.00000"), "expected TM=1.0, got:\n{}", s_rna);

    // Auto-detection must match -mol RNA
    let out_auto = Command::new(bin_path())
        .args([r1.to_str().unwrap(), r2.to_str().unwrap(), "-outfmt", "2"])
        .output()
        .unwrap();
    let out_rna2 = Command::new(bin_path())
        .args([r1.to_str().unwrap(), r2.to_str().unwrap(), "-mol", "RNA", "-outfmt", "2"])
        .output()
        .unwrap();
    assert_eq!(out_auto.stdout, out_rna2.stdout);

    // Short RNA L=20 must have d0=0.60
    let r20 = dir.join("r20.pdb");
    write_helix_pdb(&r20, 20, 'A', (0.0, 0.0, 0.0), 0.0, true);
    let out20 = Command::new(bin_path())
        .args([r20.to_str().unwrap(), r20.to_str().unwrap(), "-mol", "RNA", "-outfmt", "-1"])
        .output()
        .unwrap();
    let s20 = String::from_utf8_lossy(&out20.stdout);
    assert!(s20.contains("d0=0.60"), "expected RNA d0(20)=0.60, got:\n{}", s20);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_multimer_hungarian_chain_permutation() {
    let dir = temp_dir("mm1");
    let c1 = dir.join("complex1.pdb");
    let c2 = dir.join("complex2.pdb");

    // 3 distinct-length chains (35, 50, 65) at distinct 3D offsets, then rotated + permuted (A->C, B->A, C->B)
    let make_complex = |path: &PathBuf, order: [(usize, char); 3], rot: f64| {
        let lens = [35usize, 50, 65];
        let offs = [(0.0, 0.0, 0.0), (40.0, 0.0, 0.0), (0.0, 40.0, 0.0)];
        let (cz, sz) = (rot.cos(), rot.sin());
        let mut s = String::new();
        let mut aid = 1usize;
        for (orig, ch) in order {
            let (ox, oy, oz) = offs[orig];
            for i in 0..lens[orig] {
                let ang = i as f64 * 1.745;
                let x0 = 2.3 * ang.cos() + ox;
                let y0 = 2.3 * ang.sin() + oy;
                let z0 = i as f64 * 1.5 + oz;
                let x = cz * x0 - sz * y0 + 10.0;
                let y = sz * x0 + cz * y0 - 5.0;
                let z = z0 + 3.0;
                s.push_str(&format!(
                    "ATOM  {:5}  CA  ALA {}{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C\n",
                    aid, ch, i + 1, x, y, z
                ));
                aid += 1;
            }
            s.push_str("TER\n");
        }
        s.push_str("END\n");
        fs::write(path, s).unwrap();
    };

    make_complex(&c1, [(0, 'A'), (1, 'B'), (2, 'C')], 0.0);
    make_complex(&c2, [(1, 'A'), (2, 'B'), (0, 'C')], 1.1);

    let out = Command::new(bin_path())
        .args([c1.to_str().unwrap(), c2.to_str().unwrap(), "-mm", "1", "-ter", "0", "-outfmt", "2"])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let txt = String::from_utf8_lossy(&out.stdout);
    let line = txt.lines().last().unwrap();
    let cols: Vec<&str> = line.split('\t').collect();
    assert!(cols[0].ends_with(":1,A:1,B:1,C"), "unexpected chain1 order: {}", cols[0]);
    assert!(cols[1].ends_with(":1,C:1,A:1,B"), "Hungarian failed to recover permutation: {}", cols[1]);
    let tm1: f64 = cols[2].parse().unwrap();
    assert!(tm1 > 0.999, "expected complex TM~1.0, got {}", tm1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_batch_determinism_scalar_vs_simd_and_threads() {
    let dir = temp_dir("det");
    let mut list = String::new();
    for k in 0..6 {
        let name = format!("s{}.pdb", k);
        write_helix_pdb(&dir.join(&name), 40 + k * 5, 'A', (k as f64 * 3.0, 0.0, 0.0), k as f64 * 0.4, false);
        list.push_str(&name);
        list.push('\n');
    }
    let list_path = dir.join("list.txt");
    fs::write(&list_path, list).unwrap();

    let run = |isa: Option<&str>, threads: &str| {
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "-dir",
            &format!("{}/", dir.display()),
            list_path.to_str().unwrap(),
            "-outfmt",
            "2",
            "-t",
            threads,
        ]);
        if let Some(v) = isa {
            cmd.env("USALIGN_FAST_ISA", v);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        out.stdout
    };

    let o_1t = run(None, "1");
    let o_4t = run(None, "4");
    let o_sc = run(Some("scalar"), "1");
    assert_eq!(o_1t, o_4t, "1t != 4t");
    assert_eq!(o_1t, o_sc, "simd != scalar");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_scalar_vs_simd_all_modes_and_lengths() {
    let dir = temp_dir("modes_parity");
    // Mix short (<16, exercises tail DP branch), equal-length (exercises finalize a->n==b->n),
    // and longer (>=32, exercises steady-state G=2 DP + dp_iter cache + converged memo).
    let make_bent_pdb = |path: &PathBuf, n: usize, shift: (f64, f64, f64), rot_z: f64, bend: f64| {
        let mut s = String::new();
        let aa = ["ALA", "GLY", "LEU", "VAL", "SER", "THR", "ASP", "GLU", "LYS", "ARG"];
        let (cz, sz) = (rot_z.cos(), rot_z.sin());
        for i in 0..n {
            let t = i as f64;
            let (x0, y0, z0) = if i < n / 2 {
                (2.3 * (t * 1.745).cos(), 2.3 * (t * 1.745).sin(), t * 1.5)
            } else {
                let u = (i - n / 2) as f64;
                (
                    6.0 + u * 3.2 * bend.cos(),
                    2.0 * (u * 0.7).sin() + u * 1.8 * bend.sin(),
                    (n / 2) as f64 * 1.5 - u * 0.9,
                )
            };
            let x = cz * x0 - sz * y0 + shift.0;
            let y = sz * x0 + cz * y0 + shift.1;
            let z = z0 + shift.2;
            s.push_str(&format!(
                "ATOM  {:5}  CA  {} A{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C\n",
                i + 1, aa[i % aa.len()], i + 1, x, y, z
            ));
        }
        s.push_str("TER\nEND\n");
        fs::write(path, s).unwrap();
    };

    let p_short1 = dir.join("s11.pdb");
    let p_short2 = dir.join("s14.pdb");
    let p_eq1 = dir.join("e48a.pdb");
    let p_eq2 = dir.join("e48b.pdb");
    let p_long = dir.join("l73.pdb");
    let p_far = dir.join("far50.pdb");
    make_bent_pdb(&p_short1, 11, (0.0, 0.0, 0.0), 0.0, 0.2);
    make_bent_pdb(&p_short2, 14, (3.0, -2.0, 1.5), 0.6, 0.8);
    make_bent_pdb(&p_eq1, 48, (0.0, 0.0, 0.0), 0.0, 0.3);
    make_bent_pdb(&p_eq2, 48, (8.0, -4.0, 6.0), 1.2, 0.55);
    make_bent_pdb(&p_long, 73, (-5.0, 9.0, -3.0), 2.1, 1.1);
    // Distant structure to exercise all-lanes > d82 fast-skip + n_cut < 3 fallback
    make_bent_pdb(&p_far, 50, (500.0, -400.0, 300.0), 0.4, 1.4);

    let strip_time = |raw: &[u8]| -> String {
        String::from_utf8_lossy(raw)
            .lines()
            .filter(|l| !l.starts_with("#Total CPU time"))
            .collect::<Vec<_>>()
            .join("\n")
    };

    let check_pair = |a: &PathBuf, b: &PathBuf, extra: &[&str]| {
        let run_isa = |isa: Option<&str>| {
            let mut cmd = Command::new(bin_path());
            cmd.arg(a.to_str().unwrap()).arg(b.to_str().unwrap()).args(extra);
            if let Some(v) = isa {
                cmd.env("USALIGN_FAST_ISA", v);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "extra {:?} isa {:?} failed: {}", extra, isa, String::from_utf8_lossy(&out.stderr));
            strip_time(&out.stdout)
        };
        let simd = run_isa(None);
        let scalar = run_isa(Some("scalar"));
        assert_eq!(simd, scalar, "scalar != simd for {:?} vs {:?} with {:?}", a, b, extra);
    };

    for extra in [
        &["-outfmt", "0", "-a", "T", "-u", "60", "-d", "3.5"][..],
        &["-outfmt", "-1"][..],
        &["-outfmt", "1"][..],
        &["-outfmt", "2"][..],
        &["-fast", "-outfmt", "2"][..],
        &["-se", "-outfmt", "2"][..],
        &["-mm", "3", "-outfmt", "2"][..],
        &["-byresi", "1", "-outfmt", "2"][..],
        &["-byresi", "5", "-outfmt", "2"][..],
    ] {
        check_pair(&p_eq1, &p_eq2, extra);
        check_pair(&p_eq1, &p_long, extra);
        check_pair(&p_short1, &p_short2, extra);
    }
    check_pair(&p_eq1, &p_far, &["-se", "-outfmt", "2"]);
    check_pair(&p_eq1, &p_far, &["-outfmt", "2"]);

    // Verify batch streaming chunk output matches 1t and scalar across all 6 structures
    let list_path = dir.join("all.txt");
    fs::write(&list_path, "s11.pdb\ns14.pdb\ne48a.pdb\ne48b.pdb\nl73.pdb\nfar50.pdb\n").unwrap();
    let run_dir = |isa: Option<&str>, t: &str, outfmt: &str| {
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "-dir",
            &format!("{}/", dir.display()),
            list_path.to_str().unwrap(),
            "-outfmt",
            outfmt,
            "-t",
            t,
        ]);
        if let Some(v) = isa {
            cmd.env("USALIGN_FAST_ISA", v);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        strip_time(&out.stdout)
    };
    for outfmt in ["2", "1", "-1"] {
        let r1 = run_dir(None, "1", outfmt);
        let r4 = run_dir(None, "4", outfmt);
        let rs = run_dir(Some("scalar"), "2", outfmt);
        assert_eq!(r1, r4, "batch 1t != 4t outfmt={}", outfmt);
        assert_eq!(r1, rs, "batch simd != scalar outfmt={}", outfmt);
    }

    let _ = fs::remove_dir_all(&dir);
}
