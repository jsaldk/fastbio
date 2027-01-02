//! Byte-for-byte parity with the reference DSSP 2.0.4 on small PDB entries,
//! for every SIMD level, thread count, input format and the CLI.

use dssp_fast::driver::{self, Format};
use dssp_fast::simd::Kernel;
use std::path::{Path, PathBuf};
use std::process::Command;

const ENTRIES: [&str; 3] = ["1fkj", "2ins", "1m20"];

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// equal except for the DATE= field of line 1
fn assert_same_output(got: &[u8], want: &[u8], what: &str) {
    let g: Vec<&[u8]> = got.split(|&c| c == b'\n').collect();
    let w: Vec<&[u8]> = want.split(|&c| c == b'\n').collect();
    let cut = |l: &[u8]| -> Vec<u8> {
        let s = String::from_utf8_lossy(l).to_string();
        match s.find("DATE=") {
            Some(k) => s.as_bytes()[..k].to_vec(),
            None => s.into_bytes(),
        }
    };
    assert_eq!(cut(g[0]), cut(w[0]), "{what}: line 1");
    assert_eq!(g.len(), w.len(), "{what}: line count");
    for (k, (a, b)) in g.iter().zip(w.iter()).enumerate().skip(1) {
        assert_eq!(String::from_utf8_lossy(a), String::from_utf8_lossy(b), "{what}: line {}", k + 1);
    }
}

fn run(path: &Path, threads: usize, kern: Kernel) -> dssp_fast::util::Result<Vec<u8>> {
    let bytes = driver::load(path)?;
    let p = driver::parse(&bytes, path)?;
    let a = driver::compute_cpu(&p, threads, kern)?;
    driver::render(&p, &a, Format::Dssp, "2000-01-01", &driver::entry_name(path))
}

#[test]
fn pdb_matches_reference_for_every_kernel_and_thread_count() {
    for e in ENTRIES {
        let want = std::fs::read(data(&format!("{e}.ref.dssp"))).unwrap();
        for k in Kernel::available() {
            for t in [1, 3] {
                let got = run(&data(&format!("{e}.pdb")), t, k).unwrap();
                assert_same_output(&got, &want, &format!("{e} {k:?} threads={t}"));
            }
        }
    }
}

#[test]
fn mmcif_matches_reference() {
    let want = std::fs::read(data("1fkj.ref.dssp")).unwrap();
    let got = run(&data("1fkj.cif"), 2, Kernel::detect()).unwrap();
    assert_same_output(&got, &want, "1fkj.cif");
}

#[test]
fn gzip_input_matches_reference() {
    let dir = scratch("gz");
    let raw = std::fs::read(data("2ins.pdb")).unwrap();
    let gz = dir.join("2ins.pdb.gz");
    std::fs::write(&gz, dssp_fast::gz::gzip_stored(&raw)).unwrap();
    let want = std::fs::read(data("2ins.ref.dssp")).unwrap();
    assert_same_output(&run(&gz, 1, Kernel::detect()).unwrap(), &want, "2ins.pdb.gz");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn empty_protein_error_matches_reference() {
    let e = run(&data("1agl.pdb"), 1, Kernel::detect()).unwrap_err();
    assert_eq!(e.0, "empty protein, or no valid complete residues");
}

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("dssp-fast-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn cli_single_file_and_batch() {
    let bin = env!("CARGO_BIN_EXE_mkdssp-fast");
    let dir = scratch("cli");
    // single file, upstream syntax
    let out = dir.join("1fkj.dssp");
    let st = Command::new(bin)
        .args(["-i", data("1fkj.pdb").to_str().unwrap(), "-o", out.to_str().unwrap(), "--device", "cpu"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .status()
        .unwrap();
    assert!(st.success());
    assert_same_output(&std::fs::read(&out).unwrap(), &std::fs::read(data("1fkj.ref.dssp")).unwrap(), "cli single");

    // failing input: upstream message and exit status 1
    let o = Command::new(bin).args(["-i", data("1agl.pdb").to_str().unwrap()]).env("CUDA_VISIBLE_DEVICES", "").output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&o.stderr).trim_end(),
        "DSSP could not be created due to an error:\nempty protein, or no valid complete residues"
    );

    // batch through a list file; oversubscribed threads; one failure -> exit 2
    let list = dir.join("in.list");
    let mut text = String::new();
    for e in ENTRIES.iter().chain(["1agl"].iter()) {
        text.push_str(data(&format!("{e}.pdb")).to_str().unwrap());
        text.push('\n');
    }
    std::fs::write(&list, text).unwrap();
    let outdir = dir.join("out");
    let o = Command::new(bin)
        .args(["-i", list.to_str().unwrap(), "-o", outdir.to_str().unwrap(), "--threads", "8"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2), "{}", String::from_utf8_lossy(&o.stderr));
    for e in ENTRIES {
        let got = std::fs::read(outdir.join(format!("{e}.dssp"))).unwrap();
        assert_same_output(&got, &std::fs::read(data(&format!("{e}.ref.dssp"))).unwrap(), &format!("cli batch {e}"));
    }
    assert!(!outdir.join("1agl.dssp").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn wwpdb_header_author_compnd_source_no_panic() {
    // Regression test for BT-HEALTH-261222-DSSP-PANIC: 80-col deposited wwPDB
    // HEADER/COMPND/SOURCE/AUTHOR records invoked util::substr(r, 10, usize::MAX)
    // and previously wrapped 10 + usize::MAX -> 9 in release builds.
    let base = std::fs::read_to_string(data("1fkj.pdb")).unwrap();
    let headers = concat!(
        "HEADER    HYDROLASE                               01-JAN-26   1TST              \n",
        "COMPND    MOL_ID: 1;                                                            \n",
        "COMPND   2 MOLECULE: TEST ENZYME;                                               \n",
        "SOURCE    MOL_ID: 1;                                                            \n",
        "SOURCE   2 ORGANISM_SCIENTIFIC: ESCHERICHIA COLI;                               \n",
        "AUTHOR    J.DOE,A.SMITH                                                         \n",
    );
    let combined = format!("{headers}{base}");
    let p = driver::parse(combined.as_bytes(), Path::new("1tst.pdb")).unwrap();
    let a = driver::compute_cpu(&p, 1, Kernel::Scalar).unwrap();
    let out = driver::render(&p, &a, Format::Dssp, "2026-12-22", "1tst").unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("COMPND   2 MOLECULE: TEST ENZYME;"), "{text}");
    assert!(text.contains("SOURCE   2 ORGANISM_SCIENTIFIC: ESCHERICHIA COLI;"), "{text}");
    assert!(text.contains("AUTHOR    J.DOE,A.SMITH"), "{text}");
}

#[test]
fn gzip_corrupt_crc_isize_and_truncated_tail_fail_closed() {
    let bin = env!("CARGO_BIN_EXE_mkdssp-fast");
    let dir = scratch("gz_corrupt");
    let raw = std::fs::read(data("2ins.pdb")).unwrap();
    let good = dssp_fast::gz::gzip_stored(&raw);
    let n = good.len();

    // 1. Corrupt CRC32
    let mut bad_crc = good.clone();
    bad_crc[n - 8] ^= 0x04;
    // 2. Corrupt ISIZE
    let mut bad_isize = good.clone();
    bad_isize[n - 4] ^= 0x01;
    // 3. Truncated 2nd gzip member appended
    let mut trunc_tail = good.clone();
    trunc_tail.extend_from_slice(&good[..10]);

    for (tag, payload) in [("bad_crc", bad_crc), ("bad_isize", bad_isize), ("trunc_tail", trunc_tail)] {
        let inp = dir.join(format!("{tag}.pdb.gz"));
        let out = dir.join(format!("{tag}.dssp"));
        std::fs::write(&inp, &payload).unwrap();
        let o = Command::new(bin)
            .args(["-i", inp.to_str().unwrap(), "-o", out.to_str().unwrap(), "--device", "cpu"])
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(1), "{tag} unexpectedly succeeded");
        assert!(!out.exists(), "{tag} must not create output file on corrupt gzip");
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn compact_dots_and_hbonds_single_pass_invariants() {
    // Verify all 401 dots are packed into NBLK compact blocks with tight beta (<18 deg)
    let d = dssp_fast::surface::dots();
    let total_live: usize = d.live.iter().map(|b| b.count_ones() as usize).sum();
    assert_eq!(total_live, dssp_fast::surface::NDOTS);
    assert!(d.cosb > 0.95, "expected tight angular radius (<18 deg), got cosb={}", d.cosb);

    // Verify full-range single-pass hbonds matches split sub-range hbonds bit-for-bit
    let bytes = driver::load(&data("1fkj.pdb")).unwrap();
    let p = driver::parse(&bytes, &data("1fkj.pdb")).unwrap();
    let nb = dssp_fast::dssp::ca_neighbors(&p);
    let n = p.res.len();
    let mut a_full = dssp_fast::dssp::Assignment::new(n);
    dssp_fast::dssp::hbonds(&p, &nb, &mut a_full.acceptor, &mut a_full.donor, 0, n).unwrap();

    let mid = n / 2;
    let mut a_split = dssp_fast::dssp::Assignment::new(n);
    dssp_fast::dssp::hbonds(&p, &nb, &mut a_split.acceptor[..mid], &mut a_split.donor[..mid], 0, mid).unwrap();
    dssp_fast::dssp::hbonds(&p, &nb, &mut a_split.acceptor[mid..], &mut a_split.donor[mid..], mid, n).unwrap();
    for r in 0..n {
        for k in 0..2 {
            assert_eq!(a_full.acceptor[r][k].partner, a_split.acceptor[r][k].partner);
            assert_eq!(a_full.acceptor[r][k].energy.to_bits(), a_split.acceptor[r][k].energy.to_bits());
            assert_eq!(a_full.donor[r][k].partner, a_split.donor[r][k].partner);
            assert_eq!(a_full.donor[r][k].energy.to_bits(), a_split.donor[r][k].energy.to_bits());
        }
    }
}
