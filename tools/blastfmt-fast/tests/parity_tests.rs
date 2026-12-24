use blastfmt_fast::convert2blastmask::{self, parse_seq_id, ConvertOpts, MaskAlgo, MaskInFmt, MaskOutFmt, ParsedSeqId};
use blastfmt_fast::simd::{find_byte, scan_lower_runs, BfInterval, SimdMode};
use std::fs;

#[test]
fn simd_scan_lower_exact_across_modes() {
    let cases: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"A".to_vec(),
        b"a".to_vec(),
        b"acgtACGTacgt\nACGTaCGTACGT\n".to_vec(),
        b"aaaa\r\nbbbb\n  cc\tddEEff".to_vec(),
        b"ACGT".repeat(40),
        b"acgt".repeat(40),
        // Crossing 32-byte and 64-byte boundaries with embedded newlines
        {
            let mut v = Vec::new();
            for i in 0..300 {
                if i % 60 == 59 {
                    v.push(b'\n');
                }
                v.push(if (i / 17) % 2 == 0 { b'a' } else { b'A' });
            }
            v
        },
        // Single-base runs alternating every byte
        (0..257)
            .map(|i| if i % 2 == 0 { b'g' } else { b'G' })
            .collect(),
        // Whitespace-only input
        b"\n\r\n  \t \n".to_vec(),
    ];

    for (ci, input) in cases.iter().enumerate() {
        let mut s_out = Vec::<BfInterval>::new();
        let s_len = scan_lower_runs(SimdMode::Scalar, input, &mut s_out);

        for mode in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
            let mut m_out = Vec::<BfInterval>::new();
            let m_len = scan_lower_runs(mode, input, &mut m_out);
            assert_eq!(m_len, s_len, "case {ci} mode {mode:?} non-ws length mismatch");
            assert_eq!(m_out, s_out, "case {ci} mode {mode:?} intervals mismatch");
        }
    }
}

#[test]
fn simd_find_byte_exact() {
    let data = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\n>header1\n>header2";
    for &needle in b">\n0Z~" {
        let ref_pos = find_byte(SimdMode::Scalar, data, needle);
        for mode in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
            assert_eq!(find_byte(mode, data, needle), ref_pos);
        }
    }
}

#[test]
fn seq_id_parsing() {
    match parse_seq_id(1, b"sp|P12345.1|TEST_ECOLI desc", true) {
        ParsedSeqId::SwissProt {
            name,
            accession,
            release,
            version,
        } => {
            assert_eq!(name.as_deref(), Some("TEST_ECOLI"));
            assert_eq!(accession, "P12345");
            assert_eq!(release.as_deref(), Some("reviewed"));
            assert_eq!(version, Some(1));
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_seq_id(2, b"gnl|db|acc1 desc", true) {
        ParsedSeqId::General { db, tag_str } => {
            assert_eq!(db, "db");
            assert_eq!(tag_str, "acc1");
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse_seq_id(3, b"gi|12345|ref|NP_000001.1| desc", true) {
        ParsedSeqId::Gi(g) => assert_eq!(g, 12345),
        other => panic!("unexpected {other:?}"),
    }
    match parse_seq_id(4, b"plain_id desc", false) {
        ParsedSeqId::LocalId(n) => assert_eq!(n, 4),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn convert_interval_autodetect_and_explicit() {
    let dir = std::env::temp_dir().join(format!("blastfmt_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let iv = dir.join("dust.interval");
    fs::write(
        &iv,
        ">chr1\n1911 - 1917\n5196 - 5202\n9199 - 9205\n14138 - 14144\n16471 - 16478\n22099 - 22105\n",
    )
    .unwrap();

    let out_auto = dir.join("auto.asnt");
    let out_exp = dir.join("exp.asnt");
    let out_bin = dir.join("auto.asnb");
    let out_nops = dir.join("nops.asnt");

    let run = |in_format: Option<MaskInFmt>, outfmt: MaskOutFmt, parse_seqids: bool, out: &std::path::Path| {
        convert2blastmask::run(&ConvertOpts {
            input: iv.to_string_lossy().into_owned(),
            output: out.to_string_lossy().into_owned(),
            in_format,
            outfmt,
            algo: MaskAlgo::Dust,
            options: "dust".to_string(),
            parse_seqids,
            threads: 1,
            simd: SimdMode::Auto,
            use_gpu: false,
            auto_gpu: false,
            gpu_id: 0,
            cuda_lib: None,
        })
    };

    run(None, MaskOutFmt::Asn1Text, true, &out_auto).unwrap();
    run(Some(MaskInFmt::Interval), MaskOutFmt::Asn1Text, true, &out_exp).unwrap();
    run(None, MaskOutFmt::Asn1Bin, true, &out_bin).unwrap();
    run(None, MaskOutFmt::Asn1Text, false, &out_nops).unwrap();

    let auto_txt = fs::read_to_string(&out_auto).unwrap();
    let exp_txt = fs::read_to_string(&out_exp).unwrap();
    assert_eq!(auto_txt, exp_txt);
    assert!(auto_txt.contains("packed-int"));
    assert!(auto_txt.contains("from 1911"));
    assert!(auto_txt.contains("to 22105"));
    assert!(auto_txt.contains("id local str \"chr1\""));

    let nops_txt = fs::read_to_string(&out_nops).unwrap();
    assert!(nops_txt.contains("id local id 1"));

    let bin_bytes = fs::read(&out_bin).unwrap();
    assert!(bin_bytes.len() > 100, "binary maskinfo should contain 6 intervals");

    // Unparseable interval input must fail closed instead of emitting empty masks.
    let bad = dir.join("bad.interval");
    fs::write(&bad, ">chr1\n1911 - 1917\nGARBAGE_LINE\n").unwrap();
    let out_bad = dir.join("bad.asnt");
    let res = convert2blastmask::run(&ConvertOpts {
        input: bad.to_string_lossy().into_owned(),
        output: out_bad.to_string_lossy().into_owned(),
        in_format: None,
        outfmt: MaskOutFmt::Asn1Text,
        algo: MaskAlgo::Dust,
        options: "dust".to_string(),
        parse_seqids: true,
        threads: 1,
        simd: SimdMode::Auto,
        use_gpu: false,
        auto_gpu: false,
        gpu_id: 0,
        cuda_lib: None,
    });
    assert!(res.is_err(), "unparseable interval line must fail closed");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn swissprot_asn1_bin_uses_tag_a7() {
    let dir = std::env::temp_dir().join(format!("blastfmt_sp_ber_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let fa = dir.join("sp.fa");
    fs::write(&fa, ">sp|P12345.1|TEST_ECOLI desc\nACDEFgHiKLMN\n").unwrap();
    let out = dir.join("sp.asnb");
    convert2blastmask::run(&ConvertOpts {
        input: fa.to_string_lossy().into_owned(),
        output: out.to_string_lossy().into_owned(),
        in_format: Some(MaskInFmt::Fasta),
        outfmt: MaskOutFmt::Asn1Bin,
        algo: MaskAlgo::Seg,
        options: "window=12".to_string(),
        parse_seqids: true,
        threads: 1,
        simd: SimdMode::Auto,
        use_gpu: false,
        auto_gpu: false,
        gpu_id: 0,
        cuda_lib: None,
    })
    .unwrap();
    let bytes = fs::read(&out).unwrap();
    assert!(
        bytes.windows(4).any(|w| w == [0xA7, 0x80, 0x30, 0x80]),
        "SwissProt BER tag must be [7] (0xA7 0x80 0x30 0x80), matching NCBI BLAST+"
    );
    assert!(
        !bytes.windows(4).any(|w| w == [0xA9, 0x80, 0x30, 0x80]),
        "SwissProt must not be encoded as [9] other (0xA9)"
    );
    let _ = fs::remove_dir_all(&dir);
}
