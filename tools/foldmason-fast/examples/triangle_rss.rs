//! Deterministic short synthetic chains for peak RSS measurements of the
//! full CPU MSA path. No inference about real structure quality is intended.
use foldmason_fast::fsdb::StructDb;
use foldmason_fast::matrix::{build_aa2num, NUM2AA};
use foldmason_fast::msa::{run_structuremsa, write_msa_outputs, DeviceMode, MsaOpts};
use foldmason_fast::structure::EncodedChain;

fn make_synthetic_db(lens: &[usize]) -> StructDb {
    let aa2num = build_aa2num();
    let mut db = StructDb::empty();
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for (idx, &l) in lens.iter().enumerate() {
        let mut aa = Vec::with_capacity(l);
        let mut ss = Vec::with_capacity(l);
        let mut ca = Vec::with_capacity(l);
        for p in 0..l {
            aa.push(NUM2AA[(next() % 20) as usize]);
            ss.push(NUM2AA[(next() % 20) as usize]);
            let t = p as f32 * 0.5 + idx as f32 * 0.13;
            ca.push([t.cos() * 8.0 + (idx as f32) * 0.2, t.sin() * 8.0, p as f32 * 1.5]);
        }
        db.push_chain(
            idx as u32,
            EncodedChain {
                name: format!("s{}", idx),
                header: format!("s{}", idx),
                aa,
                ss,
                ca,
            },
            idx as u32,
            &aa2num,
        );
    }
    db
}

fn main() {
    let prefix = std::env::args().nth(1).expect("output prefix");
    let lens: Vec<_> = (0..2400).map(|i| 10 + i % 7).collect();
    let db = make_synthetic_db(&lens);
    let opts = MsaOpts {
        device: DeviceMode::Cpu,
        threads: 2,
        verbosity: 0,
        ..Default::default()
    };
    let res = run_structuremsa(&db, &opts).unwrap();
    assert_eq!(res.seq_ids.len(), lens.len());
    write_msa_outputs(&prefix, &db, &res).unwrap();
}
