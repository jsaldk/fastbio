use catapro_fast::cpu_engine::{eval_catapro_heads, CpuT5Engine};
use catapro_fast::io::read_catapro_csv;
use catapro_fast::maccs::compute_maccs_167;
use catapro_fast::tokenizer::{tokenize_prott5, UnigramTokenizer};
use catapro_fast::weights::{CataproHeads, SubstrateCache, T5Weights};
use std::path::Path;

#[test]
fn test_molt5_tokenizer_exact_200() {
    let base = std::env::var("CATAPRO_TEST_WEIGHTS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let m5_path = base.join("molt5_base.t5enc");
    let fix_path = base.join("fixtures/molt5_tokens_200.json");
    if !m5_path.exists() || !fix_path.exists() {
        eprintln!("skipping test_molt5_tokenizer_exact_200 (set CATAPRO_TEST_WEIGHTS_DIR)");
        return;
    }
    let w = T5Weights::load(&m5_path).unwrap();
    let tok = UnigramTokenizer::from_pieces(&w.vocab);
    let data: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&fix_path).unwrap()).unwrap();
    let mut mismatches = 0usize;
    for item in &data {
        let smi = item["smiles"].as_str().unwrap();
        let ref_ids: Vec<i32> = item["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let got = tok.encode(smi);
        if got != ref_ids {
            if mismatches < 10 {
                eprintln!("MISMATCH smi={smi}\n  ref={ref_ids:?}\n  got={got:?}");
            }
            mismatches += 1;
        }
    }
    println!("MolT5 tokenizer parity: {}/{} exact matches", data.len() - mismatches, data.len());
    assert_eq!(mismatches, 0, "MolT5 Unigram tokenizer had {mismatches} mismatches");

    let b64_path = base.join("fixtures/bench64_smis.json");
    let sc_path = base.join("substrates_default.catasub");
    if b64_path.exists() && sc_path.exists() {
        let cache = SubstrateCache::load(&sc_path).unwrap();
        let bdata: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&b64_path).unwrap()).unwrap();
        for item in &bdata {
            let smi = item["smiles"].as_str().unwrap();
            let ref_ids: Vec<i32> = item["ids"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
            let got_ids = tok.encode(smi);
            if got_ids != ref_ids {
                println!("BENCH64 TOK DIFF smi={smi}\n  ref={ref_ids:?}\n  got={got_ids:?}");
            }
            if let Some(ref_feat) = cache.get(smi) {
                let got_m = compute_maccs_167(smi);
                let diffs: Vec<(usize, i32, i32)> = (0..167)
                    .filter(|&k| (got_m[k] - ref_feat[768 + k]).abs() > 0.5)
                    .map(|k| (k, got_m[k] as i32, ref_feat[768 + k] as i32))
                    .collect();
                if !diffs.is_empty() {
                    println!("BENCH64 MACCS DIFF smi={smi} -> {:?}", diffs);
                }
            }
        }
    }
}

#[test]
fn test_maccs_167_vs_rdkit_all_4468() {
    let base = std::env::var("CATAPRO_TEST_WEIGHTS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let sc_path = base.join("substrates_default.catasub");
    if !sc_path.exists() {
        eprintln!("skipping test_maccs_167_vs_rdkit_all_4468 (set CATAPRO_TEST_WEIGHTS_DIR)");
        return;
    }
    let cache = SubstrateCache::load(&sc_path).unwrap();
    if let Ok(sample_csv) = std::env::var("CATAPRO_TEST_SAMPLE_CSV") {
        let sample_pairs = read_catapro_csv(Path::new(&sample_csv)).unwrap();
        for p in &sample_pairs {
            let ref_feat = cache.get(&p.smiles).unwrap();
            let ref_maccs = &ref_feat[768..935];
            let got = compute_maccs_167(&p.smiles);
            let diffs: Vec<usize> = (0..167).filter(|&k| (got[k] - ref_maccs[k]).abs() > 0.5).collect();
            assert!(diffs.is_empty(), "sample SMILES {} MACCS diffs on keys {:?}", p.smiles, diffs);
        }
    }

    // Test ALL 4,468 unique public BRENDA/SABIO-RK SMILES in substrates_default.catasub!
    let mut total_bits = 0usize;
    let mut match_bits = 0usize;
    let mut exact_mols = 0usize;
    let mut key_err_counts = [0usize; 167];
    let mut sample_diffs = 0usize;
    for idx in 0..cache.n_entries {
        let smi = cache.key_str(idx);
        let ref_maccs = &cache.feat_at(idx)[768..935];
        let got = compute_maccs_167(smi);
        let mut diffs = Vec::new();
        for k in 0..167 {
            total_bits += 1;
            if (got[k] - ref_maccs[k]).abs() < 0.5 {
                match_bits += 1;
            } else {
                key_err_counts[k] += 1;
                diffs.push((k, got[k] as i32, ref_maccs[k] as i32));
            }
        }
        if diffs.is_empty() {
            exact_mols += 1;
        } else if sample_diffs < 10 {
            println!("  diff smi={smi} -> {:?}", diffs);
            sample_diffs += 1;
        }
    }
    let bit_acc = 100.0 * match_bits as f64 / total_bits as f64;
    println!(
        "Rust MACCS-167 vs RDKit on ALL {} public BRENDA/SABIO-RK SMILES: bit_acc={:.4}% ({}/{}), exact_mols={}/{}",
        cache.n_entries, bit_acc, match_bits, total_bits, exact_mols, cache.n_entries
    );
    let mut top_errs: Vec<(usize, usize)> = key_err_counts.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(k, &c)| (k, c)).collect();
    top_errs.sort_by(|a, b| b.1.cmp(&a.1));
    if !top_errs.is_empty() {
        println!("  Top differing keys (key, count): {:?}", &top_errs[..top_errs.len().min(15)]);
    }
    assert!(bit_acc > 99.5, "MACCS bit accuracy too low: {bit_acc:.4}%");
}

#[test]
fn test_molt5_cpu_parity() {
    let base = std::env::var("CATAPRO_TEST_WEIGHTS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let m5_path = base.join("molt5_base.t5enc");
    let sc_path = base.join("substrates_default.catasub");
    if !m5_path.exists() || !sc_path.exists() {
        return;
    }
    let w = T5Weights::load(&m5_path).unwrap();
    let tok = UnigramTokenizer::from_pieces(&w.vocab);
    let cache = SubstrateCache::load(&sc_path).unwrap();
    let eng = CpuT5Engine::new(&w, true, false).unwrap();

    let smis = ["C(CC(C(=O)O)N)CN=C(N)N", "C(C(C(=O)O)N)S"];
    let toks: Vec<Vec<i32>> = smis.iter().map(|s| tok.encode(s)).collect();
    let (embs, _) = eng.encode_batch(&toks, false).unwrap();

    for (i, s) in smis.iter().enumerate() {
        let ref_e = &cache.get(s).unwrap()[..768];
        let got_e = &embs[i * 768..(i + 1) * 768];
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_abs = 0.0f32;
        for j in 0..768 {
            dot += (ref_e[j] as f64) * (got_e[j] as f64);
            na += (ref_e[j] as f64) * (ref_e[j] as f64);
            nb += (got_e[j] as f64) * (got_e[j] as f64);
            max_abs = max_abs.max((ref_e[j] - got_e[j]).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        println!("MolT5 CPU FP32 [{s}]: cos={cos:.8}, max_abs={max_abs:.2e}");
        assert!(cos > 0.999999, "MolT5 CPU cosine too low: {cos}");
        assert!(max_abs < 1e-4, "MolT5 CPU max_abs too high: {max_abs}");
    }
}

#[test]
fn test_prott5_and_catapro_sample5_cpu_fp32() {
    let base = std::env::var("CATAPRO_TEST_WEIGHTS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let p5_path = base.join("prot_t5_xl_u50.t5enc");
    let hd_path = base.join("catapro_heads.cphd");
    let sc_path = base.join("substrates_default.catasub");
    let sample_csv = match std::env::var("CATAPRO_TEST_SAMPLE_CSV") {
        Ok(p) => std::path::PathBuf::from(p),
        Err(_) => return,
    };
    if !p5_path.exists() || !hd_path.exists() || !sc_path.exists() || !sample_csv.exists() {
        return;
    }
    let pairs = read_catapro_csv(&sample_csv).unwrap();
    let w = T5Weights::load(&p5_path).unwrap();
    let heads = CataproHeads::load(&hd_path).unwrap();
    let cache = SubstrateCache::load(&sc_path).unwrap();
    let eng = CpuT5Engine::new(&w, true, false).unwrap();

    // Unique 3 proteins in sample_inp.csv
    let uniq_seqs = [&pairs[0].sequence, &pairs[3].sequence, &pairs[4].sequence];
    let toks: Vec<Vec<i32>> = uniq_seqs.iter().map(|s| tokenize_prott5(s, true, None)).collect();
    let (prot_embs, _) = eng.encode_batch(&toks, false).unwrap();

    let mut sbt_feats = Vec::new();
    let mut pair_s_idx = Vec::new();
    for (i, p) in pairs.iter().enumerate() {
        sbt_feats.extend_from_slice(cache.get(&p.smiles).unwrap());
        pair_s_idx.push(i);
    }
    let pair_p_idx = [0usize, 0, 0, 1, 2];
    let preds = eval_catapro_heads(&heads, &prot_embs, 3, &sbt_feats, 5, &pair_p_idx, &pair_s_idx);

    #[allow(clippy::excessive_precision)]
    let ref_vals: [[f32; 3]; 5] = [
        [0.47882241, 0.08610322, 0.44202083],
        [0.19406702, 0.37375277, 0.39876699],
        [0.15249106, -0.14724003, 0.46847239],
        [0.82759869, -0.43309575, 0.89839602],
        [0.39197478, -0.10648926, 0.49864227],
    ];
    let mut max_d = 0.0f32;
    for i in 0..5 {
        for c in 0..3 {
            let d = (preds[i][c] - ref_vals[i][c]).abs();
            max_d = max_d.max(d);
        }
        println!(
            "Row {i}: got=({:.6}, {:.6}, {:.6}) ref=({:.6}, {:.6}, {:.6})",
            preds[i][0], preds[i][1], preds[i][2],
            ref_vals[i][0], ref_vals[i][1], ref_vals[i][2]
        );
    }
    println!("CataPro CPU FP32 max abs diff vs reference catapro_test-pred.csv: {max_d:.2e}");
    assert!(max_d < 1e-4, "CataPro CPU FP32 parity error too large: {max_d}");
}
