#!/usr/bin/env python3
"""Parity verification and performance benchmark for ligandlift-fast vs upstream LigandLift & analyze_ligands.py."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

UPSTREAM_BIN = os.environ.get("LIGANDLIFT_UPSTREAM_BIN", "ligandlift")
BIOLIP_DB = os.environ.get("LIGANDLIFT_DB", "biolip_db")
STRUCTURES_DIR = f"{BIOLIP_DB}/structures"

_REF_SCRIPTS = os.environ.get("LIGANDLIFT_REF_SCRIPTS", "")
if _REF_SCRIPTS and _REF_SCRIPTS not in sys.path:
    sys.path.insert(0, _REF_SCRIPTS)
import analyze_ligands as al  # noqa: E402


def run_cmd(cmd: list[str]) -> tuple[int, bytes, bytes, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    dt = time.perf_counter() - t0
    return p.returncode, p.stdout, p.stderr, dt


def verify_query_parity(fast_bin: str, pack_path: str) -> dict:
    # 30 real queries spanning every subcommand, flag, and output format
    cases: list[tuple[str, list[str], str]] = [
        # (label, args, mode: 'tsv_exact' | 'json_exact' | 'bytes_exact')
        ("uniprot_P00533", ["uniprot", "P00533"], "tsv_exact"),
        ("uniprot_P00533_nr", ["uniprot", "P00533", "--nr"], "tsv_exact"),
        ("uniprot_P00533_json", ["--format", "json", "uniprot", "P00533", "--limit", "10"], "json_exact"),
        ("uniprot_P00533_order_reso", ["uniprot", "P00533", "--order", "reso", "--limit", "25"], "tsv_exact"),
        ("uniprot_P68871", ["uniprot", "P68871"], "tsv_exact"),
        ("pdb_101m", ["pdb", "101m"], "tsv_exact"),
        ("pdb_4pmz", ["pdb", "4pmz"], "tsv_exact"),
        ("pdb_1hfc_chain_A", ["pdb", "1hfc", "--chain", "A"], "tsv_exact"),
        ("pdb_1ece_json", ["--format", "json", "pdb", "1ece"], "json_exact"),
        ("ligand_ATP_limit50", ["ligand", "ATP", "--limit", "50"], "tsv_exact"),
        ("ligand_HEM_nr_limit50", ["ligand", "HEM", "--nr", "--limit", "50"], "tsv_exact"),
        ("ligand_metal_limit50", ["ligand", "metal", "--limit", "50"], "tsv_exact"),
        ("ligand_regular_limit50", ["ligand", "regular", "--limit", "50"], "tsv_exact"),
        ("ligand_rna_limit30", ["ligand", "rna", "--limit", "30"], "tsv_exact"),
        ("ligand_dna_limit30", ["ligand", "dna", "--limit", "30"], "tsv_exact"),
        ("ligand_peptide_limit30", ["ligand", "peptide", "--limit", "30"], "tsv_exact"),
        ("ec_2.7.11.1_limit50", ["ec", "2.7.11.1", "--limit", "50"], "tsv_exact"),
        ("ec_3.2.1.1_order_lig3", ["ec", "3.2.1.1", "--order", "lig3", "--limit", "30"], "tsv_exact"),
        ("ec_0_limit30", ["ec", "0", "--limit", "30"], "tsv_exact"),
        ("go_0005524_prefix_limit50", ["go", "GO:0005524", "--limit", "50"], "tsv_exact"),
        ("go_0005524_noprefix_limit50", ["go", "0005524", "--limit", "50"], "tsv_exact"),
        ("go_0_limit30", ["go", "0", "--limit", "30"], "tsv_exact"),
        ("taxon_9606_limit50", ["taxon", "9606", "--limit", "50"], "tsv_exact"),
        ("pubmed_14993226", ["pubmed", "14993226"], "tsv_exact"),
        ("ligname_adenosine_limit30", ["ligname", "adenosine", "--limit", "30"], "tsv_exact"),
        ("site_101m_A_BS01", ["site", "101m:A:BS01"], "tsv_exact"),
        ("site_4pmz_A_BS01", ["site", "4pmz:A:BS01"], "tsv_exact"),
        ("ligand_info_ATP_tsv", ["ligand-info", "ATP"], "tsv_exact"),
        ("ligand_info_ATP_json", ["--format", "json", "ligand-info", "ATP"], "json_exact"),
        ("ligand_info_ZN_tsv", ["ligand-info", "ZN"], "tsv_exact"),
        ("chem_smiles_acetic", ["chem", "--smiles", "CC(=O)O"], "tsv_exact"),
        ("chem_formula_ATP", ["chem", "--formula", "C10 H16 N5 O13 P3"], "tsv_exact"),
        ("chem_id_ATP", ["chem", "--id", "ATP"], "tsv_exact"),
        ("assembly_101m_tsv", ["assembly", "101m"], "tsv_exact"),
        ("assembly_101m_json", ["--format", "json", "assembly", "101m"], "json_exact"),
        ("assembly_4pmz_tsv", ["assembly", "4pmz"], "tsv_exact"),
        ("assembly_1abc_empty", ["assembly", "1abc"], "tsv_exact"),
        ("fetch_rec_101m_A", ["fetch", "receptor", "101m:A"], "bytes_exact"),
        ("fetch_rec_101m_A_renum", ["fetch", "receptor", "101m:A", "--renumber"], "bytes_exact"),
        ("fetch_lig_101m_HEM", ["fetch", "ligand", "101m:HEM:A:1"], "bytes_exact"),
    ]

    results = []
    n_pass = 0
    for label, args, mode in cases:
        rc_u, out_u, err_u, dt_u = run_cmd([UPSTREAM_BIN] + args)
        rc_f, out_f, err_f, dt_f = run_cmd([fast_bin, "--pack", pack_path] + args)
        ok = (rc_u == 0) and (rc_f == 0)
        detail = ""
        if not ok:
            detail = f"rc_u={rc_u} rc_f={rc_f} err_u={err_u.decode(errors='replace')[:120]} err_f={err_f.decode(errors='replace')[:120]}"
        elif mode == "bytes_exact" or mode == "tsv_exact":
            ok = out_u == out_f
            if not ok:
                lu = out_u.decode(errors="replace").splitlines()
                lf = out_f.decode(errors="replace").splitlines()
                detail = f"lines u={len(lu)} f={len(lf)}"
                for idx, (a, b) in enumerate(zip(lu, lf)):
                    if a != b:
                        detail += f" first_diff@{idx}: u={a[:80]!r} vs f={b[:80]!r}"
                        break
        elif mode == "json_exact":
            ju = json.loads(out_u.decode())
            jf = json.loads(out_f.decode())
            ok = ju == jf
            if not ok:
                detail = f"json mismatch u_len={len(ju)} f_len={len(jf)}"

        if ok:
            n_pass += 1
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {label:32s} upstream={dt_u*1e3:7.1f}ms  fast={dt_f*1e3:6.2f}ms  "
            f"speedup={dt_u/max(dt_f,1e-6):6.1f}x  {detail}",
            flush=True,
        )
        results.append({
            "case": label,
            "args": args,
            "mode": mode,
            "pass": ok,
            "upstream_ms": round(dt_u * 1e3, 3),
            "fast_ms": round(dt_f * 1e3, 3),
            "detail": detail,
        })

    return {"total": len(cases), "passed": n_pass, "cases": results}


def _perturb_pdb(pdb_text: str, seed: int, noise_a: float = 0.35) -> str:
    """Apply a known rigid rotation + translation + Gaussian noise to ATOM coords to create realistic query PDBs."""
    rng = np.random.default_rng(seed)
    # Random proper rotation via QR
    M = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(M)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    t = rng.uniform(-30.0, 30.0, size=3)

    out_lines = []
    for line in pdb_text.splitlines():
        if line.startswith("ATOM  ") and len(line) >= 54:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            p = np.array([x, y, z]) @ Q + t + rng.normal(0.0, noise_a, size=3)
            out_lines.append(f"{line[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{line[54:]}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def verify_transfer_parity(fast_bin: str, pack_path: str) -> dict:
    # 6 real PDB holo sites from BioLiP (including 4pmz, 1b3x, 1bg9, 1hfc, 1ece, 101m)
    import duckdb

    con = duckdb.connect(f"{BIOLIP_DB}/biolip.duckdb", read_only=True, config={"threads": 4})
    candidate_pdbs = ["4pmz", "1b3x", "1bg9", "1hfc", "1ece", "101m"]
    sites = []
    for p in candidate_pdbs:
        row = con.execute(
            "SELECT pdb, receptor_chain, site, ccd, ligand_chain, ligand_serial, site_residues_renum "
            "FROM rows WHERE pdb = ? AND ccd NOT IN ('rna', 'dna', 'peptide') LIMIT 1",
            [p],
        ).fetchone()
        if row:
            sites.append(row)
    br = al.BiolipBlobReader(con, STRUCTURES_DIR)
    names = []
    for pdb, rch, bs, ccd, lch, lser, _ in sites:
        names.append(f"receptor/{pdb}{rch}.pdb")
        names.append(f"ligand/{pdb}_{ccd}_{lch}_{lser}.pdb")
    br.prefetch_names(names)

    cases_out = []
    n_pass = 0
    max_rmsd_diff = 0.0

    with tempfile.TemporaryDirectory(dir="/var/tmp/ligandlift-fast") as tmp:
        tmp_p = Path(tmp)
        batch_lines = ["id\tquery\tdonor\tlig\tpairs\tqstart\ttstart\tqaln\ttaln\tsite_res\tout_pdb"]

        for idx, (pdb, rch, bs, ccd, lch, lser, s_renum) in enumerate(sites):
            rec_txt = br.read_text(f"receptor/{pdb}{rch}.pdb")
            lig_txt = br.read_text(f"ligand/{pdb}_{ccd}_{lch}_{lser}.pdb")
            assert rec_txt and lig_txt, f"Missing blob for {pdb}:{rch}:{bs}"

            # Create a realistically perturbed & rotated query PDB (with small/medium/large noise so both bb & allatom clashes are tested)
            noise = [0.40, 1.25, 0.35, 1.80, 0.45, 2.20][idx % 6]
            q_txt = _perturb_pdb(rec_txt, seed=100 + idx, noise_a=noise)
            q_path = tmp_p / f"query_{pdb}{rch}.pdb"
            q_path.write_text(q_txt)

            # Reference Python (analyze_ligands.py: unrounded kabsch + exact clash counts)
            q_struct = al.parse_pdb_chain(q_txt)
            d_struct = al.parse_pdb_chain(rec_txt)
            d_lig = al.parse_ligand_pdb(lig_txt)
            site_res = al.parse_renum(s_renum or "")
            n_res = min(len(q_struct["residues"]), len(d_struct["residues"]))
            t2q = {k: (k, "A", "A") for k in range(1, n_res + 1)}
            site_pairs = [(t, t) for _, t in site_res if t in t2q]
            ref = al.evaluate_3d_transfer(q_struct, [], d_struct, d_lig, site_pairs, t2q, shell_a=6.0)

            # Recompute unrounded Kabsch RMSD and exact clash counts directly from al.kabsch
            d_site_idx1 = [t for t, _ in site_pairs if t in d_struct["ca_by_idx1"]]
            fit_t = set(d_site_idx1)
            site_pts = np.stack([d_struct["ca_by_idx1"][t] for t in d_site_idx1])
            for ti, ca in d_struct["ca_by_idx1"].items():
                if ti not in fit_t and ti in t2q and float(np.min(np.linalg.norm(site_pts - ca, axis=1))) <= 6.0:
                    fit_t.add(ti)
            P_pts = np.stack([d_struct["ca_by_idx1"][t] for t in sorted(fit_t) if t in d_struct["ca_by_idx1"] and t in q_struct["ca_by_idx1"]])
            Q_pts = np.stack([q_struct["ca_by_idx1"][t] for t in sorted(fit_t) if t in d_struct["ca_by_idx1"] and t in q_struct["ca_by_idx1"]])
            R_ref, t_ref, ref_rmsd = al.kabsch(P_pts, Q_pts)
            lig_q_ref = d_lig @ R_ref + t_ref
            d_bb_ref = al._min_dists_fast(lig_q_ref, q_struct["bb_coords"], pad=4.0)
            d_all_ref = al._min_dists_fast(lig_q_ref, q_struct["heavy_coords"], pad=3.5)
            ref_n_lig = int(len(lig_q_ref))
            ref_bb_cnt = int(np.sum(d_bb_ref < 2.0))
            ref_all_cnt = int(np.sum(d_all_ref < 1.8))

            # Run ligandlift-fast transfer
            donor_site = f"{pdb}:{rch}:{bs}"
            out_pdb = tmp_p / f"out_{pdb}{rch}.pdb"
            rc, out, err, dt = run_cmd([
                fast_bin, "--pack", pack_path, "--format", "json", "transfer",
                "--query", str(q_path),
                "--donor-site", donor_site,
                "--structures-dir", STRUCTURES_DIR,
                "--shell", "6.0",
                "-o", str(out_pdb),
            ])
            assert rc == 0, f"transfer failed for {donor_site}: {err.decode()}"
            got = json.loads(out.decode())[0]
            rmsd_diff = abs(got["site_rmsd_A"] - ref_rmsd)
            max_rmsd_diff = max(max_rmsd_diff, rmsd_diff)
            ok = (
                rmsd_diff < 1e-4
                and got["n_fit"] == ref["n_fit_res"]
                and got["lig_n_atoms"] == ref_n_lig
                and got["bb_clash_count"] == ref_bb_cnt
                and got["allatom_clash_count"] == ref_all_cnt
                and out_pdb.is_file()
            )
            if ok:
                n_pass += 1
            print(
                f"  [{'PASS' if ok else 'FAIL'}] transfer {donor_site:12s} ({ccd:4s}) "
                f"n_fit={got['n_fit']:3d} rmsd_ref={ref_rmsd:.5f} rmsd_fast={got['site_rmsd_A']:.5f} "
                f"diff={rmsd_diff:.2e} bb_clash={got['bb_clash_count']}/{ref_bb_cnt} "
                f"all_clash={got['allatom_clash_count']}/{ref_all_cnt} ({dt*1e3:.2f}ms)",
                flush=True,
            )
            cases_out.append({
                "donor_site": donor_site,
                "ccd": ccd,
                "n_fit": got["n_fit"],
                "ref_rmsd_A": round(ref_rmsd, 6),
                "fast_rmsd_A": got["site_rmsd_A"],
                "rmsd_abs_diff_A": rmsd_diff,
                "lig_n_atoms": ref_n_lig,
                "ref_bb_clash_count": ref_bb_cnt,
                "fast_bb_clash_count": got["bb_clash_count"],
                "ref_allatom_clash_count": ref_all_cnt,
                "fast_allatom_clash_count": got["allatom_clash_count"],
                "pass": ok,
            })
            # Repeat 20x for batch throughput benchmark (120 transfers)
            for rep in range(20):
                batch_lines.append(f"{pdb}_{rep}\t{q_path}\t{donor_site}\t\t\t\t\t\t\t\t")

        # Benchmark 120 transfers: Python vs ligandlift-fast --batch (1 thread and 8 threads)
        batch_tsv = tmp_p / "batch_120.tsv"
        batch_tsv.write_text("\n".join(batch_lines) + "\n")

        # Python timing (re-evaluating 120 transfers in-process)
        t0 = time.perf_counter()
        for idx, (pdb, rch, bs, ccd, lch, lser, s_renum) in enumerate(sites):
            q_path = tmp_p / f"query_{pdb}{rch}.pdb"
            for _ in range(20):
                q_struct = al.parse_pdb_chain(q_path.read_text())
                d_struct = al.parse_pdb_chain(br.read_text(f"receptor/{pdb}{rch}.pdb"))
                d_lig = al.parse_ligand_pdb(br.read_text(f"ligand/{pdb}_{ccd}_{lch}_{lser}.pdb"))
                site_res = al.parse_renum(s_renum or "")
                n_res = min(len(q_struct["residues"]), len(d_struct["residues"]))
                t2q = {k: (k, "A", "A") for k in range(1, n_res + 1)}
                site_pairs = [(t, t) for _, t in site_res if t in t2q]
                al.evaluate_3d_transfer(q_struct, [], d_struct, d_lig, site_pairs, t2q, shell_a=6.0)
        py_transfer_s = time.perf_counter() - t0

        rc1, _, err1, rust_1t_s = run_cmd([
            fast_bin, "--pack", pack_path, "transfer", "--batch", str(batch_tsv),
            "--threads", "1", "--structures-dir", STRUCTURES_DIR,
        ])
        assert rc1 == 0, err1.decode()
        rc8, _, err8, rust_8t_s = run_cmd([
            fast_bin, "--pack", pack_path, "transfer", "--batch", str(batch_tsv),
            "--threads", "8", "--structures-dir", STRUCTURES_DIR,
        ])
        assert rc8 == 0, err8.decode()

    br.close()
    con.close()
    n_batch = len(sites) * 20
    print(
        f"  Transfer batch ({n_batch} transfers): Python={py_transfer_s:.3f}s ({n_batch/py_transfer_s:.1f}/s) | "
        f"Rust 1T={rust_1t_s:.3f}s ({n_batch/rust_1t_s:.1f}/s, {py_transfer_s/rust_1t_s:.1f}x) | "
        f"Rust 8T={rust_8t_s:.3f}s ({n_batch/rust_8t_s:.1f}/s, {py_transfer_s/rust_8t_s:.1f}x)",
        flush=True,
    )
    return {
        "total": len(sites),
        "passed": n_pass,
        "max_rmsd_abs_diff_A": max_rmsd_diff,
        "cases": cases_out,
        "batch_benchmark": {
            "n_transfers": n_batch,
            "python_s": round(py_transfer_s, 4),
            "python_per_sec": round(n_batch / py_transfer_s, 1),
            "rust_1t_s": round(rust_1t_s, 4),
            "rust_1t_per_sec": round(n_batch / rust_1t_s, 1),
            "rust_1t_speedup": round(py_transfer_s / rust_1t_s, 2),
            "rust_8t_s": round(rust_8t_s, 4),
            "rust_8t_per_sec": round(n_batch / rust_8t_s, 1),
            "rust_8t_speedup": round(py_transfer_s / rust_8t_s, 2),
        },
    }


def benchmark_queries(fast_bin: str, pack_path: str) -> dict:
    import duckdb

    con = duckdb.connect(f"{BIOLIP_DB}/biolip.duckdb", read_only=True, config={"threads": 4})
    pdbs = [r[0] for r in con.execute("SELECT DISTINCT pdb FROM rows LIMIT 40").fetchall()]
    uniprots = [r[0] for r in con.execute("SELECT value FROM keys WHERE kind='uniprot' GROUP BY value LIMIT 20").fetchall()]
    ccds = [r[0] for r in con.execute("SELECT value FROM keys WHERE kind='ccd' GROUP BY value LIMIT 20").fetchall()]
    ecs = [r[0] for r in con.execute("SELECT value FROM keys WHERE kind='ec' GROUP BY value LIMIT 10").fetchall()]
    gos = [r[0] for r in con.execute("SELECT value FROM keys WHERE kind='go' GROUP BY value LIMIT 10").fetchall()]
    con.close()

    queries: list[tuple[str, str]] = (
        [("pdb", p) for p in pdbs]
        + [("uniprot", u) for u in uniprots]
        + [("ligand", c) for c in ccds]
        + [("ec", e) for e in ecs]
        + [("go", g) for g in gos]
    )
    assert len(queries) == 100

    # 1. Single-invocation CLI latency (20 queries for upstream since each spawns python+duckdb, 100 for fast)
    sample20 = queries[:20]
    t0 = time.perf_counter()
    for cmd, val in sample20:
        rc, _, _, _ = run_cmd([UPSTREAM_BIN, cmd, val, "--limit", "50"])
        assert rc == 0
    up_cli_20_s = time.perf_counter() - t0
    up_cli_ms = (up_cli_20_s / len(sample20)) * 1e3

    t0 = time.perf_counter()
    for cmd, val in queries:
        rc, _, _, _ = run_cmd([fast_bin, "--pack", pack_path, cmd, val, "--limit", "50"])
        assert rc == 0
    fast_cli_100_s = time.perf_counter() - t0
    fast_cli_ms = (fast_cli_100_s / len(queries)) * 1e3

    # 2. In-process batch throughput (100 queries): upstream Python API vs `ligandlift-fast batch`
    _ll_tool_src = os.environ.get("LIGANDLIFT_TOOL_SRC", "")
    if _ll_tool_src:
        sys.path.insert(0, _ll_tool_src)
    from ligandlift.api import LigandLift

    db = LigandLift(BIOLIP_DB)
    t0 = time.perf_counter()
    for cmd, val in queries:
        kw = {"pdb": val} if cmd == "pdb" else (
            {"uniprot": val} if cmd == "uniprot" else (
                {"ligand": val} if cmd == "ligand" else (
                    {"ec": val} if cmd == "ec" else {"go": val}
                )
            )
        )
        db.rows(**kw)
    up_batch_100_s = time.perf_counter() - t0

    with tempfile.NamedTemporaryFile("w", dir="/var/tmp/ligandlift-fast", suffix=".tsv", delete=False) as tf:
        for cmd, val in queries:
            tf.write(f"{cmd}\t{val}\n")
        qpath = tf.name
    try:
        rc, _, err, fast_batch_100_s = run_cmd([fast_bin, "--pack", pack_path, "batch", qpath])
        assert rc == 0, err.decode()
    finally:
        os.unlink(qpath)

    print(
        f"  CLI single-query latency: upstream={up_cli_ms:.1f}ms/q | fast={fast_cli_ms:.2f}ms/q "
        f"({up_cli_ms/fast_cli_ms:.1f}x speedup)",
        flush=True,
    )
    print(
        f"  Batch 100 queries: upstream_api={up_batch_100_s*1e3:.1f}ms ({100/up_batch_100_s:.1f} q/s) | "
        f"fast_batch={fast_batch_100_s*1e3:.2f}ms ({100/fast_batch_100_s:.1f} q/s, {up_batch_100_s/fast_batch_100_s:.1f}x speedup)",
        flush=True,
    )
    return {
        "n_queries": len(queries),
        "cli_upstream_ms_per_query": round(up_cli_ms, 2),
        "cli_fast_ms_per_query": round(fast_cli_ms, 3),
        "cli_speedup": round(up_cli_ms / fast_cli_ms, 2),
        "batch_100_upstream_ms": round(up_batch_100_s * 1e3, 2),
        "batch_100_upstream_qps": round(100.0 / up_batch_100_s, 1),
        "batch_100_fast_ms": round(fast_batch_100_s * 1e3, 3),
        "batch_100_fast_qps": round(100.0 / fast_batch_100_s, 1),
        "batch_speedup": round(up_batch_100_s / fast_batch_100_s, 2),
    }


def main() -> None:
    fast_bin = sys.argv[1]
    pack_path = sys.argv[2]
    out_json = sys.argv[3] if len(sys.argv) > 3 else None

    print("=== 1. Query Parity Verification (40 cases) ===", flush=True)
    qp = verify_query_parity(fast_bin, pack_path)
    print(f"Query parity: {qp['passed']}/{qp['total']} PASSED\n", flush=True)

    print("=== 2. 3D Kabsch + Spatial-Hash Clash Transfer Parity (6 real PDBs) ===", flush=True)
    tp = verify_transfer_parity(fast_bin, pack_path)
    print(f"Transfer parity: {tp['passed']}/{tp['total']} PASSED (max RMSD diff = {tp['max_rmsd_abs_diff_A']:.2e} A)\n", flush=True)

    print("=== 3. Latency & Throughput Benchmarks (100 queries) ===", flush=True)
    bm = benchmark_queries(fast_bin, pack_path)

    summary = {"query_parity": qp, "transfer_parity": tp, "query_benchmark": bm}
    if out_json:
        Path(out_json).write_text(json.dumps(summary, indent=2) + "\n")
    if qp["passed"] != qp["total"] or tp["passed"] != tp["total"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
