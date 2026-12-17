#!/usr/bin/env python3
"""Strict hit-for-hit and column-for-column parity checker between reference EnzyMM and enzymm-fast."""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def load_tsv(path: Path) -> Tuple[List[str], Dict[Tuple[str, str, str, str, str, str], dict]]:
    header: List[str] = []
    rows: Dict[Tuple[str, str, str, str, str, str], dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            header = line.rstrip("\n").split("\t")
            break
        if not header:
            return header, rows
        reader = csv.DictReader(f, fieldnames=header, delimiter="\t")
        for row in reader:
            # Unique match key: (query_id, template_mcsa_id, template_pdb_id, cluster_id, cluster_member, template_dimension)
            key = (
                row["query_id"],
                row["template_mcsa_id"],
                row["template_pdb_id"],
                row["template_cluster_id"],
                row["template_cluster_member"],
                row["template_dimension"],
            )
            if key in rows:
                # Disambiguate rare duplicate keys with matched_residues
                key = (*key[:-1], key[-1] + ":" + row["matched_residues"])
            rows[key] = row
    return header, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--rmsd-tol", type=float, default=1e-4)
    ap.add_argument("--orient-tol", type=float, default=5e-4)
    ap.add_argument("--loge-tol", type=float, default=2e-4)
    args = ap.parse_args()

    ref_hdr, ref_rows = load_tsv(args.ref)
    cand_hdr, cand_rows = load_tsv(args.cand)

    if ref_hdr != cand_hdr:
        print(f"HEADER MISMATCH:\n  ref : {ref_hdr}\n  cand: {cand_hdr}")
        return 1

    ref_keys = set(ref_rows.keys())
    cand_keys = set(cand_rows.keys())
    missing = sorted(ref_keys - cand_keys)
    extra = sorted(cand_keys - ref_keys)

    print(f"Reference matches : {len(ref_rows)}")
    print(f"Candidate matches : {len(cand_rows)}")
    print(f"Missing in cand   : {len(missing)}")
    print(f"Extra in cand     : {len(extra)}")

    for k in missing[:10]:
        r = ref_rows[k]
        print(
            f"  MISSING {k}: rmsd={r['rmsd']} orient={r['orientation']} res={r['matched_residues']} pred={r['predicted_correct']}"
        )
    for k in extra[:10]:
        r = cand_rows[k]
        print(
            f"  EXTRA   {k}: rmsd={r['rmsd']} orient={r['orientation']} res={r['matched_residues']} pred={r['predicted_correct']}"
        )

    exact_cols = [
        "query_id",
        "pairwise_distance",
        "template_pdb_id",
        "template_cluster_id",
        "template_cluster_member",
        "template_cluster_size",
        "template_effective_size",
        "template_dimension",
        "template_mcsa_id",
        "template_uniprot_id",
        "template_ec",
        "template_cath",
        "template_multimeric",
        "query_multimeric",
        "query_atom_count",
        "query_residue_count",
        "preserved_order",
        "completeness",
        "predicted_correct",
        "matched_residues",
        "number_of_mutated_residues",
        "number_of_side_chain_residues_(template,reference)",
        "number_of_metal_ligands_(template,reference)",
        "number_of_ptm_residues_(template, reference)",
        "total_reference_residues",
    ]

    max_rmsd_diff = 0.0
    max_loge_diff = 0.0
    max_orient_diff = 0.0
    col_mismatches = 0

    for k in sorted(ref_keys & cand_keys):
        rr = ref_rows[k]
        cr = cand_rows[k]
        # Compare template_pdb_chains as a set (Python set ordering is nondeterministic)
        if set(rr["template_pdb_chains"].split(",")) != set(cr["template_pdb_chains"].split(",")):
            col_mismatches += 1
            if col_mismatches <= 10:
                print(f"  CHAINS MISMATCH {k}: ref={rr['template_pdb_chains']} cand={cr['template_pdb_chains']}")
        for col in exact_cols:
            if rr[col] != cr[col]:
                col_mismatches += 1
                if col_mismatches <= 15:
                    print(f"  COL MISMATCH {k} [{col}]: ref={rr[col]!r} cand={cr[col]!r}")
        dr = abs(float(rr["rmsd"]) - float(cr["rmsd"]))
        dl = abs(float(rr["log_evalue"]) - float(cr["log_evalue"]))
        do = abs(float(rr["orientation"]) - float(cr["orientation"]))
        max_rmsd_diff = max(max_rmsd_diff, dr)
        max_loge_diff = max(max_loge_diff, dl)
        max_orient_diff = max(max_orient_diff, do)
        if dr > args.rmsd_tol or dl > args.loge_tol or do > args.orient_tol:
            col_mismatches += 1
            if col_mismatches <= 15:
                print(f"  FLOAT DIFF {k}: d_rmsd={dr:.6g} d_loge={dl:.6g} d_orient={do:.6g}")

    print(f"Max |d_rmsd|      : {max_rmsd_diff:.6e}")
    print(f"Max |d_log_evalue|: {max_loge_diff:.6e}")
    print(f"Max |d_orient|    : {max_orient_diff:.6e}")
    print(f"Column mismatches : {col_mismatches}")

    ok = (
        len(missing) == 0
        and len(extra) == 0
        and col_mismatches == 0
        and max_rmsd_diff <= args.rmsd_tol
        and max_loge_diff <= args.loge_tol
        and max_orient_diff <= args.orient_tol
    )
    print("PARITY:", "PASS (100.00% EXACT)" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
