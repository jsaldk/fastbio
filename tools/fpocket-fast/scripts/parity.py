#!/usr/bin/env python3
"""Compare fpocket-fast output directories against reference fpocket output.

usage: parity.py <ref_root> <new_root> [--json out.json]

Each root contains one sub-directory per structure ID holding `<ID>_out/`.
Reports, per structure and in aggregate:
  * pocket count equality
  * top pocket: residue-set Jaccard, |score diff|, |drug score diff|
  * exact match of every _info.txt field except the Monte-Carlo volume
  * relative volume difference of matched pockets (MC noise)
"""
import json
import os
import re
import sys


def parse_info(path):
    pockets = []
    cur = None
    if not os.path.exists(path):
        return None
    for line in open(path):
        m = re.match(r"Pocket (\d+) :", line)
        if m:
            cur = {}
            pockets.append(cur)
            continue
        if cur is not None and ":" in line:
            k, v = line.split(":", 1)
            cur[k.strip()] = v.strip()
    return pockets


def pocket_residues(path):
    res = set()
    if not os.path.exists(path):
        return res
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            res.add((line[21], line[22:26].strip(), line[17:20].strip()))
    return res


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def compare(ref_dir, new_dir, sid):
    r = {"id": sid}
    ri = parse_info(os.path.join(ref_dir, f"{sid}_out", f"{sid}_info.txt"))
    ni = parse_info(os.path.join(new_dir, f"{sid}_out", f"{sid}_info.txt"))
    if ri is None or ni is None:
        r["error"] = "missing info"
        return r
    r["n_ref"] = len(ri)
    r["n_new"] = len(ni)
    if not ri or not ni:
        r["top_jaccard"] = 1.0 if len(ri) == len(ni) else 0.0
        return r
    rr = pocket_residues(os.path.join(ref_dir, f"{sid}_out", "pockets", "pocket1_atm.pdb"))
    nr = pocket_residues(os.path.join(new_dir, f"{sid}_out", "pockets", "pocket1_atm.pdb"))
    r["top_jaccard"] = jaccard(rr, nr)
    r["top_score_ref"] = float(ri[0]["Score"])
    r["top_score_new"] = float(ni[0]["Score"])
    r["top_drug_ref"] = float(ri[0]["Druggability Score"])
    r["top_drug_new"] = float(ni[0]["Druggability Score"])
    # field-exact comparison of rank-aligned pockets, volume excluded
    n = min(len(ri), len(ni))
    exact = 0
    vol = []
    for a, b in zip(ri[:n], ni[:n]):
        ka = {k: v for k, v in a.items() if k != "Volume"}
        kb = {k: v for k, v in b.items() if k != "Volume"}
        if ka == kb:
            exact += 1
            va, vb = float(a["Volume"]), float(b["Volume"])
            if va > 0:
                vol.append(abs(va - vb) / va)
    r["exact_pockets"] = exact
    r["vol_rel_mean"] = sum(vol) / len(vol) if vol else 0.0
    # best-match residue overlap for top-5 reference pockets
    ref_sets = [pocket_residues(os.path.join(ref_dir, f"{sid}_out", "pockets", f"pocket{i+1}_atm.pdb")) for i in range(min(5, len(ri)))]
    new_sets = [pocket_residues(os.path.join(new_dir, f"{sid}_out", "pockets", f"pocket{i+1}_atm.pdb")) for i in range(min(len(ni), 40))]
    r["top5_best_jaccard"] = [max((jaccard(s, t) for t in new_sets), default=0.0) for s in ref_sets]
    return r


def main():
    ref, new = sys.argv[1], sys.argv[2]
    out_json = None
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]
    ids = sorted(d for d in os.listdir(ref) if os.path.isdir(os.path.join(ref, d)))
    rows = [compare(os.path.join(ref, i), os.path.join(new, i), i) for i in ids]
    ok = [r for r in rows if "error" not in r]
    n = len(ok)
    same_count = sum(r["n_ref"] == r["n_new"] for r in ok)
    top_same = sum(r.get("top_jaccard", 0) >= 0.999 for r in ok)
    top_70 = sum(r.get("top_jaccard", 0) >= 0.7 for r in ok)
    tot_pk = sum(min(r["n_ref"], r["n_new"]) for r in ok)
    tot_exact = sum(r.get("exact_pockets", 0) for r in ok)
    sd = [abs(r["top_score_ref"] - r["top_score_new"]) for r in ok if "top_score_ref" in r]
    dd = [abs(r["top_drug_ref"] - r["top_drug_new"]) for r in ok if "top_drug_ref" in r]
    t5 = [j for r in ok for j in r.get("top5_best_jaccard", [])]
    vr = [r["vol_rel_mean"] for r in ok if r.get("exact_pockets")]
    summary = {
        "structures": len(rows),
        "compared": n,
        "errors": [r["id"] for r in rows if "error" in r],
        "pocket_count_equal": same_count,
        "top_pocket_identical_residues": top_same,
        "top_pocket_jaccard_ge_0.7": top_70,
        "rank_aligned_pockets_exact_ex_volume": f"{tot_exact}/{tot_pk}",
        "top_score_absdiff_max": max(sd) if sd else 0.0,
        "top_score_absdiff_mean": sum(sd) / len(sd) if sd else 0.0,
        "top_drug_absdiff_max": max(dd) if dd else 0.0,
        "top_drug_absdiff_mean": sum(dd) / len(dd) if dd else 0.0,
        "top5_ref_pockets_best_jaccard_mean": sum(t5) / len(t5) if t5 else 0.0,
        "mc_volume_rel_diff_mean": sum(vr) / len(vr) if vr else 0.0,
    }
    print(json.dumps(summary, indent=1))
    worst = sorted(ok, key=lambda r: r.get("top_jaccard", 0))[:8]
    for r in worst:
        print(r["id"], "n", r["n_ref"], r["n_new"], "topJ %.3f" % r.get("top_jaccard", 0), "exact", r.get("exact_pockets"))
    if out_json:
        json.dump({"summary": summary, "rows": rows}, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
