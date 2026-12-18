#!/usr/bin/env python3
"""Compile a LigandLift DuckDB tool directory into a 64-byte-aligned mmap binary pack (.llpack).

Usage:
  python3 tools/export_pack.py \
      --db /path/to/ligandlift_db \
      --out ~/.cache/fastbio/ligandlift-fast/ligandlift.llpack
"""
from __future__ import annotations

import argparse
import array
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import duckdb

MAGIC = b"LLPACK01"
VERSION = 1
HEADER_SIZE = 512
NUM_SECTIONS = 16
KEY_KINDS = ("pdb", "chain", "ccd", "uniprot", "ec", "pubmed", "taxid", "go")
POLYMERS = {"rna", "dna", "peptide"}

ROW_COLS_20 = (
    "pdb", "receptor_chain", "resolution", "site", "ccd", "ligand_chain", "ligand_serial",
    "site_residues_pdb", "site_residues_renum", "catalytic_pdb", "catalytic_renum", "ec", "go",
    "affinity_manual", "affinity_moad", "affinity_pdbbind", "affinity_bindingdb",
    "uniprot", "pubmed", "ligand_resseq",
)
LIGAND_COLUMNS = ("ccd", "formula", "inchi", "inchikey", "smiles", "name", "chembl", "drugbank", "zinc")


def pad64(n: int) -> int:
    return (64 - (n % 64)) % 64


def write_section(fh, data: bytes | bytearray | memoryview) -> tuple[int, int]:
    pos = fh.tell()
    assert pos % 64 == 0, f"unaligned section offset {pos}"
    mv = memoryview(data).cast("B")
    fh.write(mv)
    length = mv.nbytes
    pad = pad64(length)
    if pad:
        fh.write(b"\x00" * pad)
    return pos, length


def export_pack(db_dir: Path, out_path: Path, threads: int = 4, zlib_level: int = 3) -> None:
    t0 = time.time()
    db_file = db_dir / "biolip.duckdb"
    if not db_file.is_file():
        raise FileNotFoundError(f"DuckDB not found: {db_file}")

    con = duckdb.connect(str(db_file), read_only=True, config={"threads": threads})

    # 1. Load metals
    metals = {r[0] for r in con.execute("SELECT ccd FROM metal").fetchall()}
    print(f"[{time.time()-t0:6.1f}s] Loaded {len(metals)} metals", flush=True)

    # 2. Load GO-indexed row_nos for has_go flag (used by `go 0`)
    has_go_rows = {r[0] for r in con.execute("SELECT DISTINCT row_no FROM keys WHERE kind = 'go'").fetchall()}
    print(f"[{time.time()-t0:6.1f}s] Loaded {len(has_go_rows)} rows with GO annotations", flush=True)

    # 3. Load ligands & smiles_programs
    lig_rows = con.execute(
        f"SELECT {', '.join(LIGAND_COLUMNS)}, extra_ids FROM ligand ORDER BY ccd"
    ).fetchall()
    lig_rows.sort(key=lambda r: (r[0] or "").encode("utf-8"))
    ccd_to_lig_id: dict[str, int] = {}
    smiles_by_ccd: dict[str, list[tuple[str, str]]] = {}
    for ccd, smi, prog in con.execute("SELECT ccd, smiles, program FROM smiles ORDER BY ccd, line_no").fetchall():
        smiles_by_ccd.setdefault(ccd, []).append((smi or "", prog or ""))

    ccd_counts = dict(
        con.execute("SELECT value, count(*) FROM keys WHERE kind = 'ccd' GROUP BY value").fetchall()
    )

    lig_meta = bytearray()
    lig_text = bytearray()
    smi_progs = bytearray()
    smi_text = bytearray()
    n_smi_total = 0

    for idx, r in enumerate(lig_rows):
        ccd = r[0] or ""
        ccd_to_lig_id[ccd] = idx
        ccd_b = ccd.encode("utf-8")
        fields9 = [("" if x is None else str(x)) for x in r[:9]]
        extra = [str(x) for x in (r[9] or []) if x is not None]
        rec_str = "\t".join(fields9)
        if extra:
            rec_str += "\x1f" + "\x1f".join(extra)
        rec_b = rec_str.encode("utf-8")

        rec_off = len(lig_text)
        ccd_off = rec_off  # ccd is the first field of rec_b!
        lig_text.extend(rec_b)

        sp_start = n_smi_total
        sp_list = smiles_by_ccd.get(ccd, ())
        for smi, prog in sp_list:
            sb = smi.encode("utf-8")
            pb = prog.encode("utf-8")
            s_off = len(smi_text)
            smi_text.extend(sb)
            p_off = len(smi_text)
            smi_text.extend(pb)
            smi_progs.extend(struct.pack("<IIHH", s_off, p_off, len(sb), len(pb)))
            n_smi_total += 1
        sp_count = len(sp_list)

        flags = 1 if ccd in metals else 0
        biolip_cnt = int(ccd_counts.get(ccd, 0))
        lig_meta.extend(
            struct.pack(
                "<IHHIIIIII",
                ccd_off, len(ccd_b), flags,
                rec_off, len(rec_b),
                sp_start, sp_count,
                biolip_cnt, 0,
            )
        )
    print(
        f"[{time.time()-t0:6.1f}s] Packed {len(lig_rows)} ligands ({len(lig_text)/1e6:.1f} MB) "
        f"& {n_smi_total} smiles_progs ({len(smi_text)/1e6:.1f} MB)",
        flush=True,
    )

    # 4. Load rows (ordered by row_no, 1..N)
    row_meta = bytearray()
    row_text = bytearray()
    seq_to_id: dict[str, int] = {}
    seq_offsets = array.array("I", [0])
    seq_pool = bytearray()

    cols_sql = ", ".join(ROW_COLS_20)
    cur = con.execute(f"SELECT row_no, {cols_sql}, sequence, nr FROM rows ORDER BY row_no")
    n_rows = 0
    while batch := cur.fetchmany(50_000):
        for r in batch:
            row_no = r[0]
            assert row_no == n_rows + 1, f"Non-dense row_no: expected {n_rows+1}, got {row_no}"
            line20 = "\t".join("" if x is None else str(x) for x in r[1:21]).encode("utf-8")
            seq = r[21] or ""
            nr = bool(r[22])
            ccd = r[5] or ""
            ec = r[12] or ""

            seq_id = seq_to_id.get(seq)
            if seq_id is None:
                seq_id = len(seq_to_id)
                seq_to_id[seq] = seq_id
                seq_pool.extend(seq.encode("utf-8"))
                seq_offsets.append(len(seq_pool))

            flags = 0
            if nr:
                flags |= 1 << 0
            if row_no in has_go_rows:
                flags |= 1 << 1
            if ec != "":
                flags |= 1 << 2
            if ccd in metals:
                flags |= 1 << 3
            if ccd in POLYMERS:
                flags |= 1 << 4

            t_off = len(row_text)
            t_len = len(line20)
            assert t_len <= 65535, f"row_text too long: {t_len}"
            row_text.extend(line20)
            ccd_id = ccd_to_lig_id.get(ccd, 0xFFFFFFFF)
            row_meta.extend(struct.pack("<IHHII", t_off, t_len, flags, seq_id, ccd_id))
            n_rows += 1

    print(
        f"[{time.time()-t0:6.1f}s] Packed {n_rows} rows ({len(row_text)/1e6:.1f} MB text, "
        f"{len(seq_to_id)} unique seqs / {len(seq_pool)/1e6:.1f} MB)",
        flush=True,
    )
    del seq_to_id
    del has_go_rows

    # 5. Build inverted indexes for all 8 key kinds
    key_dir = bytearray()
    key_entries = bytearray()
    key_strings = bytearray()
    key_postings = array.array("I")
    total_entries = 0

    for kind in KEY_KINDS:
        entry_start = total_entries
        # Fetch grouped by value, sorted by UTF-8 byte order (DuckDB VARCHAR ORDER BY is bytewise UTF-8)
        cur = con.execute(
            "SELECT value, list(row_no - 1 ORDER BY row_no) FROM keys WHERE kind = ? GROUP BY value ORDER BY value",
            [kind],
        )
        # Ensure strict Python bytes lexicographical sort (exact match with Rust &[u8]::cmp)
        pairs: list[tuple[bytes, list[int]]] = []
        while batch := cur.fetchmany(50_000):
            for val, rnos in batch:
                pairs.append((val.encode("utf-8"), rnos))
        pairs.sort(key=lambda x: x[0])

        for vb, rnos in pairs:
            s_off = len(key_strings)
            key_strings.extend(vb)
            p_off = len(key_postings)
            key_postings.extend(rnos)
            key_entries.extend(struct.pack("<IHHII", s_off, len(vb), 0, p_off, len(rnos)))
            total_entries += 1

        entry_count = total_entries - entry_start
        key_dir.extend(struct.pack("<IIQ", entry_start, entry_count, 0))
        print(
            f"[{time.time()-t0:6.1f}s] Indexed kind={kind:8s}: {entry_count:8d} keys, "
            f"total_postings={len(key_postings):10d}",
            flush=True,
        )
        del pairs

    # 6. Build assembly_sites per-PDB zlib blocks
    asm_index = bytearray()
    asm_data = bytearray()
    has_asm = con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'assembly_sites'"
    ).fetchone()[0]
    n_asm_pdbs = 0
    if has_asm:
        cur = con.execute("SELECT * FROM assembly_sites ORDER BY pdb")
        asm_cols = [d[0] for d in cur.description]
        cur_pdb = None
        prev_pdb_b = b""
        cur_rows = []

        def flush_pdb(pdb_id: str, rows_list: list) -> None:
            nonlocal n_asm_pdbs, prev_pdb_b
            pb = pdb_id.encode("ascii")
            assert len(pb) == 4, f"Unexpected assembly pdb len: {pdb_id!r}"
            assert pb > prev_pdb_b, f"Assembly PDBs not strictly sorted: {pb!r} <= {prev_pdb_b!r}"
            prev_pdb_b = pb
            tsv = "\n".join("\t".join("" if v is None else str(v) for v in r) for r in rows_list) + "\n"
            tsv_b = tsv.encode("utf-8")
            js_b = (json.dumps([dict(zip(asm_cols, r)) for r in rows_list], indent=1, default=str) + "\n").encode("utf-8")
            payload = struct.pack("<I", len(tsv_b)) + tsv_b + js_b
            comp = zlib.compress(payload, zlib_level)
            c_off = len(asm_data)
            asm_data.extend(comp)
            asm_index.extend(struct.pack("<4sIQ", pb, len(comp), c_off))
            n_asm_pdbs += 1

        while batch := cur.fetchmany(20_000):
            for r in batch:
                p = r[0]
                if p != cur_pdb:
                    if cur_pdb is not None:
                        flush_pdb(cur_pdb, cur_rows)
                    cur_pdb = p
                    cur_rows = [r]
                else:
                    cur_rows.append(r)
        if cur_pdb is not None:
            flush_pdb(cur_pdb, cur_rows)
    print(
        f"[{time.time()-t0:6.1f}s] Packed {n_asm_pdbs} assembly PDBs ({len(asm_data)/1e6:.1f} MB zlib)",
        flush=True,
    )

    # 7. Build structure index (sorted by name)
    struct_rows = con.execute('SELECT name, key, "offset", length, size FROM structure ORDER BY name').fetchall()
    struct_pairs = [(r[0].encode("utf-8"), r[1].encode("ascii"), int(r[2]), int(r[3]), int(r[4])) for r in struct_rows]
    struct_pairs.sort(key=lambda x: x[0])
    struct_index = bytearray()
    struct_names = bytearray()
    for nb, kb, off, length, size in struct_pairs:
        assert len(kb) == 2, f"Unexpected structure key: {kb!r}"
        n_off = len(struct_names)
        struct_names.extend(nb)
        struct_index.extend(struct.pack("<IH2sQII", n_off, len(nb), kb, off, length, size))
    n_structures = len(struct_pairs)
    print(
        f"[{time.time()-t0:6.1f}s] Packed {n_structures} structure entries ({len(struct_index)/1e6:.1f} MB)",
        flush=True,
    )
    del struct_rows, struct_pairs
    con.close()

    # 8. Write 64-byte-aligned binary pack atomically
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    sections_data = [
        row_meta,                     # 0: SEC_ROW_META
        row_text,                     # 1: SEC_ROW_TEXT
        memoryview(seq_offsets),      # 2: SEC_SEQ_OFFSETS
        seq_pool,                     # 3: SEC_SEQ_POOL
        key_dir,                      # 4: SEC_KEY_DIR
        key_entries,                  # 5: SEC_KEY_ENTRIES
        key_strings,                  # 6: SEC_KEY_STRINGS
        memoryview(key_postings),     # 7: SEC_KEY_POSTINGS
        lig_meta,                     # 8: SEC_LIGAND_META
        lig_text,                     # 9: SEC_LIGAND_TEXT
        smi_progs,                    # 10: SEC_SMILES_PROGS
        smi_text,                     # 11: SEC_SMILES_TEXT
        asm_index,                    # 12: SEC_ASM_INDEX
        asm_data,                     # 13: SEC_ASM_DATA
        struct_index,                 # 14: SEC_STRUCT_INDEX
        struct_names,                 # 15: SEC_STRUCT_NAMES
    ]
    assert len(sections_data) == NUM_SECTIONS

    with open(tmp_path, "wb") as fh:
        fh.write(b"\x00" * HEADER_SIZE)
        sec_descs: list[tuple[int, int]] = []
        for sdata in sections_data:
            sec_descs.append(write_section(fh, sdata))
        total_size = fh.tell()

        # Write header
        hdr = bytearray(HEADER_SIZE)
        struct.pack_into(
            "<8sIIIIIIII",
            hdr,
            0,
            MAGIC,
            VERSION,
            NUM_SECTIONS,
            n_rows,
            len(seq_offsets) - 1,
            len(lig_rows),
            n_smi_total,
            n_asm_pdbs,
            n_structures,
        )
        for i, (off, length) in enumerate(sec_descs):
            struct.pack_into("<QQ", hdr, 64 + i * 16, off, length)
        fh.seek(0)
        fh.write(hdr)

    os.replace(tmp_path, out_path)
    print(
        f"[{time.time()-t0:6.1f}s] Wrote {out_path} ({total_size/1e6:.2f} MB, {NUM_SECTIONS} sections, 64B-aligned)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--db",
        type=Path,
        required=True,
        help="LigandLift tool dir containing biolip.duckdb",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output .llpack path")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--zlib-level", type=int, default=3)
    args = ap.parse_args()
    export_pack(args.db, args.out, args.threads, args.zlib_level)


if __name__ == "__main__":
    main()
