#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Drop-in accelerated wrapper for GEMME (`gemme.py`), preserving exact upstream
CLI syntax while executing the prediction stage (`computePred.R` + `pred.R`)
through the native pure-Rust + SIMD `gemme-fast` binary.
"""

from __future__ import print_function
import argparse
import os
import re
import shutil
import subprocess
import sys


AA_THREE = {
    "C": "CYS", "D": "ASP", "S": "SER", "Q": "GLN", "K": "LYS",
    "I": "ILE", "P": "PRO", "T": "THR", "F": "PHE", "N": "ASN",
    "G": "GLY", "H": "HIS", "L": "LEU", "R": "ARG", "W": "TRP",
    "A": "ALA", "V": "VAL", "E": "GLU", "Y": "TYR", "M": "MET",
}


def find_gemme_fast_bin():
    env_bin = os.environ.get("GEMME_FAST_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "gemme-fast"),
        os.path.join(here, "bin", "gemme-fast"),
        os.path.join(os.path.dirname(here), "gemme-fast"),
        shutil.which("gemme-fast") or "",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError(
        "gemme-fast binary not found; set GEMME_FAST_BIN or add gemme-fast to PATH"
    )


def extract_query_seq(filename):
    with open(filename, "r") as fh:
        lines = fh.readlines()
    if not lines or not lines[0].startswith(">"):
        raise ValueError("bad FASTA format: " + filename)
    prot = re.compile(r"[^A-Z0-9a-z]").split(lines[0][1:])[0]
    seq_parts = []
    i = 1
    with open(prot + ".fasta", "w") as fout:
        fout.write(">" + prot + "\n")
        while i < len(lines) and not lines[i].startswith(">"):
            seq_parts.append(lines[i].strip().strip(".").strip("-"))
            fout.write(lines[i])
            i += 1
    return prot, "".join(seq_parts), i - 1


def create_dummy_pdb(prot, seq):
    with open(prot + ".pdb", "w") as fout:
        for idx, aa in enumerate(seq, start=1):
            res3 = AA_THREE[aa.upper()]
            fout.write(
                "ATOM%7d  CA  %s A%4d      43.524  70.381  46.465  1.00   0.0\n"
                % (idx, res3, idx)
            )


def launch_jet(prot, ret_met, b_file, f_file, n_iter, n_seqs, nl):
    gemme_path = os.environ.get("GEMME_PATH", "")
    jet_path = os.environ.get("JET_PATH", "")
    if not jet_path:
        raise RuntimeError(
            "JET_PATH is not set and --jet-res was not provided; "
            "either pass --jet-res <prot>_jet.res or set JET_PATH and GEMME_PATH"
        )
    if gemme_path and os.path.isfile(os.path.join(gemme_path, "default.conf")):
        shutil.copy(os.path.join(gemme_path, "default.conf"), "default.conf")
    if ret_met == "input":
        if b_file:
            shutil.copy(b_file, prot + "_A.psiblast")
            jet_args = [
                "java", "-Xmx1000m",
                "-cp", "{0}:{0}/jet/extLibs/vecmath.jar".format(jet_path),
                "jet.JET", "-c", "default.conf",
                "-i", prot + ".pdb", "-o", os.getcwd(),
                "-p", "J", "-r", "input",
                "-b", prot + "_A.psiblast", "-d", "chain", "-n", str(n_iter),
            ]
        else:
            if os.path.isfile("default.conf"):
                with open("default.conf", "r") as fh:
                    cfg = fh.read().replace("results\t\t5000", "results\t\t" + str(n_seqs))
                with open("default.conf", "w") as fh:
                    fh.write(cfg)
            max_records = int(n_seqs) + 1
            rec_count = 0
            with open(f_file, "r") as fin, open(prot + "_A.fasta", "w") as fout:
                for ln in fin:
                    if ln.startswith(">"):
                        rec_count += 1
                        if rec_count > max_records:
                            break
                    fout.write(ln)
            jet_args = [
                "java", "-Xmx1000m",
                "-cp", "{0}:{0}/jet/extLibs/vecmath.jar".format(jet_path),
                "jet.JET", "-c", "default.conf",
                "-i", prot + ".pdb", "-o", os.getcwd(),
                "-p", "J", "-r", "input",
                "-f", prot + "_A.fasta", "-d", "chain", "-n", str(n_iter),
            ]
    else:
        jet_args = [
            "java", "-Xmx1000m",
            "-cp", "{0}:{0}/jet/extLibs/vecmath.jar".format(jet_path),
            "jet.JET", "-c", "default.conf",
            "-i", prot + ".pdb", "-o", os.getcwd(),
            "-p", "J", "-r", ret_met, "-d", "chain", "-n", str(n_iter),
        ]
    with open(prot + ".out", "w") as out_fh:
        rc = subprocess.call(jet_args, stdout=out_fh)
    nested = os.path.join(prot, prot + "_jet.res")
    if os.path.isfile(nested):
        os.rename(nested, prot + "_jet.res")
    return rc


def clean_temp(prot, b_file, f_file):
    if b_file and b_file != prot + "_A.psiblast" and os.path.isfile(prot + "_A.psiblast"):
        os.remove(prot + "_A.psiblast")
    if f_file and f_file != prot + "_A.fasta" and os.path.isfile(prot + "_A.fasta"):
        os.remove(prot + "_A.fasta")
    if os.path.isfile(prot + ".pdb"):
        os.remove(prot + ".pdb")
    if os.path.isdir(prot):
        shutil.rmtree(prot, ignore_errors=True)


def check_argument_groups(parser, arg_dict, group, arguments):
    c = sum(1 for a in arguments if arg_dict[a.replace("-", "")] != "")
    g = group.replace("-", "")
    if arg_dict[g] == "input":
        if c != 1:
            parser.error("gemme requires %s if %s is set to input." % (arguments, group))
    else:
        if c > 0:
            parser.error("gemme requires %s to be set to input if %s is used." % (group, arguments))


def parse_args():
    parser = argparse.ArgumentParser(
        prog="gemme",
        description="GEMME (Global Epistasis Model for predicting Mutational Effects) — gemme-fast drop-in wrapper",
    )
    parser.add_argument("input", metavar="aliFile", type=str, help="input alignment file in FASTA format")
    parser.add_argument("-m", "--mutations", default="", help="mutations file")
    parser.add_argument("-n", "--nIter", default="2", help="JET iterations")
    parser.add_argument("-N", "--NSeqs", default="20000", help="max sequences for JET")
    parser.add_argument("-r", "--retrievingMethod", default="local", help="input, local, or server")
    parser.add_argument("-b", "--blastFile", default="", help="psiblast file")
    parser.add_argument("-f", "--fastaFile", default="", help="fasta file")
    parser.add_argument("--jet-res", default="", help="precomputed <prot>_jet.res (skips Java JET)")
    parser.add_argument("-t", "--threads", type=int, default=0, help="worker threads for gemme-fast")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="gemme-fast compute device (results are identical on all devices)")
    args = parser.parse_args()
    if not args.jet_res:
        check_argument_groups(parser, vars(args), "--retrievingMethod", ["--blastFile", "--fastaFile"])
    return args


def main():
    args = parse_args()
    gemme_bin = find_gemme_fast_bin()
    prot, seq, nl = extract_query_seq(args.input)
    print("query protein: " + prot)

    if args.jet_res:
        jet_res = args.jet_res
    else:
        create_dummy_pdb(prot, seq)
        print("computing conservation levels...")
        rc = launch_jet(prot, args.retrievingMethod, args.blastFile, args.fastaFile, args.nIter, args.NSeqs, nl)
        if rc != 0:
            sys.exit(rc)
        print("done")
        jet_res = prot + "_jet.res"

    cmd = [gemme_bin, "--ali", args.input, "--jet-res", jet_res, "--prot", prot]
    if args.mutations:
        cmd += ["-m", args.mutations]
    if args.threads > 0:
        cmd += ["-t", str(args.threads)]
    if args.device != "auto":
        cmd += ["--device", args.device]
    subprocess.check_call(cmd)

    if not args.jet_res:
        clean_temp(prot, args.blastFile, args.fastaFile)


if __name__ == "__main__":
    main()
