"""Deterministic, artificial file formats. No downloads or user data."""
import random
from pathlib import Path


def fixture(name, cwd, seed):
    rng = random.Random(seed)

    def write(path, lines):
        with (Path(cwd) / path).open("w") as f:
            f.writelines(lines)

    def letters(n):
        return "".join(rng.choices("ACGT", k=n))

    def case(command, outputs="", setup=()):
        return [s.split() for s in setup], command.split(), outputs.split()

    if name == "ufasta":
        write("sizes.fa", (f">id{i}\n{'X' * (i % 79 + 1)}\n" for i in range(300_000 + seed)))
        return case("sizes -i sizes.fa")
    if name == "mummer":
        write("in.delta", ["a b\nNUCMER\n"] + [
            f">r{i} q{i} 100000 100000\n{j} {j+70} {j} {j+70} 0 0 0\n0\n"
            for i in range(35_000) for j in [rng.randrange(1, 90000)]])
        return case("delta-filter in.delta")
    if name == "gffread":
        write("in.gtf", (
            f'chr1\tsim\texon\t{i*101+1}\t{i*101+80}\t.\t+\t.\tgene_id "g{i}"; transcript_id "t{i}";\n'
            for i in range(20_000 + seed)))
        return case("in.gtf -T -o out.gtf", "out.gtf")
    if name == "blastmask":
        write("in.fa", (f">r{i}\n{'A' * rng.randrange(42, 100)}\n" for i in range(6000)))
        return case("--program dustmasker -in in.fa -out out.txt -t 1", "out.txt")
    if name == "windowmasker":
        sample = letters(200_000)
        write("in.fa", (f">r{i}\n{sample[i:i+100]}{'A' * 140}\n" for i in range(0, 199000, 100)))
        return case("-ustat hist -in in.fa -out out.txt -t 1", "out.txt",
                    ["-mk_counts -in in.fa -out hist -sformat ascii -t 1"])
    if name == "kaiju":
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        rows = ["".join(rng.choices(alphabet, k=50)) for _ in range(256)]
        write("dict.fa", (f">x{i}\n{x}\n" for i, x in enumerate(rows)))
        write("in.fa", (f">q{i}\n{rows[i % 256]}\n" for i in range(4000)))
        return case("kaijup -a mem -f db.fmi -i in.fa -z 1 -o out.txt", "out.txt",
                    [f"mkbwt -n 1 -a {alphabet} -o db dict.fa", "mkfmi db"])
    if name == "sga":
        raw = letters(320_100)
        write("in.fa", (f">r{i}\n{raw[i:i+80]}\n" for i in range(0, 320000, 40)))
        return case("overlap -m 40 -t 1 in.fa", "in.asqg.gz")
    if name in {"snap", "bowtie2", "trimmomatic"}:
        raw = letters(100_000)
        write("ref.fa", [f">r\n{raw}\n"])
        n = {"snap": 12000, "bowtie2": 2000, "trimmomatic": 90000}[name]
        write("in.fq", (f"@q{i}\n{raw[j:j+75]}\n+\n{'I' * 75}\n"
                        for i in range(n) for j in [rng.randrange(99900)]))
        if name == "snap":
            return case("single idx in.fq -o out.sam -t 1", "out.sam", ["index ref.fa idx -t 1"])
        if name == "bowtie2":
            return case("-p 1 -x idx -U in.fq -S out.sam", "out.sam", ["build ref.fa idx"])
        return case("SE -threads 1 -phred33 -trimlog log.txt in.fq out.fq MINLEN:1",
                    "out.fq log.txt")
    raise ValueError(name)
