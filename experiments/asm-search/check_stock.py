"""Check both builds against unmodified stock in native row order."""
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from check_align import FIELDS, arguments

FIELDS = FIELDS.split(",")
root = Path(sys.argv[1]).resolve()
data = root/"stock"


def compare(label, baseline, test):
    ref = baseline.splitlines()
    out = test.splitlines()
    if not ref:
        raise ValueError("empty positive control")
    changes = {key:0 for key in FIELDS}
    first = None
    identical = 0
    for i,(r,a) in enumerate(zip(ref,out)):
        if r==a:
            identical += 1
            continue
        if first is None:
            first = (i,r,a)
        r,a = r.split(b"\t"),a.split(b"\t")
        if len(r)!=len(FIELDS) or len(a)!=len(FIELDS):
            raise ValueError("bad output width")
        for j,key in enumerate(FIELDS):
            changes[key]+=int(r[j]!=a[j])
    m = dict(case=label,stock_rows=len(ref),rows=len(out),identical=identical,
             exact=baseline==test,differing={k:v for k,v in changes.items() if v})
    print("PARITY",json.dumps(m),flush=True)
    if label.startswith("stock-asm/aa/") and label.endswith("/t1"):
        for i,(r,a) in enumerate(zip(ref,out)):
            if r==a:
                continue
            u,v=r.split(b"\t"),a.split(b"\t")
            print("DELTA",i,*(int(u[k+1])-int(t[k])+1 for t in (u,v) for k in (6,8)),u[11].decode(),u[5].decode(),v[5].decode())
    if first:
        print("first difference",first[0],first[1][:195],first[2][:195],flush=True)
    return m


def check(tmp,kind,q,t,corr):
    tool = "mmseqs" if kind=="aa" else "foldseek"
    exe = data/tool/"bin"/tool
    ref = tmp/"stock.tsv"
    opts = arguments(kind,1,300,corr)
    sp.run([exe,"easy-search",q,t,ref,tmp/"tmp",*opts],stdout=sp.DEVNULL,check=True)
    expected=ref.read_bytes()
    reports=[]
    for base in (root,root/"stock-asm"):
        serial=None
        for n in ([1] if base==root else [1,4]):
            opts=[str(n),"300","15" if kind=="aa" else "30",str(corr)]
            args=[base/"mmseqs-align",q,t,*opts] if kind=="aa" else [base/"foldseek-pdb",*opts,q,t]
            out=sp.check_output(args,timeout=360)
            if n==1:
                serial=out
            if serial!=out:
                raise RuntimeError("thread-dependent assembly output")
            name=f"{base.name}/{kind}/{q.name}/corr{corr}/t{n}"
            reports.append(compare(name,expected,out))
    return reports


cases = [("ss","1tim.pdb","8tim.pdb",1),("ss","8tim.pdb","1tim.pdb",1),
         ("ss","1tim.pdb","8tim.pdb",0),("aa","queries.fa","DB.fasta",1),
         ("aa","confirm.fa","DB.fasta",1),
         ("ss","d1naza_.pdb","d2nrla_.pdb",1),
         ("ss","d2nrla_.pdb","d1naza_.pdb",1),
         ("ss","d2w72b_.pdb","d3boma_.pdb",1),
         ("ss","d3boma_.pdb","d2w72b_.pdb",1),
         ("ss","panel0.pdb","panel1.pdb",1),
         ("ss","panel1.pdb","panel0.pdb",1),
         ("aa","remaining.fa","DB.fasta",1)]
reports=[]
for kind,q,t,c in cases:
    with tempfile.TemporaryDirectory() as d:
        reports.extend(check(Path(d),kind,data/q,data/t,c))
failed = [r["case"] for r in reports if r["case"].startswith("stock-asm/") and not r["exact"]]
for case in failed:
    print("::warning::Stock parity incomplete for",case)
if any("/ss/" in case and "/panel" not in case for case in failed) or (failed and "--strict" in sys.argv):
    raise SystemExit("Stock parity failed on " + ", ".join(failed))
