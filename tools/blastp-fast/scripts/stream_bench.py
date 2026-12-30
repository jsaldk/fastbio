"""Matched CPU trials on private copies. Invoke via stream.sbatch."""
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess as sp
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for buf in iter(lambda: src.read(1048576), b''):
            h.update(buf)
    return h.hexdigest()


def prepare(paths, mode):
    # Evict only the files copied to private scratch by this process.
    libc = ctypes.CDLL(None, use_errno=True)
    total = 0
    for path in paths:
        size = path.stat().st_size
        if not size:
            continue
        pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        total += pages
        flags = (ctypes.c_ubyte * pages)()
        with path.open('rb', buffering=0) as f:
            for _ in range(10):
                if mode == 'warm':
                    f.seek(0)
                    while f.read(1048576):
                        pass
                else:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                with mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY) as m:
                    ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(m))
                    if libc.mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(size), flags):
                        raise OSError(ctypes.get_errno(), 'mincore')
                if sum(x & 1 for x in flags) == (pages if mode == 'warm' else 0):
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError('cache check failed for ' + mode)
    return total


def run(cmd, dest, err):
    with dest.open('wb') as out, err.open('wb') as log:
        redirects = [(os.POSIX_SPAWN_DUP2, out.fileno(), 1), (os.POSIX_SPAWN_DUP2, log.fileno(), 2)]
        start = time.perf_counter_ns()
        pid = os.posix_spawn(str(cmd[0]), list(map(str, cmd)), os.environ, file_actions=redirects)
        _, status, usage = os.wait4(pid, 0)
        ns = time.perf_counter_ns() - start
    if status or not usage.ru_maxrss:
        raise RuntimeError((cmd[0].name, status, 'failed or no RSS', err.stat().st_size))
    return dict(ns=ns, rss_KiB=usage.ru_maxrss, stderr_bytes=err.stat().st_size)


def validate(path, long):
    count = residues = n = 0
    first = bytearray()
    with path.open('rb') as f:
        for line in f:
            if line.startswith(b'>'):
                if count and (not n or (long and n < 1000)):
                    raise ValueError('invalid query length')
                count += 1
                n = 0
            else:
                seq = line.strip()
                if not count or not seq.isalpha():
                    raise ValueError('expected letter-only FASTA')
                n += len(seq)
                residues += len(seq)
            if count == 1:
                first.extend(line)
    if not n or (long and n < 1000):
        raise ValueError('empty or invalid query cohort')
    return dict(records=count, residues=residues, sha256=digest(path)), first


def main(root, stock, source, queries, long, report, rev):
    where = ' '.join((platform.node(), os.getenv('SLURM_JOB_NODELIST', ''), os.getenv('SLURM_JOB_PARTITION', '')))
    if 'puma' in where.lower() or report.exists():
        raise SystemExit('require a non-Puma host and unused report path')
    features = Path('/proc/cpuinfo').read_text().split('flags', 1)[-1].splitlines()[0].split()
    if not {'avx2', 'popcnt'}.issubset(features):
        raise SystemExit('require AVX2 and POPCNT to measure assembly')
    threads = int(os.getenv('SLURM_CPUS_PER_TASK', os.getenv('THREADS', '1')))
    rounds = int(os.getenv('ROUNDS', '6'))
    if rounds < 1 or not 1 <= threads <= len(os.sched_getaffinity(0)):
        raise ValueError('invalid rounds or CPU allocation')
    version = sp.check_output([stock, '-version']).decode().splitlines()[0]
    if '2.9.0' not in version:
        raise ValueError('need NCBI blastp 2.9.0')
    tools = {'ncbi': stock, **{k: root/k for k in ('main', 'advice', 'rows', 'asm', 'both')}}
    hashes = {k: digest(v) for k, v in tools.items()}
    if len(set(hashes.values())) != len(tools):
        raise ValueError('duplicate binaries')
    db = root/'private_db'
    db.mkdir()
    if source.with_name(source.name+'.pal').exists():
        raise ValueError('use a single-volume DB, no alias files')
    files = []
    for path in sorted(source.parent.glob(source.name+'.p??')):
        if not path.is_file():
            continue
        dest = db/('swiss'+path.suffix)
        with path.open('rb') as src, dest.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1048576)
            dst.flush()
            os.fsync(dst.fileno())
        if digest(path) != digest(dest):
            raise RuntimeError('database changed while copying')
        files.append(dest)
    if not {'.pin', '.phr', '.psq'}.issubset(p.suffix for p in files):
        raise ValueError('missing database components')
    datasets = {}
    tiny = root/'one.fa'
    for name, orig in [('representative', queries), ('long', long)]:
        path = root/(name+'.fa')
        shutil.copyfile(orig, path)
        meta, first = validate(path, name == 'long')
        datasets[name] = meta
        if name == 'representative':
            tiny.write_bytes(first)
    if datasets['representative']['sha256'] == datasets['long']['sha256']:
        raise ValueError('identical cohorts')
    data = dict(revision=rev, stock_version=version, job=os.getenv('SLURM_JOB_ID'),
                threads=threads, binary_sha256=hashes, inputs=datasets,
                db_sha256={p.suffix: digest(p) for p in files}, results=[])
    ref, out, err = root/'reference', root/'actual', root/'stderr'
    for name, modes in [('one', ['warm']), ('representative', ['warm', 'cold']), ('long', ['warm', 'cold'])]:
        tiny_run = name == 'one'
        q = root/(name+'.fa')
        args = ['-query', q, '-outfmt', '6', '-num_threads', str(threads)]
        args += ['-subject', tiny] if tiny_run else ['-db', db/'swiss']
        cmds = {k: [exe, *args, *([] if k == 'ncbi' else ['--device', 'cpu'])] for k, exe in tools.items()}
        run(cmds['ncbi'], ref, err)
        if not ref.stat().st_size:
            raise RuntimeError('empty stock output')
        for mode in modes:
            rows = []
            for i in range(12 if tiny_run else rounds):
                keys = list(tools)
                offset = i % len(keys)
                keys = keys[offset:] + keys[:offset]
                if (i // len(keys)) % 2:
                    keys.reverse()
                row = {}
                for key in keys:
                    pages = prepare([] if tiny_run else files, mode)
                    row[key] = run(cmds[key], out, err)
                    if sp.run(['cmp', '-s', ref, out]).returncode:
                        raise RuntimeError((name, mode, key, i, 'stock byte mismatch', digest(ref), digest(out)))
                rows.append(row)
            stats = {}
            for key in tools:
                ns = median(r[key]['ns'] for r in rows)
                stats[key] = dict(ms=ns/1e6, peak_KiB=max(r[key]['rss_KiB'] for r in rows),
                                  queries_s=(1 if tiny_run else datasets[name]['records'])*1e9/ns,
                                  vs_stock=median(r['ncbi']['ns']/r[key]['ns'] for r in rows),
                                  vs_main=median(r['main']['ns']/r[key]['ns'] for r in rows),
                                  wins_main=sum(r[key]['ns'] < r['main']['ns'] for r in rows))
            data['results'].append(dict(cohort=name, cache=mode, checked_db_pages=pages,
                                        output_sha256=digest(ref), output_bytes=ref.stat().st_size,
                                        parity=True, trials=rows, summary=stats))
            print(name, mode, json.dumps(stats), flush=True)
    with report.open('x') as out_file:
        json.dump(data, out_file, indent=2, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:7]), sys.argv[7])
