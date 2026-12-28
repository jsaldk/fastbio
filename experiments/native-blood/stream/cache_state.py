"""Linux page-cache checks on a private scratch copy only."""
import ctypes
import mmap
import os
import time


def resident(fd, size):
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vec = (ctypes.c_ubyte * pages)()
    libc = ctypes.CDLL(None, use_errno=True)
    with mmap.mmap(fd, size, access=mmap.ACCESS_COPY) as mapping:
        ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping))
        if libc.mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(size), vec):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
    return sum(x & 1 for x in vec), pages


def condition(path, mode):
    if mode not in ('warm', 'cold'):
        raise ValueError('unknown cache mode')
    with path.open('rb', buffering=0) as f:
        fd = f.fileno()
        size = os.fstat(fd).st_size
        if not size:
            raise ValueError('empty cache fixture')
        for _ in range(5):
            if mode == 'warm':
                while f.read(1024 * 1024):
                    pass
                f.seek(0)
            else:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            present, pages = resident(fd, size)
            if present == (pages if mode == 'warm' else 0):
                return present, pages
            time.sleep(.05)
    raise RuntimeError(f'{mode} cache precondition failed: {present}/{pages} pages resident')
