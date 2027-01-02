"""Small CUDA Driver API runner. Only accepts native cubins, no CPU fallback."""
import ctypes as C
from contextlib import contextmanager, ExitStack
from pathlib import Path
import math


class Device:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        dev, major, minor, driver = (C.c_int() for _ in range(4))
        self.call("cuDeviceGet", C.byref(dev), 0)
        self.call("cuDeviceGetAttribute", C.byref(major), 75, dev)
        self.call("cuDeviceGetAttribute", C.byref(minor), 76, dev)
        self.call("cuDriverGetVersion", C.byref(driver))
        name = C.create_string_buffer(256)
        self.call("cuDeviceGetName", name, len(name), dev)
        self.arch = f"{major.value}{minor.value}"
        self.info = dict(gpu=name.value.decode(), sm=self.arch, driver=driver.value)
        self.dev = dev
        self.ctx = C.c_void_p()
        self.call("cuDevicePrimaryCtxRetain", C.byref(self.ctx), dev)
        self.call("cuCtxSetCurrent", self.ctx)

    def call(self, fn, *args):
        rc = getattr(self.lib, fn)(*args)
        if rc:
            error = C.c_char_p()
            self.lib.cuGetErrorString(rc, C.byref(error))
            raise RuntimeError(f"{fn} failed ({rc}): {error.value!r}")

    def close(self):
        self.call("cuCtxSetCurrent", None)
        self.call("cuDevicePrimaryCtxRelease_v2", self.dev)

    @contextmanager
    def prepare(self, case, builds):
        with ExitStack() as stack:
            def create(api, release, *args, dtype=C.c_void_p):
                obj = dtype()
                self.call(api, C.byref(obj), *args)
                stack.callback(self.call, release, obj)
                return obj

            funcs = {}
            for key, build in builds.items():
                module = create("cuModuleLoad", "cuModuleUnload",
                                bytes(Path(build["cubin"])))
                func = C.c_void_p()
                self.call("cuModuleGetFunction", C.byref(func), module, build["entry"].encode())
                funcs[key] = func

            def allocate(n):
                return create("cuMemAlloc_v2", "cuMemFree_v2", C.c_size_t(n),
                              dtype=C.c_uint64)

            inputs = []
            for array in case.inputs:
                data = array.tobytes()
                ptr = allocate(len(data))
                self.call("cuMemcpyHtoD_v2", ptr, data, C.c_size_t(len(data)))
                inputs.append(ptr.value)
            wanted = case.expected.tobytes()
            size = C.c_size_t(len(wanted))
            output = allocate(len(wanted))
            actual = C.create_string_buffer(len(wanted))
            # Complement every byte before every launch, including warm-ups.
            poison = bytes(v ^ 255 for v in wanted)
            params = case.params(*inputs, output.value)
            argv = (C.c_void_p * len(params))(*(C.addressof(p) for p in params))
            start = create("cuEventCreate", "cuEventDestroy_v2", 0)
            end = create("cuEventCreate", "cuEventDestroy_v2", 0)

            def launch(key):
                self.call("cuMemcpyHtoD_v2", output, poison, size)
                self.call("cuEventRecord", start, None)
                self.call("cuLaunchKernel", funcs[key], *case.grid, 1, 256, 1, 1,
                          0, None, argv, None)
                self.call("cuEventRecord", end, None)
                self.call("cuEventSynchronize", end)
                ms = C.c_float()
                self.call("cuEventElapsedTime", C.byref(ms), start, end)
                if not math.isfinite(ms.value) or ms.value <= 0:
                    raise RuntimeError(f"{key}: invalid event timing {ms.value}")
                self.call("cuMemcpyDtoH_v2", actual, output, size)
                return actual.raw, ms.value

            yield launch
