//! Packed samples and scores in task order. The default binary links no CUDA code.

// Only an explicit CUDA request should require the embedded library or its runtime.
#[cfg(feature = "standalone-cuda")]
type Pairs = unsafe extern "C" fn(*const u8, i32, i32, i32, *const i32, *mut i32) -> i32;

#[cfg(feature = "standalone-cuda")]
fn standalone_pairs() -> Result<Pairs, String> {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::sync::OnceLock;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlerror() -> *const c_char;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    static ENTRY: OnceLock<Result<Pairs, String>> = OnceLock::new();
    ENTRY.get_or_init(|| {
        let exe = include!(env!("FASTBIO_SHIM_LOCATOR"));
        let path = exe.map_err(|e| e.to_string())?.with_file_name("libjet2_pairs.so");
        let name = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: the embedded shim exports the same versioned C ABI as the linked build.
        // Keep the successful handle open for the lifetime of the cached entry point.
        unsafe {
            const RTLD_NOW: c_int = 2;
            let handle = dlopen(name.as_ptr(), RTLD_NOW);
            if handle.is_null() {
                let error = dlerror();
                return Err(if error.is_null() {
                    "cannot load libjet2_pairs.so".into()
                } else {
                    CStr::from_ptr(error).to_string_lossy().into_owned()
                });
            }
            let symbol = dlsym(handle, b"jet2_cuda_pairs_v1\0".as_ptr().cast());
            if symbol.is_null() {
                dlclose(handle);
                return Err("libjet2_pairs.so lacks jet2_cuda_pairs_v1".into());
            }
            Ok(std::mem::transmute::<*mut c_void, Pairs>(symbol))
        }
    }).clone()
}

pub(crate) struct Batch {
    pub rows: Vec<u8>,
    pub scores: Vec<[i32; 2]>,
    row_stride: usize,
    pair_stride: usize,
    #[cfg(feature = "cuda")]
    dimensions: (i32, i32, i32),
}

impl Batch {
    #[cfg(feature = "cuda")]
    pub fn new(tasks: usize, m: usize, width: usize) -> Result<Self, String> {
        if !(1..=1 << 20).contains(&tasks) || !(2..=51).contains(&m)
            || !(1..=1 << 20).contains(&width)
        {
            return Err("unsupported CUDA batch dimensions".into());
        }
        let row_stride = m * width;
        let pair_stride = m * (m - 1) / 2;
        if tasks > (128 << 20) / (row_stride + pair_stride * 8) {
            return Err("CUDA batch exceeds 128 MiB, reduce --n-iter or use CPU".into());
        }
        Ok(Self {
            rows: Vec::with_capacity(tasks * row_stride),
            scores: vec![[0; 2]; tasks * pair_stride],
            row_stride,
            pair_stride,
            dimensions: (tasks as i32, m as i32, width as i32),
        })
    }

    pub fn tree(&self, id: usize) -> (&[u8], &[[i32; 2]]) {
        let rows = &self.rows[id * self.row_stride..][..self.row_stride];
        let scores = &self.scores[id * self.pair_stride..][..self.pair_stride];
        (rows, scores)
    }

    #[cfg(feature = "cuda")]
    pub fn score(&mut self) -> Result<(), String> {
        use crate::matrices::{GAP_IDX, MATRICES};
        #[cfg(not(feature = "standalone-cuda"))]
        #[link(name = "jet2_pairs")]
        extern "C" {
            fn jet2_cuda_pairs_v1(
                rows: *const u8, tasks: i32, m: i32, width: i32,
                matrix: *const i32, out: *mut i32,
            ) -> i32;
        }

        let (tasks, m, width) = self.dimensions;
        let sm = &MATRICES[0];
        if !sm.is_int || sm.scale != 1.0 || GAP_IDX != 23
            || self.rows.len() != tasks as usize * self.row_stride
            || self.scores.len() != tasks as usize * self.pair_stride
        {
            return Err("incompatible CUDA batch or substitution matrix".into());
        }
        #[cfg(feature = "standalone-cuda")]
        let jet2_cuda_pairs_v1 = standalone_pairs()?;
        // SAFETY: new() bounds the dimensions and the checks above validate
        // both buffers. [i32; 2] is contiguous. The call is synchronous.
        let status = unsafe {
            jet2_cuda_pairs_v1(
                self.rows.as_ptr(), tasks, m, width, sm.scores_i32.as_ptr(),
                self.scores.as_mut_ptr().cast::<i32>(),
            )
        };
        if status != 0 {
            return Err(format!("CUDA pair scoring failed with status {status}"));
        }
        Ok(())
    }
}
