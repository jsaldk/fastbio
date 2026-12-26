// Included as an expression only at the tool's CUDA path lookup. No executable
// is unpacked. Keep normal dlopen, symbol checks and driver selection in charge.
{
    use std::{fs, io, path::PathBuf, sync::OnceLock};
    use std::os::unix::{ffi::{OsStrExt, OsStringExt}, fs::symlink};

    static ROOT: OnceLock<io::Result<(u32, PathBuf)>> = OnceLock::new();
    unsafe extern "C" {
        fn mkdtemp(template: *mut std::ffi::c_char) -> *mut std::ffi::c_char;
        fn atexit(callback: extern "C" fn()) -> i32;
    }

    extern "C" fn cleanup() {
        if let Some(Ok((pid, root))) = ROOT.get() {
            if *pid == std::process::id() {
                let _ = fs::remove_dir_all(root);
            }
        }
    }

    fn stage() -> io::Result<(u32, PathBuf)> {
        let tmp = std::env::temp_dir().canonicalize()?;
        let mut template = tmp.join("fastbio-XXXXXX").as_os_str().as_bytes().to_vec();
        template.push(0);
        // SAFETY: mutable NUL-terminated buffer. mkdtemp atomically creates
        // a private directory (0700), never reusing another process's files.
        if unsafe { mkdtemp(template.as_mut_ptr().cast()) }.is_null() {
            return Err(io::Error::last_os_error());
        }
        template.pop();
        let root = PathBuf::from(std::ffi::OsString::from_vec(template));
        let result = (|| -> io::Result<()> {
            let bin = root.join("bin");
            fs::create_dir(&bin)?;
            // Some locators canonicalize before taking the parent. This empty
            // marker and the lib alias support both original search layouts.
            fs::File::create(bin.join("anchor"))?;
            symlink("bin", root.join("lib"))?;
            let shims: &[(&str, &[u8])] = include!(env!("FASTBIO_SHIM_BYTES"));
            for &(name, data) in shims {
                fs::write(bin.join(name), data)?;
            }
            // SAFETY: static, non-throwing callback with the C ABI.
            if unsafe { atexit(cleanup) } != 0 {
                return Err(io::Error::other("cannot register CUDA cleanup"));
            }
            Ok(())
        })();
        if let Err(e) = result {
            let _ = fs::remove_dir_all(root);
            return Err(e);
        }
        Ok((std::process::id(), root))
    }

    ROOT.get_or_init(stage).as_ref()
        .map(|(_, root)| root.join("bin/anchor"))
        .map_err(|e| io::Error::new(e.kind(), e.to_string()))
}
