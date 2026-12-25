const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_STRTAB: u64 = 5;
const DT_STRSZ: u64 = 10;

pub struct ElfInfo {
    pub is_elf64: bool,
    pub dt_needed: Vec<String>,
    pub extra_needed: Vec<String>,
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let s = bytes.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[derive(Clone, Copy)]
struct LoadSeg {
    vaddr: u64,
    offset: u64,
    filesz: u64,
}

fn vaddr_to_offset(segs: &[LoadSeg], vaddr: u64) -> Option<usize> {
    for seg in segs {
        if vaddr >= seg.vaddr && vaddr < seg.vaddr.saturating_add(seg.filesz) {
            let off = seg.offset.checked_add(vaddr - seg.vaddr)?;
            return usize::try_from(off).ok();
        }
    }
    None
}

pub fn is_allowed_needed(lib: &str, allow_cuda: bool) -> bool {
    const BASE_PREFIXES: &[&str] = &[
        "libc.so.",
        "libm.so.",
        "libgcc_s.so.",
        "libpthread.so.",
        "libdl.so.",
        "librt.so.",
        "ld-linux-",
    ];
    if BASE_PREFIXES.iter().any(|p| lib.starts_with(p)) {
        return true;
    }
    if allow_cuda {
        const CUDA_PREFIXES: &[&str] = &[
            "libcudart.so.",
            "libcuda.so.",
            "libcublas",
            "libcufft",
            "libcusparse",
            "libcusolver",
            "libcurand",
            "libnvrtc",
            "libnvJitLink",
            "libstdc++.so.",
        ];
        if CUDA_PREFIXES.iter().any(|p| lib.starts_with(p)) {
            return true;
        }
    }
    false
}

pub fn parse_elf64(bytes: &[u8], allow_cuda: bool) -> ElfInfo {
    if bytes.len() < 64 || bytes[0..4] != ELF_MAGIC || bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB {
        return ElfInfo {
            is_elf64: false,
            dt_needed: Vec::new(),
            extra_needed: Vec::new(),
        };
    }

    let e_phoff = match read_u64_le(bytes, 32).and_then(|v| usize::try_from(v).ok()) {
        Some(v) => v,
        None => {
            return ElfInfo {
                is_elf64: true,
                dt_needed: Vec::new(),
                extra_needed: Vec::new(),
            }
        }
    };
    let e_phentsize = read_u16_le(bytes, 54).unwrap_or(0) as usize;
    let e_phnum = read_u16_le(bytes, 56).unwrap_or(0) as usize;
    if e_phentsize < 56 || e_phnum == 0 {
        return ElfInfo {
            is_elf64: true,
            dt_needed: Vec::new(),
            extra_needed: Vec::new(),
        };
    }

    let mut loads = Vec::new();
    let mut dyn_range: Option<(usize, usize)> = None;

    for i in 0..e_phnum {
        let base = match i.checked_mul(e_phentsize).and_then(|d| e_phoff.checked_add(d)) {
            Some(v) => v,
            None => break,
        };
        let p_type = match read_u32_le(bytes, base) {
            Some(v) => v,
            None => break,
        };
        let p_offset = match read_u64_le(bytes, base + 8) {
            Some(v) => v,
            None => break,
        };
        let p_vaddr = match read_u64_le(bytes, base + 16) {
            Some(v) => v,
            None => break,
        };
        let p_filesz = match read_u64_le(bytes, base + 32) {
            Some(v) => v,
            None => break,
        };

        if p_type == PT_LOAD && p_filesz > 0 {
            loads.push(LoadSeg {
                vaddr: p_vaddr,
                offset: p_offset,
                filesz: p_filesz,
            });
        } else if p_type == PT_DYNAMIC && p_filesz > 0 {
            if let (Ok(off), Ok(sz)) = (usize::try_from(p_offset), usize::try_from(p_filesz)) {
                if let Some(end) = off.checked_add(sz) {
                    if end <= bytes.len() {
                        dyn_range = Some((off, end));
                    }
                }
            }
        }
    }

    let (dyn_start, dyn_end) = match dyn_range {
        Some(r) => r,
        None => {
            return ElfInfo {
                is_elf64: true,
                dt_needed: Vec::new(),
                extra_needed: Vec::new(),
            }
        }
    };

    let mut needed_offsets = Vec::new();
    let mut strtab_vaddr: Option<u64> = None;
    let mut strsz: Option<usize> = None;

    let mut cur = dyn_start;
    while cur.saturating_add(16) <= dyn_end {
        let d_tag = match read_u64_le(bytes, cur) {
            Some(v) => v,
            None => break,
        };
        let d_val = match read_u64_le(bytes, cur + 8) {
            Some(v) => v,
            None => break,
        };
        cur += 16;

        match d_tag {
            DT_NULL => break,
            DT_NEEDED => needed_offsets.push(d_val),
            DT_STRTAB => strtab_vaddr = Some(d_val),
            DT_STRSZ => strsz = usize::try_from(d_val).ok(),
            _ => {}
        }
    }

    let mut dt_needed = Vec::with_capacity(needed_offsets.len());
    let mut extra_needed = Vec::new();

    if let Some(vaddr) = strtab_vaddr {
        if let Some(strtab_off) = vaddr_to_offset(&loads, vaddr) {
            let max_end = match strsz.and_then(|s| strtab_off.checked_add(s)) {
                Some(e) => e.min(bytes.len()),
                None => bytes.len(),
            };
            if strtab_off < max_end {
                let table = &bytes[strtab_off..max_end];
                for noff in needed_offsets {
                    if let Ok(idx) = usize::try_from(noff) {
                        if let Some(rest) = table.get(idx..) {
                            let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                            let name = String::from_utf8_lossy(&rest[..end]).into_owned();
                            if !is_allowed_needed(&name, allow_cuda) {
                                extra_needed.push(name.clone());
                            }
                            dt_needed.push(name);
                        }
                    }
                }
            }
        }
    }

    ElfInfo {
        is_elf64: true,
        dt_needed,
        extra_needed,
    }
}
