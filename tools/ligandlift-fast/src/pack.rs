use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::slice;

use flate2::read::{GzDecoder, ZlibDecoder};

pub const MAGIC: &[u8; 8] = b"LLPACK01";
pub const HEADER_SIZE: usize = 512;
pub const NUM_SECTIONS: usize = 16;

const SEC_ROW_META: usize = 0;
const SEC_ROW_TEXT: usize = 1;
const SEC_SEQ_OFFSETS: usize = 2;
const SEC_SEQ_POOL: usize = 3;
const SEC_KEY_DIR: usize = 4;
const SEC_KEY_ENTRIES: usize = 5;
const SEC_KEY_STRINGS: usize = 6;
const SEC_KEY_POSTINGS: usize = 7;
const SEC_LIGAND_META: usize = 8;
const SEC_LIGAND_TEXT: usize = 9;
const SEC_SMILES_PROGS: usize = 10;
const SEC_SMILES_TEXT: usize = 11;
const SEC_ASM_INDEX: usize = 12;
const SEC_ASM_DATA: usize = 13;
const SEC_STRUCT_INDEX: usize = 14;
const SEC_STRUCT_NAMES: usize = 15;

pub const FLAG_NR: u16 = 1 << 0;
pub const FLAG_HAS_GO: u16 = 1 << 1;
pub const FLAG_HAS_EC: u16 = 1 << 2;
pub const FLAG_IS_METAL: u16 = 1 << 3;
pub const FLAG_IS_POLYMER: u16 = 1 << 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum KeyKind {
    Pdb = 0,
    Chain = 1,
    Ccd = 2,
    Uniprot = 3,
    Ec = 4,
    Pubmed = 5,
    Taxid = 6,
    Go = 7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortOrder {
    PdbId,
    Lig3,
    Uniprot,
    Reso,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowMeta {
    pub text_off: u32,
    pub text_len: u16,
    pub flags: u16,
    pub seq_id: u32,
    pub ccd_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KeyKindDir {
    entry_start: u32,
    entry_count: u32,
    _pad: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KeyEntry {
    str_off: u32,
    str_len: u16,
    _pad: u16,
    post_off: u32,
    post_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LigandMeta {
    pub ccd_off: u32,
    pub ccd_len: u16,
    pub flags: u16,
    pub rec_off: u32,
    pub rec_len: u32,
    pub smiles_prog_start: u32,
    pub smiles_prog_count: u32,
    pub biolip_rows: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SmilesProg {
    smiles_off: u32,
    prog_off: u32,
    smiles_len: u16,
    prog_len: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AsmIndex {
    pdb: [u8; 4],
    comp_len: u32,
    comp_off: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StructIndex {
    pub name_off: u32,
    pub name_len: u16,
    pub key: [u8; 2],
    pub blob_offset: u64,
    pub blob_length: u32,
    pub raw_size: u32,
}

pub struct MmapPack {
    ptr: *mut libc::c_void,
    len: usize,
    pub num_rows: u32,
    pub num_seqs: u32,
    pub num_ligands: u32,
    pub num_smiles_progs: u32,
    pub num_asm_pdbs: u32,
    pub num_structures: u32,
    sections: [(usize, usize); NUM_SECTIONS],
}

unsafe impl Send for MmapPack {}
unsafe impl Sync for MmapPack {}

impl Drop for MmapPack {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

impl MmapPack {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "llpack file smaller than header",
            ));
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let bytes = unsafe { slice::from_raw_parts(ptr as *const u8, len) };
        if &bytes[0..8] != MAGIC {
            unsafe { libc::munmap(ptr, len) };
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid llpack magic",
            ));
        }
        let version = read_u32_le(bytes, 8);
        let num_sec = read_u32_le(bytes, 12) as usize;
        if version != 1 || num_sec != NUM_SECTIONS {
            unsafe { libc::munmap(ptr, len) };
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported llpack version={version} sections={num_sec}"),
            ));
        }
        let num_rows = read_u32_le(bytes, 16);
        let num_seqs = read_u32_le(bytes, 20);
        let num_ligands = read_u32_le(bytes, 24);
        let num_smiles_progs = read_u32_le(bytes, 28);
        let num_asm_pdbs = read_u32_le(bytes, 32);
        let num_structures = read_u32_le(bytes, 36);

        let mut sections = [(0usize, 0usize); NUM_SECTIONS];
        for i in 0..NUM_SECTIONS {
            let off = read_u64_le(bytes, 64 + i * 16) as usize;
            let slen = read_u64_le(bytes, 64 + i * 16 + 8) as usize;
            if off % 64 != 0 || off.saturating_add(slen) > len {
                unsafe { libc::munmap(ptr, len) };
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid section {i}: off={off} len={slen}"),
                ));
            }
            sections[i] = (off, slen);
        }

        Ok(Self {
            ptr,
            len,
            num_rows,
            num_seqs,
            num_ligands,
            num_smiles_progs,
            num_asm_pdbs,
            num_structures,
            sections,
        })
    }

    #[inline]
    fn raw_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    #[inline]
    fn sec_bytes(&self, sec: usize) -> &[u8] {
        let (off, slen) = self.sections[sec];
        &self.raw_bytes()[off..off + slen]
    }

    #[inline]
    fn sec_slice<T: Copy>(&self, sec: usize) -> &[T] {
        let (off, slen) = self.sections[sec];
        let count = slen / std::mem::size_of::<T>();
        unsafe { slice::from_raw_parts((self.ptr as *const u8).add(off) as *const T, count) }
    }

    #[inline]
    pub fn row_metas(&self) -> &[RowMeta] {
        self.sec_slice::<RowMeta>(SEC_ROW_META)
    }

    #[inline]
    pub fn row_text_and_seq(&self, row_idx: u32) -> (&str, &str) {
        let meta = self.row_metas()[row_idx as usize];
        let rtext = self.sec_bytes(SEC_ROW_TEXT);
        let t_off = meta.text_off as usize;
        let t_len = meta.text_len as usize;
        let text20 = unsafe { std::str::from_utf8_unchecked(&rtext[t_off..t_off + t_len]) };

        let soff = self.sec_slice::<u32>(SEC_SEQ_OFFSETS);
        let s0 = soff[meta.seq_id as usize] as usize;
        let s1 = soff[meta.seq_id as usize + 1] as usize;
        let spool = self.sec_bytes(SEC_SEQ_POOL);
        let seq = unsafe { std::str::from_utf8_unchecked(&spool[s0..s1]) };
        (text20, seq)
    }

    /// Extract the k-th tab-separated field (0..20) from `text20`.
    #[inline]
    pub fn field_n(text20: &str, col: usize) -> &str {
        text20.split('\t').nth(col).unwrap_or("")
    }

    pub fn lookup_key(&self, kind: KeyKind, value: &[u8]) -> &[u32] {
        let dirs = self.sec_slice::<KeyKindDir>(SEC_KEY_DIR);
        let d = dirs[kind as usize];
        let entries = &self.sec_slice::<KeyEntry>(SEC_KEY_ENTRIES)
            [d.entry_start as usize..(d.entry_start + d.entry_count) as usize];
        let strings = self.sec_bytes(SEC_KEY_STRINGS);
        let res = entries.binary_search_by(|e| {
            let s = &strings[e.str_off as usize..e.str_off as usize + e.str_len as usize];
            s.cmp(value)
        });
        match res {
            Ok(idx) => {
                let e = entries[idx];
                let posts = self.sec_slice::<u32>(SEC_KEY_POSTINGS);
                &posts[e.post_off as usize..e.post_off as usize + e.post_len as usize]
            }
            Err(_) => &[],
        }
    }

    pub fn query_rows(&self, q: &RowQuery) -> Vec<u32> {
        let mut posting_slices: Vec<&[u32]> = Vec::new();
        let mut owned_postings: Vec<Vec<u32>> = Vec::new();
        let mut site_filter: Option<(&str, &str)> = None;
        let mut flag_req: u16 = 0;
        let mut flag_forbid: u16 = 0;

        let pdb_lower_buf: String;
        if let Some(site_str) = q.site.as_deref() {
            let mut parts = site_str.split(':');
            if let (Some(p), Some(ch), Some(bs)) = (parts.next(), parts.next(), parts.next()) {
                pdb_lower_buf = p.to_ascii_lowercase();
                site_filter = Some((ch, bs));
                posting_slices.push(self.lookup_key(KeyKind::Pdb, pdb_lower_buf.as_bytes()));
            } else {
                return Vec::new();
            }
        }

        if let Some(pdb) = q.pdb.as_deref() {
            let pl = pdb.to_ascii_lowercase();
            if let Some(ch) = q.chain.as_deref() {
                let key = format!("{pl}:{ch}");
                posting_slices.push(self.lookup_key(KeyKind::Chain, key.as_bytes()));
            } else {
                posting_slices.push(self.lookup_key(KeyKind::Pdb, pl.as_bytes()));
            }
        }

        if let Some(u) = q.uniprot.as_deref() {
            let up = u.to_ascii_uppercase();
            posting_slices.push(self.lookup_key(KeyKind::Uniprot, up.as_bytes()));
        }

        if let Some(ec) = q.ec.as_deref() {
            if ec == "0" {
                flag_req |= FLAG_HAS_EC;
            } else {
                posting_slices.push(self.lookup_key(KeyKind::Ec, ec.as_bytes()));
            }
        }

        if let Some(go_raw) = q.go.as_deref() {
            let up = go_raw.to_ascii_uppercase();
            let tok = up.split_whitespace().next().unwrap_or("");
            let code = tok.strip_prefix("GO:").unwrap_or(tok);
            if code == "0" {
                flag_req |= FLAG_HAS_GO;
            } else {
                posting_slices.push(self.lookup_key(KeyKind::Go, code.as_bytes()));
            }
        }

        if let Some(tax) = q.taxid.as_deref() {
            posting_slices.push(self.lookup_key(KeyKind::Taxid, tax.as_bytes()));
        }

        if let Some(pm) = q.pubmed.as_deref() {
            posting_slices.push(self.lookup_key(KeyKind::Pubmed, pm.as_bytes()));
        }

        if let Some(lig) = q.ligand.as_deref() {
            let cls = lig.to_ascii_lowercase();
            if cls == "metal" {
                flag_req |= FLAG_IS_METAL;
            } else if cls == "regular" {
                flag_forbid |= FLAG_IS_METAL | FLAG_IS_POLYMER;
            } else if matches!(cls.as_str(), "rna" | "dna" | "peptide") {
                posting_slices.push(self.lookup_key(KeyKind::Ccd, cls.as_bytes()));
            } else {
                let up = lig.to_ascii_uppercase();
                posting_slices.push(self.lookup_key(KeyKind::Ccd, up.as_bytes()));
            }
        }

        if let Some(ln) = q.ligname.as_deref() {
            let needle: String = ln
                .to_ascii_uppercase()
                .chars()
                .filter(|&c| c != '\'' && c != '"')
                .collect();
            let mut matched_rows: Vec<u32> = Vec::new();
            let lig_metas = self.sec_slice::<LigandMeta>(SEC_LIGAND_META);
            let lig_text = self.sec_bytes(SEC_LIGAND_TEXT);
            for lm in lig_metas {
                let rec = unsafe {
                    std::str::from_utf8_unchecked(
                        &lig_text[lm.rec_off as usize..lm.rec_off as usize + lm.rec_len as usize],
                    )
                };
                let main9 = rec.split('\x1f').next().unwrap_or(rec);
                let name = main9.split('\t').nth(5).unwrap_or("");
                let norm: String = name
                    .to_ascii_uppercase()
                    .chars()
                    .filter(|&c| c != '\'')
                    .collect();
                if norm.contains(&needle) {
                    let ccd = &lig_text[lm.ccd_off as usize..lm.ccd_off as usize + lm.ccd_len as usize];
                    matched_rows.extend_from_slice(self.lookup_key(KeyKind::Ccd, ccd));
                }
            }
            matched_rows.sort_unstable();
            matched_rows.dedup();
            owned_postings.push(matched_rows);
        }

        if q.nr {
            flag_req |= FLAG_NR;
        }

        let metas = self.row_metas();
        let mut candidates: Vec<u32>;

        if posting_slices.is_empty() && owned_postings.is_empty() {
            // Full scan over row_metas (e.g., `ligand metal`, `ligand regular`, `ec 0`, `go 0`)
            candidates = Vec::new();
            for (i, m) in metas.iter().enumerate() {
                if (m.flags & flag_req) == flag_req && (m.flags & flag_forbid) == 0 {
                    candidates.push(i as u32);
                    if q.order.is_none() {
                        if let Some(lim) = q.limit {
                            if candidates.len() >= lim {
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            let mut all_lists: Vec<&[u32]> = posting_slices;
            for v in &owned_postings {
                all_lists.push(v.as_slice());
            }
            // Short-circuit if any list is empty
            if all_lists.iter().any(|s| s.is_empty()) {
                return Vec::new();
            }
            all_lists.sort_by_key(|s| s.len());
            candidates = all_lists[0].to_vec();
            for other in &all_lists[1..] {
                candidates = intersect_sorted(&candidates, other);
                if candidates.is_empty() {
                    return Vec::new();
                }
            }
            // Apply flag filters and site filter
            if flag_req != 0 || flag_forbid != 0 || site_filter.is_some() {
                candidates.retain(|&idx| {
                    let m = metas[idx as usize];
                    if (m.flags & flag_req) != flag_req || (m.flags & flag_forbid) != 0 {
                        return false;
                    }
                    if let Some((ch, bs)) = site_filter {
                        let (t20, _) = self.row_text_and_seq(idx);
                        let mut it = t20.split('\t');
                        let _pdb = it.next();
                        let rch = it.next().unwrap_or("");
                        let _res = it.next();
                        let st = it.next().unwrap_or("");
                        if rch != ch || st != bs {
                            return false;
                        }
                    }
                    true
                });
            }
        }

        if let Some(order) = q.order {
            candidates.sort_by(|&a, &b| {
                let (ta, _) = self.row_text_and_seq(a);
                let (tb, _) = self.row_text_and_seq(b);
                let ord = match order {
                    SortOrder::PdbId => {
                        let mut ia = ta.split('\t');
                        let mut ib = tb.split('\t');
                        let pa = ia.next().unwrap_or("");
                        let pb = ib.next().unwrap_or("");
                        pa.cmp(pb).then_with(|| {
                            let ca = ia.next().unwrap_or("");
                            let cb = ib.next().unwrap_or("");
                            ca.cmp(cb)
                        })
                    }
                    SortOrder::Lig3 => Self::field_n(ta, 4).cmp(Self::field_n(tb, 4)),
                    SortOrder::Uniprot => Self::field_n(ta, 17).cmp(Self::field_n(tb, 17)),
                    SortOrder::Reso => Self::field_n(ta, 2).cmp(Self::field_n(tb, 2)),
                };
                ord.then_with(|| a.cmp(&b))
            });
        }

        if let Some(lim) = q.limit {
            if candidates.len() > lim {
                candidates.truncate(lim);
            }
        }
        candidates
    }

    pub fn ligand_info(&self, ccd: &str) -> Option<LigandInfo<'_>> {
        let up = ccd.to_ascii_uppercase();
        let metas = self.sec_slice::<LigandMeta>(SEC_LIGAND_META);
        let text = self.sec_bytes(SEC_LIGAND_TEXT);
        let idx = metas
            .binary_search_by(|m| {
                let s = &text[m.ccd_off as usize..m.ccd_off as usize + m.ccd_len as usize];
                s.cmp(up.as_bytes())
            })
            .ok()?;
        let m = metas[idx];
        let rec = unsafe {
            std::str::from_utf8_unchecked(&text[m.rec_off as usize..m.rec_off as usize + m.rec_len as usize])
        };
        let main9 = rec.split('\x1f').next().unwrap_or(rec);
        let mut fields = [""; 9];
        for (i, f) in main9.split('\t').take(9).enumerate() {
            fields[i] = f;
        }
        let sps = self.sec_slice::<SmilesProg>(SEC_SMILES_PROGS);
        let stext = self.sec_bytes(SEC_SMILES_TEXT);
        let mut smiles_programs = Vec::with_capacity(m.smiles_prog_count as usize);
        for sp in &sps[m.smiles_prog_start as usize..(m.smiles_prog_start + m.smiles_prog_count) as usize] {
            let smi = unsafe {
                std::str::from_utf8_unchecked(&stext[sp.smiles_off as usize..sp.smiles_off as usize + sp.smiles_len as usize])
            };
            let prog = unsafe {
                std::str::from_utf8_unchecked(&stext[sp.prog_off as usize..sp.prog_off as usize + sp.prog_len as usize])
            };
            smiles_programs.push((smi, prog));
        }
        Some(LigandInfo {
            fields,
            smiles_programs,
            metal: (m.flags & 1) != 0,
            biolip_rows: m.biolip_rows,
        })
    }

    pub fn query_chem(&self, q: &ChemQuery) -> Vec<[&str; 9]> {
        let metas = self.sec_slice::<LigandMeta>(SEC_LIGAND_META);
        let text = self.sec_bytes(SEC_LIGAND_TEXT);

        let xref_up = q.xref.as_deref().map(|s| s.to_ascii_uppercase());
        let ik_up = q
            .inchikey
            .as_deref()
            .map(|s| s.to_ascii_uppercase().replace(' ', ""));
        let inchi_up = q.inchi.as_deref().map(|s| {
            let mut x = s.to_ascii_uppercase().replace(['"', ' '], "");
            while x.ends_with(';') {
                x.pop();
            }
            if x.starts_with("INCHI=") {
                x
            } else {
                format!("INCHI={x}")
            }
        });
        let smi_up = q.smiles.as_deref().map(|s| {
            let mut x = s.to_ascii_uppercase().replace(' ', "");
            while x.ends_with(';') {
                x.pop();
            }
            x
        });
        let form_tokens: Option<Vec<String>> = q.formula.as_deref().map(|s| {
            let mut v: Vec<String> = s
                .to_ascii_uppercase()
                .split_whitespace()
                .map(|t| t.to_string())
                .collect();
            v.sort();
            v.dedup();
            v
        });
        let name_up = q.ligname.as_deref().map(|s| {
            s.to_ascii_uppercase()
                .chars()
                .filter(|&c| c != '\'' && c != '"')
                .collect::<String>()
        });

        let mut out = Vec::new();
        for m in metas {
            let rec = unsafe {
                std::str::from_utf8_unchecked(
                    &text[m.rec_off as usize..m.rec_off as usize + m.rec_len as usize],
                )
            };
            let mut parts = rec.split('\x1f');
            let main9 = parts.next().unwrap_or("");
            let mut fields = [""; 9];
            for (i, f) in main9.split('\t').take(9).enumerate() {
                fields[i] = f;
            }
            if let Some(ref x) = xref_up {
                let hit = fields[0] == x
                    || fields[6] == x
                    || fields[7] == x
                    || fields[8] == x
                    || parts.any(|e| e == x);
                if !hit {
                    continue;
                }
            }
            if let Some(ref ik) = ik_up {
                if fields[3] != ik {
                    continue;
                }
            }
            if let Some(ref inc) = inchi_up {
                if fields[2].to_ascii_uppercase() != *inc {
                    continue;
                }
            }
            if let Some(ref smi) = smi_up {
                let hit = fields[4]
                    .split(';')
                    .any(|tok| tok.trim().to_ascii_uppercase() == *smi);
                if !hit {
                    continue;
                }
            }
            if let Some(ref ft) = form_tokens {
                let mut cur: Vec<String> = fields[1]
                    .to_ascii_uppercase()
                    .split_whitespace()
                    .map(|t| t.to_string())
                    .collect();
                cur.sort();
                cur.dedup();
                if cur != *ft {
                    continue;
                }
            }
            if let Some(ref nm) = name_up {
                let norm: String = fields[5]
                    .to_ascii_uppercase()
                    .chars()
                    .filter(|&c| c != '\'')
                    .collect();
                if !norm.contains(nm.as_str()) {
                    continue;
                }
            }
            out.push(fields);
        }
        out
    }

    /// Returns `(tsv_rows_without_header, json_bytes)` for one PDB, or `None` if no assembly sites.
    pub fn assembly_sites(&self, pdb: &str) -> io::Result<Option<(Vec<u8>, Vec<u8>)>> {
        let pl = pdb.to_ascii_lowercase();
        if pl.len() != 4 {
            return Ok(None);
        }
        let key: [u8; 4] = pl.as_bytes().try_into().unwrap();
        let idx_arr = self.sec_slice::<AsmIndex>(SEC_ASM_INDEX);
        let pos = match idx_arr.binary_search_by(|a| a.pdb.cmp(&key)) {
            Ok(i) => i,
            Err(_) => return Ok(None),
        };
        let entry = idx_arr[pos];
        let data = self.sec_bytes(SEC_ASM_DATA);
        let comp = &data[entry.comp_off as usize..entry.comp_off as usize + entry.comp_len as usize];
        let mut dec = ZlibDecoder::new(comp);
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw)?;
        if raw.len() < 4 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "corrupt assembly block"));
        }
        let tsv_len = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let tsv = raw[4..4 + tsv_len].to_vec();
        let json = raw[4 + tsv_len..].to_vec();
        Ok(Some((tsv, json)))
    }

    pub fn lookup_structure(&self, name: &str) -> Option<StructIndex> {
        let arr = self.sec_slice::<StructIndex>(SEC_STRUCT_INDEX);
        let names = self.sec_bytes(SEC_STRUCT_NAMES);
        let pos = arr
            .binary_search_by(|s| {
                let sn = &names[s.name_off as usize..s.name_off as usize + s.name_len as usize];
                sn.cmp(name.as_bytes())
            })
            .ok()?;
        Some(arr[pos])
    }

    pub fn fetch_structure(
        &self,
        structures_dir: &Path,
        name: &str,
        renumbered: bool,
    ) -> io::Result<Option<Vec<u8>>> {
        let entry = match self.lookup_structure(name) {
            Some(e) => e,
            None => return Ok(None),
        };
        let key_str = std::str::from_utf8(&entry.key).unwrap_or("00");
        let blob_path = structures_dir.join(format!("{key_str}.blob"));
        let mut f = File::open(&blob_path)?;
        f.seek(SeekFrom::Start(entry.blob_offset))?;
        let mut comp = vec![0u8; entry.blob_length as usize];
        f.read_exact(&mut comp)?;
        let mut dec = GzDecoder::new(comp.as_slice());
        let mut raw = Vec::with_capacity(entry.raw_size as usize);
        dec.read_to_end(&mut raw)?;
        if renumbered {
            let txt = String::from_utf8_lossy(&raw);
            Ok(Some(renumber_pdb(&txt).into_bytes()))
        } else {
            Ok(Some(raw))
        }
    }
}

pub fn renumber_pdb(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut r: usize = 0;
    let mut prev: Option<&str> = None;
    for line in text.lines() {
        if line.len() >= 54 && (line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
            let resi = &line[22..27];
            if prev != Some(resi) {
                r += 1;
                prev = Some(resi);
            }
            out.push_str(&line[..22]);
            let num = format!("{r:>4} ");
            out.push_str(&num[..5]);
            out.push_str(&line[27..]);
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub fn receptor_name(pdb: &str, chain: &str) -> String {
    format!("receptor/{}{}.pdb", pdb.to_ascii_lowercase(), chain)
}

pub fn ligand_name(pdb: &str, ccd: &str, chain: &str, serial: &str) -> String {
    let cl = ccd.to_ascii_lowercase();
    if matches!(cl.as_str(), "rna" | "dna" | "peptide") {
        format!("ligand/{}_{}_{}_0.pdb", pdb.to_ascii_lowercase(), cl, chain)
    } else {
        format!(
            "ligand/{}_{}_{}_{}.pdb",
            pdb.to_ascii_lowercase(),
            ccd,
            chain,
            serial
        )
    }
}

fn intersect_sorted(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().min(b.len()));
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let va = a[i];
        let vb = b[j];
        if va == vb {
            out.push(va);
            i += 1;
            j += 1;
        } else if va < vb {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

#[derive(Default, Debug)]
pub struct RowQuery {
    pub pdb: Option<String>,
    pub chain: Option<String>,
    pub uniprot: Option<String>,
    pub ligand: Option<String>,
    pub ec: Option<String>,
    pub go: Option<String>,
    pub taxid: Option<String>,
    pub pubmed: Option<String>,
    pub ligname: Option<String>,
    pub site: Option<String>,
    pub nr: bool,
    pub order: Option<SortOrder>,
    pub limit: Option<usize>,
}

#[derive(Default, Debug)]
pub struct ChemQuery {
    pub smiles: Option<String>,
    pub inchikey: Option<String>,
    pub inchi: Option<String>,
    pub formula: Option<String>,
    pub xref: Option<String>,
    pub ligname: Option<String>,
}

pub struct LigandInfo<'a> {
    pub fields: [&'a str; 9],
    pub smiles_programs: Vec<(&'a str, &'a str)>,
    pub metal: bool,
    pub biolip_rows: u32,
}
