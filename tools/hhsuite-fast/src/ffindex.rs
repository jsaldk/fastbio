//! ffindex database access (port of lib/ffindex `ffindex.c`, `ffindexdatabase.cpp`
//! and the entry-listing half of `hhdatabase.cpp`).
//!
//! An ffindex database is a pair of files: `<base>.ffdata` (all entries concatenated, each
//! followed by a NUL byte) and `<base>.ffindex` (one `name\toffset\tlength\n` line per entry,
//! `length` including the trailing NUL). Both files are memory-mapped read-only, so entry
//! names and entry data are handed out as zero-copy slices; databases of tens of GB cost only
//! address space.
//!
//! [`HHblitsDatabase`] mirrors upstream `HHblitsDatabase`: it opens the `_cs219`, `_a3m`,
//! `_hhm` (or compressed `_ca3m` + `_sequence` + `_header`) members of a database base name,
//! chooses the `query_database`, and turns prefilter results (`(length, name)` pairs) into
//! [`DbEntry`] handles with upstream's "hhm preferred" rule (`getEntriesFromNames`).

use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

/// Upstream `FFINDEX_MAX_ENTRY_NAME_LENTH`: names are stored in a `char[32]`.
pub const FFINDEX_MAX_ENTRY_NAME_LENGTH: usize = 32;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

/// A read-only private memory map of a whole file (`ffindex_mmap_data`).
pub struct Mmap {
    ptr: *const u8,
    len: usize,
}

// The mapping is read-only and never mutated, so sharing it between threads is sound.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Map `path` read-only. Empty files map to an empty slice (mmap rejects length 0).
    pub fn open(path: &Path) -> Mmap {
        let file = File::open(path).unwrap_or_else(|e| panic!("cannot open {}: {e}", path.display()));
        let len = file
            .metadata()
            .unwrap_or_else(|e| panic!("cannot stat {}: {e}", path.display()))
            .len() as usize;
        if len == 0 {
            return Mmap { ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(), len: 0 };
        }
        // SAFETY: plain read-only private mapping of a file we hold open; checked for MAP_FAILED.
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 {
            panic!("mmap of {} ({len} bytes) failed: {}", path.display(), std::io::Error::last_os_error());
        }
        Mmap { ptr: p as *const u8, len }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr/len describe a live read-only mapping (or a dangling ptr with len 0).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len != 0 {
            // SAFETY: unmapping exactly the region returned by mmap.
            unsafe { munmap(self.ptr as *mut c_void, self.len) };
        }
    }
}

/// One index line (`ffindex_entry_t`). The name is a range into the mapped index file.
#[derive(Clone, Copy, Debug)]
pub struct FfEntry {
    name_start: usize,
    name_len: u32,
    /// byte offset of the entry in `.ffdata`
    pub offset: u64,
    /// entry length in bytes, including the trailing NUL
    pub length: u64,
}

/// An opened ffindex database (`FFindexDatabase`): mapped data + parsed index.
pub struct FFindexDatabase {
    pub data_filename: String,
    pub index_filename: String,
    /// `isCompressed` flag of upstream (true for the `_ca3m`/`_sequence`/`_header` members)
    pub is_compressed: bool,
    data: Mmap,
    index: Mmap,
    entries: Vec<FfEntry>,
    sorted_by_name: bool,
}

impl FFindexDatabase {
    /// Port of the `FFindexDatabase` constructor + `ffindex_index_parse`.
    ///
    /// Entries keep file order (upstream never re-sorts the index on load). Name lookups use a
    /// binary search like upstream's `bsearch`, which is only defined on a name-sorted index;
    /// [`FFindexDatabase::entry_by_name`] panics on an unsorted index instead of guessing.
    pub fn open(data_filename: &str, index_filename: &str, is_compressed: bool) -> FFindexDatabase {
        let data = Mmap::open(Path::new(data_filename));
        let index = Mmap::open(Path::new(index_filename));
        let entries = parse_index(index.as_slice(), index_filename);
        let idx = index.as_slice();
        let sorted_by_name = entries.windows(2).all(|w| {
            let a = &idx[w[0].name_start..w[0].name_start + w[0].name_len as usize];
            let b = &idx[w[1].name_start..w[1].name_start + w[1].name_len as usize];
            a < b
        });
        let size = data.len as u64;
        for e in &entries {
            if e.offset.checked_add(e.length).map_or(true, |end| end > size) {
                panic!(
                    "{index_filename}: entry {} (offset {}, length {}) exceeds {data_filename} ({size} bytes)",
                    String::from_utf8_lossy(&idx[e.name_start..e.name_start + e.name_len as usize]),
                    e.offset,
                    e.length
                );
            }
        }
        FFindexDatabase {
            data_filename: data_filename.to_string(),
            index_filename: index_filename.to_string(),
            is_compressed,
            data,
            index,
            entries,
            sorted_by_name,
        }
    }

    /// `db_index->n_entries`
    #[inline]
    pub fn n_entries(&self) -> usize {
        self.entries.len()
    }

    /// `ffindex_get_entry_by_index`
    #[inline]
    pub fn entry(&self, n: usize) -> &FfEntry {
        &self.entries[n]
    }

    #[inline]
    pub fn entries(&self) -> &[FfEntry] {
        &self.entries
    }

    /// Entry name (`entry->name`).
    #[inline]
    pub fn name(&self, e: &FfEntry) -> &str {
        let b = &self.index.as_slice()[e.name_start..e.name_start + e.name_len as usize];
        // validated as UTF-8 in parse_index
        std::str::from_utf8(b).unwrap()
    }

    /// Entry bytes: `length` bytes from `offset` (`ffindex_get_data_by_entry` /
    /// `ffindex_fopen_by_entry`), including the trailing NUL.
    #[inline]
    pub fn data(&self, e: &FfEntry) -> &[u8] {
        &self.data.as_slice()[e.offset as usize..(e.offset + e.length) as usize]
    }

    /// Whole mapped `.ffdata` (for kernels that index by offset).
    #[inline]
    pub fn raw_data(&self) -> &[u8] {
        self.data.as_slice()
    }

    /// Index of the entry called `name` (`ffindex_get_entry_by_name`, glibc `bsearch` with
    /// `strncmp(.., 32)`). Names of 32 bytes or more never occur in a valid index (rejected
    /// at parse time), so a longer query name compares unequal to everything, as upstream's
    /// truncated `strncmp` would only match a (rejected) 32-byte-prefix name.
    pub fn entry_index_by_name(&self, name: &str) -> Option<usize> {
        if !self.sorted_by_name {
            panic!(
                "{}: index is not sorted by name; upstream's bsearch lookup is undefined on it \
                 (sort the index, e.g. with ffindex_build -s)",
                self.index_filename
            );
        }
        let key = name.as_bytes();
        let key = &key[..key.len().min(FFINDEX_MAX_ENTRY_NAME_LENGTH)];
        let idx = self.index.as_slice();
        let (mut lo, mut hi) = (0usize, self.entries.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            let e = &self.entries[mid];
            let n = &idx[e.name_start..e.name_start + e.name_len as usize];
            match key.cmp(n) {
                std::cmp::Ordering::Less => hi = mid,
                std::cmp::Ordering::Greater => lo = mid + 1,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    pub fn entry_by_name(&self, name: &str) -> Option<&FfEntry> {
        self.entry_index_by_name(name).map(|i| &self.entries[i])
    }
}

/// `ffindex_index_parse`: one `name\toffset\tlength\n` record per line.
fn parse_index(idx: &[u8], index_filename: &str) -> Vec<FfEntry> {
    let mut entries = Vec::new();
    let mut pos = 0usize;
    let mut line_no = 0usize;
    while pos < idx.len() {
        line_no += 1;
        let end = idx[pos..].iter().position(|&c| c == b'\n').map_or(idx.len(), |p| pos + p);
        let line = &idx[pos..end];
        let bad = |what: &str| -> ! {
            panic!("{index_filename}:{line_no}: malformed ffindex line ({what}): {:?}", String::from_utf8_lossy(line))
        };
        let tab1 = line.iter().position(|&c| c == b'\t').unwrap_or_else(|| bad("no tab"));
        let name = &line[..tab1];
        if name.len() >= FFINDEX_MAX_ENTRY_NAME_LENGTH {
            bad("name longer than 31 bytes overflows upstream's char[32]");
        }
        if std::str::from_utf8(name).is_err() {
            bad("name is not UTF-8");
        }
        let mut fields = line[tab1 + 1..].split(|&c| c == b'\t');
        let mut num = |what: &str| -> u64 {
            let f = fields.next().unwrap_or_else(|| bad(what));
            std::str::from_utf8(f).ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or_else(|| bad(what))
        };
        let offset = num("offset");
        let length = num("length");
        if fields.next().is_some() {
            bad("extra fields");
        }
        entries.push(FfEntry { name_start: pos, name_len: name.len() as u32, offset, length });
        pos = end + 1;
    }
    entries
}

/// Which member database a [`DbEntry`] lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DbKind {
    Cs219,
    A3m,
    Hhm,
    Ca3m,
}

/// A database entry selected for alignment (`HHDatabaseEntry`): the ffindex member it is read
/// from, its index there, and `sequence_length` (prefilter length; for the no-prefilter path
/// the cs219 entry length including the NUL, exactly as upstream).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DbEntry {
    pub sequence_length: i32,
    pub kind: DbKind,
    pub index: usize,
}

/// Port of `HHblitsDatabase` (hhdatabase.cpp).
pub struct HHblitsDatabase {
    pub basename: String,
    pub cs219_database: Option<FFindexDatabase>,
    pub a3m_database: Option<FFindexDatabase>,
    pub hhm_database: Option<FFindexDatabase>,
    pub use_compressed: bool,
    pub ca3m_database: Option<FFindexDatabase>,
    pub sequence_database: Option<FFindexDatabase>,
    pub header_database: Option<FFindexDatabase>,
    /// which member `query_database` points to
    pub query_kind: DbKind,
}

/// `HHDatabase::buildDatabaseName`
pub fn build_database_name(base: &str, extension: &str, suffix: &str) -> String {
    if extension.is_empty() {
        format!("{base}{suffix}")
    } else {
        format!("{base}_{extension}{suffix}")
    }
}

fn file_exists(p: &str) -> bool {
    Path::new(p).is_file()
}

impl HHblitsDatabase {
    /// `HHblitsDatabase::HHblitsDatabase(base, initCs219)`.
    pub fn open(base: &str, init_cs219: bool) -> HHblitsDatabase {
        let member = |ext: &str, compressed: bool| {
            FFindexDatabase::open(
                &build_database_name(base, ext, ".ffdata"),
                &build_database_name(base, ext, ".ffindex"),
                compressed,
            )
        };
        let exists = |ext: &str| {
            file_exists(&build_database_name(base, ext, ".ffdata"))
                && file_exists(&build_database_name(base, ext, ".ffindex"))
        };
        let cs219_database = if init_cs219 { Some(member("cs219", false)) } else { None };
        let mut db = HHblitsDatabase {
            basename: base.to_string(),
            cs219_database,
            a3m_database: None,
            hhm_database: None,
            use_compressed: false,
            ca3m_database: None,
            sequence_database: None,
            header_database: None,
            query_kind: DbKind::Cs219,
        };
        // checkAndBuildCompressedDatabase
        if exists("ca3m") && exists("header") && exists("sequence") {
            db.use_compressed = true;
            db.ca3m_database = Some(member("ca3m", true));
            db.sequence_database = Some(member("sequence", true));
            db.header_database = Some(member("header", true));
            if exists("hhm") {
                db.hhm_database = Some(member("hhm", false));
            }
            if db.cs219_database.is_none() {
                panic!("{base}: compressed database needs its _cs219 member as query database");
            }
            db.query_kind = DbKind::Cs219;
        } else {
            if exists("a3m") {
                db.a3m_database = Some(member("a3m", false));
            }
            if exists("hhm") {
                db.hhm_database = Some(member("hhm", false));
            }
            db.query_kind = match (&db.a3m_database, &db.hhm_database) {
                (None, None) => panic!("{base}: could find neither hhm_db nor a3m_db"),
                (Some(_), _) => DbKind::A3m, // a3m only, or both: upstream uses the a3m
                (None, Some(_)) => DbKind::Hhm,
            };
        }
        db
    }

    pub fn member(&self, kind: DbKind) -> &FFindexDatabase {
        let m = match kind {
            DbKind::Cs219 => &self.cs219_database,
            DbKind::A3m => &self.a3m_database,
            DbKind::Hhm => &self.hhm_database,
            DbKind::Ca3m => &self.ca3m_database,
        };
        m.as_ref().unwrap_or_else(|| panic!("{}: database has no {kind:?} member", self.basename))
    }

    pub fn cs219(&self) -> &FFindexDatabase {
        self.member(DbKind::Cs219)
    }

    /// `query_database`
    pub fn query_database(&self) -> &FFindexDatabase {
        self.member(self.query_kind)
    }

    /// Contribution to `par.dbsize` in hhsearch (`query_database->db_index->n_entries`).
    pub fn hhsearch_dbsize(&self) -> usize {
        self.query_database().n_entries()
    }

    /// Contribution to `par.dbsize` in hhblits (`cs219_database->db_index->n_entries`).
    pub fn hhblits_dbsize(&self) -> usize {
        self.cs219().n_entries()
    }

    /// `HHblitsDatabase::initNoPrefilter` (= `Prefilter::init_no_prefiltering` on the cs219
    /// index, in index order, `sequence_length = entry->length`, then `getEntriesFromNames`).
    pub fn init_no_prefilter(&self) -> Vec<DbEntry> {
        let cs = self.cs219();
        let names: Vec<(i32, &str)> = cs.entries().iter().map(|e| (e.length as i32, cs.name(e))).collect();
        self.entries_from_names(&names)
    }

    /// `HHblitsDatabase::initSelected` (`Prefilter::init_selected`).
    pub fn init_selected(&self, templates: &[String]) -> Vec<DbEntry> {
        let cs = self.cs219();
        let names: Vec<(i32, &str)> = templates
            .iter()
            .map(|t| {
                let e = cs
                    .entry_by_name(t)
                    .unwrap_or_else(|| panic!("{}: selected template {t} not in cs219 index", self.basename));
                (e.length as i32, cs.name(e))
            })
            .collect();
        self.entries_from_names(&names)
    }

    /// `HHblitsDatabase::getEntriesFromNames`: the `_hhm` member wins when it has the entry,
    /// else `_ca3m` (compressed) or `_a3m`. Upstream logs a warning and skips names found in
    /// neither; we panic (missing data is an error).
    pub fn entries_from_names<S: AsRef<str>>(&self, hits: &[(i32, S)]) -> Vec<DbEntry> {
        let mut out = Vec::with_capacity(hits.len());
        for (len, name) in hits {
            let name = name.as_ref();
            if let Some(h) = &self.hhm_database {
                if let Some(i) = h.entry_index_by_name(name) {
                    out.push(DbEntry { sequence_length: *len, kind: DbKind::Hhm, index: i });
                    continue;
                }
            }
            let kind = if self.use_compressed { DbKind::Ca3m } else { DbKind::A3m };
            let i = self
                .member(kind)
                .entry_index_by_name(name)
                .unwrap_or_else(|| panic!("{}: entry {name} found in neither _hhm nor _{kind:?}", self.basename));
            out.push(DbEntry { sequence_length: *len, kind, index: i });
        }
        out
    }

    /// `HHDatabaseEntry::getName`
    pub fn entry_name(&self, e: &DbEntry) -> &str {
        let m = self.member(e.kind);
        m.name(m.entry(e.index))
    }

    /// Raw bytes of an entry (including the trailing NUL), the stream upstream fmemopens.
    pub fn entry_data(&self, e: &DbEntry) -> &[u8] {
        let m = self.member(e.kind);
        m.data(m.entry(e.index))
    }
}

/// `getMaxTemplateLength`
pub fn max_template_length(entries: &[DbEntry]) -> i32 {
    entries.iter().map(|e| e.sequence_length).fold(0, i32::max)
}
