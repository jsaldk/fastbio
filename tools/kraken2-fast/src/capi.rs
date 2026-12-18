//! Minimal C ABI (`include/kraken2_fast.h`): open a database and classify
//! single sequences with the same rules as the CLI (CPU engine).

use crate::classify::{call_fragment, ClassifyOpts, CpuEngine, FragRuns, Workspace};
use crate::db::{CompactHashTable, IndexOptions, Taxonomy};
use crate::scanner::ScanParams;
use std::ffi::{c_char, c_int, CStr};

pub struct K2fDb {
    hash: CompactHashTable,
    tax: Taxonomy,
    params: ScanParams,
    idx: IndexOptions,
}

/// Open `<dir>/{hash,opts,taxo}.k2d`; returns NULL on error.
/// # Safety
/// `db_dir` must be a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn k2f_open(db_dir: *const c_char, memory_mapping: c_int) -> *mut K2fDb {
    if db_dir.is_null() {
        return std::ptr::null_mut();
    }
    let dir = CStr::from_ptr(db_dir).to_string_lossy().into_owned();
    for f in ["hash.k2d", "opts.k2d", "taxo.k2d"] {
        if !std::path::Path::new(&format!("{}/{}", dir, f)).is_file() {
            return std::ptr::null_mut();
        }
    }
    // malformed files come back as NULL; nothing here may exit the caller
    let open = || -> Result<K2fDb, crate::util::Fatal> {
        let idx = IndexOptions::load(&format!("{}/opts.k2d", dir));
        let params = ScanParams::try_from_index(&idx)?;
        let hp = format!("{}/hash.k2d", dir);
        let hash = if memory_mapping != 0 { CompactHashTable::try_map(&hp)? } else { CompactHashTable::try_load(&hp, 4, true)? };
        let tax = Taxonomy::try_load(&format!("{}/taxo.k2d", dir))?;
        Ok(K2fDb { hash, tax, params, idx })
    };
    match open() {
        Ok(db) => Box::into_raw(Box::new(db)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Classify one sequence (or a pair when `seq2` is non-NULL). Writes the
/// external taxid of the call (0 = unclassified) to `*taxid`. Returns 0 on
/// success.
/// # Safety
/// Pointers must be valid for the given lengths; `db` from `k2f_open`.
#[no_mangle]
pub unsafe extern "C" fn k2f_classify(
    db: *const K2fDb,
    seq: *const u8,
    len: usize,
    seq2: *const u8,
    len2: usize,
    confidence: f64,
    min_hit_groups: i64,
    taxid: *mut u64,
) -> c_int {
    if db.is_null() || (seq.is_null() && len > 0) || taxid.is_null() {
        return -1;
    }
    let db = &*db;
    let s1 = if len == 0 { &[][..] } else { std::slice::from_raw_parts(seq, len) };
    let s2 = if seq2.is_null() { None } else { Some(if len2 == 0 { &[][..] } else { std::slice::from_raw_parts(seq2, len2) }) };
    let opts = ClassifyOpts {
        quick: false,
        confidence,
        min_hit_groups,
        paired: s2.is_some(),
        translated: !db.idx.dna_db,
        print_names: false,
        min_quality: 0,
        min_hash_value: db.idx.minimum_acceptable_hash_value,
    };
    let eng = CpuEngine { hash: &db.hash, params: &db.params, opts: &opts };
    let mut ws = Workspace::default();
    let mut taxa = Vec::new();
    let mut ft: Vec<FragRuns> = Vec::new();
    eng.run(&[(s1, s2)], &mut ws, &mut taxa, &mut ft);
    let mut counts = Vec::new();
    let call = call_fragment(&ft[0], &taxa, &opts, &db.tax, &mut counts);
    *taxid = db.tax.nodes[call as usize].external_id;
    0
}

/// # Safety
/// `db` must come from `k2f_open` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn k2f_close(db: *mut K2fDb) {
    if !db.is_null() {
        drop(Box::from_raw(db));
    }
}
