//! `mem_opt_t` and its defaults (bwamem.c: mem_opt_init).

pub const MEM_F_PE: i32 = 0x2;
pub const MEM_F_NOPAIRING: i32 = 0x4;
pub const MEM_F_ALL: i32 = 0x8;
pub const MEM_F_NO_MULTI: i32 = 0x10;
pub const MEM_F_NO_RESCUE: i32 = 0x20;
pub const MEM_F_REF_HDR: i32 = 0x100;
pub const MEM_F_SOFTCLIP: i32 = 0x200;
pub const MEM_F_SMARTPE: i32 = 0x400;
pub const MEM_F_PRIMARY5: i32 = 0x800;
pub const MEM_F_KEEP_SUPP_MAPQ: i32 = 0x1000;
pub const MEM_F_XB: i32 = 0x2000;

#[derive(Clone, Debug)]
pub struct MemOpt {
    pub a: i32,
    pub b: i32,
    pub o_del: i32,
    pub e_del: i32,
    pub o_ins: i32,
    pub e_ins: i32,
    pub pen_unpaired: i32,
    pub pen_clip5: i32,
    pub pen_clip3: i32,
    pub w: i32,
    pub zdrop: i32,
    pub max_mem_intv: u64,
    pub t: i32,
    pub flag: i32,
    pub min_seed_len: i32,
    pub min_chain_weight: i32,
    pub max_chain_extend: i32,
    pub split_factor: f32,
    pub split_width: i32,
    pub max_occ: i32,
    pub max_chain_gap: i32,
    pub n_threads: i32,
    pub chunk_size: i32,
    pub mask_level: f32,
    pub drop_ratio: f32,
    pub xa_drop_ratio: f32,
    pub mask_level_redun: f32,
    pub mapq_coef_len: f32,
    pub mapq_coef_fac: i32,
    pub max_ins: i32,
    pub max_matesw: i32,
    pub max_xa_hits: i32,
    pub max_xa_hits_alt: i32,
    pub mat: [i8; 25],
}

pub fn fill_scmat(a: i32, b: i32) -> [i8; 25] {
    let mut mat = [0i8; 25];
    let mut k = 0;
    for i in 0..4 {
        for j in 0..4 {
            mat[k] = if i == j { a as i8 } else { (-b) as i8 };
            k += 1;
        }
        mat[k] = -1;
        k += 1;
    }
    for _ in 0..5 {
        mat[k] = -1;
        k += 1;
    }
    mat
}

impl Default for MemOpt {
    fn default() -> Self {
        let mapq_coef_len = 50.0f32;
        MemOpt {
            a: 1,
            b: 4,
            o_del: 6,
            e_del: 1,
            o_ins: 6,
            e_ins: 1,
            pen_unpaired: 17,
            pen_clip5: 5,
            pen_clip3: 5,
            w: 100,
            zdrop: 100,
            max_mem_intv: 20,
            t: 30,
            flag: 0,
            min_seed_len: 19,
            min_chain_weight: 0,
            max_chain_extend: 1 << 30,
            split_factor: 1.5,
            split_width: 10,
            max_occ: 500,
            max_chain_gap: 10000,
            n_threads: 1,
            chunk_size: 10_000_000,
            mask_level: 0.50,
            drop_ratio: 0.50,
            xa_drop_ratio: 0.80,
            mask_level_redun: 0.95,
            mapq_coef_len,
            mapq_coef_fac: (mapq_coef_len as f64).ln() as i32,
            max_ins: 10000,
            max_matesw: 50,
            max_xa_hits: 5,
            max_xa_hits_alt: 200,
            mat: fill_scmat(1, 4),
        }
    }
}
