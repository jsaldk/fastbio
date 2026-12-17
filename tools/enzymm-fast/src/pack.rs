use crate::template::{
    ClusterInfo, LogisticRegressionModel, McsaAnnotation, ModelEnsemble, Template, TemplateAtom,
    TemplateResidue,
};
use anyhow::{bail, Context, Result};
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"EZMFAST1";

fn write_u8(w: &mut impl Write, v: u8) -> Result<()> {
    w.write_all(&[v])?;
    Ok(())
}
fn write_u16(w: &mut impl Write, v: u16) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_i16(w: &mut impl Write, v: i16) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_i32(w: &mut impl Write, v: i32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_u32(w: &mut impl Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_f64(w: &mut impl Write, v: f64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_str(w: &mut impl Write, s: &str) -> Result<()> {
    let b = s.as_bytes();
    write_u32(w, b.len() as u32)?;
    w.write_all(b)?;
    Ok(())
}
fn write_opt_str(w: &mut impl Write, s: &Option<String>) -> Result<()> {
    match s {
        Some(v) => {
            write_u8(w, 1)?;
            write_str(w, v)
        }
        None => write_u8(w, 0),
    }
}
fn write_str_vec(w: &mut impl Write, v: &[String]) -> Result<()> {
    write_u32(w, v.len() as u32)?;
    for s in v {
        write_str(w, s)?;
    }
    Ok(())
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("Unexpected EOF in .ezm pack");
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn read_str(&mut self) -> Result<String> {
        let n = self.read_u32()? as usize;
        let b = self.read_bytes(n)?;
        Ok(std::str::from_utf8(b)?.to_string())
    }
    fn read_opt_str(&mut self) -> Result<Option<String>> {
        if self.read_u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.read_str()?))
        }
    }
    fn read_str_vec(&mut self) -> Result<Vec<String>> {
        let n = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.read_str()?);
        }
        Ok(out)
    }
}

/// Save pre-annotated templates and logistic regression models to a fast binary `.ezm` pack.
pub fn save_pack(path: &Path, templates: &[Template], ensemble: &ModelEnsemble) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let f = File::create(path).with_context(|| format!("Failed to create {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    w.write_all(MAGIC)?;

    // Ensemble models
    write_u32(&mut w, ensemble.min_effective_size as u32)?;
    write_u32(&mut w, ensemble.min_true_template_size as u32)?;
    write_u32(&mut w, ensemble.known_distance_tenths.len() as u32)?;
    for &dt in &ensemble.known_distance_tenths {
        write_i32(&mut w, dt)?;
    }
    write_u32(&mut w, ensemble.models.len() as u32)?;
    for (&(sz, dt), list) in &ensemble.models {
        write_u32(&mut w, sz as u32)?;
        write_i32(&mut w, dt)?;
        write_u32(&mut w, list.len() as u32)?;
        for m in list {
            write_f64(&mut w, m.coef[0])?;
            write_f64(&mut w, m.coef[1])?;
            write_f64(&mut w, m.intercept)?;
            write_f64(&mut w, m.threshold)?;
        }
    }

    // Templates
    write_u32(&mut w, templates.len() as u32)?;
    for t in templates {
        write_str(&mut w, &t.id)?;
        write_opt_str(&mut w, &t.pdb_id)?;
        match t.mcsa_id {
            Some(v) => {
                write_u8(&mut w, 1)?;
                write_i32(&mut w, v)?;
            }
            None => write_u8(&mut w, 0)?,
        }
        write_opt_str(&mut w, &t.template_id_string)?;
        match t.cluster {
            Some(cl) => {
                write_u8(&mut w, 1)?;
                write_i32(&mut w, cl.id)?;
                write_i32(&mut w, cl.member)?;
                write_i32(&mut w, cl.size)?;
            }
            None => write_u8(&mut w, 0)?,
        }
        write_opt_str(&mut w, &t.uniprot_id)?;
        write_opt_str(&mut w, &t.organism)?;
        write_opt_str(&mut w, &t.organism_id)?;
        match t.resolution {
            Some(v) => {
                write_u8(&mut w, 1)?;
                write_f64(&mut w, v)?;
            }
            None => write_u8(&mut w, 0)?,
        }
        write_opt_str(&mut w, &t.experimental_method)?;
        write_opt_str(&mut w, &t.enzyme_description)?;
        match t.represented_sites {
            Some(v) => {
                write_u8(&mut w, 1)?;
                write_i32(&mut w, v)?;
            }
            None => write_u8(&mut w, 0)?,
        }
        write_str_vec(&mut w, &t.ec)?;
        write_str_vec(&mut w, &t.cath)?;
        write_u8(&mut w, t.dimension as u8)?;
        write_u8(&mut w, t.effective_size as u8)?;
        write_u8(&mut w, if t.multimeric { 1 } else { 0 })?;
        write_u8(&mut w, t.relative_order.len() as u8)?;
        for &ro in &t.relative_order {
            write_u8(&mut w, ro as u8)?;
        }
        match &t.annotation {
            Some(ann) => {
                write_u8(&mut w, 1)?;
                write_i32(&mut w, ann.number_of_mutated_residues)?;
                write_i32(&mut w, ann.number_of_side_chain_residues.0)?;
                write_i32(&mut w, ann.number_of_side_chain_residues.1)?;
                write_i32(&mut w, ann.number_of_metal_ligands.0)?;
                write_i32(&mut w, ann.number_of_metal_ligands.1)?;
                write_i32(&mut w, ann.number_of_ptm_residues.0)?;
                write_i32(&mut w, ann.number_of_ptm_residues.1)?;
                write_i32(&mut w, ann.total_reference_residues)?;
                write_i32(&mut w, ann.assembly)?;
            }
            None => write_u8(&mut w, 0)?,
        }
        write_u8(&mut w, t.residues.len() as u8)?;
        for r in &t.residues {
            write_f64(&mut w, r.orientation_vec[0])?;
            write_f64(&mut w, r.orientation_vec[1])?;
            write_f64(&mut w, r.orientation_vec[2])?;
            write_u8(&mut w, r.orientation_indices.0)?;
            write_u8(&mut w, r.orientation_indices.1)?;
            for a in &r.atoms {
                write_i16(&mut w, a.match_mode)?;
                w.write_all(&a.atom_name)?;
                write_u8(&mut w, a.res_names.len() as u8)?;
                for rn in &a.res_names {
                    w.write_all(rn)?;
                }
                write_u16(&mut w, a.chain_id)?;
                write_i32(&mut w, a.res_seq)?;
                write_f64(&mut w, a.x)?;
                write_f64(&mut w, a.y)?;
                write_f64(&mut w, a.z)?;
                write_f64(&mut w, a.dist_weight)?;
            }
        }
    }
    w.flush()?;
    Ok(())
}

/// Load pre-annotated templates + logistic regression models from `.ezm` binary pack (~3 ms for 7,605 templates).
pub fn load_pack(path: &Path) -> Result<(Vec<Template>, ModelEnsemble)> {
    let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut reader = BufReader::new(f);
    let mut buf = Vec::new();
    reader.read_to_end(&mut buf)?;

    let mut c = Cursor::new(&buf);
    if c.read_bytes(8)? != MAGIC {
        bail!("Invalid .ezm pack magic in {}", path.display());
    }

    let min_effective_size = c.read_u32()? as usize;
    let min_true_template_size = c.read_u32()? as usize;
    let n_dt = c.read_u32()? as usize;
    let mut known_distance_tenths = Vec::with_capacity(n_dt);
    for _ in 0..n_dt {
        known_distance_tenths.push(c.read_i32()?);
    }
    let n_groups = c.read_u32()? as usize;
    let mut models = FxHashMap::default();
    for _ in 0..n_groups {
        let sz = c.read_u32()? as usize;
        let dt = c.read_i32()?;
        let nm = c.read_u32()? as usize;
        let mut list = Vec::with_capacity(nm);
        for _ in 0..nm {
            let c0 = c.read_f64()?;
            let c1 = c.read_f64()?;
            let intercept = c.read_f64()?;
            let threshold = c.read_f64()?;
            list.push(LogisticRegressionModel::new([c0, c1], intercept, threshold));
        }
        models.insert((sz, dt), list);
    }
    let ensemble = ModelEnsemble {
        models,
        min_effective_size,
        min_true_template_size,
        known_distance_tenths,
    };

    let n_tpls = c.read_u32()? as usize;
    let mut templates = Vec::with_capacity(n_tpls);
    for _ in 0..n_tpls {
        let id = c.read_str()?;
        let pdb_id = c.read_opt_str()?;
        let mcsa_id = if c.read_u8()? != 0 {
            Some(c.read_i32()?)
        } else {
            None
        };
        let template_id_string = c.read_opt_str()?;
        let cluster = if c.read_u8()? != 0 {
            Some(ClusterInfo {
                id: c.read_i32()?,
                member: c.read_i32()?,
                size: c.read_i32()?,
            })
        } else {
            None
        };
        let uniprot_id = c.read_opt_str()?;
        let organism = c.read_opt_str()?;
        let organism_id = c.read_opt_str()?;
        let resolution = if c.read_u8()? != 0 {
            Some(c.read_f64()?)
        } else {
            None
        };
        let experimental_method = c.read_opt_str()?;
        let enzyme_description = c.read_opt_str()?;
        let represented_sites = if c.read_u8()? != 0 {
            Some(c.read_i32()?)
        } else {
            None
        };
        let ec = c.read_str_vec()?;
        let cath = c.read_str_vec()?;
        let dimension = c.read_u8()? as usize;
        let effective_size = c.read_u8()? as usize;
        let multimeric = c.read_u8()? != 0;
        let n_ro = c.read_u8()? as usize;
        let mut relative_order = Vec::with_capacity(n_ro);
        for _ in 0..n_ro {
            relative_order.push(c.read_u8()? as usize);
        }
        let annotation = if c.read_u8()? != 0 {
            Some(McsaAnnotation {
                number_of_mutated_residues: c.read_i32()?,
                number_of_side_chain_residues: (c.read_i32()?, c.read_i32()?),
                number_of_metal_ligands: (c.read_i32()?, c.read_i32()?),
                number_of_ptm_residues: (c.read_i32()?, c.read_i32()?),
                total_reference_residues: c.read_i32()?,
                assembly: c.read_i32()?,
            })
        } else {
            None
        };
        let n_res = c.read_u8()? as usize;
        let mut residues = Vec::with_capacity(n_res);
        for _ in 0..n_res {
            let ov = [c.read_f64()?, c.read_f64()?, c.read_f64()?];
            let oi = (c.read_u8()?, c.read_u8()?);
            let mut ta_vec = Vec::with_capacity(3);
            for _ in 0..3 {
                let match_mode = c.read_i16()?;
                let atom_name: [u8; 4] = c.read_bytes(4)?.try_into().unwrap();
                let n_rn = c.read_u8()? as usize;
                let mut res_names = Vec::with_capacity(n_rn);
                for _ in 0..n_rn {
                    res_names.push(c.read_bytes(3)?.try_into().unwrap());
                }
                let chain_id = c.read_u16()?;
                let res_seq = c.read_i32()?;
                let x = c.read_f64()?;
                let y = c.read_f64()?;
                let z = c.read_f64()?;
                let dist_weight = c.read_f64()?;
                ta_vec.push(TemplateAtom {
                    match_mode,
                    atom_name,
                    res_names,
                    chain_id,
                    res_seq,
                    x,
                    y,
                    z,
                    dist_weight,
                });
            }
            let atoms: [TemplateAtom; 3] = ta_vec.try_into().unwrap();
            residues.push(TemplateResidue {
                atoms,
                orientation_vec: ov,
                orientation_indices: oi,
            });
        }
        templates.push(Template {
            id,
            pdb_id,
            mcsa_id,
            template_id_string,
            cluster,
            uniprot_id,
            organism,
            organism_id,
            resolution,
            experimental_method,
            enzyme_description,
            represented_sites,
            ec,
            cath,
            residues,
            dimension,
            effective_size,
            multimeric,
            relative_order,
            annotation,
        });
    }

    Ok((templates, ensemble))
}
