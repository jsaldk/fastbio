use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionKind {
    None,
    NonIterative,
    Iterative,
}

#[derive(Debug, Clone)]
pub struct Parameters {
    pub version: String,
    pub output_file_tag: String,
    pub ligand_typing: String,
    pub ph_mode: String,
    pub reference: String,

    pub model_pkas: HashMap<String, f64>,
    pub custom_model_pkas: HashMap<String, f64>,
    pub protein_group_mapping: HashMap<String, String>,
    pub protein_group_pairs: HashMap<(String, String), String>,
    pub use_fast_default_protein_map: bool,
    pub charge: HashMap<String, f64>,
    pub ions: HashMap<String, f64>,
    pub vdw_volume: HashMap<String, f64>,

    pub backbone_nh_hb: HashMap<String, [f64; 3]>,
    pub backbone_co_hb: HashMap<String, [f64; 3]>,

    pub acid_list: HashSet<String>,
    pub base_list: HashSet<String>,
    pub backbone_reorg_list: HashSet<String>,
    pub ignore_residues: HashSet<String>,
    pub angular_dependent: HashSet<String>,
    pub exclude_sidechain_interactions: HashSet<String>,
    pub write_out_order: Vec<String>,

    // Dense interned tables for O(1) inner-loop lookups
    pub type_ids: HashMap<String, u16>,
    pub type_names: Vec<String>,
    pub interaction_stride: usize,
    pub interaction_matrix: Vec<InteractionKind>,
    pub sidechain_default_cutoffs: [f64; 2],
    pub sidechain_cutoffs: HashMap<(String, String), [f64; 2]>,
    pub sidechain_cutoffs_dense: Vec<[f64; 2]>,
    pub backbone_nh_dense: Vec<Option<[f64; 3]>>,
    pub backbone_co_dense: Vec<Option<[f64; 3]>>,
    pub angular_dense: Vec<bool>,
    pub ignore_res3_fast: Vec<[u8; 3]>,
    pub ignore_has_non3: bool,
    pub bbn_type_id: u16,
    pub bbc_type_id: u16,
    pub bb_fast_setup: bool,

    // Scalar parameters
    pub sidechain_interaction: f64,
    pub coo_his_exception: f64,
    pub oco_his_exception: f64,
    pub cys_his_exception: f64,
    pub cys_cys_exception: f64,

    pub coulomb_cutoff1: f64,
    pub coulomb_cutoff2: f64,
    pub coulomb_diel: f64,

    pub desolv_surface_scaling: f64,
    pub desolv_prefactor: f64,
    pub desolv_allowance: f64,
    pub desolv_cutoff: f64,
    pub buried_cutoff: f64,
    pub n_min: i32,
    pub n_max: i32,

    pub min_bond_distance_for_hbonds: usize,
    pub coupling_max_bonds: usize,
    pub shared_determinants: bool,
    pub common_charge_centre: bool,
    pub remove_penalised_group: bool,

    pub max_intrinsic_pka_diff: f64,
    pub min_interaction_energy: f64,
    pub max_free_energy_diff: f64,
    pub min_swap_pka_shift: f64,
    pub min_pka: f64,
    pub max_pka: f64,

    // Raw interaction matrix rows accumulated while parsing
    raw_im_keys: Vec<String>,
    raw_im: HashMap<(String, String), InteractionKind>,
}

const DEFAULT_PROPKA_CFG: &str = r#"
version VersionA

model_pkas C-   3.20
model_pkas ASP  3.80
model_pkas GLU  4.50
model_pkas HIS  6.50
model_pkas CYS  9.00
model_pkas TYR 10.00
model_pkas LYS 10.50
model_pkas ARG 12.50
model_pkas N+   8.00
model_pkas CG  11.50
model_pkas C2N 11.50
model_pkas N30 10.00
model_pkas N31 10.00
model_pkas N32 10.00
model_pkas N33 10.00
model_pkas NAR  5.00
model_pkas OCO  4.50
model_pkas SH  10.00
model_pkas OP   6.00

custom_model_pkas DA-N1   3.82
custom_model_pkas DA-N3   3.82
custom_model_pkas DA-N7   3.82
custom_model_pkas DA-OP1  1.00
custom_model_pkas DA-OP2  1.00
custom_model_pkas DG-N1   9.59
custom_model_pkas DG-N3   9.59
custom_model_pkas DG-N7   9.59
custom_model_pkas DG-OP1  1.00
custom_model_pkas DG-OP2  1.00
custom_model_pkas DC-N3   4.34
custom_model_pkas DC-OP1  1.00
custom_model_pkas DC-OP2  1.00
custom_model_pkas DT-N3  10.12
custom_model_pkas DT-OP1  1.00
custom_model_pkas DT-OP2  1.00

protein_group_mapping ASP-CG  COO
protein_group_mapping GLU-CD  COO
protein_group_mapping HIS-CG  HIS
protein_group_mapping CYS-SG  CYS
protein_group_mapping TYR-OH  TYR
protein_group_mapping LYS-NZ  LYS
protein_group_mapping ARG-CZ  ARG
protein_group_mapping THR-OG1 ROH
protein_group_mapping SER-OG  ROH
protein_group_mapping ASN-CG  AMD
protein_group_mapping GLN-CD  AMD
protein_group_mapping TRP-NE1 TRP

interaction_matrix CYS I
interaction_matrix N+  N I
interaction_matrix HIS I N I
interaction_matrix LYS N N N I
interaction_matrix AMD N - N - -
interaction_matrix COO I N I N N I
interaction_matrix ARG N N N N - N I
interaction_matrix TRP N - - - - N - -
interaction_matrix ROH N - - - - N - - -
interaction_matrix TYR N I I I N N N N N I
interaction_matrix SER N N N N N N I N N N I
interaction_matrix CG  N N N N - N I - - N I I
interaction_matrix C2N N N N N - N I - - N I I I
interaction_matrix N30 N I N N - N N - - I N I I I
interaction_matrix N31 N I N N - N N - - I N I I I I
interaction_matrix N32 N I N N - N N - - I N I I I I I
interaction_matrix N33 N I N N - N N - - I N I I I I I I
interaction_matrix NAR I N I I N I N - - I N N N N N N N I
interaction_matrix OCO I N I N N I N N N N N N N N N N N I I
interaction_matrix NP1 N - N - - N - - - N N - - - - - - N N -
interaction_matrix OH  N - - - - N - - - N N - - - - - - - N - -
interaction_matrix O3  N - N - - N - - - N N - - - - - - N N - - -
interaction_matrix CL  N - N - - N - - - N N - - - - - - N N - - - -
interaction_matrix F   N - N - - N - - - N N - - - - - - N N - - - - -
interaction_matrix NAM N - N - - N - - - N N - - - - - - N N - - - - - -
interaction_matrix N1  N - N - - N - - - N N - - - - - - N N - - - - - - -
interaction_matrix O2  N - N - - N - - - N N - - - - - - N N - - - - - - - -
interaction_matrix OP  I N I N N I N N N N N N N N N N N I I N N N N N N N N I
interaction_matrix SH  I N N N N N N N N N N I I I I I I N N N N N N N N N N N I

sidechain_cutoffs default 3.0  4.0
sidechain_cutoffs COO COO 2.5  3.5
sidechain_cutoffs COO SER 2.65 3.65
sidechain_cutoffs COO ARG 1.85 2.85
sidechain_cutoffs COO LYS 2.85 3.85
sidechain_cutoffs COO HIS 2.0  3.0
sidechain_cutoffs COO AMD 2.0  3.0
sidechain_cutoffs COO TRP 2.0  3.0
sidechain_cutoffs COO ROH 2.65 3.65
sidechain_cutoffs COO TYR 2.65 3.65
sidechain_cutoffs COO  N+ 2.85 3.85
sidechain_cutoffs COO  CG 1.85 2.85
sidechain_cutoffs COO C2N 1.85 2.85
sidechain_cutoffs COO N30 2.85 3.85
sidechain_cutoffs COO N31 2.85 3.85
sidechain_cutoffs COO N32 2.85 3.85
sidechain_cutoffs COO N33 2.85 3.85
sidechain_cutoffs COO NAR 2.0  3.0
sidechain_cutoffs COO OCO 2.5  3.5
sidechain_cutoffs COO  OH 2.65 3.65
sidechain_cutoffs COO NAM 2.0  3.0
sidechain_cutoffs SER SER 3.5  4.5
sidechain_cutoffs SER ARG 2.5  4.0
sidechain_cutoffs SER HIS 2.0  3.0
sidechain_cutoffs SER AMD 2.5  3.5
sidechain_cutoffs SER CYS 3.5  4.5
sidechain_cutoffs SER TRP 2.5  3.5
sidechain_cutoffs SER ROH 3.5  4.5
sidechain_cutoffs SER  CG 2.5  4.0
sidechain_cutoffs SER C2N 2.5  4.0
sidechain_cutoffs SER NAR 2.0  3.0
sidechain_cutoffs SER  OH 3.5  4.5
sidechain_cutoffs SER  SH 3.5  4.5
sidechain_cutoffs SER TYR 3.5  4.5
sidechain_cutoffs SER  N+ 3.0  4.5
sidechain_cutoffs SER NAM 2.5  3.5
sidechain_cutoffs ARG CYS 2.5  4.0
sidechain_cutoffs ARG TYR 2.5  4.0
sidechain_cutoffs ARG OCO 1.85 2.85
sidechain_cutoffs ARG  SH 2.5  4.0
sidechain_cutoffs HIS AMD 2.0  3.0
sidechain_cutoffs HIS TYR 2.0  3.0
sidechain_cutoffs HIS OCO 2.0  3.0
sidechain_cutoffs CYS CYS 3.0  5.0
sidechain_cutoffs CYS TRP 2.5  3.5
sidechain_cutoffs CYS ROH 3.5  4.5
sidechain_cutoffs CYS AMD 2.5  3.5
sidechain_cutoffs CYS TYR 3.5  4.5
sidechain_cutoffs CYS  N+ 3.0  4.5
sidechain_cutoffs CYS  CG 2.5  4.0
sidechain_cutoffs CYS C2N 2.5  4.0
sidechain_cutoffs CYS N30 3.0  4.5
sidechain_cutoffs CYS N31 3.0  4.5
sidechain_cutoffs CYS N32 3.0  4.5
sidechain_cutoffs CYS N33 3.0  4.5
sidechain_cutoffs CYS  OH 3.5  4.5
sidechain_cutoffs CYS NAM 2.5  3.5
sidechain_cutoffs CYS  SH 3.0  5.0
sidechain_cutoffs TYR TYR 3.5  4.5
sidechain_cutoffs TYR  N+ 3.0  4.5
sidechain_cutoffs TYR AMD 2.5  3.5
sidechain_cutoffs TYR TRP 2.5  3.5
sidechain_cutoffs TYR ROH 3.5  4.5
sidechain_cutoffs TYR  CG 2.5  4.0
sidechain_cutoffs TYR C2N 2.5  4.0
sidechain_cutoffs TYR OCO 2.65 3.65
sidechain_cutoffs TYR NAR 2.0  3.0
sidechain_cutoffs TYR  OH 3.5  4.5
sidechain_cutoffs TYR NAM 2.5  3.5
sidechain_cutoffs TYR  SH 3.5  4.5
sidechain_cutoffs  N+ OCO 2.85 3.85
sidechain_cutoffs  N+  SH 3.0  4.5
sidechain_cutoffs LYS OCO 2.85 3.85
sidechain_cutoffs OCO OCO 2.5  3.5
sidechain_cutoffs OCO TRP 2.0  3.0
sidechain_cutoffs OCO ROH 2.65 3.65
sidechain_cutoffs OCO AMD 2.0  3.0
sidechain_cutoffs OCO  CG 1.85 2.85
sidechain_cutoffs OCO C2N 1.85 2.85
sidechain_cutoffs OCO N30 2.85 3.85
sidechain_cutoffs OCO N31 2.85 3.85
sidechain_cutoffs OCO N32 2.85 3.85
sidechain_cutoffs OCO N33 2.85 3.85
sidechain_cutoffs OCO NAR 2.0  3.0
sidechain_cutoffs OCO  OH 2.65 3.65
sidechain_cutoffs OCO NAM 2.0  3.0
sidechain_cutoffs NAR AMD 2.0  3.0
sidechain_cutoffs  SH ROH 3.5  4.5
sidechain_cutoffs  SH TRP 2.5  3.5
sidechain_cutoffs  SH AMD 2.5  3.5
sidechain_cutoffs  SH NAM 2.5  3.5
sidechain_cutoffs  SH  CG 2.5  4.0
sidechain_cutoffs  SH C2N 2.5  4.0
sidechain_cutoffs  SH  OH 3.5  4.5
sidechain_cutoffs  SH  SH 3.0  5.0

sidechain_interaction 0.85

angular_dependent_sidechain_interactions HIS
angular_dependent_sidechain_interactions ARG
angular_dependent_sidechain_interactions AMD
angular_dependent_sidechain_interactions TRP

COO_HIS_exception 1.60
OCO_HIS_exception 1.60
CYS_HIS_exception 1.60
CYS_CYS_exception 3.60

coulomb_cutoff1  4.0
coulomb_cutoff2 10.0
coulomb_diel    80.0

backbone_NH_hydrogen_bond COO -0.85 2.00 3.00
backbone_NH_hydrogen_bond CYS -0.85 3.00 4.00
backbone_NH_hydrogen_bond TYR -0.85 2.20 3.20
backbone_NH_hydrogen_bond OCO -0.85 2.00 3.50
backbone_NH_hydrogen_bond NAR -0.85 2.00 3.50

backbone_CO_hydrogen_bond HIS  0.85 2.00 3.00
backbone_CO_hydrogen_bond OCO  0.85 3.00 4.00
backbone_CO_hydrogen_bond CG   0.85 2.00 4.00
backbone_CO_hydrogen_bond C2N  0.85 2.00 4.00
backbone_CO_hydrogen_bond N30  0.85 2.00 4.00
backbone_CO_hydrogen_bond N31  0.85 2.00 4.00
backbone_CO_hydrogen_bond N32  0.85 2.00 4.00
backbone_CO_hydrogen_bond N33  0.85 2.00 4.00
backbone_CO_hydrogen_bond NAR  0.85 2.00 3.50

charge COO -1
charge HIS +1
charge CYS -1
charge TYR -1
charge LYS +1
charge ARG +1
charge N+  +1
charge C-  -1
charge OCO -1
charge SER -1
charge CG  +1
charge C2N +1
charge N30 +1
charge N31 +1
charge N32 +1
charge N33 +1
charge NAR +1
charge SH  -1
charge OP  -1

acid_list ASP
acid_list GLU
acid_list CYS
acid_list TYR
acid_list SER
acid_list C-
acid_list OCO
acid_list OP
acid_list SH

base_list ARG
base_list LYS
base_list HIS
base_list N+
base_list CG
base_list C2N
base_list N30
base_list N31
base_list N32
base_list N33
base_list NAR

backbone_reorganisation_list ASP
backbone_reorganisation_list GLU

ignore_residues HOH
ignore_residues H2O
ignore_residues SO4
ignore_residues PO4
ignore_residues PEG
ignore_residues EPE
ignore_residues TRS

VanDerWaalsVolume C  1.40
VanDerWaalsVolume C4 2.64
VanDerWaalsVolume N  1.06
VanDerWaalsVolume O  1.00
VanDerWaalsVolume S  1.66
VanDerWaalsVolume F  0.90
VanDerWaalsVolume Cl 1.53
VanDerWaalsVolume P  1.66

desolvationSurfaceScalingFactor 0.25
desolvationPrefactor -13.0
desolvationAllowance 0.0
desolv_cutoff 20.0
buried_cutoff 15.0
Nmin 280
Nmax 560

ligand_typing groups
min_bond_distance_for_hydrogen_bonds 4

coupling_max_number_of_bonds 3
shared_determinants 0
common_charge_centre 0
remove_penalised_group 1

max_intrinsic_pka_diff 2.0
min_interaction_energy 0.5
max_free_energy_diff 1.0
min_swap_pka_shift 1.0
min_pka 0.0
max_pka 10.0
pH variable
reference neutral

ions 1P   1
ions 2P   2
ions 1N  -1
ions 2N  -2
ions MG   2
ions CA   2
ions ZN   2
ions NA   1
ions CL  -1
ions MN   2
ions K    1
ions CD   2
ions FE   3
ions SR   2
ions CU   2
ions IOD -1
ions HG   2
ions BR  -1
ions CO   2
ions NI   2
ions FE2  2

write_out_order ASP
write_out_order GLU
write_out_order C-
write_out_order HIS
write_out_order CYS
write_out_order TYR
write_out_order LYS
write_out_order ARG
write_out_order SER
write_out_order N+
write_out_order CG
write_out_order C2N
write_out_order N30
write_out_order N31
write_out_order N32
write_out_order N33
write_out_order NAR
write_out_order OCO
write_out_order SH
write_out_order OP
"#;

impl Parameters {
    pub fn default_propka35() -> Self {
        let mut p = Self::empty();
        p.parse_str(DEFAULT_PROPKA_CFG).expect("embedded propka.cfg must parse");
        p.use_fast_default_protein_map = true;
        p.finalize();
        p
    }

    pub fn from_cfg_str(cfg: &str) -> Result<Self, String> {
        let mut p = Self::empty();
        p.parse_str(cfg)?;
        p.finalize();
        Ok(p)
    }

    fn empty() -> Self {
        Self {
            version: "VersionA".to_string(),
            output_file_tag: String::new(),
            ligand_typing: "groups".to_string(),
            ph_mode: "variable".to_string(),
            reference: "neutral".to_string(),
            model_pkas: HashMap::new(),
            custom_model_pkas: HashMap::new(),
            protein_group_mapping: HashMap::new(),
            protein_group_pairs: HashMap::new(),
            use_fast_default_protein_map: false,
            charge: HashMap::new(),
            ions: HashMap::new(),
            vdw_volume: HashMap::new(),
            backbone_nh_hb: HashMap::new(),
            backbone_co_hb: HashMap::new(),
            acid_list: HashSet::new(),
            base_list: HashSet::new(),
            backbone_reorg_list: HashSet::new(),
            ignore_residues: HashSet::new(),
            angular_dependent: HashSet::new(),
            exclude_sidechain_interactions: HashSet::new(),
            write_out_order: Vec::new(),
            type_ids: HashMap::new(),
            type_names: Vec::new(),
            interaction_stride: 0,
            interaction_matrix: Vec::new(),
            sidechain_default_cutoffs: [0.0, 0.0],
            sidechain_cutoffs: HashMap::new(),
            sidechain_cutoffs_dense: Vec::new(),
            backbone_nh_dense: Vec::new(),
            backbone_co_dense: Vec::new(),
            angular_dense: Vec::new(),
            ignore_res3_fast: Vec::new(),
            ignore_has_non3: false,
            bbn_type_id: u16::MAX,
            bbc_type_id: u16::MAX,
            bb_fast_setup: false,
            sidechain_interaction: 0.85,
            coo_his_exception: 1.60,
            oco_his_exception: 1.60,
            cys_his_exception: 1.60,
            cys_cys_exception: 3.60,
            coulomb_cutoff1: 4.0,
            coulomb_cutoff2: 10.0,
            coulomb_diel: 80.0,
            desolv_surface_scaling: 0.25,
            desolv_prefactor: -13.0,
            desolv_allowance: 0.0,
            desolv_cutoff: 20.0,
            buried_cutoff: 15.0,
            n_min: 280,
            n_max: 560,
            min_bond_distance_for_hbonds: 4,
            coupling_max_bonds: 3,
            shared_determinants: false,
            common_charge_centre: false,
            remove_penalised_group: true,
            max_intrinsic_pka_diff: 2.0,
            min_interaction_energy: 0.5,
            max_free_energy_diff: 1.0,
            min_swap_pka_shift: 1.0,
            min_pka: 0.0,
            max_pka: 10.0,
            raw_im_keys: Vec::new(),
            raw_im: HashMap::new(),
        }
    }

    pub fn parse_str(&mut self, cfg: &str) -> Result<(), String> {
        for raw_line in cfg.lines() {
            let line = match raw_line.find('#') {
                Some(idx) => &raw_line[..idx],
                None => raw_line,
            };
            let words: Vec<&str> = line.split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            match words[0] {
                "version" if words.len() == 2 => self.version = words[1].to_string(),
                "output_file_tag" if words.len() == 2 => self.output_file_tag = words[1].to_string(),
                "ligand_typing" if words.len() == 2 => self.ligand_typing = words[1].to_string(),
                "pH" if words.len() == 2 => self.ph_mode = words[1].to_string(),
                "reference" if words.len() == 2 => self.reference = words[1].to_string(),

                "model_pkas" if words.len() == 3 => {
                    self.model_pkas.insert(words[1].to_string(), parse_f64(words[2])?);
                }
                "custom_model_pkas" if words.len() == 3 => {
                    self.custom_model_pkas.insert(words[1].to_string(), parse_f64(words[2])?);
                }
                "protein_group_mapping" if words.len() == 3 => {
                    self.protein_group_mapping.insert(words[1].to_string(), words[2].to_string());
                    if let Some((r, a)) = words[1].split_once('-') {
                        self.protein_group_pairs
                            .insert((r.to_string(), a.to_string()), words[2].to_string());
                    }
                }
                "charge" if words.len() == 3 => {
                    self.charge.insert(words[1].to_string(), parse_f64(words[2])?);
                }
                "ions" if words.len() == 3 => {
                    self.ions.insert(words[1].to_string(), parse_f64(words[2])?);
                }
                "VanDerWaalsVolume" if words.len() == 3 => {
                    self.vdw_volume.insert(words[1].to_string(), parse_f64(words[2])?);
                }
                "backbone_NH_hydrogen_bond" if words.len() == 5 => {
                    self.backbone_nh_hb.insert(
                        words[1].to_string(),
                        [parse_f64(words[2])?, parse_f64(words[3])?, parse_f64(words[4])?],
                    );
                }
                "backbone_CO_hydrogen_bond" if words.len() == 5 => {
                    self.backbone_co_hb.insert(
                        words[1].to_string(),
                        [parse_f64(words[2])?, parse_f64(words[3])?, parse_f64(words[4])?],
                    );
                }
                "acid_list" if words.len() == 2 => {
                    self.acid_list.insert(words[1].to_string());
                }
                "base_list" if words.len() == 2 => {
                    self.base_list.insert(words[1].to_string());
                }
                "backbone_reorganisation_list" if words.len() == 2 => {
                    self.backbone_reorg_list.insert(words[1].to_string());
                }
                "ignore_residues" if words.len() == 2 => {
                    self.ignore_residues.insert(words[1].to_string());
                }
                "angular_dependent_sidechain_interactions" if words.len() == 2 => {
                    self.angular_dependent.insert(words[1].to_string());
                }
                "exclude_sidechain_interactions" if words.len() == 2 => {
                    self.exclude_sidechain_interactions.insert(words[1].to_string());
                }
                "write_out_order" if words.len() == 2 => {
                    self.write_out_order.push(words[1].to_string());
                }
                "interaction_matrix" if words.len() >= 2 => {
                    let new_group = words[1].to_string();
                    self.raw_im_keys.push(new_group.clone());
                    for (i, group) in self.raw_im_keys.iter().enumerate() {
                        if let Some(tok) = words.get(i + 2) {
                            let kind = match *tok {
                                "I" => InteractionKind::Iterative,
                                "N" => InteractionKind::NonIterative,
                                _ => InteractionKind::None,
                            };
                            self.raw_im.insert((group.clone(), new_group.clone()), kind);
                            self.raw_im.insert((new_group.clone(), group.clone()), kind);
                        }
                    }
                }
                "sidechain_cutoffs" => {
                    if words.len() == 4 && words[1] == "default" {
                        self.sidechain_default_cutoffs = [parse_f64(words[2])?, parse_f64(words[3])?];
                    } else if words.len() == 5 {
                        let c = [parse_f64(words[3])?, parse_f64(words[4])?];
                        self.sidechain_cutoffs.insert((words[1].to_string(), words[2].to_string()), c);
                        self.sidechain_cutoffs.insert((words[2].to_string(), words[1].to_string()), c);
                    }
                }
                "sidechain_interaction" if words.len() == 2 => {
                    self.sidechain_interaction = parse_f64(words[1])?;
                }
                "COO_HIS_exception" if words.len() == 2 => {
                    self.coo_his_exception = parse_f64(words[1])?;
                }
                "OCO_HIS_exception" if words.len() == 2 => {
                    self.oco_his_exception = parse_f64(words[1])?;
                }
                "CYS_HIS_exception" if words.len() == 2 => {
                    self.cys_his_exception = parse_f64(words[1])?;
                }
                "CYS_CYS_exception" if words.len() == 2 => {
                    self.cys_cys_exception = parse_f64(words[1])?;
                }
                "coulomb_cutoff1" if words.len() == 2 => self.coulomb_cutoff1 = parse_f64(words[1])?,
                "coulomb_cutoff2" if words.len() == 2 => self.coulomb_cutoff2 = parse_f64(words[1])?,
                "coulomb_diel" if words.len() == 2 => self.coulomb_diel = parse_f64(words[1])?,
                "desolvationSurfaceScalingFactor" if words.len() == 2 => {
                    self.desolv_surface_scaling = parse_f64(words[1])?;
                }
                "desolvationPrefactor" if words.len() == 2 => {
                    self.desolv_prefactor = parse_f64(words[1])?;
                }
                "desolvationAllowance" if words.len() == 2 => {
                    self.desolv_allowance = parse_f64(words[1])?;
                }
                "desolv_cutoff" if words.len() == 2 => self.desolv_cutoff = parse_f64(words[1])?,
                "buried_cutoff" if words.len() == 2 => self.buried_cutoff = parse_f64(words[1])?,
                "Nmin" if words.len() == 2 => self.n_min = parse_f64(words[1])? as i32,
                "Nmax" if words.len() == 2 => self.n_max = parse_f64(words[1])? as i32,
                "min_bond_distance_for_hydrogen_bonds" if words.len() == 2 => {
                    self.min_bond_distance_for_hbonds = parse_f64(words[1])? as usize;
                }
                "coupling_max_number_of_bonds" if words.len() == 2 => {
                    self.coupling_max_bonds = parse_f64(words[1])? as usize;
                }
                "shared_determinants" if words.len() == 2 => {
                    self.shared_determinants = parse_f64(words[1])? != 0.0;
                }
                "common_charge_centre" if words.len() == 2 => {
                    self.common_charge_centre = parse_f64(words[1])? != 0.0;
                }
                "remove_penalised_group" if words.len() == 2 => {
                    self.remove_penalised_group = parse_f64(words[1])? != 0.0;
                }
                "max_intrinsic_pka_diff" if words.len() == 2 => {
                    self.max_intrinsic_pka_diff = parse_f64(words[1])?;
                }
                "min_interaction_energy" if words.len() == 2 => {
                    self.min_interaction_energy = parse_f64(words[1])?;
                }
                "max_free_energy_diff" if words.len() == 2 => {
                    self.max_free_energy_diff = parse_f64(words[1])?;
                }
                "min_swap_pka_shift" if words.len() == 2 => {
                    self.min_swap_pka_shift = parse_f64(words[1])?;
                }
                "min_pka" if words.len() == 2 => self.min_pka = parse_f64(words[1])?,
                "max_pka" if words.len() == 2 => self.max_pka = parse_f64(words[1])?,
                _ => {}
            }
        }
        Ok(())
    }

    pub fn finalize(&mut self) {
        self.type_ids.clear();
        self.type_names.clear();
        let add_type = |name: &str, ids: &mut HashMap<String, u16>, names: &mut Vec<String>| {
            if !ids.contains_key(name) {
                let id = names.len() as u16;
                ids.insert(name.to_string(), id);
                names.push(name.to_string());
            }
        };
        for k in &self.raw_im_keys {
            add_type(k, &mut self.type_ids, &mut self.type_names);
        }
        for (a, b) in self.sidechain_cutoffs.keys() {
            add_type(a, &mut self.type_ids, &mut self.type_names);
            add_type(b, &mut self.type_ids, &mut self.type_names);
        }
        for k in self.backbone_nh_hb.keys() {
            add_type(k, &mut self.type_ids, &mut self.type_names);
        }
        for k in self.backbone_co_hb.keys() {
            add_type(k, &mut self.type_ids, &mut self.type_names);
        }
        for k in &self.angular_dependent {
            add_type(k, &mut self.type_ids, &mut self.type_names);
        }
        for k in ["BBN", "BBC", "ION", "Cl", "C-"] {
            add_type(k, &mut self.type_ids, &mut self.type_names);
        }

        let n = self.type_names.len();
        self.interaction_stride = n;
        self.interaction_matrix = vec![InteractionKind::None; n * n];
        for ((a, b), &kind) in &self.raw_im {
            if let (Some(&ia), Some(&ib)) = (self.type_ids.get(a), self.type_ids.get(b)) {
                self.interaction_matrix[ia as usize * n + ib as usize] = kind;
            }
        }
        self.sidechain_cutoffs_dense = vec![self.sidechain_default_cutoffs; n * n];
        for ((a, b), &cut) in &self.sidechain_cutoffs {
            if let (Some(&ia), Some(&ib)) = (self.type_ids.get(a), self.type_ids.get(b)) {
                self.sidechain_cutoffs_dense[ia as usize * n + ib as usize] = cut;
            }
        }
        self.backbone_nh_dense = vec![None; n];
        for (k, &v) in &self.backbone_nh_hb {
            if let Some(&id) = self.type_ids.get(k) {
                self.backbone_nh_dense[id as usize] = Some(v);
            }
        }
        self.backbone_co_dense = vec![None; n];
        for (k, &v) in &self.backbone_co_hb {
            if let Some(&id) = self.type_ids.get(k) {
                self.backbone_co_dense[id as usize] = Some(v);
            }
        }
        self.angular_dense = vec![false; n];
        for k in &self.angular_dependent {
            if let Some(&id) = self.type_ids.get(k) {
                self.angular_dense[id as usize] = true;
            }
        }
        self.ignore_res3_fast.clear();
        self.ignore_has_non3 = false;
        for k in &self.ignore_residues {
            let b = k.as_bytes();
            if b.len() == 3 {
                self.ignore_res3_fast.push([b[0], b[1], b[2]]);
            } else {
                self.ignore_has_non3 = true;
            }
        }
        self.bbn_type_id = self.type_ids.get("BBN").copied().unwrap_or(u16::MAX);
        self.bbc_type_id = self.type_ids.get("BBC").copied().unwrap_or(u16::MAX);
        self.bb_fast_setup = !self.charge.contains_key("BBN")
            && !self.charge.contains_key("BBC")
            && !self.ions.contains_key("BBN")
            && !self.ions.contains_key("BBC")
            && !self.model_pkas.contains_key("BBN")
            && !self.model_pkas.contains_key("BBC");
    }

    #[inline(always)]
    pub fn is_ignored_res3(&self, raw3: &[u8]) -> bool {
        if raw3.len() == 3 {
            let key = [raw3[0], raw3[1], raw3[2]];
            for &ig in &self.ignore_res3_fast {
                if ig == key {
                    return true;
                }
            }
            if !self.ignore_has_non3 {
                return false;
            }
        }
        let s = std::str::from_utf8(raw3).unwrap_or("");
        self.ignore_residues.contains(s)
    }

    #[inline]
    pub fn type_id(&self, name: &str) -> u16 {
        self.type_ids.get(name).copied().unwrap_or(u16::MAX)
    }

    #[inline]
    pub fn interaction_kind(&self, id1: u16, id2: u16) -> InteractionKind {
        let n = self.interaction_stride;
        if (id1 as usize) < n && (id2 as usize) < n {
            self.interaction_matrix[id1 as usize * n + id2 as usize]
        } else {
            InteractionKind::None
        }
    }

    #[inline]
    pub fn sidechain_cutoff(&self, id1: u16, id2: u16) -> [f64; 2] {
        let n = self.interaction_stride;
        if (id1 as usize) < n && (id2 as usize) < n {
            self.sidechain_cutoffs_dense[id1 as usize * n + id2 as usize]
        } else {
            self.sidechain_default_cutoffs
        }
    }

    #[inline]
    pub fn is_angular(&self, id: u16) -> bool {
        (id as usize) < self.angular_dense.len() && self.angular_dense[id as usize]
    }

    #[inline]
    pub fn lookup_protein_group(&self, res_name: &str, atom_name: &str) -> Option<&str> {
        if self.use_fast_default_protein_map {
            return match (res_name, atom_name) {
                ("ASP", "CG") | ("GLU", "CD") => Some("COO"),
                ("HIS", "CG") => Some("HIS"),
                ("CYS", "SG") => Some("CYS"),
                ("TYR", "OH") => Some("TYR"),
                ("LYS", "NZ") => Some("LYS"),
                ("ARG", "CZ") => Some("ARG"),
                ("THR", "OG1") | ("SER", "OG") => Some("ROH"),
                ("ASN", "CG") | ("GLN", "CD") => Some("AMD"),
                ("TRP", "NE1") => Some("TRP"),
                _ => None,
            };
        }
        let key = format!("{res_name}-{atom_name}");
        self.protein_group_mapping.get(&key).map(|s| s.as_str())
    }

    #[inline]
    pub fn vdw_for(&self, element: &str, atom_name: &str) -> f64 {
        if element == "C" && atom_name != "CA" && atom_name != "C" {
            return self.vdw_volume.get("C4").copied().unwrap_or(2.64);
        }
        self.vdw_volume.get(element).copied().unwrap_or(1.0)
    }
}

fn parse_f64(s: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|e| format!("failed to parse float '{s}': {e}"))
}
