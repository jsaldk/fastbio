//! Transition matrices and distance-matrix setup.
//! (FastTree.c 4610-4759 ReadMatrix..SetupDistanceMatrix, 9488-9655 CreateGTR..TransMatToDistanceMat)
//! OWNER: agent B
use crate::mathx::{tqli, tred2};
use crate::opts::opts;
use crate::types::*;
use std::ffi::{c_char, CString};

extern "C" {
    fn strtod(s: *const c_char, endp: *mut *mut c_char) -> f64;
}

/// C `strtod` on the bytes starting at `s` (stops at the first NUL or the end).
/// Returns the value and the number of bytes consumed (0 == no conversion).
fn c_strtod(s: &[u8]) -> (f64, usize) {
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    let cs = CString::new(&s[..end]).unwrap();
    let mut endp: *mut c_char = std::ptr::null_mut();
    // SAFETY: cs is a valid NUL-terminated string that outlives the call; endp points into it.
    let v = unsafe { strtod(cs.as_ptr(), &mut endp) };
    let used = endp as usize - cs.as_ptr() as usize;
    (v, used)
}

/// `sscanf(field, "%lf", &x) == 1`
fn sscanf_double(field: &[u8]) -> Option<f64> {
    let (v, used) = c_strtod(field);
    if used == 0 { None } else { Some(v) }
}

fn read_file_or_die(filename: &str) -> Vec<u8> {
    match std::fs::read(filename) {
        Ok(b) => b,
        Err(_) => {
            eprint!("Cannot read {}\n", filename);
            std::process::exit(1);
        }
    }
}

/// `fgets(buf, BUFFER_SIZE, fp)`: at most BUFFER_SIZE-1 bytes, through the first '\n'.
fn fgets<'a>(data: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    if *pos >= data.len() {
        return None;
    }
    let start = *pos;
    let maxlen = BUFFER_SIZE - 1;
    let mut end = start;
    while end < data.len() && end - start < maxlen {
        end += 1;
        if data[end - 1] == b'\n' {
            break;
        }
    }
    *pos = end;
    Some(&data[start..end])
}

/// Minimal C `strtok` over a NUL-terminated byte buffer.
struct Strtok {
    buf: Vec<u8>,
    pos: usize,
}

impl Strtok {
    fn new(line: &[u8]) -> Self {
        let mut buf = line.to_vec();
        buf.push(0);
        Strtok { buf, pos: 0 }
    }
    fn next(&mut self, delim: &[u8]) -> Option<(usize, usize)> {
        let mut p = self.pos;
        while self.buf[p] != 0 && delim.contains(&self.buf[p]) {
            p += 1;
        }
        if self.buf[p] == 0 {
            self.pos = p;
            return None;
        }
        let start = p;
        while self.buf[p] != 0 && !delim.contains(&self.buf[p]) {
            p += 1;
        }
        if self.buf[p] != 0 {
            self.buf[p] = 0;
            self.pos = p + 1;
        } else {
            self.pos = p;
        }
        Some((start, p))
    }
}

fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

pub fn read_matrix(filename: &str, codes: &mut [[f64; MAXCODES]; MAXCODES], check_codes: bool) {
    let o = opts();
    let n_codes = o.n_codes;
    let codes_string = o.codes_string;
    let data = read_file_or_die(filename);
    let mut pos = 0usize;
    let buf: &[u8] = match fgets(&data, &mut pos) {
        Some(b) => b,
        None => {
            eprint!("Error reading header line for {}:\n{}\n", filename, "");
            std::process::exit(1);
        }
    };
    if check_codes {
        // bytes past the line read are the C string's NUL terminator
        let at = |k: usize| -> u8 { if k < buf.len() { buf[k] } else { 0 } };
        let mut i_buf_pos = 0usize;
        let mut i = 0usize;
        while i < n_codes {
            if at(i_buf_pos) != codes_string[i] {
                eprint!(
                    "Header line\n{}\nin file {} does not have expected code {} # {} in {}\n",
                    lossy(buf), filename, codes_string[i] as char, i, lossy(codes_string)
                );
                std::process::exit(1);
            }
            i_buf_pos += 1;
            let c = at(i_buf_pos);
            if c != b'\n' && c != b'\r' && c != 0 && c != b'\t' {
                eprint!("Header line in {} should be tab-delimited\n", filename);
                std::process::exit(1);
            }
            if c == 0 && i < n_codes - 1 {
                eprint!("Header line in {} ends prematurely\n", filename);
                std::process::exit(1);
            }
            i += 1;
            i_buf_pos += 1;
        } /* end loop over codes */
        /* Should be at end, but allow \n because of potential DOS \r\n */
        let c = at(i_buf_pos);
        if c != 0 && c != b'\n' && c != b'\r' {
            eprint!("Header line in {} has too many entries\n", filename);
            std::process::exit(1);
        }
    }
    for i_line in 0..n_codes {
        let line = match fgets(&data, &mut pos) {
            Some(b) => b,
            None => {
                eprint!("Cannot read line {} from file {}\n", i_line + 2, filename);
                std::process::exit(1);
            }
        };
        let mut tok = Strtok::new(line);
        let _ = tok.next(b"\t\r\n");
        let mut field = tok.next(b"\t"); /* ignore first column */
        let mut i_column = 0usize;
        while i_column < n_codes {
            let Some((s, e)) = field else { break };
            let fb = &tok.buf[s..e];
            match sscanf_double(fb) {
                Some(v) => codes[i_line][i_column] = v,
                None => {
                    eprint!("Cannot parse field {} in file {}\n", lossy(fb), filename);
                    std::process::exit(1);
                }
            }
            i_column += 1;
            field = tok.next(b"\t");
        }
    }
}

pub fn read_vector(filename: &str, codes: &mut [f64; MAXCODES]) {
    let n_codes = opts().n_codes;
    let data = read_file_or_die(filename);
    let mut pos = 0usize;
    for i in 0..n_codes {
        /* fscanf(fp, "%lf", &codes[i]): skip white space, then parse */
        while pos < data.len() && matches!(data[pos], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            pos += 1;
        }
        let (v, used) = c_strtod(&data[pos..]);
        if used == 0 {
            eprint!("Cannot read {} entry of {}\n", i + 1, filename);
            std::process::exit(1);
        }
        codes[i] = v;
        pos += used;
    }
}

pub fn read_distance_matrix(prefix: &str) -> DistanceMatrix {
    let mut dmat = DistanceMatrix::default();

    if prefix.len() > BUFFER_SIZE - 20 {
        eprint!("Filename {} too long\n", prefix);
        std::process::exit(1);
    }

    read_matrix(&format!("{}.distances", prefix), &mut dmat.distances, true);
    read_matrix(&format!("{}.inverses", prefix), &mut dmat.eigeninv, false);
    read_vector(&format!("{}.eigenvalues", prefix), &mut dmat.eigenval);

    if opts().verbose > 1 {
        eprint!("Read distance matrix from {}\n", prefix);
    }
    setup_distance_matrix(&mut dmat);
    dmat
}

/// set eigentot, code_freq, gap_freq
pub fn setup_distance_matrix(dmat: &mut DistanceMatrix) {
    let n_codes = opts().n_codes;
    /* Check that the eigenvalues and eigen-inverse are consistent with the
       distance matrix and that the matrix is symmetric */
    for i in 0..n_codes {
        for j in 0..n_codes {
            if (dmat.distances[i][j] - dmat.distances[j][i]).abs() > 1e-6 {
                eprint!(
                    "Distance matrix not symmetric for {},{}: {:.6} vs {:.6}\n",
                    i + 1, j + 1, dmat.distances[i][j], dmat.distances[j][i]
                );
                std::process::exit(1);
            }
            let mut total = 0.0;
            for k in 0..n_codes {
                total += dmat.eigenval[k] * dmat.eigeninv[k][i] * dmat.eigeninv[k][j];
            }
            if (total - dmat.distances[i][j]).abs() > 1e-6 {
                eprint!(
                    "Distance matrix entry {},{} should be {:.6} but eigen-representation gives {:.6}\n",
                    i + 1, j + 1, dmat.distances[i][j], total
                );
                std::process::exit(1);
            }
        }
    }

    /* And compute eigentot */
    for k in 0..n_codes {
        dmat.eigentot[k] = 0.0;
        for j in 0..n_codes {
            dmat.eigentot[k] += dmat.eigeninv[k][j];
        }
    }

    /* And compute codeFreq */
    for code in 0..n_codes {
        for k in 0..n_codes {
            dmat.code_freq[code][k] = dmat.eigeninv[k][code];
        }
    }
    /* And gapFreq */
    for code in 0..n_codes {
        let mut gap_freq = 0.0;
        for k in 0..n_codes {
            gap_freq += dmat.code_freq[k][code];
        }
        dmat.gap_freq[code] = gap_freq / n_codes as f64;
    }

    if opts().verbose > 10 {
        eprint!("Made codeFreq\n");
    }
}

/// r = rates ac ag at cg ct gt; f = frequencies acgt
pub fn create_gtr(gtrrates: &[f64; 6], gtrfreq: &[f64; 4]) -> Box<TransMat> {
    let n_codes = opts().n_codes;
    let r = gtrrates;
    let f = gtrfreq;
    let mut matrix = [[0.0f64; MAXCODES]; MAXCODES];
    assert!(n_codes == 4);
    /* Place rates onto a symmetric matrix, but correct by f(target), so that
       stationary distribution f[] is maintained
       Leave diagonals as 0 (CreateTransitionMatrix will fix them) */
    let mut imat = 0usize;
    for i in 0..n_codes {
        matrix[i][i] = 0.0;
        for j in (i + 1)..n_codes {
            let rate = r[imat];
            imat += 1;
            assert!(rate > 0.0);
            /* Want t(matrix) * f to be 0 */
            matrix[i][j] = rate * f[i];
            matrix[j][i] = rate * f[j];
        }
    }
    /* Compute average mutation rate */
    let mut total_rate = 0.0;
    for i in 0..n_codes {
        for j in 0..n_codes {
            total_rate += f[i] * matrix[i][j];
        }
    }
    assert!(total_rate > 1e-6);
    let inv = 1.0 / total_rate;
    for i in 0..n_codes {
        for j in 0..n_codes {
            matrix[i][j] *= inv;
        }
    }
    let mut stat = [0.0f64; MAXCODES];
    stat[..4].copy_from_slice(f);
    create_transition_matrix(&matrix, &stat)
}

pub fn create_transition_matrix(matrix: &[[f64; MAXCODES]; MAXCODES], stat: &[f64; MAXCODES]) -> Box<TransMat> {
    let o = opts();
    let n = o.n_codes;
    let approx_ml_near_t = o.approx_ml_near_t;
    let mut transmat: Box<TransMat> = Box::default();
    let mut sqrtstat = [0.0f64; 20];
    for i in 0..n {
        transmat.stat[i] = stat[i];
        transmat.statinv[i] = 1.0 / stat[i];
        sqrtstat[i] = stat[i].sqrt();
    }

    let mut sym = [0.0f64; 20 * 20]; /* symmetrized matrix M' */
    /* set diagonals so columns sums are 0 before symmetrization */
    for i in 0..n {
        for j in 0..n {
            sym[n * i + j] = matrix[i][j];
        }
    }
    for j in 0..n {
        let mut sum = 0.0;
        sym[n * j + j] = 0.0;
        for i in 0..n {
            sum += sym[n * i + j];
        }
        sym[n * j + j] = -sum;
    }
    /* M' = S**-1 M S */
    for i in 0..n {
        for j in 0..n {
            sym[n * i + j] *= sqrtstat[j] / sqrtstat[i];
        }
    }

    /* eigen decomposition of M' -- note that eigenW is the transpose of what we want,
       which is eigenvectors in columns */
    let mut eigen_w = [0.0f64; 20 * 20];
    let mut eval = [0.0f64; 20];
    let mut e = [0.0f64; 20];
    for i in 0..n * n {
        eigen_w[i] = sym[i];
    }
    tred2(&mut eigen_w, n as i32, n as i32, &mut eval, &mut e);
    tqli(&mut eval, &mut e, n as i32, n as i32, &mut eigen_w);

    /* save eigenvalues */
    for i in 0..n {
        transmat.eigenval[i] = eval[i];
    }

    /* compute eigen decomposition of M into t(codeFreq): V = S*W */
    /* compute inverse of V in eigeninv: V**-1 = t(W) S**-1  */
    for i in 0..n {
        for j in 0..n {
            transmat.eigeninv[i][j] = eigen_w[n * i + j] / sqrtstat[j];
            transmat.eigeninv_t[j][i] = transmat.eigeninv[i][j];
        }
    }
    for i in 0..n {
        for j in 0..n {
            transmat.code_freq[i][j] = eigen_w[j * n + i] * sqrtstat[i];
        }
    }
    /* codeFreq[NOCODE] is the rotation of (1,1,...) not (1/nCodes,1/nCodes,...), which
       gives correct posterior probabilities */
    let nocode = NOCODE as usize;
    for j in 0..n {
        transmat.code_freq[nocode][j] = 0.0;
        for i in 0..n {
            transmat.code_freq[nocode][j] += transmat.code_freq[i][j];
        }
    }
    /* save some posterior probabilities for approximating later:
       first, we compute P(B | A, t) for t = approxMLnearT, by using
       V * exp(L*t) * V**-1 */
    let mut expvalues = [0.0f64; MAXCODES];
    for i in 0..n {
        expvalues[i] = (approx_ml_near_t * transmat.eigenval[i]).exp();
    }
    let mut lvinv = [[0.0f64; MAXCODES]; MAXCODES]; /* exp(L*t) * V**-1 */
    for i in 0..n {
        for j in 0..n {
            lvinv[i][j] = transmat.eigeninv[i][j] * expvalues[i];
        }
    }
    /* matrix transform for converting A -> B given t: transt[i][j] = P(j->i | t) */
    let mut transt = [[0.0f64; MAXCODES]; MAXCODES];
    for i in 0..n {
        for j in 0..n {
            transt[i][j] = 0.0;
            for k in 0..n {
                transt[i][j] += transmat.code_freq[i][k] * lvinv[k][j];
            }
        }
    }
    /* nearP[i][j] = P(parent = j | both children are i) = P(j | i,i) ~ stat(j) * P(j->i | t)**2 */
    for i in 0..n {
        let mut near_p = [0.0f64; MAXCODES];
        let mut tot = 0.0;
        for j in 0..n {
            assert!(transt[j][i] > 0.0);
            assert!(transmat.stat[j] > 0.0);
            near_p[j] = transmat.stat[j] * transt[i][j] * transt[i][j];
            tot += near_p[j];
        }
        assert!(tot > 0.0);
        for j in 0..n {
            near_p[j] *= 1.0 / tot;
        }
        /* save nearP in transmat->nearP[i][] */
        for j in 0..n {
            transmat.near_p[i][j] = near_p[j];
        }
        /* multiply by 1/stat and rotate nearP */
        for j in 0..n {
            near_p[j] /= transmat.stat[j];
        }
        for j in 0..n {
            let mut rot = 0.0;
            for k in 0..n {
                // upstream multiplies by codeFreq[i][j] (not [k][j]); kept as is
                rot += near_p[k] * transmat.code_freq[i][j];
            }
            transmat.near_freq[i][j] = rot;
        }
    }
    transmat
}

/// Upstream leaves eigenval/gapFreq uninitialized (mymalloc); they are zero here.
pub fn trans_mat_to_distance_mat(transmat: Option<&TransMat>) -> Option<DistanceMatrix> {
    let transmat = transmat?;
    let n = opts().n_codes;
    let mut dmat = DistanceMatrix::default();
    for i in 0..n {
        for j in 0..n {
            dmat.distances[i][j] = 0.0; /* never actually used */
            dmat.eigeninv[i][j] = transmat.eigeninv[i][j];
            dmat.code_freq[i][j] = transmat.code_freq[i][j];
        }
    }
    /* eigentot . rotated-vector is the total frequency of the unrotated vector
       (used to normalize in NormalizeFreq()). For transition matrices, we rotate by
       transpose of eigenvectors, so we need to multiply by the inverse matrix by 1....1
       to get this vector, or in other words, sum the columns */
    for i in 0..n {
        dmat.eigentot[i] = 0.0;
        for j in 0..n {
            dmat.eigentot[i] += transmat.eigeninv[i][j];
        }
    }
    Some(dmat)
}

#[cfg(test)]
mod tests {
    //! Expected values from an instrumented gcc -O2 -DUSE_DOUBLE build of FastTree.c 2.1.8
    //! (scratch-b/dump.c): FNV-1a hashes over every field's bit pattern plus "%.17g" spot values.
    use super::*;
    use crate::matrices::*;
    use crate::mathx::testutil::{assert_bits, Fnv};
    use crate::opts::{set_opts, Opts};

    const HASH_BLOSUM_SETUP: u64 = 0x3B12A48DF1C4BA3E;
    const HASH_JTT: u64 = 0xC4E96645DF6B7BF0;
    const HASH_WAG: u64 = 0x7FD39E2CCA79D643;
    const HASH_LG: u64 = 0x5175440EFBC579BD;
    const HASH_JTT_DIST: u64 = 0xEC735D5883DA3E93;
    const HASH_GTR: u64 = 0x0D6AE8575709D253;
    const HASH_GTR_DIST: u64 = 0x77B7422029C7575A;
    const BLOSUM_SETUP_EIGENTOT: [f64; 20] = [-4.4648572779172966, -0.0096871826953444373, -0.070290935967832924, 0.021454760706413833, 0.02651920597917494, 0.033094280693780065, -0.049761852997955561, 0.10643222468509678, -0.089740883900188584, 0.027620425560238249, 0.015225867444185526, -0.026970746791229072, 0.038815433032580449, 0.11120985380855972, 0.022432865552248396, 0.0093017546247317895, 0.031351253882569541, -0.11789743177122217, 0.065053292912488209, 0.024448708896010529];
    const BLOSUM_SETUP_GAPFREQ: [f64; 20] = [-0.22324286389586484, -0.00048435913476722187, -0.0035145467983916461, 0.0010727380353206916, 0.001325960298958747, 0.0016547140346890032, -0.0024880926498977779, 0.005321611234254839, -0.0044870441950094295, 0.0013810212780119124, 0.00076129337220927633, -0.0013485373395614535, 0.0019407716516290224, 0.0055604926904279858, 0.0011216432776124199, 0.0004650877312365895, 0.0015675626941284771, -0.0058948715885611081, 0.0032526646456244104, 0.0012224354448005265];
    const GTR_CODEFREQ0: [f64; 4] = [0.27386127875258304, -0.12247448713915891, -1.0971354589302191e-18, 0.10000000000000002];
    const GTR_CODEFREQNOCODE: [f64; 4] = [5.5511151231257827e-17, -5.5511151231257827e-17, -1.1102230246251565e-16, 1.0];
    const GTR_EIGENINVLAST: [f64; 4] = [1.0000000000000002, 0.99999999999999989, 1.0000000000000002, 1.0];
    const GTR_EIGENVAL: [f64; 4] = [-1.1666666666666667, -0.83333333333333337, -1.3333333333333333, -6.114900252818245e-17];
    const GTR_NEARFREQ0: [f64; 4] = [2.7280077841203583, -1.2200021696883387, -1.0928869118806996e-17, 0.99612760027493608];
    const GTR_NEARP0: [f64; 4] = [0.99419140041240384, 0.00069542585203794883, 0.0037223220314821833, 0.0013908517040758877];
    const GTR_DIST_EIGENTOT: [f64; 4] = [1.8257418583505536, -0.81649658092772681, 0.91287092917527657, 4.0];
    const JTT_CODEFREQ0: [f64; 20] = [0.011075776569152693, -0.053491026453771823, -0.029699490573719931, -0.037343145004290583, 0.037036351124516427, 0.058916769429392585, -0.014407900872570168, -0.038831100049090531, -0.11401139655179912, -0.036111006609059207, -0.042170051157862209, 0.050392443779653288, -0.046345611618972389, -0.017888235824358088, 0.010800235827763681, 0.12900441925241776, 0.10295861174460272, 0.042614116706971857, -0.093676792959879532, 0.076747983302788952];
    const JTT_CODEFREQNOCODE: [f64; 20] = [7.306865060160983e-07, 6.0225306790229194e-07, 1.2296676425195552e-07, 4.5251781835564664e-07, -5.7627259565217609e-07, 1.6249672072504717e-07, 3.7354165501393699e-07, 1.0893701112013598e-07, -3.7798198248423232e-07, 5.7481896922895181e-07, 3.0805084032248242e-08, -4.8490341843579476e-07, 8.5434195754149553e-08, 3.4833125317035134e-07, -1.6883921417215619e-07, -1.295226103766034e-07, 1.7932345550142337e-07, -4.8521854297076811e-08, 1.1891414847253756e-07, 0.99999999499871983];
    const JTT_EIGENINVLAST: [f64; 20] = [1.0000012157049394, 1.0000014391472394, 0.99999978796371269, 0.999999102634888, 0.99999946709902576, 0.99999857991278263, 0.99999718152101169, 1.0000029306763349, 1.0000030251848135, 1.0000011515565701, 0.99999909659346775, 0.99999861580745619, 1.0000011320863944, 0.99999739851249003, 0.99999989080726503, 1.0000004031220004, 1.0000012816471793, 0.99999761327907388, 0.99999811004268113, 1.0000004353083844];
    const JTT_EIGENVAL: [f64; 20] = [-0.71685426054018897, -0.6500038109688272, -0.60941421291062614, -0.76456530748224327, -0.55981324420510692, -0.85506545445029625, -1.0492183210682342, -0.99682555057736288, -1.1695668996991846, -0.45436081826060315, -1.2685489809167689, -1.2986386941775681, -1.3976013756976393, -0.31171954770798643, -0.34428523837168029, -1.523270368443616, -1.6107608357580663, -1.800970053702869, -1.8886382976989409, 2.7263781421371647e-07];
    const JTT_NEARFREQ0: [f64; 20] = [0.144731839183108, -0.69898978099726505, -0.3880957571415421, -0.48797861022271743, 0.4839696053287853, 0.76989025058451843, -0.18827411143907843, -0.50742234573968925, -1.4898349571924323, -0.47187773865343807, -0.55105382673768255, 0.65849929561359355, -0.60561763464618557, -0.23375311468553459, 0.14113123221689511, 1.6857551020984105, 1.3454035610503357, 0.55685661837393641, -1.2241141241165177, 1.0028982354107632];
    const JTT_NEARP0: [f64; 20] = [0.9883387226392778, 7.644414507332556e-05, 8.0651175798417081e-05, 0.00013965304976718348, 2.9516478814402722e-05, 5.7710007273894467e-05, 0.00025663392579639591, 0.00087418267535827922, 9.7065280699058672e-06, 6.8076240955144445e-05, 4.6468079599712512e-05, 3.8389989764774752e-05, 3.6664721621300109e-05, 5.8530828515013983e-06, 0.00071984976039677728, 0.0031693186183447786, 0.0041867247185846225, 8.0909224481438273e-07, 2.6660395185387104e-06, 0.0018619590308885851];
    const JTT_DIST_EIGENTOT: [f64; 20] = [1.7067938867832926, 1.5075213501062499, 1.6784031572658609, -1.3065081379145562, 2.3222905515123875, -0.36410121102426357, -2.5241980268793571, 0.9336098808804022, 2.6117175859652297, 3.7612149831454271, 3.9316474284469209, 1.212298442211835, -0.89661245364063291, 6.5433713907478754, 0.48221051911344948, 0.26342404143247145, -0.13243875077428602, 0.64563147181137925, -0.25494226974437728, 19.999997858607713];
    const LG_CODEFREQ0: [f64; 20] = [0.085369651279176534, 0.035505047467892785, -0.03694070741816171, 0.035748496199532666, -0.13677226317388599, 0.030711025833773213, -0.14146261556445069, -0.014269546708426046, 0.014217863660033948, -0.10238492335587665, -0.0033423189828078559, 0.010334051537208734, 0.050607389794500843, 0.0013924822870345012, -0.026504276254396116, -0.016049282326319369, 0.01974322414913934, -0.073397544260591835, -0.07906596111904865, 0.040686916999984224];
    const LG_CODEFREQNOCODE: [f64; 20] = [-1.858919455866026e-09, -2.3996056391917264e-09, -7.6884700793422578e-09, -3.666480591357768e-09, 1.7370549519179351e-09, -4.9405545488045988e-09, -6.0218626612984494e-10, 6.0383972128041918e-12, 2.6597361700228528e-09, 3.0370815966296316e-09, -5.3959763168104358e-09, -4.1670962583340021e-09, 5.3159130049273973e-09, -3.7102221121798618e-09, 5.6152645866447415e-09, 8.0641277336312989e-10, -9.3264030526230002e-09, -4.7621905030492684e-10, -1.0000004999998757, 2.1725381216253226e-09];
    const LG_EIGENINVLAST: [f64; 20] = [0.51459435155419808, 0.014486223789291723, 0.053258331667423824, 0.0051427599723957986, 0.21351051722007122, 0.040621188876013417, -0.004015636281264676, -0.017123965933368016, -0.0024834577156706058, 2.850510530892338, -0.28372312859547871, -0.018262598948090826, -0.57601918229999949, 0.003668222272869579, 0.014073972229759391, -0.46594431191739338, 0.36434034078164979, 0.019898316016028973, 0.0056261657035684741, -2.5145589253135521];
    const LG_EIGENVAL: [f64; 20] = [-0.98565523013520695, -1.0048426483974933, -0.91682364423267093, -1.0633771729962227, -1.251743297158266, -1.1683943816062334, -1.3370743894549151, -1.4335179502017832, -1.4587299133813185, -0.75391442667306641, -0.60825341198349614, -0.5461721931502399, -0.48767794356163185, -0.43276500638768528, -0.40553163871258541, -1.6534242439853837, -0.26718047039606047, -1.7991131407342122, 2.3363674816342196e-09, -2.116158589187898];
    const LG_NEARFREQ0: [f64; 20] = [1.0845849801189238, 0.45107647302149523, -0.46931591988918731, 0.45416938524274991, -1.7376332234292822, 0.39017047445149122, -1.7972221485103459, -0.18128850008362829, 0.18063188901432078, -1.3007567490145906, -0.042462736033267348, 0.13128971376933998, 0.6429452859616831, 0.017690893086354367, -0.33672551666440331, -0.2038992814424202, 0.25082923557052028, -0.93248447065016127, -1.0044992873164529, 0.51690991358532168];
    const LG_NEARP0: [f64; 20] = [0.99107493679943248, 4.8135031164353744e-05, 2.9696807270018572e-05, 4.3962559294122006e-05, 0.00029295163274129269, 0.00014873272316754334, 0.00029152397974166613, 0.00091468392941471556, 1.4575611577736494e-05, 2.7670349432001839e-05, 7.2644181470032378e-05, 8.2818338545044231e-05, 0.00010254437724661868, 1.339670028398539e-05, 0.00024241572992347786, 0.0042418095406336368, 0.00093281729795023627, 1.9489811615138928e-06, 8.1170926012374118e-06, 0.0014146183369482413];
    const WAG_CODEFREQ0: [f64; 20] = [-0.00056019873816114704, -0.017001308093099694, -0.0097475497056314277, 0.02138015786054397, 0.013908698929585586, 0.031101361965236121, -0.093397682077842173, 0.050859640656521612, -0.064649051909408506, -0.013189112013354886, -0.1429758260914108, -0.15461323250214098, -0.029323744788765222, 0.071271990511698469, 0.031825538998141563, 0.035561727618148742, 0.013251487098980474, 0.075958979596508311, 0.054297251838054617, 0.086627985926051476];
    const WAG_CODEFREQNOCODE: [f64; 20] = [3.1148958063928478e-07, -4.8493596055410038e-08, -1.7212378045734431e-07, -3.5129981196084514e-07, -6.8480888565369824e-07, 2.7055801034986393e-07, 3.5702912004609288e-07, 2.759054432491248e-07, -2.1805570692146059e-07, 9.4863754004914647e-09, 4.7489556395836907e-07, 2.0428032829894471e-07, -1.8773202246913367e-07, 2.4495243032551794e-07, 1.806034780234278e-08, -6.1077193858061207e-09, -3.5951614379969854e-07, 4.5075307084085914e-08, 5.9135630458423405e-08, 0.99999999999922928];
    const WAG_EIGENINVLAST: [f64; 20] = [1.0000009918981236, 1.000001021417442, 0.99999764310913186, 0.99999810696241587, 0.99999902686386599, 1.0000006172730715, 1.0000009612400671, 0.99999887065188153, 1.0000011201291719, 1.0000018517305245, 0.99999984482378379, 0.99999955757348358, 0.9999996982290531, 0.99999860704601096, 1.0000018363336443, 1.0000001956934299, 0.99999974993378327, 0.99999542974468136, 1.0000003949605529, 1.0000007922434382];
    const WAG_EIGENVAL: [f64; 20] = [-0.55499750647566226, -0.55037899563918091, -0.48893261900103852, -0.62967224081101769, -0.45515944294394195, -0.7907409917243895, -0.85502518462792332, -0.93428407878491737, -1.0050212316219234, -1.071218841887208, -1.2188401003801863, -1.2762113524912704, -1.3890444849201848, -1.4070274035540815, -1.5483104523902345, -0.35122771196045954, -1.6655486543055398, -1.7075342267710421, -1.7791694247305374, -5.4979266603639298e-08];
    const WAG_NEARFREQ0: [f64; 20] = [-0.0064893130032078463, -0.19694226738575396, -0.11291510805933466, 0.24766663500615324, 0.16111764392353764, 0.36027655699649785, -1.0819138842880904, 0.58915542818645816, -0.7488912498765784, -0.15278198656778896, -1.6562245221132221, -1.7910316318055006, -0.33968473221684287, 0.82561102566965483, 0.36866538602471671, 0.41194520038816018, 0.15350453631068012, 0.87990486309204574, 0.62897653705492862, 1.00349407668591];
    const WAG_NEARP0: [f64; 20] = [0.99171122554669677, 7.5713774832003475e-05, 7.3497330829535524e-05, 0.00016738803712183418, 9.9077906143674351e-05, 0.00015067667031822487, 0.00062330372695436169, 0.00077478397636524779, 1.5828063636327529e-05, 2.4801766723729528e-05, 7.7211287305437216e-05, 0.00025004247713256351, 7.2088447255929698e-05, 1.0736315587676795e-05, 0.00044065640865642878, 0.003058380464156225, 0.0012041845677209042, 1.4934311185649638e-06, 1.2586893280679506e-05, 0.0011563229081638956];

    fn hash_transmat(t: &TransMat, n: usize) -> u64 {
        let mut h = Fnv::new();
        for i in 0..n { h.add(t.stat[i]); }
        for i in 0..n { h.add(t.statinv[i]); }
        for i in 0..n { for j in 0..n { h.add(t.code_freq[i][j]); } }
        for j in 0..n { h.add(t.code_freq[NOCODE as usize][j]); }
        for i in 0..n { for j in 0..n { h.add(t.eigeninv[i][j]); } }
        for i in 0..n { for j in 0..n { h.add(t.eigeninv_t[i][j]); } }
        for i in 0..n { h.add(t.eigenval[i]); }
        for i in 0..n { for j in 0..n { h.add(t.near_p[i][j]); } }
        for i in 0..n { for j in 0..n { h.add(t.near_freq[i][j]); } }
        h.0
    }

    fn hash_dmat(d: &DistanceMatrix, n: usize, with_eigenval_gap: bool) -> u64 {
        let mut h = Fnv::new();
        for i in 0..n { for j in 0..n { h.add(d.distances[i][j]); } }
        for i in 0..n { for j in 0..n { h.add(d.eigeninv[i][j]); } }
        if with_eigenval_gap { for i in 0..n { h.add(d.eigenval[i]); } }
        for i in 0..n { h.add(d.eigentot[i]); }
        for i in 0..n { for j in 0..n { h.add(d.code_freq[i][j]); } }
        if with_eigenval_gap { for i in 0..n { h.add(d.gap_freq[i]); } }
        h.0
    }

    fn check_transmat(t: &TransMat, n: usize, hash: u64, spots: [(&str, &[f64]); 6]) {
        // spot values first: a mismatch there is more informative than the hash
        let nc = NOCODE as usize;
        let got: [Vec<f64>; 6] = [
            t.eigenval[..n].to_vec(),
            t.code_freq[0][..n].to_vec(),
            t.code_freq[nc][..n].to_vec(),
            t.near_p[0][..n].to_vec(),
            t.near_freq[0][..n].to_vec(),
            t.eigeninv[n - 1][..n].to_vec(),
        ];
        for (g, (what, want)) in got.iter().zip(spots.iter()) {
            assert_bits(g, want, what);
        }
        assert_eq!(hash_transmat(t, n), hash, "transmat hash");
    }

    /// One test so the global n_codes option is switched 20 -> 4 without racing.
    #[test]
    fn transmat_and_distance_setup_match_upstream() {
        let _g = crate::opts::test_guard();
        set_opts(Opts { n_codes: 20, ..Opts::default() });
        let mut b = blosum45();
        setup_distance_matrix(&mut b);
        assert_bits(&b.eigentot, &BLOSUM_SETUP_EIGENTOT, "blosum eigentot");
        assert_bits(&b.gap_freq, &BLOSUM_SETUP_GAPFREQ, "blosum gapFreq");
        assert_eq!(hash_dmat(&b, 20, true), HASH_BLOSUM_SETUP, "blosum setup hash");

        // ReadDistanceMatrix on BLOSUM45 written as text (\n, \r\n and whitespace-separated
        // eigenvalues) must reproduce the built-in matrix after setup exactly.
        let dir = std::env::current_exe().unwrap().parent().unwrap()
            .join(format!("ft_b_readmat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = blosum45();
        let codes = crate::opts::CODES_STRING_AA;
        let mut dist = String::new();
        let mut inv = String::from("ignored header\r\n");
        for c in codes.iter() {
            dist.push_str(&format!("{}\t", *c as char));
        }
        dist.pop();
        dist.push('\n');
        for i in 0..20 {
            dist.push(codes[i] as char);
            inv.push_str(&format!("row{i}"));
            for j in 0..20 {
                dist.push_str(&format!("\t{:?}", raw.distances[i][j]));
                inv.push_str(&format!("\t{:?}", raw.eigeninv[i][j]));
            }
            dist.push('\n');
            inv.push_str("\r\n");
        }
        let ev: Vec<String> = raw.eigenval.iter().map(|v| format!("{v:?}")).collect();
        let prefix = dir.join("bl").to_str().unwrap().to_string();
        std::fs::write(format!("{prefix}.distances"), dist).unwrap();
        std::fs::write(format!("{prefix}.inverses"), inv).unwrap();
        std::fs::write(format!("{prefix}.eigenvalues"), ev.join(" \n ") + "\n").unwrap();
        let rd = read_distance_matrix(&prefix);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(hash_dmat(&rd, 20, true), HASH_BLOSUM_SETUP, "read_distance_matrix hash");

        let jtt = create_transition_matrix(&MATRIX_JTT92, &STAT_JTT92);
        check_transmat(&jtt, 20, HASH_JTT, [("jtt eigenval", &JTT_EIGENVAL), ("jtt codeFreq0", &JTT_CODEFREQ0),
            ("jtt codeFreqNOCODE", &JTT_CODEFREQNOCODE), ("jtt nearP0", &JTT_NEARP0),
            ("jtt nearFreq0", &JTT_NEARFREQ0), ("jtt eigeninvLast", &JTT_EIGENINVLAST)]);
        let wag = create_transition_matrix(&MATRIX_WAG01, &STAT_WAG01);
        check_transmat(&wag, 20, HASH_WAG, [("wag eigenval", &WAG_EIGENVAL), ("wag codeFreq0", &WAG_CODEFREQ0),
            ("wag codeFreqNOCODE", &WAG_CODEFREQNOCODE), ("wag nearP0", &WAG_NEARP0),
            ("wag nearFreq0", &WAG_NEARFREQ0), ("wag eigeninvLast", &WAG_EIGENINVLAST)]);
        let lg = create_transition_matrix(&MATRIX_LG08, &STAT_LG08);
        check_transmat(&lg, 20, HASH_LG, [("lg eigenval", &LG_EIGENVAL), ("lg codeFreq0", &LG_CODEFREQ0),
            ("lg codeFreqNOCODE", &LG_CODEFREQNOCODE), ("lg nearP0", &LG_NEARP0),
            ("lg nearFreq0", &LG_NEARFREQ0), ("lg eigeninvLast", &LG_EIGENINVLAST)]);
        let dj = trans_mat_to_distance_mat(Some(&jtt)).unwrap();
        assert_bits(&dj.eigentot, &JTT_DIST_EIGENTOT, "jtt dist eigentot");
        assert_eq!(hash_dmat(&dj, 20, false), HASH_JTT_DIST, "jtt dist hash");
        assert!(trans_mat_to_distance_mat(None).is_none());

        set_opts(Opts { n_codes: 4, codes_string: crate::opts::CODES_STRING_NT, ..Opts::default() });
        let gtr = create_gtr(&[1.0, 2.0, 1.0, 1.0, 2.0, 1.0], &[0.1, 0.2, 0.3, 0.4]);
        check_transmat(&gtr, 4, HASH_GTR, [("gtr eigenval", &GTR_EIGENVAL), ("gtr codeFreq0", &GTR_CODEFREQ0),
            ("gtr codeFreqNOCODE", &GTR_CODEFREQNOCODE), ("gtr nearP0", &GTR_NEARP0),
            ("gtr nearFreq0", &GTR_NEARFREQ0), ("gtr eigeninvLast", &GTR_EIGENINVLAST)]);
        let dg = trans_mat_to_distance_mat(Some(&gtr)).unwrap();
        assert_bits(&dg.eigentot[..4], &GTR_DIST_EIGENTOT, "gtr dist eigentot");
        assert_eq!(hash_dmat(&dg, 4, false), HASH_GTR_DIST, "gtr dist hash");
        set_opts(Opts::default());
    }
}
