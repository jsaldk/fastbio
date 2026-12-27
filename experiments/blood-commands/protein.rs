// Read the compact BWT and build a sorted position list per symbol.
struct Protein<'a> {
    ids: Vec<&'a [u8]>,
    symbols: [u8; 256],
    starts: Vec<usize>,
    rows: Vec<usize>,
    owner: Vec<usize>,
}

fn read(db: &[u8], p: usize, n: usize) -> usize {
    db[p..p + n]
        .iter()
        .rev()
        .fold(0, |v, &x| v * 256 + x as usize)
}

impl<'a> Protein<'a> {
    fn open(db: &'a [u8]) -> Self {
        let n = read(db, 0, 8);
        let docs = read(db, 8, 4);
        let k = read(db, 12, 4);
        assert!(n <= db.len() && docs > 0 && docs <= n && k == 21);
        assert_eq!(&db[17..16 + k], b"ACDEFGHIKLMNPQRSTVWY");
        let mut symbols = [0; 256];
        for i in 1..k {
            symbols[db[16 + i] as usize] = i as u8;
        }
        let h = 16 + k;
        assert!(read(db, h, 8) == n && read(db, h + 48, 4) == docs);
        let mut p = h + 52;
        let mut ids = Vec::new();
        for _ in 0..docs {
            let end = p + 1 + db[p] as usize;
            ids.push(&db[p + 1..end]);
            p = end;
        }
        p += 12 * docs + read(db, h + 8, 8) * read(db, h + 20, 4);
        assert_eq!(read(db, p, 4), k);
        assert_eq!(read(db, p + 4, 8), n);
        let raw = p + 20;
        let bounds = raw + n + k * (8 * read(db, p + 12, 4) + 2 * read(db, p + 16, 4));
        let mut decode = [0; 256];
        for i in 0..k {
            let l = read(db, bounds + 4 * i, 4);
            let r = read(db, bounds + 4 * i + 4, 4);
            assert!(l < r && r <= 256);
            decode[l..r].fill(i);
        }
        let bwt = &db[raw..raw + n];
        let mut starts = vec![0; k + 1];
        for &c in bwt {
            starts[1 + decode[c as usize]] += 1;
        }
        for i in 0..k {
            starts[i + 1] += starts[i]
        }
        assert_eq!(starts[1], docs);
        let mut cursor = starts.clone();
        let mut rows = vec![0; n];
        let mut next = vec![0; n];
        for (i, &c) in bwt.iter().enumerate() {
            let slot = &mut cursor[decode[c as usize]];
            next[i] = *slot;
            rows[*slot] = i;
            *slot += 1;
        }
        let mut owner = vec![usize::MAX; n];
        for i in 0..docs {
            let mut j = i;
            let mut steps = 0;
            while next[j] >= docs {
                j = next[j];
                steps += 1;
                assert!(steps < n)
            }
            let id = next[j];
            j = i;
            loop {
                owner[j] = id;
                j = next[j];
                if j < docs {
                    break;
                }
            }
        }
        Self {
            ids,
            symbols,
            starts,
            rows,
            owner,
        }
    }

    fn rank(&self, c: usize, row: usize) -> usize {
        let start = self.starts[c];
        start + self.rows[start..self.starts[c + 1]].partition_point(|&x| x < row)
    }

    fn search(&self, name: &[u8], seq: &[u8], out: &mut Vec<u8>) {
        use std::io::Write;
        let mut best = 11;
        let mut eligible = false;
        let mut ids = Vec::new();
        for frag in seq.split(|&x| x == 0) {
            eligible |= frag.len() >= 11;
            for e in (1..=frag.len()).rev() {
                if e < best {
                    break;
                }
                let (mut a, mut b, mut i) = (0, self.rows.len(), e);
                while i > 0 {
                    let c = frag[i - 1] as usize;
                    let (l, r) = (self.rank(c, a), self.rank(c, b));
                    if l >= r {
                        break;
                    }
                    (a, b) = (l, r);
                    i -= 1;
                }
                if e - i >= best {
                    if e - i > best {
                        best = e - i;
                        ids.clear()
                    }
                    ids.extend_from_slice(&self.owner[a..b]);
                }
                if i <= 1 {
                    break;
                }
            }
        }
        if ids.is_empty() {
            out.extend_from_slice(b"U\t");
            out.extend_from_slice(name);
            if !eligible {
                out.extend_from_slice(b"\t0")
            }
            out.push(b'\n');
            return;
        }
        ids.sort_unstable();
        ids.dedup();
        out.extend_from_slice(b"C\t");
        out.extend_from_slice(name);
        write!(out, "\t{best}\t").unwrap();
        for id in ids {
            out.extend_from_slice(self.ids[id]);
            out.push(b',')
        }
        out.extend_from_slice(b"\t\n");
    }
}

pub fn proteins(data: &[u8], db: &[u8]) -> Vec<u8> {
    let f = Protein::open(db);
    let mut out = Vec::new();
    let mut seq = Vec::new();
    let mut name = None;
    for raw in data.split(|&x| x == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if let Some(header) = line.strip_prefix(b">") {
            if let Some(prev) = name.replace(header) {
                f.search(prev, &seq, &mut out)
            }
            seq.clear();
        } else {
            seq.extend(
                line.iter()
                    .filter(|x| x.is_ascii_alphabetic())
                    .map(|x| f.symbols[x.to_ascii_uppercase() as usize]),
            );
        }
    }
    if let Some(prev) = name {
        f.search(prev, &seq, &mut out)
    }
    out
}
