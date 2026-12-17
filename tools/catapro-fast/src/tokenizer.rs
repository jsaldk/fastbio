use crate::weights::UnigramPiece;
use std::collections::HashMap;

/// Exact ProtT5-XL-U50 amino acid tokenizer.
/// Matches Rostlab/prot_t5_xl_uniref50 T5Tokenizer(do_lower_case=False) + CataPro preprocessing:
///   - Optional CataPro truncation: len > 1000 -> seq[..500] + seq[len-500..]
///   - [UZOB] -> X (token 23)
///   - Appends EOS token (1)
pub fn tokenize_prott5(seq: &str, catapro_truncate: bool, max_len: Option<usize>) -> Vec<i32> {
    let cleaned: Vec<u8> = seq
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| b.to_ascii_uppercase())
        .collect();

    let effective: Vec<u8> = if catapro_truncate && cleaned.len() > 1000 {
        let mut v = Vec::with_capacity(1000);
        v.extend_from_slice(&cleaned[..500]);
        v.extend_from_slice(&cleaned[cleaned.len() - 500..]);
        v
    } else if let Some(ml) = max_len {
        if cleaned.len() > ml {
            cleaned[..ml].to_vec()
        } else {
            cleaned
        }
    } else {
        cleaned
    };

    let mut ids = Vec::with_capacity(effective.len() + 1);
    for b in effective {
        let id = match b {
            b'A' => 3,
            b'L' => 4,
            b'G' => 5,
            b'V' => 6,
            b'S' => 7,
            b'R' => 8,
            b'E' => 9,
            b'D' => 10,
            b'T' => 11,
            b'I' => 12,
            b'P' => 13,
            b'K' => 14,
            b'F' => 15,
            b'Q' => 16,
            b'N' => 17,
            b'Y' => 18,
            b'M' => 19,
            b'H' => 20,
            b'W' => 21,
            b'C' => 22,
            b'X' | b'U' | b'Z' | b'O' | b'B' => 23,
            _ => 2, // <unk>
        };
        ids.push(id);
    }
    ids.push(1); // </s> EOS
    ids
}

/// Pure-Rust SentencePiece Unigram Viterbi tokenizer matching HuggingFace T5Tokenizer (MolT5-base).
pub struct UnigramTokenizer {
    trie_nodes: Vec<TrieNode>,
    unk_id: i32,
    eos_id: i32,
    unk_score: f64,
}

#[derive(Default)]
struct TrieNode {
    children: HashMap<u8, usize>,
    token: Option<(i32, f64)>,
}

impl UnigramTokenizer {
    pub fn from_pieces(pieces: &[UnigramPiece]) -> Self {
        let mut trie_nodes = vec![TrieNode::default()];
        let mut min_score = 0.0f64;
        let mut unk_id = 2i32;

        for (idx, p) in pieces.iter().enumerate() {
            if p.flags == 2 {
                unk_id = idx as i32;
                continue;
            }
            if p.flags == 1 || p.flags == 3 || p.piece.is_empty() {
                continue;
            }
            let sc = p.score as f64;
            if sc < min_score {
                min_score = sc;
            }
            let mut cur = 0usize;
            for &b in p.piece.as_bytes() {
                let next = if let Some(&nxt) = trie_nodes[cur].children.get(&b) {
                    nxt
                } else {
                    let nid = trie_nodes.len();
                    trie_nodes.push(TrieNode::default());
                    trie_nodes[cur].children.insert(b, nid);
                    nid
                };
                cur = next;
            }
            trie_nodes[cur].token = Some((idx as i32, sc));
        }

        // SentencePiece default unknown penalty: min_score - 10.0
        let unk_score = min_score - 10.0;
        Self {
            trie_nodes,
            unk_id,
            eos_id: 1,
            unk_score,
        }
    }

    /// Normalize input the SentencePiece way for SMILES:
    /// collapse/strip leading/trailing ASCII whitespace, prepend '▁' (U+2581), replace spaces with '▁'.
    fn normalize_spiece(text: &str) -> String {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        let mut out = String::with_capacity(trimmed.len() + 8);
        out.push('\u{2581}');
        let mut prev_ws = false;
        for ch in trimmed.chars() {
            if ch.is_whitespace() {
                if !prev_ws {
                    out.push('\u{2581}');
                    prev_ws = true;
                }
            } else {
                out.push(ch);
                prev_ws = false;
            }
        }
        out
    }

    /// Encode text with Viterbi Unigram DP + trailing EOS token (1).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let norm = Self::normalize_spiece(text);
        if norm.is_empty() {
            return vec![self.eos_id];
        }
        let bytes = norm.as_bytes();
        let n = bytes.len();

        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut prev_pos = vec![0usize; n + 1];
        let mut chosen_id = vec![self.unk_id; n + 1];
        best_score[0] = 0.0;

        let mut i = 0usize;
        while i < n {
            if best_score[i] == f32::NEG_INFINITY {
                i += 1;
                continue;
            }
            let base = best_score[i];
            let mut matched_any = false;
            let mut cur = 0usize;
            for j in i..n {
                if let Some(&nxt) = self.trie_nodes[cur].children.get(&bytes[j]) {
                    cur = nxt;
                    if let Some((tid, sc)) = self.trie_nodes[cur].token {
                        let cand = base + sc as f32;
                        if cand >= best_score[j + 1] {
                            best_score[j + 1] = cand;
                            prev_pos[j + 1] = i;
                            chosen_id[j + 1] = tid;
                        }
                        matched_any = true;
                    }
                } else {
                    break;
                }
            }
            // Fallback single UTF-8 char as <unk> if no vocab piece covers starting at i
            if !matched_any {
                let ch_len = norm[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                let cand = base + self.unk_score as f32;
                if cand >= best_score[i + ch_len] {
                    best_score[i + ch_len] = cand;
                    prev_pos[i + ch_len] = i;
                    chosen_id[i + ch_len] = self.unk_id;
                }
            }
            let ch_len = norm[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            i += ch_len;
        }

        // Backtrack and merge consecutive <unk> tokens (standard SentencePiece behavior)
        let mut rev = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let tid = chosen_id[pos];
            rev.push(tid);
            pos = prev_pos[pos];
        }
        rev.reverse();

        let mut out = Vec::with_capacity(rev.len() + 1);
        for tid in rev {
            if tid == self.unk_id && out.last() == Some(&self.unk_id) {
                continue;
            }
            out.push(tid);
        }
        out.push(self.eos_id);
        out
    }
}
