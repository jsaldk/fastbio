use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterKind {
    HmmerFastHmmsearch,
    HmmerFastHmmscan,
    PhmmerFast,
    Passthrough,
}

impl AdapterKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim() {
            "hmmer-fast-hmmsearch" | "hmmsearch" => Ok(Self::HmmerFastHmmsearch),
            "hmmer-fast-hmmscan" | "hmmscan" => Ok(Self::HmmerFastHmmscan),
            "phmmer-fast" | "phmmer" => Ok(Self::PhmmerFast),
            "passthrough" | "stock" => Ok(Self::Passthrough),
            other => Err(format!("unknown adapter kind '{other}'")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HmmerFastHmmsearch => "hmmer-fast-hmmsearch",
            Self::HmmerFastHmmscan => "hmmer-fast-hmmscan",
            Self::PhmmerFast => "phmmer-fast",
            Self::Passthrough => "passthrough",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemberSpec {
    pub name: String,
    pub enabled: bool,
    pub adapter: AdapterKind,
    pub db_version: String,
    pub db_path: String,
    pub exec_path: String,
    pub flags: String,
    pub max_batch: usize,
    pub qualification: String,
}

impl MemberSpec {
    pub fn resolved_db_path(&self, install_root: &str) -> PathBuf {
        resolve_path(install_root, &self.db_path)
    }

    pub fn resolved_exec_path(&self, install_root: &str) -> PathBuf {
        resolve_path(install_root, &self.exec_path)
    }

    pub fn flag_vec(&self) -> Vec<String> {
        self.flags
            .split_whitespace()
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect()
    }
}

fn resolve_path(root: &str, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() || root.is_empty() {
        pb
    } else {
        Path::new(root).join(pb)
    }
}

#[derive(Clone, Debug)]
pub struct ReleaseManifest {
    pub interproscan_version: String,
    pub install_root: String,
    pub members: Vec<MemberSpec>,
}

impl ReleaseManifest {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read manifest '{}': {e}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut interproscan_version = String::new();
        let mut install_root = String::new();
        let mut members = Vec::new();

        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw.trim_end_matches('\r');
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() == 2 {
                match cols[0].trim() {
                    "interproscan_version" => interproscan_version = cols[1].trim().to_string(),
                    "install_root" => install_root = cols[1].trim().to_string(),
                    other => {
                        return Err(format!(
                            "manifest line {line_no}: unknown header key '{other}'"
                        ));
                    }
                }
                continue;
            }
            if cols.len() != 9 {
                return Err(format!(
                    "manifest line {line_no}: expected 2 header columns or 9 member columns, got {}",
                    cols.len()
                ));
            }
            let enabled = match cols[1].trim() {
                "true" | "1" | "yes" => true,
                "false" | "0" | "no" => false,
                other => {
                    return Err(format!(
                        "manifest line {line_no}: invalid enabled flag '{other}'"
                    ));
                }
            };
            let adapter = AdapterKind::parse(cols[2])
                .map_err(|e| format!("manifest line {line_no}: {e}"))?;
            let max_batch: usize = cols[7].trim().parse().map_err(|_| {
                format!(
                    "manifest line {line_no}: invalid max_batch '{}'",
                    cols[7].trim()
                )
            })?;
            if max_batch == 0 {
                return Err(format!("manifest line {line_no}: max_batch must be >= 1"));
            }
            members.push(MemberSpec {
                name: cols[0].trim().to_string(),
                enabled,
                adapter,
                db_version: cols[3].trim().to_string(),
                db_path: cols[4].trim().to_string(),
                exec_path: cols[5].trim().to_string(),
                flags: cols[6].trim().to_string(),
                max_batch,
                qualification: cols[8].trim().to_string(),
            });
        }

        if interproscan_version.is_empty() {
            return Err("manifest missing required key 'interproscan_version'".to_string());
        }

        Ok(Self {
            interproscan_version,
            install_root,
            members,
        })
    }

    pub fn filter_members(&self, appl: Option<&[String]>) -> Result<Vec<MemberSpec>, String> {
        match appl {
            None => Ok(self.members.iter().filter(|m| m.enabled).cloned().collect()),
            Some(requested) => {
                let mut out = Vec::new();
                for req in requested {
                    let found = self
                        .members
                        .iter()
                        .find(|m| m.name.eq_ignore_ascii_case(req))
                        .ok_or_else(|| format!("member '{req}' not found in manifest"))?;
                    out.push(found.clone());
                }
                Ok(out)
            }
        }
    }

    pub fn to_json(&self) -> String {
        let mut s = String::from("{\n");
        s.push_str(&format!(
            "  \"interproscan_version\": \"{}\",\n",
            json_escape(&self.interproscan_version)
        ));
        s.push_str(&format!(
            "  \"install_root\": \"{}\",\n",
            json_escape(&self.install_root)
        ));
        s.push_str("  \"members\": [\n");
        for (i, m) in self.members.iter().enumerate() {
            let comma = if i + 1 == self.members.len() { "" } else { "," };
            s.push_str(&format!(
                "    {{\"name\":\"{}\",\"enabled\":{},\"adapter\":\"{}\",\"db_version\":\"{}\",\"db_path\":\"{}\",\"exec_path\":\"{}\",\"flags\":\"{}\",\"max_batch\":{},\"qualification\":\"{}\"}}{comma}\n",
                json_escape(&m.name),
                m.enabled,
                m.adapter.as_str(),
                json_escape(&m.db_version),
                json_escape(&m.db_path),
                json_escape(&m.exec_path),
                json_escape(&m.flags),
                m.max_batch,
                json_escape(&m.qualification),
            ));
        }
        s.push_str("  ]\n}\n");
        s
    }

    pub fn template() -> &'static str {
        "# interproscan-fast release manifest (TSV)\n\
         # Header keys: key<TAB>value\n\
         interproscan_version\t5.48-83.0\n\
         install_root\t/path/to/interproscan-5.48-83.0\n\
         #\n\
         # Member rows (9 tab-separated columns):\n\
         # member\tenabled\tadapter\tdb_version\tdb_path\texec_path\tflags\tmax_batch\tqualification\n\
         Pfam\ttrue\thmmer-fast-hmmsearch\t33.1\tdata/pfam/33.1/pfam_a.hmm\thmmsearch-fast\t--cut_ga --noali\t4000\tadapter-ready\n\
         TIGRFAM\ttrue\thmmer-fast-hmmsearch\t15.0\tdata/tigrfam/15.0/TIGRFAMs_HMM.LIB\thmmsearch-fast\t--cut_tc --noali\t4000\tadapter-ready\n\
         Gene3D\ttrue\thmmer-fast-hmmsearch\t4.2.0\tdata/gene3d/4.2.0/gene3d_main.hmm\thmmsearch-fast\t--noali\t4000\trequires-postprocess\n\
         PANTHER\tfalse\tpassthrough\t15.0\tdata/panther/15.0/panther.hmm\tbin/panther/panther_score.py\t\t500\tstock-passthrough\n\
         TMHMM\tfalse\tpassthrough\t2.0c\tdata/tmhmm/2.0c/TMHMM2.0c.model\tbin/tmhmm/2.0c/decodeanhmm\t\t16000\tmissing-licensed-binary\n"
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_template_manifest() {
        let m = ReleaseManifest::parse(ReleaseManifest::template()).unwrap();
        assert_eq!(m.interproscan_version, "5.48-83.0");
        assert_eq!(m.members.len(), 5);
        let enabled = m.filter_members(None).unwrap();
        assert_eq!(enabled.len(), 3);
        assert_eq!(enabled[0].name, "Pfam");
        assert_eq!(enabled[0].adapter, AdapterKind::HmmerFastHmmsearch);
    }

    #[test]
    fn rejects_missing_version() {
        let err = ReleaseManifest::parse("Pfam\ttrue\thmmsearch\t33.1\ta\tb\t\t10\tok\n")
            .unwrap_err();
        assert!(err.contains("interproscan_version"));
    }
}
