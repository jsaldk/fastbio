use std::collections::BTreeSet;
use std::process::Command;

fn output(cmd: &mut Command) -> String {
    let result = cmd.output().unwrap();
    assert!(result.status.success(), "{:?}: {:?}", cmd, result.status);
    String::from_utf8(result.stdout).unwrap()
}

fn fastbio(args: &[&str]) -> String {
    output(Command::new(env!("CARGO_BIN_EXE_fastbio")).args(args))
}

fn names(listing: &str) -> BTreeSet<&str> {
    listing
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| name.ends_with("-fast") || *name == "plmc-cuda")
        .collect()
}

#[test]
fn catalog_visibility_does_not_change_direct_lookup() {
    let default = fastbio(&["list"]);
    let all = fastbio(&["list", "--all"]);
    let (visible, full) = (names(&default), names(&all));
    assert!(visible.is_subset(&full));
    assert!(visible.contains("mmseqs-fast") && visible.contains("foldseek-fast"));
    let additional = &full - &visible;
    assert_eq!(additional.len(), 52);
    assert!(additional.contains("jet2-fast") && additional.contains("bowtie1-fast"));

    for name in [
        "fastp-fast", "bbduk-fast", "bwamem-fast", "bowtie2-fast", "snap-fast",
        "samtools-fast", "bamtools-fast", "kallisto-fast", "cuffdiff-fast",
        "abyss-fast", "canu-fast", "sga-fast",
    ] {
        assert!(additional.contains(name), "{name} should be available only by request");
    }

    for cmd in ["help", "info", "bench", "doctor"] {
        let default = fastbio(&[cmd]);
        let all = fastbio(&[cmd, "--all"]);
        assert!(default.contains("mmseqs-fast"));
        for &name in &additional {
            assert!(!default.contains(name), "{cmd} exposed {name}");
            assert!(all.contains(name), "{cmd} --all missed {name}");
        }
    }
    for name in additional {
        assert!(fastbio(&["info", name]).contains(name));
        assert!(fastbio(&["bench", name]).contains(name));
    }
}

#[cfg(unix)]
#[test]
fn installer_visibility_matches_the_cli() {
    let installer = |arg: &str| output(Command::new("bash").args(["../install.sh", arg]));
    let default = installer("--list");
    let all = installer("--list-all");
    let help = installer("--help");
    let cli = fastbio(&["list"]);
    let cli_all = fastbio(&["list", "--all"]);
    let featured = names(&default);
    // A comparison of set differences alone missed a featured installer
    // entry missing from *both* launcher lists.
    assert_eq!(featured, names(&cli));
    assert_eq!(names(&all), names(&cli_all));
    let readme = std::fs::read_to_string("../README.md").unwrap();
    let additional = std::fs::read_to_string("../ADDITIONAL.md").unwrap();
    assert!(readme.starts_with("# fastbio\n\n> **All credit belongs to the original authors"));
    assert_eq!(readme.matches("<table>").count(), 1);
    assert!(!readme.lines().any(|line| line.starts_with("| ")));
    for page in [&readme, &additional] {
        assert!(!page.contains("<details"));
    }
    for name in names(&all) {
        let link = format!("href=\"tools/{name}/README.md\"");
        assert_eq!(readme.matches(&link).count(), usize::from(featured.contains(name)), "{name}");
        assert_eq!(additional.contains(&link), !featured.contains(name), "{name}");
        assert_eq!(help.contains(name), featured.contains(name), "{name}");
    }
}

#[cfg(unix)]
#[test]
fn featured_commands_forward_arguments_and_status() {
    use std::ffi::OsStr;
    use std::fs;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::PermissionsExt;

    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let path = std::env::temp_dir().join(format!("fastbio test {}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let scratch = Scratch(path);
    let launcher = scratch.0.join("fastbio");
    fs::copy(env!("CARGO_BIN_EXE_fastbio"), &launcher).unwrap();
    let listing = fastbio(&["list"]);
    let featured = names(&listing);
    assert!(featured.contains("ufasta-fast"));
    let mut checked = BTreeSet::new();
    for line in listing.lines() {
        let mut cols = line.split_whitespace();
        let Some(name) = cols.next() else { continue };
        if !featured.contains(name) {
            continue;
        }
        let alias = cols.next().unwrap();
        let executable = if name == "dssp-fast" { "mkdssp-fast" } else { name };
        let stub = scratch.0.join(executable);
        fs::write(&stub, b"#!/bin/sh\nprintf '%s\\000' \"$@\"\nexit 23\n").unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o700)).unwrap();
        for prefix in [vec![alias], vec!["run", name]] {
            let result = Command::new(&launcher)
                .args(prefix)
                .args(["--threads=4", "", "two words", "--", "-x", "$HOME*", "é"])
                .arg(OsStr::from_bytes(b"input-\xff"))
                .output()
                .unwrap();
            assert_eq!(result.status.code(), Some(23), "{name} {result:?}");
            assert_eq!(result.stdout, b"--threads=4\0\0two words\0--\0-x\0$HOME*\0\xc3\xa9\0input-\xff\0");
        }
        fs::remove_file(stub).unwrap();
        assert!(checked.insert(name));
    }
    assert_eq!(checked, featured);
    eprintln!("Verified {} canonical names and {} aliases", checked.len(), checked.len());
}
