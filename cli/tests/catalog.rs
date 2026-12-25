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
    assert_eq!(additional.len(), 40);
    assert!(additional.contains("jet2-fast") && additional.contains("bowtie1-fast"));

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
    assert_eq!(&names(&all) - &featured, &names(&cli_all) - &names(&cli));
    let readme = std::fs::read_to_string("../README.md").unwrap();
    let (native, rest) = readme.split_once("\n## Python runners\n").unwrap();
    let additional = rest.split_once("\n## Additional tools\n").unwrap().1;
    let (additional, _) = additional.split_once("\n## Install a Single Tool\n").unwrap();
    for name in names(&all) {
        let link = format!("(tools/{name}/README.md)");
        assert_eq!(native.contains(&link), featured.contains(name), "{name}");
        assert_eq!(additional.contains(&link), !featured.contains(name), "{name}");
        assert_eq!(help.contains(name), featured.contains(name), "{name}");
    }
}
