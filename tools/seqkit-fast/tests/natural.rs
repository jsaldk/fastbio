use std::process::Command;

#[test]
fn padded_numbers_and_equal_keys_remain_stable() {
    let dir = std::env::temp_dir().join(format!("seqkit-numeric-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("input.fa");
    let keys = ["11", "02", "1", "001", "0", "10", "01", "2", "00"];
    let mut records = Vec::new();
    for i in 0..4101 {
        let key = keys[i % keys.len()];
        let text = format!(">shared9_label_{} row{}\nXXXXXXXXXXXX\n", key, i);
        records.push(((key.parse::<u32>().unwrap(), key.len()), text));
    }
    let input: String = records.iter().map(|(_, line)| line.as_str()).collect();
    std::fs::write(&path, input).unwrap();
    for reverse in [false, true] {
        let mut expected = records.clone();
        expected.sort_by(|(a, _), (b, _)| if reverse { b.cmp(a) } else { a.cmp(b) });
        let want: String = expected.iter().map(|(_, line)| line.as_str()).collect();
        for flags in [&["-j", "1"][..], &["-j", "4"], &["-j", "1", "-2"]] {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_seqkit-fast"));
            cmd.args(["sort", "-N"]).args(flags);
            if reverse { cmd.arg("-r"); }
            let result = cmd.arg(&path).output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
            assert!(result.stdout == want.as_bytes(), "reverse={reverse} flags={flags:?}");
        }
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}
