// SPDX-License-Identifier: MIT
use std::{collections::HashMap,env,fs,io::{self,Write}};

#[derive(Default)]
struct Tx<'a> {
    seq: &'a str,
    source: &'a str,
    tid: &'a str,
    gene: &'a str,
    name: &'a str,
    strand: &'a str,
    exons: Vec<(u32,u32,&'a str)>,
    cds: Vec<(u32,u32,&'a str)>,
}

fn main() {
    let a: Vec<_> = env::args().skip(1).collect();
    assert!(a.len()==2 || (a.len()==4 && a[2]=="-o" && a[0]!=a[3]));
    assert_eq!(a[1],"-T");
    let file = fs::read_to_string(&a[0]).unwrap();
    let mut groups = HashMap::new();
    for line in file.lines().filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut it = line.splitn(9,'\t');
        let fields: [&str;9] = std::array::from_fn(|_| it.next().unwrap());
        let [seq,source,kind,left,right,_,strand,phase,attrs] = fields;
        if !matches!(kind, "transcript"|"exon"|"CDS") { continue; }
        let mut tid = "";
        let mut gene = "";
        let mut name = "";
        for field in attrs.split(';') {
            if let Some((key,value)) = field.trim().split_once(char::is_whitespace) {
                let val = value.trim().trim_matches('"');
                match key {
                    "transcript_id" => tid = val,
                    "gene_id" => gene = val,
                    "gene_name" => name = val,
                    _ => {}
                }
            }
        }
        assert!(!tid.is_empty() && matches!(strand,"+"|"-"|"."));
        let tx = groups.entry(tid).or_insert_with(||Tx{seq,source,tid,gene,name,strand,..Tx::default()});
        if tx.gene.is_empty() { tx.gene = gene; }
        if tx.name.is_empty() { tx.name = name; }
        if kind == "transcript" {continue;}
        let start = left.parse().unwrap();
        let end = right.parse().unwrap();
        assert!(start>0 && end>=start);
        if kind == "exon" { tx.exons.push((start,end,".")); }
        else { tx.cds.push((start,end,phase)); }
    }
    let mut txs = Vec::new();
    for mut tx in groups.into_values() {
        tx.cds.sort_by_key(|p| (p.0,p.1));
        if tx.exons.is_empty() {tx.exons = tx.cds.iter().map(|p| (p.0,p.1,".")).collect();}
        if tx.exons.is_empty() {continue;}
        tx.exons.sort_by_key(|p| (p.0,p.1));
        txs.push(tx);
    }
    txs.sort_by_key(|t| (t.seq, t.exons[0].0, t.exons.last().unwrap().1,t.strand,t.tid));
    let mut out = Vec::with_capacity(file.len());
    for tx in txs {
        let gene = if tx.gene.is_empty() { tx.tid } else { tx.gene };
        for (kind,parts) in [("exon",tx.exons),("CDS",tx.cds)] {
            for (start,end,phase) in parts {
                write!(out,"{}\t{}\t{kind}\t{start}\t{end}\t.\t{}\t{phase}\ttranscript_id \"{}\"; gene_id \"{gene}\";", tx.seq,tx.source,tx.strand,tx.tid).unwrap();
                if !tx.name.is_empty() { write!(out," gene_name \"{}\";",tx.name).unwrap(); }
                out.push(b'\n');
            }
        }
    }
    if a.len()==2 || a[3]=="-" { io::stdout().write_all(&out).unwrap(); }
    else { fs::write(&a[3],out).unwrap(); }
}
