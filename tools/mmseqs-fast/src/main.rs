use mmseqs_fast::workflow;

const USAGE: &str = "mmseqs-fast: MMseqs2-compatible protein search and clustering

usage: mmseqs-fast <module> [<args>...] [options]

modules:
  easy-search    <query.fasta[.gz]> ... <target.fasta[.gz]|targetDB> <alignmentFile> <tmpDir>
  easy-linsearch <query.fasta[.gz]> ... <target.fasta[.gz]|targetDB> <alignmentFile> <tmpDir>
  easy-cluster   <fastaFile[.gz]> ... <clusterPrefix> <tmpDir>
  easy-linclust  <fastaFile[.gz]> ... <clusterPrefix> <tmpDir>
  createdb       <fastaFile[.gz]> ... <sequenceDB>
  search         <queryDB> <targetDB> <alignmentDB> <tmpDir>
  linsearch      <queryDB> <targetDB> <alignmentDB> <tmpDir>
  convertalis    <queryDB> <targetDB> <alignmentDB> <alignmentFile>
  version

Options use MMseqs2 syntax (e.g. --threads 8 -s 5.7 -e 1e-3 --min-seq-id 0.5 -c 0.8).
GPU: --device auto|gpu|cpu (default auto; --gpu 1 = gpu).";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(module) = args.first() else {
        eprintln!("{USAGE}");
        std::process::exit(1);
    };
    let rest = &args[1..];
    match module.as_str() {
        "easy-search" => workflow::easy_search(rest),
        "easy-linsearch" => workflow::easy_linsearch(rest),
        "easy-cluster" => workflow::easy_cluster(rest),
        "easy-linclust" => workflow::easy_linclust(rest),
        "createdb" => workflow::createdb(rest),
        "search" => workflow::search(rest),
        "linsearch" => workflow::linsearch(rest),
        "convertalis" => workflow::convertalis(rest),
        "version" | "--version" => println!("mmseqs-fast {} (MMseqs2 18-8cc5c compatible)", env!("CARGO_PKG_VERSION")),
        "-h" | "--help" | "help" => println!("{USAGE}"),
        m => {
            eprintln!("Error: unknown module '{m}'\n\n{USAGE}");
            std::process::exit(1);
        }
    }
}
