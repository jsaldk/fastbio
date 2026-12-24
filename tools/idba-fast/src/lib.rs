pub mod cli;
pub mod dbg;
pub mod gpu;
pub mod gzip;
pub mod kmer;
pub mod scaffold;
pub mod seqio;
pub mod simd;

pub fn run_cli(args: &[String]) -> i32 {
    match cli::dispatch(args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("idba-fast error: {}", msg);
            1
        }
    }
}
