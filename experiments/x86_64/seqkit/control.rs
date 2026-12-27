// Rust algorithm control for the same, restricted, successful sort inputs.
// Same mmap, natural key, 8 radix passes, tie groups, 60-byte lines, 1 MiB output.
// The group sorter uses stable slice sorting. This is not an instruction-level port.
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufWriter, Write, stdout};
use std::os::fd::AsRawFd;
include!("../../blood/seqkit/direct.rs");

fn rank(mut a: &[u8]) -> [u64;4] {
    let mut bytes=[0u8;32];
    let mut n=0;
    while n<32 && !a.is_empty() {
        let c=a[0];
        if !c.is_ascii_digit() {
            bytes[n]=c;
            n+=1;
            a=&a[1..];
            continue;
        }
        let zeros=a.iter().take_while(|&&b| b==b'0').count();
        a=&a[zeros..];
        let k=a.iter().take_while(|b| b.is_ascii_digit()).count();
        bytes[n]=48+k.min(9) as u8;
        n+=1;
        if k>=9 {
            if n==32 {break}
            bytes[n]=(k-9).min(255) as u8;
            n+=1;
            if k>=264 {break}
        }
        let take=k.min(32-n);
        bytes[n..n+take].copy_from_slice(&a[..take]);
        n+=take;
        if n==32 {break}
        bytes[n]=zeros.min(255) as u8;
        n+=1;
        if zeros>=255 {break}
        a=&a[k..];
    }
    std::array::from_fn(|i|u64::from_be_bytes(bytes[i*8..i*8+8].try_into().unwrap()))
}

struct Row<'a> {
    header: &'a [u8],
    body: &'a [u8],
    key: [u64;4],
}
impl Row<'_> {
    fn id(&self) -> &[u8] {
        self.header[1..].split(|b|matches!(*b,b' '|b'\t'|b'\r')).next().unwrap()
    }
}
fn line<'a>(input: &mut &'a [u8]) -> &'a [u8] {
    let (a,b) = match input.iter().position(|&b|b==10) {
        Some(i) => (&input[..i], &input[i+1..]),
        None => (*input,&[][..]),
    };
    *input=b;
    a.strip_suffix(b"\r").unwrap_or(a)
}
fn main() {
    let file=File::open(std::env::args_os().nth(1).unwrap()).unwrap();
    let n=file.metadata().unwrap().len() as usize;
    if n==0 {return}
    assert!(n<=isize::MAX as usize);
    extern "C" {fn mmap(addr:*mut u8,len:usize,prot:i32,flags:i32,fd:i32,offset:i64)->*mut u8;}
    // Linux x86-64, private read-only mapping of a stable regular file until exit.
    let p=unsafe { mmap(std::ptr::null_mut(),n,1,2,file.as_raw_fd(),0) };
    assert!(p as isize != -1 && !p.is_null());
    let mut data=unsafe{std::slice::from_raw_parts(p,n)};
    let mut rows=Vec::with_capacity((n/128).min(1<<20));
    while !data.is_empty() {
        assert!(data[0]==b'>' && rows.len()<(1<<20));
        let header=line(&mut data);
        let body=if data.is_empty() || data[0]==b'>' {&[][..]} else {line(&mut data)};
        rows.push(Row{header,body,key:[0;4]});
    }
    let first=rows[0].id();
    let mut skip=first.len();
    for row in &rows[1..] {
        skip=first[..skip].iter().zip(row.id()).take_while(|(a,b)|a==b).count();
        if skip==0 {break}
    }
    while skip>0 && first[skip-1].is_ascii_digit(){skip-=1}
    let mut idx=Vec::with_capacity(rows.len());
    for (i,row) in rows.iter_mut().enumerate() {
        row.key=rank(&row.id()[skip..]);
        idx.push((row.key[0],i));
    }
    if !idx.windows(2).all(|w|w[0].0<w[1].0) {
        let mut dest=vec![(0u64,0usize);idx.len()];
        for shift in (0..64).step_by(8) {
            let digit=|k:u64| (k>>shift) as u8 as usize;
            let mut buckets=[0usize;256];
            for &(k,_) in &idx { buckets[digit(k)]+=1; }
            if buckets[digit(idx[0].0)]==idx.len(){continue}
            let mut offset=0;
            for count in &mut buckets {let v=*count;*count=offset;offset+=v;}
            for &item in &idx {
                let b=&mut buckets[digit(item.0)];
                dest[*b]=item;
                *b+=1;
            }
            std::mem::swap(&mut idx,&mut dest);
        }
        for group in idx.chunk_by_mut(|a,b|a.0==b.0) {
            if group.len()>1 {
                group.sort_by(|x,y| {
                    let (a,b)=(&rows[x.1],&rows[y.1]);
                    a.key.cmp(&b.key).then_with(||natural_cmp(&a.id()[skip..], &b.id()[skip..]))
                });
            }
        }
    }
    let mut out=BufWriter::with_capacity(1<<20,stdout().lock());
    for (_,i) in idx {
        let row=&rows[i];
        out.write_all(row.header).unwrap();
        out.write_all(b"\n").unwrap();
        if row.body.is_empty(){out.write_all(b"\n").unwrap()}
        for chunk in row.body.chunks(60) {
            out.write_all(chunk).unwrap();
            out.write_all(b"\n").unwrap();
        }
    }
    out.flush().unwrap();
}
