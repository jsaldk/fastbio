use std::cmp::Ordering;
include!(env!("ORIG_RS"));
include!("direct.rs");
include!("rank.rs");
include!("ffi.rs");

fn check(a: &[u8], b: &[u8]) {
    let c = orig(a,b);
    assert_eq!(blood_compare(a,b), c);
    assert_eq!(natural_cmp(a,b), c);
    let mut i = a.iter().zip(b).take_while(|(x,y)| x==y).count();
    while i!=0 && a[i-1].is_ascii_digit() { i-=1; }
    for (x,y) in [(a,b),(&a[i..],&b[i..])] {
        let u = natural_rank(x);
        let v = natural_rank(y);
        assert_eq!(u,blood_rank(x));
        assert_eq!(v,blood_rank(y));
        assert_eq!(u.cmp(&v).then_with(|| orig(x,y)),c);
    }
}
fn main(){
    let mut samples=vec![vec![]];
    let alphabet=b"\0/019:a\xFF";
    for n in 1..=4 {
        for mut idx in 0..alphabet.len().pow(n) {
            let mut s=vec![];
            for _ in 0..n {s.push(alphabet[idx%alphabet.len()]); idx/=alphabet.len();}
            samples.push(s);
        }
    }
    for a in &samples { for b in &samples { check(a,b); } }
    println!("{} exhaustive pairs, lengths 0 to 4, alphabet size 8",samples.len().pow(2));
    let mut state=1u64;
    let mut rnd=||{state^=state<<13;state^=state>>7;state^=state<<17;state as usize};
    for _ in 0..500_000 {
        let n=rnd()%74;
        let mut a=vec![0;n + rnd()%36];
        let mut b=vec![0;n + rnd()%36];
        for c in a.iter_mut().chain(b.iter_mut()) {
            *c=match rnd()%8 { 0=>rnd() as u8,1..=4=>b'0', _=>b'0'+(rnd()%10) as u8 };
        }
        b[..n].copy_from_slice(&a[..n]);
        check(&a,&b);
    }
    println!("500000 random pairs");
    let mut long=vec![];
    for k in [7,8,9,10,253,254,255,256,263,264,265,321,1000000] {
        for c in b"09" {
            for tail in [b"01a",b"1zz"] {
                let mut s=vec![*c;k];
                s.extend(tail);
                long.push(s);
            }
        }
    }
    for a in &long { for b in &long { check(a,b); } }
    println!("{} long and saturation-boundary pairs",long.len().pow(2));
}
