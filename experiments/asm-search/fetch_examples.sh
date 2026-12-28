#!/usr/bin/env bash
# Run from experiments/asm-search in a clean checkout.
set -eu
mkdir -p build/stock
cd build/stock
curl --retry 4 --retry-all-errors -fsSL 'https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz' -o mmseqs-linux-avx2.tar.gz
echo '170e3e73e73449c43619ef9ee3de1401bc653df9ec3fe1761d00ee042846cc9d  mmseqs-linux-avx2.tar.gz' | sha256sum -c -
tar xzf mmseqs-linux-avx2.tar.gz 'mmseqs/bin/mmseqs'
curl --retry 4 --retry-all-errors -fsSL 'https://raw.githubusercontent.com/soedinglab/MMseqs2/ae60ef6964f3de689139bcfe290d9fad18f70b06/examples/DB.fasta' -o DB.fasta
test "$(git hash-object DB.fasta)" = 1689f24943ff3df1f949a232b17757d398205028
curl --retry 4 --retry-all-errors -fsSL 'https://raw.githubusercontent.com/soedinglab/MMseqs2/ae60ef6964f3de689139bcfe290d9fad18f70b06/examples/QUERY.fasta' -o QUERY.fasta
test "$(git hash-object QUERY.fasta)" = 2d0eec3d6a7db4810d5394e7262b55adbf231ee6
curl --retry 4 --retry-all-errors -fsSL 'https://github.com/steineggerlab/foldseek/releases/download/11-b853a93/foldseek-linux-avx2.tar.gz' -o foldseek-linux-avx2.tar.gz
echo '322a33e62ac13b63b5f467b825c3c295b129deb4e0f0a445122478fee07859cf  foldseek-linux-avx2.tar.gz' | sha256sum -c -
tar xzf foldseek-linux-avx2.tar.gz 'foldseek/bin/foldseek'
curl --retry 4 --retry-all-errors -fsSL 'https://raw.githubusercontent.com/steineggerlab/foldseek/b853a934220a12e4a1815dbc7640b88dc9f17c75/example/1tim.pdb.gz' -o 1tim.pdb.gz
test "$(git hash-object 1tim.pdb.gz)" = cbc71f16c2120e850358e2fcd697c038c2e00bcd
gzip -d 1tim.pdb.gz
curl --retry 4 --retry-all-errors -fsSL 'https://raw.githubusercontent.com/steineggerlab/foldseek/b853a934220a12e4a1815dbc7640b88dc9f17c75/example/8tim.pdb.gz' -o 8tim.pdb.gz
test "$(git hash-object 8tim.pdb.gz)" = 88f2445a5745d4fe046eebeded1258e960aad392
gzip -d 8tim.pdb.gz
while read -r name sha; do
  curl --retry 4 --retry-all-errors -fsSL "https://raw.githubusercontent.com/steineggerlab/foldseek/b853a934220a12e4a1815dbc7640b88dc9f17c75/example/$name" -o "$name.pdb"
  test "$(git hash-object "$name.pdb")" = "$sha"
done <<'PAIRS'
d1asha_ 546ad1350cbd4aee28c0ec0bcf921805d7a6cace
d1b0ba_ bbdba827c6427cc5f19129a3124109379ea82ed1
d1cg5a_ 7e2fcb5e5fbab1a4df7ee3b10f4ad42633b9788b
d1cg5b_ 871c6f58c1f74e9172e003972004d49761586e19
d1cqxa1 418fc611c0a346115c99d3b0bb9b5b693ef87c22
d1ecaa_ a412b782ab4eb052ede367a0f8d6b778235e400a
d1h97a_ 0ee7239ea8c34159ac3845c750c4fbb705fe758d
d1hlba_ 58430987fc11a626418cfa17b8985d42a23eeb36
d1it2a_ 71569a5082b6028fee8c3b0ee39564128831df5e
d1itha_ 4dc4618c464df0a137451b123ef39c6f9f8d7076
d1jl7a_ eaf848e3cdab28aae9f652dab0088864be65f396
d1mbaa_ e43d7b08e756859068fe93da1dbfd3c02a26804c
d1naza_ 72d37daa1a8b0f6de6f06bc37a3a6eb083d48754
d1or4a_ 4d04f8ab8175f4d514cd208df00f4446787142f1
d1q1fa_ 0c5996ba124a7e32787b3696557d2ade642f7558
d1tu9a_ fae1a5012f4bc7c8c0056403fec7971b7b037266
d1urva_ 37e37be708255adad0da9d0035fd5d86dde1bfe7
d1x9fc_ 6c08871618f983ba7f32864d57713809e4e57700
d1x9fd_ f7a4c80c553a086af49fd2605a0f7d5301e527dc
d2gdma_ 89bc7afe9d3d5500e47e3033cc8e61ac68dd2044
d2nrla_ a7c4729e83e6ad40182335cf7213ed801223f099
d2w72b_ f854cab36a0dacac2973caf0067a8a54a82a12d5
d3boma_ 8f8ec1a4a211b504e357e4a49b6875c5d69e2794
d3g46a_ 8a9eeace31b8430d9b36de43e372072d2cdee7bf
d3lb2a_ 5e83c3e064f6237cf21bb5cb3ce4715efeab45ac
d3mkbb_ dc32f7d6b0aaa0843b53495be7dea3706288a35b
PAIRS
awk '/^>/{n++} n>73' QUERY.fasta > remaining.fa
test "$(grep -c '^>' remaining.fa)" = 427
python3 -B ../../stock_panel.py
grep -c '^>' DB.fasta
awk '/^>/{n++} n<=8' QUERY.fasta > queries.fa
awk '/^>/{n++} n>8 && n<=73' QUERY.fasta > confirm.fa
test "$(grep -c '^>' confirm.fa)" = 65
mkdir -p ../stock-asm/data
curl --retry 4 --retry-all-errors -fsSL 'https://raw.githubusercontent.com/steineggerlab/foldseek/b853a934220a12e4a1815dbc7640b88dc9f17c75/data/evalue_nn.kerasify' -o ../stock-asm/data/evalue_nn.kerasify
